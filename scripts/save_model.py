#!/usr/bin/env python
"""
Train (or load) a RelationalTemporalFusionModel on IEEE-CIS and save a versioned artifact.

The artifact (``<artifacts-root>/vN/``, never overwritten) bundles:

1. the PyTorch checkpoint — full state_dict plus per-branch state_dicts (relational RB-GNN, temporal
   RBGNN+, attention fusion, static encoder, risk head), the model config and optionally the
   optimizer state;
2. the preprocessing state — fitted transaction featurizer, graph-construction config, entity
   (card / pseudo-user, device, e-mail, address, product) vocabularies and entity node features;
3. TorchScript and ONNX exports of a pure-tensor serving wrapper, with an eager-vs-export parity
   check on a sample batch;

plus ``manifest.json`` (sha256 of every file, package versions, git commit, metrics, parity).

Examples::

    # real data (see README: Data: IEEE-CIS Fraud Detection)
    python scripts/save_model.py --data-dir data/ieee-fraud-detection --nrows 100000 --epochs 50

    # no download: tiny FAKE data in the IEEE-CIS schema (smoke test, metrics are meaningless)
    python scripts/save_model.py --fake-data 600 --epochs 5 --artifacts-root artifacts

    # re-package an existing checkpoint (no training) as a new version
    python scripts/save_model.py --data-dir data/ieee-fraud-detection --nrows 100000 \\
        --init-checkpoint artifacts/v1/model/checkpoint.pt --epochs 0
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

from hybrid_fraud.data import build_ieee_cis_graph, load_ieee_cis, time_split, to_event_graph
from hybrid_fraud.data.fake_ieee_cis import write_fake_ieee_cis
from hybrid_fraud.data.ieee_cis import DOWNLOAD_HELP, IDENTITY_FILE, TRANSACTION_FILE
from hybrid_fraud.models import RelationalTemporalFusionModel
from hybrid_fraud.serving import IEEECISPreprocessor, load_checkpoint, save_artifact


def scores(y_true: np.ndarray, prob: np.ndarray) -> Dict[str, Optional[float]]:
    if len(np.unique(y_true)) < 2:
        return {"auc": None, "pr_auc": None}
    return {
        "auc": float(roc_auc_score(y_true, prob)),
        "pr_auc": float(average_precision_score(y_true, prob)),
    }


def train(
    model: RelationalTemporalFusionModel,
    graph,
    event,
    time_scale: float,
    epochs: int,
    lr: float,
    patience: int,
):
    """Full-batch training; each phase only sees edges up to the end of its period."""
    data, split = graph.data, graph.split
    tx = data["transaction"]
    masks = {"train": tx.train_mask, "val": tx.val_mask, "test": tx.test_mask}
    index = {p: m.nonzero().squeeze(1) for p, m in masks.items()}
    y = {p: tx.y[m] for p, m in masks.items()}
    newest = float(event.edge_time.max()) if event.edge_time.numel() else None
    horizon = {"train": split.train_end, "val": split.val_end, "test": newest}

    def logits(phase: str) -> torch.Tensor:
        out, _ = model(
            data,
            event.x,
            event.edge_index,
            event.edge_time,
            index[phase],
            query_time=horizon[phase],
            time_scale=time_scale,
        )
        return out

    def evaluate(phase: str) -> Dict[str, Optional[float]]:
        model.eval()
        with torch.no_grad():
            prob = torch.softmax(logits(phase), dim=-1)[:, 1]
        return scores(y[phase].numpy(), prob.numpy())

    counts = torch.bincount(y["train"], minlength=2).float().clamp(min=1.0)
    criterion = nn.CrossEntropyLoss(weight=counts.sum() / (2.0 * counts))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    best, best_state, best_epoch, epochs_run = -1.0, copy.deepcopy(model.state_dict()), -1, 0
    t0 = time.time()
    for epoch in range(epochs):
        epochs_run = epoch + 1
        model.train()
        opt.zero_grad()
        loss = criterion(logits("train"), y["train"])
        loss.backward()
        opt.step()
        val = evaluate("val")["pr_auc"]
        if val is not None and val > best:
            best, best_state, best_epoch = val, copy.deepcopy(model.state_dict()), epoch
        elif patience and epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    metrics = {
        "val": evaluate("val"),
        "test": evaluate("test"),
        "best_epoch": best_epoch,
        "epochs_run": epochs_run,
        "train_seconds": round(time.time() - t0, 1),
        "selection": "best validation PR-AUC",
    }
    return metrics, opt


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--data-dir", default=None, help="directory with the Kaggle IEEE-CIS CSVs")
    src.add_argument(
        "--fake-data", type=int, default=None, metavar="N", help="generate N FAKE rows instead"
    )
    p.add_argument("--nrows", type=int, default=None, help="chronological prefix of transactions")
    p.add_argument(
        "--card-key", default="card1_addr1_d1", choices=["card1", "card1_addr1", "card1_addr1_d1"]
    )
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--relational-layers", type=int, default=2)
    p.add_argument("--temporal-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--patience", type=int, default=0, help="early-stopping patience (0 = off)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--init-checkpoint", default=None, help="start from this checkpoint.pt")
    p.add_argument("--save-optimizer", action="store_true", help="also store the optimizer state")
    p.add_argument("--artifacts-root", default="artifacts")
    p.add_argument("--no-torchscript", action="store_true")
    p.add_argument("--no-onnx", action="store_true")
    p.add_argument("--opset", type=int, default=18)
    p.add_argument("--atol", type=float, default=1e-4)
    p.add_argument("--rtol", type=float, default=1e-4)
    p.add_argument("--parity-rows", type=int, default=512, help="rows in the parity sample")
    p.add_argument("--no-latest", action="store_true", help="do not move the 'latest' pointer")
    p.add_argument("--notes", default=None)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> Path:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    tmp = None
    if args.fake_data is not None:
        tmp = tempfile.TemporaryDirectory()
        data_dir = write_fake_ieee_cis(Path(tmp.name) / "ieee", n=args.fake_data, seed=args.seed)
        source = f"FAKE IEEE-CIS-schema data ({args.fake_data} rows, seed {args.seed})"
    else:
        data_dir = Path(args.data_dir or "data/ieee-fraud-detection")
        if not (data_dir / TRANSACTION_FILE).is_file():
            print(
                DOWNLOAD_HELP.format(path=data_dir, files=f"{TRANSACTION_FILE}, {IDENTITY_FILE}"),
                file=sys.stderr,
            )
            raise SystemExit(2)
        source = f"IEEE-CIS {data_dir} (nrows={args.nrows})"

    df = load_ieee_cis(data_dir, nrows=args.nrows)
    split = time_split(df, val_frac=args.val_frac, test_frac=args.test_frac)
    graph = build_ieee_cis_graph(df, split, card_key=args.card_key)
    event = to_event_graph(graph.data)
    pre = IEEECISPreprocessor.from_graph(graph, event)

    if args.init_checkpoint:
        model, _ = load_checkpoint(args.init_checkpoint)
    else:
        model = RelationalTemporalFusionModel.from_graph(
            graph.data,
            event.x.size(1),
            hidden_channels=args.hidden,
            num_relational_layers=args.relational_layers,
            num_temporal_layers=args.temporal_layers,
            dropout=args.dropout,
        )
    metrics: Dict[str, Any]
    opt = None
    if args.epochs > 0:
        metrics, opt = train(
            model, graph, event, pre.time_scale, args.epochs, args.lr, args.patience
        )
    else:
        metrics = {"note": "no training run (epochs=0)"}
    model.eval()

    # Export sample: newest rows. Parity sample: a different-sized slice with earlier history,
    # so the dynamic axes are exercised as well.
    n = len(df)
    k = max(2, min(args.parity_rows, n // 4))
    example = pre.build(df.iloc[n - k :])
    m = max(2, min(k + 7, n // 3))
    lo = max(0, n // 2 - m)
    parity = pre.build(df.iloc[lo : lo + m], history=df.iloc[max(0, lo - 2 * m) : lo])

    training = {
        "data": source,
        "rows": n,
        "fraud_rate": float(df["isFraud"].mean()),
        "train/val/test": [int(split.train.sum()), int(split.val.sum()), int(split.test.sum())],
        "args": {k2: v for k2, v in vars(args).items()},
    }
    out = save_artifact(
        model,
        pre,
        args.artifacts_root,
        example_batch=example,
        parity_batch=parity,
        optimizer=opt if args.save_optimizer else None,
        metrics=metrics,
        training=training,
        export_torchscript=not args.no_torchscript,
        export_onnx=not args.no_onnx,
        onnx_opset=args.opset,
        atol=args.atol,
        rtol=args.rtol,
        make_latest=not args.no_latest,
        notes=args.notes,
    )
    manifest = json.loads((out / "manifest.json").read_text())
    print(f"Saved {out}  (latest -> {(Path(args.artifacts_root) / 'latest').read_text().strip()})")
    for name, info in manifest["exports"].items():
        diffs = manifest["parity"].get(name, {}).get("max_abs_diff")
        print(f"  {name:<12} status={info['status']:<14} max|diff| vs eager={diffs}")
    print(f"  metrics: {json.dumps(metrics)}")
    if tmp is not None:
        tmp.cleanup()
    return out


if __name__ == "__main__":
    main()
