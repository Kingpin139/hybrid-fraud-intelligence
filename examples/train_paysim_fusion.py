"""
Train and benchmark the RB-GNN+ + LightGBM fusion pipeline on Kaggle PaySim (ealaxi/paysim1).

Usage:
    python examples/train_paysim_fusion.py \
        --csv-path /path/to/PS_20174392719_1491204439457_log.csv \
        --artifact-dir /workspace/hfi-save/real-artifacts/paysim-fusion

If --csv-path is omitted, downloads ealaxi/paysim1 via kagglehub.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from hybrid_fraud.data.paysim import load_paysim_dataset, temporal_split_paysim
from hybrid_fraud.models.paysim_fusion import PaySimFusionConfig, PaySimFusionPipeline


def _resolve_csv_path(csv_path: str | None) -> Path:
    if csv_path:
        p = Path(csv_path)
        if not p.is_file():
            raise FileNotFoundError(f"PaySim CSV not found at {p}")
        return p
    import kagglehub

    folder = Path(kagglehub.dataset_download("ealaxi/paysim1"))
    csvs = sorted(folder.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV file found in downloaded Kaggle PaySim folder: {folder}")
    return csvs[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RB-GNN+ + LightGBM fusion on Kaggle PaySim")
    parser.add_argument("--csv-path", type=str, default=None, help="Path to PaySim CSV")
    parser.add_argument(
        "--artifact-dir",
        type=str,
        default="artifacts/paysim-fusion",
        help="Output directory for the saved fusion artifact bundle",
    )
    parser.add_argument("--max-rows", type=int, default=None, help="Optional row cap after filter")
    parser.add_argument("--gnn-epochs", type=int, default=10, help="Stage 1 RB-GNN+ epochs")
    parser.add_argument("--window-size", type=int, default=80_000, help="GNN temporal window size")
    parser.add_argument("--hidden-dim", type=int, default=16, help="RB-GNN+ hidden dimension")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    t0 = time.perf_counter()
    csv_path = _resolve_csv_path(args.csv_path)
    print(f"[1/4] Loading Kaggle PaySim from {csv_path} ...")
    df = load_paysim_dataset(csv_path, transfer_and_cashout_only=True, max_rows=args.max_rows)
    print(
        f"      Loaded {len(df):,} TRANSFER/CASH_OUT rows "
        f"(fraud={int(df['isFraud'].sum()):,}, {df['isFraud'].mean() * 100:.4f}%) "
        f"in {time.perf_counter() - t0:.1f}s"
    )

    train_df, val_df, test_df = temporal_split_paysim(df)
    print(
        f"[2/4] Strict temporal split by step: "
        f"train={len(train_df):,} (steps {int(train_df['step'].min())}-"
        f"{int(train_df['step'].max())}), "
        f"val={len(val_df):,} (steps {int(val_df['step'].min())}-{int(val_df['step'].max())}), "
        f"test={len(test_df):,} (steps {int(test_df['step'].min())}-{int(test_df['step'].max())})"
    )

    cfg = PaySimFusionConfig(
        hidden_dim=args.hidden_dim,
        gnn_epochs=args.gnn_epochs,
        gnn_window_size=args.window_size,
        seed=args.seed,
    )
    t1 = time.perf_counter()
    print("[3/4] Training Stage 1 RB-GNN+ + Stage 2 LightGBM fusion and baselines ...")
    pipeline, metrics = PaySimFusionPipeline.fit(train_df, val_df, test_df, config=cfg)
    print(f"      Training & evaluation finished in {time.perf_counter() - t1:.1f}s")

    print("\n=== BENCHMARK RESULTS (Kaggle PaySim TRANSFER + CASH_OUT, pre-tx features) ===")
    for name, res in metrics["benchmarks"].items():
        v, te = res["val"], res["test"]
        print(
            f"  {name:24s} | Val ROC={v['roc_auc']:.4f} PR={v['pr_auc']:.4f} "
            f"| Test ROC={te['roc_auc']:.4f} PR={te['pr_auc']:.4f}"
        )

    th = metrics["thresholds"]
    print(
        f"\nThresholds (tuned on val): step_up={th['step_up_threshold']:.4f}, "
        f"hold={th['hold_threshold']:.4f}"
    )
    print("Test bands:")
    for band, stats in th["test_bands"]["bands"].items():
        print(
            f"  {band:32s}: count={stats['count']:,} ({stats['volume_pct']:.2f}% vol), "
            f"fraud={stats['fraud_count']:,} ({stats['fraud_rate_pct']:.2f}% rate, "
            f"{stats['fraud_capture_pct']:.2f}% capture)"
        )

    out_dir = pipeline.save(args.artifact_dir)
    print(f"\n[4/4] Saved SHA-256 verified artifact bundle to {out_dir}")
    reloaded = PaySimFusionPipeline.load(out_dir, verify=True)
    sample = test_df[
        ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "nameDest", "oldbalanceDest"]
    ].head(2)
    preds = reloaded.predict_frame(sample)
    print("Reload verification sample:", json.dumps(preds[0], indent=2))


if __name__ == "__main__":
    main()
