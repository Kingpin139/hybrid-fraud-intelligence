#!/usr/bin/env python
"""
Load a saved artifact (verifying every sha256 in its manifest) and score new raw transactions.

Examples::

    python scripts/load_model.py --list                                   # versions + latest
    python scripts/load_model.py --input new.csv --backend onnx           # score with latest
    python scripts/load_model.py --version v1 --input new.jsonl --history recent.csv \\
        --output out.csv
    python scripts/load_model.py --rollback v1                            # latest -> v1
    python scripts/load_model.py --version v2 --verify-only               # integrity check only

Input files: CSV, JSON (list of records) or JSON Lines with raw IEEE-CIS columns
(TransactionID, TransactionDT, card1 required; TransactionAmt, card2-6, addr1/2, e-mail domains,
C/D/M columns, identity columns ... optional). Labels are not needed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd

from hybrid_fraud.serving import (
    ArtifactIntegrityError,
    FraudPipeline,
    list_versions,
    read_latest,
    resolve_artifact_dir,
    set_latest,
    verify_artifact,
)
from hybrid_fraud.serving.pipeline import BACKENDS


def read_transactions(path: str) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() == ".csv":
        return pd.read_csv(p)
    if p.suffix.lower() in (".jsonl", ".ndjson"):
        return pd.read_json(p, lines=True)
    if p.suffix.lower() == ".json":
        return pd.DataFrame(json.loads(p.read_text()))
    raise SystemExit(f"Unsupported input format: {p.suffix} (use .csv, .json or .jsonl)")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--artifacts", default="artifacts", help="artifacts root or a version directory")
    p.add_argument("--version", default=None, help="vN or 'latest' (default: latest)")
    p.add_argument("--backend", default="eager", choices=BACKENDS)
    p.add_argument("--input", default=None, help="new raw transactions to score")
    p.add_argument("--history", default=None, help="earlier raw transactions (graph context)")
    p.add_argument("--query-time", type=float, default=None, help="default: newest edge time")
    p.add_argument("--output", default=None, help="write predictions CSV here (default: stdout)")
    p.add_argument("--list", action="store_true", help="list versions and the latest pointer")
    p.add_argument("--rollback", default=None, metavar="vN", help="point 'latest' at vN")
    p.add_argument("--verify-only", action="store_true", help="only check manifest hashes")
    p.add_argument("--no-verify", action="store_true", help="skip hash verification (not advised)")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> Optional[pd.DataFrame]:
    args = parse_args(argv)
    root = Path(args.artifacts)

    if args.list:
        latest = read_latest(root)
        for v in list_versions(root):
            man = json.loads((root / v / "manifest.json").read_text())
            mark = "*" if v == latest else " "
            exports = {k: e["status"] for k, e in man.get("exports", {}).items()}
            print(
                f"{mark} {v}  created {man['created_at']}  "
                f"commit {man['git'].get('commit')}  {exports}"
            )
        return None

    if args.rollback:
        target = set_latest(root, args.rollback)
        print(f"latest -> {target.name}")
        return None

    directory = resolve_artifact_dir(root, args.version)
    if args.verify_only:
        try:
            man = verify_artifact(directory)
        except ArtifactIntegrityError as exc:
            print(f"FAILED: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        print(f"OK: {directory} ({len(man['files'])} files match manifest.json)")
        return None

    if not args.input:
        raise SystemExit("--input is required to score transactions.")
    pipe = FraudPipeline.load(directory, backend=args.backend, verify=not args.no_verify)
    history = read_transactions(args.history) if args.history else None
    preds = pipe.predict(read_transactions(args.input), history=history, query_time=args.query_time)
    if args.output:
        preds.to_csv(args.output, index=False)
        print(f"{pipe.version} [{args.backend}]: wrote {len(preds)} predictions to {args.output}")
    else:
        print(f"# artifact {pipe.version}, backend {args.backend}")
        print(preds.to_csv(index=False), end="")
    return preds


if __name__ == "__main__":
    main()
