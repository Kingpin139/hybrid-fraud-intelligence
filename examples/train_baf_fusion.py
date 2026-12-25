"""Train and benchmark the RB-GNN+ + LightGBM fusion pipeline on Feedzai BAF (Base.csv)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hybrid_fraud.data.baf import load_baf_dataset
from hybrid_fraud.models.baf_fusion import BAFFusionConfig, BAFFusionPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Feedzai BAF RB-GNN+ + LightGBM fusion.")
    parser.add_argument("--csv", required=True, help="Path to Feedzai BAF Base.csv")
    parser.add_argument("--output-dir", required=True, help="Directory to save artifact bundle")
    parser.add_argument(
        "--max-rows", type=int, default=None, help="Optional row cap for quick runs"
    )
    parser.add_argument("--gnn-epochs", type=int, default=12)
    parser.add_argument("--max-train-windows", type=int, default=60)
    args = parser.parse_args()

    df = load_baf_dataset(args.csv, max_rows=args.max_rows)
    cfg = BAFFusionConfig(
        gnn_epochs=args.gnn_epochs,
        max_train_windows=args.max_train_windows,
    )
    pipeline, metrics = BAFFusionPipeline.train(df, config=cfg)
    out = pipeline.save(Path(args.output_dir))
    print(f"Saved BAF fusion artifacts to {out}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
