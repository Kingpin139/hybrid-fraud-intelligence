"""
Load an artifact version and score new raw transactions with the eager, TorchScript or ONNX backend.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd

from . import export as ex
from .artifacts import resolve_artifact_dir, verify_artifact
from .checkpoint import load_checkpoint
from .preprocessing import IEEECISPreprocessor, PreparedBatch

BACKENDS = ("eager", "torchscript", "onnx")


class FraudPipeline:
    """Preprocessor + model (eager PyTorch, TorchScript or ONNX Runtime) from one artifact."""

    def __init__(self, artifact_dir: Path, manifest: Dict[str, Any], backend: str):
        self.artifact_dir = artifact_dir
        self.manifest = manifest
        self.version = manifest["version"]
        self.backend = backend
        self.preprocessor = IEEECISPreprocessor.load(artifact_dir / "preprocessing")
        self.serving_config = json.loads(
            (artifact_dir / "serving" / "serving_config.json").read_text()
        )
        self.node_types = self.serving_config["node_types"]
        self.edge_types = self.serving_config["edge_types"]
        self.model = None
        self.module = None
        self.session = None
        if backend == "eager":
            self.model, _ = load_checkpoint(artifact_dir / "model" / "checkpoint.pt")
        elif backend in ("torchscript", "onnx"):
            info = manifest["exports"].get(backend, {})
            if info.get("status") != "ok":
                raise RuntimeError(
                    f"{backend} export of {self.version} is not usable "
                    f"(status={info.get('status')!r}, error={info.get('error')!r}); "
                    "use backend='eager'."
                )
            path = artifact_dir / info["file"]
            if backend == "torchscript":
                self.module = ex.load_torchscript(path)
            else:
                self.session = ex.onnx_session(path)
        else:
            raise ValueError(f"backend must be one of {BACKENDS}.")

    @classmethod
    def load(
        cls,
        path: Union[str, Path] = "artifacts",
        version: Optional[str] = None,
        backend: str = "eager",
        verify: bool = True,
    ) -> FraudPipeline:
        """
        ``path``: an artifacts root (``version`` = "vN" / "latest" / None) or a version directory.
        With ``verify`` (default) every file's sha256 is checked against the manifest first.
        """
        directory = resolve_artifact_dir(path, version)
        if verify:
            manifest = verify_artifact(directory)
        else:
            manifest = json.loads((directory / "manifest.json").read_text())
        return cls(directory, manifest, backend)

    def prepare(
        self,
        transactions: pd.DataFrame,
        history: Optional[pd.DataFrame] = None,
        query_time: Optional[float] = None,
    ) -> PreparedBatch:
        return self.preprocessor.build(transactions, history=history, query_time=query_time)

    def outputs(self, batch: PreparedBatch) -> Dict[str, np.ndarray]:
        if self.backend == "eager":
            return ex.eager_outputs(self.model, batch, self.preprocessor.time_scale)  # type: ignore[arg-type]
        if self.backend == "torchscript":
            return ex.module_outputs(self.module, batch, self.node_types, self.edge_types)
        return ex.onnx_outputs(self.session, batch, self.node_types, self.edge_types)

    def predict(
        self,
        transactions: pd.DataFrame,
        history: Optional[pd.DataFrame] = None,
        query_time: Optional[float] = None,
    ) -> pd.DataFrame:
        """One row per transaction: TransactionID, fraud_probability and the fusion coefficients."""
        batch = self.prepare(transactions, history=history, query_time=query_time)
        out = self.outputs(batch)
        w = out["fusion_weights"]
        return pd.DataFrame(
            {
                "TransactionID": batch.transaction_ids,
                "fraud_probability": out["fraud_probability"].astype(np.float64),
                "alpha_graph": w[:, 0],
                "beta_temporal": w[:, 1],
                "gamma_static": w[:, 2],
            }
        )
