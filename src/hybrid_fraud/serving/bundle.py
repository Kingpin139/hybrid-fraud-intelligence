"""
Write one complete, versioned artifact: checkpoint + preprocessing + TorchScript + ONNX + manifest.
"""

from __future__ import annotations

import json
import shutil
import traceback
from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch

from ..models import RelationalTemporalFusionModel
from . import export as ex
from .artifacts import read_latest, reserve_version, set_latest, write_manifest
from .checkpoint import save_checkpoint
from .preprocessing import IEEECISPreprocessor, PreparedBatch


def _error(exc: BaseException) -> str:
    last = traceback.format_exception_only(type(exc), exc)[-1].strip()
    return last[:2000]


def save_artifact(
    model: RelationalTemporalFusionModel,
    preprocessor: IEEECISPreprocessor,
    artifacts_root: Union[str, Path] = "artifacts",
    *,
    example_batch: PreparedBatch,
    parity_batch: Optional[PreparedBatch] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    metrics: Optional[Dict[str, Any]] = None,
    training: Optional[Dict[str, Any]] = None,
    export_torchscript: bool = True,
    export_onnx: bool = True,
    onnx_opset: int = ex.DEFAULT_OPSET,
    atol: float = 1e-4,
    rtol: float = 1e-4,
    make_latest: bool = True,
    notes: Optional[str] = None,
) -> Path:
    """
    Save everything needed to serve ``model`` into a new ``<artifacts_root>/vN`` and return it.

    * ``example_batch`` traces / exports the serving wrapper; ``parity_batch`` (default: the same)
      is used for the eager-vs-TorchScript-vs-ONNX parity check — use a batch of a *different size*
      to also exercise the dynamic axes.
    * An export that fails is recorded with its error in the manifest (``status: "failed"``) and the
      artifact is still written; an export whose parity check fails is kept but marked
      ``status: "parity_failed"`` and :class:`FraudPipeline` refuses to serve it.
    * The previous ``latest`` is recorded as ``parent_version``; with ``make_latest`` the new
      version becomes ``latest``.
    """
    root = Path(artifacts_root)
    model = model.eval()
    parity_batch = parity_batch or example_batch
    parent = read_latest(root)
    out = reserve_version(root)
    try:
        ckpt_summary = save_checkpoint(
            model,
            out / "model" / "checkpoint.pt",
            optimizer=optimizer,
            optimizer_path=(out / "model" / "optimizer.pt") if optimizer is not None else None,
        )
        (out / "model" / "model_config.json").write_text(json.dumps(model.config, indent=2))
        pre_files = preprocessor.save(out / "preprocessing")

        serving_dir = out / "serving"
        serving_dir.mkdir()
        serving = ex.ServingModel(model, preprocessor.time_scale)
        exports: Dict[str, Any] = {}
        ts_module = None
        sess = None

        if export_torchscript:
            try:
                ex.export_torchscript(serving, serving_dir / "model.torchscript.pt")
                ts_module = ex.load_torchscript(serving_dir / "model.torchscript.pt")
                exports["torchscript"] = {
                    "file": "serving/model.torchscript.pt",
                    "method": "torch.jit.script(ServingModel)",
                    "status": "ok",
                }
            except Exception as exc:  # recorded honestly, artifact still usable via eager
                exports["torchscript"] = {"status": "failed", "error": _error(exc)}
        else:
            exports["torchscript"] = {"status": "skipped"}

        if export_onnx:
            try:
                meta = ex.export_onnx(
                    serving,
                    example_batch.serving_args(serving.node_types, serving.edge_types),
                    serving_dir / "model.onnx",
                    opset=onnx_opset,
                )
                exports["onnx"] = {"file": "serving/model.onnx", "status": "ok", **meta}
                try:
                    sess = ex.onnx_session(serving_dir / "model.onnx")
                except ImportError:
                    exports["onnx"]["status"] = "unverified"
                    exports["onnx"]["error"] = "onnxruntime not installed; parity not checked"
            except Exception as exc:
                (serving_dir / "model.onnx").unlink(missing_ok=True)
                exports["onnx"] = {"status": "failed", "error": _error(exc)}
        else:
            exports["onnx"] = {"status": "skipped"}

        parity = ex.parity_report(
            model,
            parity_batch,
            preprocessor.time_scale,
            serving=serving,
            torchscript_module=ts_module,
            onnx_sess=sess,
            atol=atol,
            rtol=rtol,
        )
        for name in ("torchscript", "onnx"):
            if name in parity and exports[name]["status"] == "ok":
                exports[name]["parity_passed"] = parity[name]["passed"]
                if not parity[name]["passed"]:
                    exports[name]["status"] = "parity_failed"

        serving_config = {
            "format_version": 1,
            "wrapper": "hybrid_fraud.serving.export.ServingModel",
            "node_types": serving.node_types,
            "edge_types": serving.edge_types,
            "input_names": ex.onnx_input_names(serving.node_types, serving.edge_types),
            "output_names": ex.OUTPUT_NAMES,
            "time_scale": preprocessor.time_scale,
            "onnx_opset": onnx_opset,
            "notes": "Eval-mode semantics (dropout off). RBGNNPlus memory is not supported.",
        }
        (serving_dir / "serving_config.json").write_text(json.dumps(serving_config, indent=2))

        content = {
            "parent_version": parent,
            "notes": notes,
            "contents": {
                "checkpoint": "model/checkpoint.pt",
                "model_config": "model/model_config.json",
                "optimizer": "model/optimizer.pt" if optimizer is not None else None,
                "preprocessing": [f"preprocessing/{p}" for p in pre_files],
                "serving_config": "serving/serving_config.json",
                "torchscript": exports["torchscript"].get("file"),
                "onnx": exports["onnx"].get("file"),
            },
            "model": {
                "class": f"{type(model).__module__}.{type(model).__name__}",
                "config": model.config,
                **ckpt_summary,
            },
            "preprocessing": {
                "featurizer_features": len(preprocessor.featurizer.feature_names_),
                "entity_vocab_sizes": {k: len(v) for k, v in preprocessor.entity_vocab.items()},
                "card_key": preprocessor.card_key,
                "time_scale": preprocessor.time_scale,
                "train_end": preprocessor.graph_config["train_end"],
                "val_end": preprocessor.graph_config["val_end"],
            },
            "training": training or {},
            "metrics": metrics or {},
            "exports": exports,
            "parity": parity,
        }
        write_manifest(out, content)
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)  # only removes the directory reserved above
        raise
    if make_latest:
        set_latest(root, out.name)
    return out
