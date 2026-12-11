"""
Model artifacts: versioned checkpoints, preprocessing state, TorchScript / ONNX exports.

Layout of one artifact version (``artifacts/vN/``)::

    manifest.json                      every file + sha256 + size, versions, config, metrics, parity
    model/checkpoint.pt                full state_dict + per-branch state_dicts + model config
    model/model_config.json            the same config as JSON
    model/optimizer.pt                 optional optimizer state
    preprocessing/featurizer.json      TransactionFeaturizer (medians / means / stds / vocabularies)
    preprocessing/graph_config.json    graph construction: card key, relations, node / edge types,
                                       event-view layout, time cutoffs and time scale
    preprocessing/entity_vocab.json    entity key -> node index, per node type (card, device, ...)
    preprocessing/entity_features.npz  entity node features ([1, log1p(train degree)])
    preprocessing/source/ieee_cis.py   reference copy of the graph-construction code (provenance)
    serving/model.torchscript.pt       scripted pure-tensor serving wrapper
    serving/model.onnx                 ONNX export of the same wrapper (dynamic axes)
    serving/serving_config.json        input names / order and export settings

``artifacts/latest`` is a plain-text file naming the current version; :func:`set_latest` rolls back.
"""

from .artifacts import (
    ArtifactIntegrityError,
    list_versions,
    read_latest,
    resolve_artifact_dir,
    set_latest,
    verify_artifact,
)
from .bundle import save_artifact
from .checkpoint import load_branch, load_checkpoint, save_checkpoint, split_state_dict
from .export import ServingModel
from .pipeline import FraudPipeline
from .preprocessing import IEEECISPreprocessor, PreparedBatch

__all__ = [
    "ArtifactIntegrityError",
    "FraudPipeline",
    "IEEECISPreprocessor",
    "PreparedBatch",
    "ServingModel",
    "list_versions",
    "load_branch",
    "load_checkpoint",
    "read_latest",
    "resolve_artifact_dir",
    "save_artifact",
    "save_checkpoint",
    "set_latest",
    "split_state_dict",
    "verify_artifact",
]
