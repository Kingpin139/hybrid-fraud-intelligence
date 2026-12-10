"""
PyTorch checkpoints with the full ``state_dict`` plus one ``state_dict`` per branch.

The file is written with ``torch.save`` and only ever read back with
``torch.load(weights_only=True)``, so loading it cannot execute arbitrary code. Per-branch
dicts reference the same tensors as the full dict, so ``torch.save`` stores every tensor once.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn

from ..models import HybridFraudModel, RelationalTemporalFusionModel

CHECKPOINT_FORMAT_VERSION = 1

#: Branch name -> state_dict key prefix, per supported model class.
BRANCH_PREFIXES: Dict[str, Dict[str, str]] = {
    "RelationalTemporalFusionModel": {
        "relational": "relational.",
        "temporal": "temporal.",
        "fusion": "fusion.",
        "static_encoder": "static_encoder.",
        "risk_head": "risk_head.",
    },
    "HybridFraudModel": {
        "relational": "rb_gnn.",
        "temporal": "tgnn.",
        "fusion": "fusion.",
        "static_encoder": "static_encoder.",
        "risk_head": "risk_head.",
    },
}

_BUILDERS = {"RelationalTemporalFusionModel": RelationalTemporalFusionModel}
_ = HybridFraudModel  # supported for checkpoints; rebuild it yourself and pass ``model=``


def branch_prefixes(model: nn.Module) -> Dict[str, str]:
    name = type(model).__name__
    if name not in BRANCH_PREFIXES:
        raise ValueError(f"No branch map for {name}; supported: {sorted(BRANCH_PREFIXES)}.")
    return BRANCH_PREFIXES[name]


def _check_materialised(model: nn.Module) -> None:
    lazy = [
        n for n, p in model.named_parameters() if isinstance(p, nn.parameter.UninitializedParameter)
    ]
    if lazy:
        raise ValueError(
            f"Model has uninitialised (lazy) parameters {lazy[:3]}...; run a forward pass "
            "that covers every node type, or pass explicit in_channels before checkpointing."
        )


def split_state_dict(model: nn.Module) -> Dict[str, Dict[str, torch.Tensor]]:
    """Split ``model.state_dict()`` into branches (prefix stripped); every key belongs to one."""
    _check_materialised(model)
    prefixes = branch_prefixes(model)
    out: Dict[str, Dict[str, torch.Tensor]] = {b: {} for b in prefixes}
    unassigned = []
    for key, value in model.state_dict().items():
        for branch, prefix in prefixes.items():
            if key.startswith(prefix):
                out[branch][key[len(prefix) :]] = value
                break
        else:
            unassigned.append(key)
    if unassigned:
        raise ValueError(f"state_dict keys not covered by any branch: {unassigned}")
    return out


def save_checkpoint(
    model: nn.Module,
    path: Union[str, Path],
    optimizer: Optional[torch.optim.Optimizer] = None,
    optimizer_path: Union[str, Path, None] = None,
) -> Dict[str, Any]:
    """
    Write ``{format_version, model_class, model_config, state_dict, branches}`` to ``path``.

    The optimizer state (if given) goes to a separate ``optimizer_path`` so serving never loads it.
    Returns a JSON-safe summary (tensor / parameter counts per branch) for the manifest.
    """
    branches = split_state_dict(model)
    state = model.state_dict()
    config = getattr(model, "config", None)
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model_class": type(model).__name__,
        "model_config": config,
        "state_dict": state,
        "branches": branches,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    if optimizer is not None:
        if optimizer_path is None:
            raise ValueError("optimizer_path is required when optimizer is given.")
        torch.save({"format_version": 1, "state_dict": optimizer.state_dict()}, optimizer_path)
    return {
        "model_class": type(model).__name__,
        "num_tensors": len(state),
        "num_parameters": int(sum(p.numel() for p in model.parameters())),
        "branches": {
            b: {
                "prefix": branch_prefixes(model)[b],
                "num_tensors": len(sd),
                "num_elements": int(sum(t.numel() for t in sd.values())),
            }
            for b, sd in branches.items()
        },
        "optimizer_saved": optimizer is not None,
    }


def read_checkpoint(path: Union[str, Path]) -> Dict[str, Any]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if payload.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(f"Unsupported checkpoint format {payload.get('format_version')!r}.")
    return payload


def load_checkpoint(
    path: Union[str, Path], model: Optional[nn.Module] = None, strict: bool = True
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Load a checkpoint. Without ``model`` the model is rebuilt from the stored config (supported
    for :class:`RelationalTemporalFusionModel`). Returns ``(model in eval mode, payload)``.
    """
    payload = read_checkpoint(path)
    if model is None:
        builder = _BUILDERS.get(payload["model_class"])
        if builder is None or payload.get("model_config") is None:
            raise ValueError(
                f"Cannot rebuild {payload['model_class']} from the checkpoint; pass model=."
            )
        model = builder.from_config(payload["model_config"])
    elif type(model).__name__ != payload["model_class"]:
        raise ValueError(f"Checkpoint holds {payload['model_class']}, got {type(model).__name__}.")
    model.load_state_dict(payload["state_dict"], strict=strict)
    return model.eval(), payload


def load_branch(model: nn.Module, payload_or_path: Any, branch: str) -> nn.Module:
    """Load a single branch (e.g. ``"relational"``) from a checkpoint into ``model`` in place."""
    payload = (
        payload_or_path if isinstance(payload_or_path, dict) else read_checkpoint(payload_or_path)
    )
    prefixes = branch_prefixes(model)
    if branch not in prefixes:
        raise KeyError(f"Unknown branch {branch!r}; choose from {sorted(prefixes)}.")
    module = model.get_submodule(prefixes[branch].rstrip("."))
    module.load_state_dict(payload["branches"][branch])
    return model
