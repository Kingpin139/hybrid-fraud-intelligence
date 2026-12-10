"""
Pure-tensor serving wrapper and TorchScript / ONNX export with parity checks.

PyG's ``HeteroConv`` / ``SAGEConv`` take a ``HeteroData`` object and dict inputs, which neither
TorchScript nor the ONNX exporter handle reliably. :class:`ServingModel` therefore re-expresses the
**same parameters** (shared, not copied) as plain tensor ops on fixed inputs:

* one node-feature tensor per node type, one ``edge_index`` + ``edge_time`` per edge type,
* the event view (``event_x``, ``event_edge_index``, ``event_edge_time``),
* ``target_index`` (transactions to score) and a scalar ``query_time``.

Every size is dynamic. Aggregations use ``scatter_add`` / ``scatter_reduce(amax)``
(ONNX opset >= 18).
:func:`parity_report` compares the wrapper, TorchScript and ONNX outputs to the eager PyG model.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..models import RelationalTemporalFusionModel
from ..models.rbgnn_plus import RBGNNPlusLayer

OUTPUT_NAMES = ["fraud_probability", "logits", "fusion_weights"]
DEFAULT_OPSET = 18


class _SageRelation(nn.Module):
    """``SAGEConv`` (mean aggregation, root weight) for one edge type, as tensor ops."""

    def __init__(self, conv: nn.Module):
        super().__init__()
        aggr = getattr(conv, "aggr", None)
        if (
            str(aggr) != "mean"
            or getattr(conv, "project", False)
            or getattr(conv, "normalize", False)
            or not getattr(conv, "root_weight", True)
        ):
            raise NotImplementedError(
                "ServingModel supports SAGEConv(aggr='mean', project=False, normalize=False, "
                "root_weight=True) only."
            )
        self.lin_l = conv.lin_l
        self.lin_r = conv.lin_r

    def forward(self, x_src: Tensor, x_dst: Tensor, edge_index: Tensor) -> Tensor:
        src = edge_index[0]
        dst = edge_index[1]
        dim = x_src.size(1)
        msg = x_src.index_select(0, src)
        summed = torch.zeros(
            [x_dst.size(0), dim], dtype=x_src.dtype, device=x_src.device
        ).scatter_add(0, dst.unsqueeze(1).expand(-1, dim), msg)
        count = torch.zeros([x_dst.size(0), 1], dtype=x_src.dtype, device=x_src.device).scatter_add(
            0, dst.unsqueeze(1), torch.ones_like(msg[:, :1])
        )
        return self.lin_l(summed / count.clamp(min=1.0)) + self.lin_r(x_dst)


class _RelationalLayer(nn.Module):
    """One ``HeteroConv(aggr="sum")`` layer of :class:`RBGNN` + ReLU, LayerNorm and residual."""

    def __init__(self, hetero_conv: nn.Module, norms: nn.ModuleDict, node_types, edge_types):
        super().__init__()
        self.rels = nn.ModuleList(
            [_SageRelation(hetero_conv.convs[tuple(et)]) for et in edge_types]
        )
        self.norms = nn.ModuleList([norms[nt] for nt in node_types])
        self.src_idx: List[int] = [node_types.index(et[0]) for et in edge_types]
        self.dst_idx: List[int] = [node_types.index(et[2]) for et in edge_types]
        self.receives: List[bool] = [any(et[2] == nt for et in edge_types) for nt in node_types]

    def forward(self, h: List[Tensor], edge_indices: List[Tensor]) -> List[Tensor]:
        agg: List[Tensor] = [torch.zeros_like(t) for t in h]
        for j, rel in enumerate(self.rels):
            d = self.dst_idx[j]
            agg[d] = agg[d] + rel(h[self.src_idx[j]], h[d], edge_indices[j])
        out: List[Tensor] = []
        for k, norm in enumerate(self.norms):
            if self.receives[k]:
                out.append(h[k] + norm(torch.relu(agg[k])))
            else:
                out.append(h[k])
        return out


class _TemporalLayer(nn.Module):
    """:class:`RBGNNPlusLayer` as tensor ops (attention softmax per destination via scatter)."""

    def __init__(self, layer: RBGNNPlusLayer):
        super().__init__()
        self.lin_msg = layer.lin_msg
        self.lin_self = layer.lin_self
        self.score = layer.attention.score
        self.time_lin = layer.time_enc.lin
        self.norm = layer.norm
        self.raw_lambda = layer.decay.raw_lambda  # shared Parameter

    def forward(self, x: Tensor, edge_index: Tensor, dt: Tensor) -> Tensor:
        src = edge_index[0]
        dst = edge_index[1]
        n = x.size(0)
        h_src = self.lin_msg(x.index_select(0, src))
        h_dst = self.lin_msg(x.index_select(0, dst))
        logits = self.score(torch.cat([h_src, h_dst], dim=-1)).squeeze(-1)
        mx = torch.full([n], -3.0e38, dtype=logits.dtype, device=logits.device).scatter_reduce(
            0, dst, logits, reduce="amax", include_self=True
        )
        e = torch.exp(logits - mx.index_select(0, dst))
        denom = torch.zeros([n], dtype=e.dtype, device=e.device).scatter_add(0, dst, e) + 1e-16
        att = e / denom.index_select(0, dst)
        decay = torch.exp(-F.softplus(self.raw_lambda) * dt.clamp(min=0.0))
        msg = (h_src + torch.cos(self.time_lin(dt.unsqueeze(-1)))) * (att * decay).unsqueeze(-1)
        agg = torch.zeros_like(x).scatter_add(0, dst.unsqueeze(1).expand(-1, x.size(1)), msg)
        return torch.relu(self.norm(agg + self.lin_self(x)))


class ServingModel(nn.Module):
    """
    Export-friendly view of a :class:`RelationalTemporalFusionModel` (eval semantics, no dropout).

    ``forward(xs, edge_indices, edge_times, event_x, event_edge_index, event_edge_time,
    target_index, query_time) -> (fraud_probability [B], logits [B, C], fusion_weights [B, 3])``.
    ``xs`` follows :attr:`node_types` and the edge lists follow :attr:`edge_types`.
    """

    def __init__(self, model: RelationalTemporalFusionModel, time_scale: float):
        super().__init__()
        rel = model.relational
        tmp = model.temporal
        if tmp.memory is not None or not tmp.bidirectional:
            raise NotImplementedError(
                "Serving export needs RBGNNPlus(use_memory=False, bidirectional=True)."
            )
        self.node_types: List[str] = list(rel.node_types)
        self.edge_types: List[List[str]] = [list(et) for et in rel.edge_types]
        self.target: int = self.node_types.index(model.target_node_type)

        self.rel_input_proj = nn.ModuleList([rel.input_proj[nt] for nt in self.node_types])
        self.rel_layers = nn.ModuleList(
            [
                _RelationalLayer(conv, norms, self.node_types, self.edge_types)
                for conv, norms in zip(rel.convs, rel.norms, strict=True)
            ]
        )
        self.rel_out = rel.lin
        self.tmp_input_proj = tmp.input_proj
        self.tmp_layers = nn.ModuleList([_TemporalLayer(layer) for layer in tmp.layers])
        self.static_encoder = model.static_encoder
        self.risk_head = model.risk_head
        self.fusion_base_logits = model.fusion.base_logits
        self.use_dynamic_attention: bool = bool(model.fusion.use_dynamic_attention)
        self.fusion_attention = (
            model.fusion.attention if self.use_dynamic_attention else nn.Identity()
        )
        self.fusion_out = model.fusion.out
        self.register_buffer("time_scale", torch.tensor(float(time_scale), dtype=torch.float32))
        self.eval()

    def forward(
        self,
        xs: List[Tensor],
        edge_indices: List[Tensor],
        edge_times: List[Tensor],
        event_x: Tensor,
        event_edge_index: Tensor,
        event_edge_time: Tensor,
        target_index: Tensor,
        query_time: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        # Relational branch on the causal snapshot (edge_time <= query_time) of every relation.
        h: List[Tensor] = []
        for i, proj in enumerate(self.rel_input_proj):
            h.append(proj(xs[i]))
        eis: List[Tensor] = []
        for j in range(len(edge_indices)):
            eis.append(edge_indices[j][:, edge_times[j] <= query_time])
        for layer in self.rel_layers:
            h = layer(h, eis)
        G = self.rel_out(h[self.target]).index_select(0, target_index)

        # Temporal branch: causal, scale-normalised dt, reverse edges added (as RBGNNPlus does).
        keep = event_edge_time <= query_time
        dt = ((query_time - event_edge_time) / self.time_scale).clamp(min=0.0)[keep]
        ei = event_edge_index[:, keep]
        ei = torch.cat([ei, torch.stack([ei[1], ei[0]], dim=0)], dim=1)
        dt = torch.cat([dt, dt], dim=0)
        t = self.tmp_input_proj(event_x)
        for layer in self.tmp_layers:
            t = layer(t, ei, dt)
        T = t.index_select(0, target_index)

        S = self.static_encoder(xs[self.target].index_select(0, target_index))
        if self.use_dynamic_attention:
            w = torch.softmax(
                self.fusion_base_logits + self.fusion_attention(torch.cat([G, T, S], dim=-1)),
                dim=-1,
            )
        else:
            w = torch.softmax(self.fusion_base_logits, dim=-1).unsqueeze(0).expand(G.size(0), -1)
        H = self.fusion_out(w[:, 0:1] * G + w[:, 1:2] * T + w[:, 2:3] * S)
        logits = self.risk_head(H)
        prob = torch.softmax(logits, dim=-1)[:, -1]
        return prob, logits, w


def onnx_input_names(node_types: Sequence[str], edge_types: Sequence[Sequence[str]]) -> List[str]:
    names = [f"x__{nt}" for nt in node_types]
    names += ["edge_index__" + "__".join(et) for et in edge_types]
    names += ["edge_time__" + "__".join(et) for et in edge_types]
    return names + ["event_x", "event_edge_index", "event_edge_time", "target_index", "query_time"]


def onnx_dynamic_axes(
    node_types: Sequence[str], edge_types: Sequence[Sequence[str]]
) -> Dict[str, Dict[int, str]]:
    axes: Dict[str, Dict[int, str]] = {f"x__{nt}": {0: f"num_{nt}"} for nt in node_types}
    for j, et in enumerate(edge_types):
        key = "__".join(et)
        axes[f"edge_index__{key}"] = {1: f"num_edges_{j}"}
        axes[f"edge_time__{key}"] = {0: f"num_edges_{j}"}
    axes.update(
        {
            "event_x": {0: "num_event_nodes"},
            "event_edge_index": {1: "num_event_edges"},
            "event_edge_time": {0: "num_event_edges"},
            "target_index": {0: "batch"},
            "fraud_probability": {0: "batch"},
            "logits": {0: "batch"},
            "fusion_weights": {0: "batch"},
        }
    )
    return axes


def export_torchscript(serving: ServingModel, path: Union[str, Path]) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # torch.jit.script deprecation notice in recent torch
        scripted = torch.jit.script(serving)
        scripted.save(str(path))


def load_torchscript(path: Union[str, Path]) -> torch.jit.ScriptModule:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return torch.jit.load(str(path), map_location="cpu")


def export_onnx(
    serving: ServingModel,
    example_args: Tuple[Any, ...],
    path: Union[str, Path],
    opset: int = DEFAULT_OPSET,
) -> Dict[str, Any]:
    """
    Export with the TorchScript-based ONNX exporter (``dynamo=False``) and dynamic axes.
    Returns export metadata. Raises if the export fails (callers record the failure).
    """
    names = onnx_input_names(serving.node_types, serving.edge_types)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            serving,
            example_args,
            str(path),
            input_names=names,
            output_names=OUTPUT_NAMES,
            dynamic_axes=onnx_dynamic_axes(serving.node_types, serving.edge_types),
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    try:
        import onnx

        onnx.checker.check_model(onnx.load(str(path)))
        checked = True
    except ImportError:
        checked = False
    return {
        "exporter": "torch.onnx.export(dynamo=False)",
        "opset": opset,
        "input_names": names,
        "output_names": OUTPUT_NAMES,
        "onnx_checker": checked,
    }


def onnx_session(path: Union[str, Path]):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


# --------------------------------------------------------------------------- parity


def eager_outputs(
    model: RelationalTemporalFusionModel, batch, time_scale: float
) -> Dict[str, np.ndarray]:
    """Reference outputs from the eager PyG model (``HeteroData`` path)."""
    model.eval()
    with torch.no_grad():
        logits, w = model(
            batch.data,
            batch.event.x,
            batch.event.edge_index,
            batch.event.edge_time,
            batch.target_index,
            query_time=batch.query_time,
            time_scale=time_scale,
        )
        prob = torch.softmax(logits, dim=-1)[:, -1]
    return {
        "fraud_probability": prob.numpy(),
        "logits": logits.numpy(),
        "fusion_weights": w.numpy(),
    }


def module_outputs(module: Any, batch, node_types, edge_types) -> Dict[str, np.ndarray]:
    with torch.no_grad():
        prob, logits, w = module(*batch.serving_args(node_types, edge_types))
    return {
        "fraud_probability": prob.numpy(),
        "logits": logits.numpy(),
        "fusion_weights": w.numpy(),
    }


def onnx_outputs(session: Any, batch, node_types, edge_types) -> Dict[str, np.ndarray]:
    names = [i.name for i in session.get_inputs()]
    expected = onnx_input_names(node_types, edge_types)
    if names != expected:
        raise ValueError(
            "ONNX graph inputs differ from the serving config (some input was pruned?)."
        )
    outs = session.run(OUTPUT_NAMES, batch.onnx_feed(expected, node_types, edge_types))
    return dict(zip(OUTPUT_NAMES, outs, strict=True))


def compare(
    reference: Dict[str, np.ndarray],
    other: Dict[str, np.ndarray],
    atol: float,
    rtol: float,
) -> Dict[str, Any]:
    diffs = {}
    ok = True
    for k, ref in reference.items():
        out = other[k]
        if out.shape != ref.shape:
            diffs[k] = None
            ok = False
            continue
        diffs[k] = float(np.max(np.abs(out - ref))) if ref.size else 0.0
        ok = ok and bool(np.allclose(out, ref, atol=atol, rtol=rtol))
    return {"max_abs_diff": diffs, "atol": atol, "rtol": rtol, "passed": ok}


def batch_summary(batch) -> Dict[str, int]:
    data = batch.data
    return {
        "scored_transactions": int(batch.target_index.numel()),
        "graph_nodes": int(sum(data[nt].num_nodes for nt in data.node_types)),
        "graph_edges": int(sum(data[et].edge_index.size(1) for et in data.edge_types)),
        "event_edges": int(batch.event.edge_index.size(1)),
    }


def parity_report(
    model: RelationalTemporalFusionModel,
    batch,
    time_scale: float,
    serving: Optional[ServingModel] = None,
    torchscript_module: Any = None,
    onnx_sess: Any = None,
    atol: float = 1e-4,
    rtol: float = 1e-4,
) -> Dict[str, Any]:
    """Max |difference| of every output vs the eager PyG model, per backend."""
    ref = eager_outputs(model, batch, time_scale)
    serving = serving or ServingModel(model, time_scale)
    nt, et = serving.node_types, serving.edge_types
    report: Dict[str, Any] = {
        "reference": "eager PyTorch RelationalTemporalFusionModel (PyG HeteroConv / RBGNNPlus)",
        "sample": batch_summary(batch),
        "serving_wrapper": compare(ref, module_outputs(serving, batch, nt, et), atol, rtol),
    }
    if torchscript_module is not None:
        report["torchscript"] = compare(
            ref, module_outputs(torchscript_module, batch, nt, et), atol, rtol
        )
    if onnx_sess is not None:
        report["onnx"] = compare(ref, onnx_outputs(onnx_sess, batch, nt, et), atol, rtol)
    return report
