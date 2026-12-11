"""
Relational + temporal GNN with attention fusion for the IEEE-CIS transaction graph.

This wires together three existing building blocks (no new layer types):

* **Relational branch** — :class:`~hybrid_fraud.models.RBGNN` (heterogeneous GraphSAGE) over the
  ``HeteroData`` built by :func:`hybrid_fraud.data.build_ieee_cis_graph` → embedding **G** of every
  transaction node.
* **Temporal branch** — :class:`~hybrid_fraud.models.RBGNNPlus` (temporal decay, time encoding, edge
  attention) over the homogeneous event view from :func:`hybrid_fraud.data.to_event_graph` →
  embedding **T** of every transaction node (transactions are the first block of the event view).
* **Static encoder** — MLP over the transaction features → **S**.
* **Attention fusion** — :class:`~hybrid_fraud.models.AttentionFusion`: ``H = αG + βT + γS``,
  then a risk head produces class logits.

Causality: with ``query_time`` set, the relational branch only sees
``snapshot(data, query_time)`` and the temporal branch only edges with ``edge_time <= query_time``.

All constructor arguments are plain JSON values and are kept in :attr:`config`, so a checkpoint can
rebuild the model with :meth:`from_config`. Input sizes must be explicit (no ``LazyLinear``), which
is what makes the state dict loadable and the model exportable.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch_geometric.data import HeteroData

from .fusion import AttentionFusion
from .rb_gnn import RBGNN
from .rbgnn_plus import RBGNNPlus


class RelationalTemporalFusionModel(nn.Module):
    """
    RB-GNN (relational) + RBGNN+ (temporal) + attention fusion, scoring transaction nodes.

    Submodules (also the checkpoint "branches"): ``relational``, ``temporal``, ``fusion``,
    ``static_encoder``, ``risk_head``. The temporal branch's own ``classifier`` is unused here (its
    embeddings feed the fusion layer) but is kept so ``RBGNNPlus`` stays unmodified.
    """

    BRANCHES = ("relational", "temporal", "fusion", "static_encoder", "risk_head")

    def __init__(
        self,
        node_in_channels: Mapping[str, int],
        edge_types: Sequence[Sequence[str]],
        event_in_dim: int,
        target_node_type: str = "transaction",
        hidden_channels: int = 32,
        num_relational_layers: int = 2,
        num_temporal_layers: int = 2,
        dropout: float = 0.1,
        num_classes: int = 2,
        use_dynamic_attention: bool = True,
        fusion_init_weights: Sequence[float] = (0.40, 0.35, 0.25),
        init_lambda: float = 1.0,
    ):
        super().__init__()
        etypes = [tuple(str(p) for p in e) for e in edge_types]
        if any(len(e) != 3 for e in etypes):
            raise ValueError("edge_types must be (src, relation, dst) triples.")
        if target_node_type not in node_in_channels:
            raise ValueError(
                f"target_node_type {target_node_type!r} has no entry in node_in_channels."
            )
        used = {nt for e in etypes for nt in (e[0], e[2])}
        missing = sorted(used - set(node_in_channels))
        if missing:
            raise ValueError(f"node_in_channels is missing node types {missing}.")
        if hidden_channels < 2:
            raise ValueError("hidden_channels must be >= 2.")

        self._config: Dict[str, Any] = {
            "node_in_channels": {str(k): int(v) for k, v in node_in_channels.items()},
            "edge_types": [list(e) for e in etypes],
            "event_in_dim": int(event_in_dim),
            "target_node_type": str(target_node_type),
            "hidden_channels": int(hidden_channels),
            "num_relational_layers": int(num_relational_layers),
            "num_temporal_layers": int(num_temporal_layers),
            "dropout": float(dropout),
            "num_classes": int(num_classes),
            "use_dynamic_attention": bool(use_dynamic_attention),
            "fusion_init_weights": [float(w) for w in fusion_init_weights],
            "init_lambda": float(init_lambda),
        }
        self.target_node_type = target_node_type
        self.num_classes = num_classes

        self.relational = RBGNN(
            hidden_channels=hidden_channels,
            num_layers=num_relational_layers,
            dropout=dropout,
            edge_types=etypes,  # type: ignore[arg-type]
            in_channels=dict(self._config["node_in_channels"]),
        )
        self.temporal = RBGNNPlus(
            in_dim=event_in_dim,
            hidden_dim=hidden_channels,
            out_dim=num_classes,
            num_layers=num_temporal_layers,
            dropout=dropout,
            use_memory=False,  # stateful memory is not part of a reproducible artifact
            bidirectional=True,
            init_lambda=init_lambda,
        )
        static_dim = int(node_in_channels[target_node_type])
        self.static_encoder = nn.Sequential(
            nn.Linear(static_dim, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels),
        )
        self.fusion = AttentionFusion(
            embed_dim=hidden_channels,
            use_dynamic_attention=use_dynamic_attention,
            init_weights=tuple(fusion_init_weights),
        )
        self.risk_head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, num_classes),
        )

    # ------------------------------------------------------------------ config
    @property
    def config(self) -> Dict[str, Any]:
        """JSON-serialisable constructor arguments (a deep copy)."""
        return copy.deepcopy(self._config)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> RelationalTemporalFusionModel:
        return cls(**dict(config))

    @classmethod
    def from_graph(
        cls, data: HeteroData, event_in_dim: int, **kwargs: Any
    ) -> RelationalTemporalFusionModel:
        """Size the input layers from an IEEE-CIS ``HeteroData`` (node types, sizes, edges)."""
        return cls(
            node_in_channels={nt: int(data[nt].x.size(1)) for nt in data.node_types},
            edge_types=[list(et) for et in data.edge_types],
            event_in_dim=event_in_dim,
            **kwargs,
        )

    # ------------------------------------------------------------------ forward
    def forward(
        self,
        data: HeteroData,
        event_x: torch.Tensor,
        event_edge_index: torch.Tensor,
        event_edge_time: torch.Tensor,
        target_index: torch.Tensor,
        query_time: Optional[float] = None,
        time_scale: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Score the transactions ``target_index`` (row indices of ``data[target_node_type]``).

        Args:
            data: Heterogeneous graph (every edge type needs ``edge_time`` when ``query_time``
                is given).
            event_x / event_edge_index / event_edge_time: :func:`~hybrid_fraud.data.to_event_graph`
                view of the same graph (target nodes are its first block).
            target_index: ``[batch]`` integer indices of the scored transactions.
            query_time: Only edges with ``edge_time <= query_time`` are used (default: all).
            time_scale: Divisor for ``Δt`` in the temporal branch (pass the training span).

        Returns:
            ``(logits [batch, num_classes], fusion coefficients [batch, 3])``.
        """
        idx = torch.as_tensor(target_index).long()
        graph = data
        if query_time is not None:
            from ..data.ieee_cis import snapshot  # local import: models do not depend on data

            graph = snapshot(data, float(query_time))
        G = self.relational(graph)[self.target_node_type].index_select(0, idx)
        T = self.temporal.encode(
            event_x, event_edge_index, event_edge_time, query_time=query_time, time_scale=time_scale
        ).index_select(0, idx)
        S = self.static_encoder(data[self.target_node_type].x.index_select(0, idx))
        H, w = self.fusion.fuse(G, T, S)
        return self.risk_head(H), w
