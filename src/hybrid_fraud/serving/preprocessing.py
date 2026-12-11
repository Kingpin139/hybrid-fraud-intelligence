"""
Preprocessing state for inference: rebuild model inputs exactly as at training time.

:class:`IEEECISPreprocessor` captures everything :func:`hybrid_fraud.data.build_ieee_cis_graph` and
:func:`hybrid_fraud.data.to_event_graph` derived from the training data:

* the fitted :class:`~hybrid_fraud.data.TransactionFeaturizer` (transaction node feature scaler:
  medians, means, stds, clip, one-hot vocabularies) → ``featurizer.json``;
* the graph construction settings (card / pseudo-user key, relations, node and edge types, event
  view layout, time cutoffs, the ``Δt`` time scale) → ``graph_config.json``;
* the entity vocabularies (card / cardholder pseudo-user, device, e-mail, address, product /
  merchant-category keys → node index) → ``entity_vocab.json``;
* the entity node features (``[1, log1p(train-period degree)]``) → ``entity_features.npz``.

Only JSON and ``.npz`` (loaded with ``allow_pickle=False``) are used — no pickle.

:meth:`IEEECISPreprocessor.build` applies the same rules to new raw transactions. Entities seen in
training keep their stored features; unseen ones get ``[1, 0]`` (degree 0), exactly as
``build_ieee_cis_graph`` treats entities first seen after the training period. Pass the recent
``history`` of transactions to reproduce the neighbourhoods the model saw; with the full training
frame as history the graph is identical to the training graph.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

from ..data import ieee_cis
from ..data.ieee_cis import (
    ID_COL,
    IDENTITY_CATEGORICAL,
    TIME_COL,
    TRANSACTION_CATEGORICAL,
    EventGraph,
    IEEECISGraph,
    TransactionFeaturizer,
    _dtype_map,
    entity_keys,
    to_event_graph,
)

GRAPH_CONFIG_FORMAT = 1
REQUIRED_RAW_COLUMNS = (ID_COL, TIME_COL, "card1")
UNSEEN_ENTITY_FEATURES = (1.0, 0.0)  # [1, log1p(0)]: no training-period degree


@dataclass
class PreparedBatch:
    """Model inputs for one batch of new transactions (eager, TorchScript and ONNX views)."""

    data: HeteroData
    event: EventGraph
    target_index: torch.Tensor  # [B] rows of data["transaction"] to score
    query_time: float
    transaction_ids: np.ndarray  # [B]
    unseen_entities: Dict[str, int] = field(default_factory=dict)

    def serving_args(
        self, node_types: Sequence[str], edge_types: Sequence[Sequence[str]]
    ) -> Tuple[Any, ...]:
        """Positional arguments of :class:`~hybrid_fraud.serving.export.ServingModel`."""
        xs = [self.data[nt].x.float().contiguous() for nt in node_types]
        eis, ets = [], []
        for et in edge_types:
            store = self.data[tuple(et)]
            eis.append(store.edge_index.long().contiguous())
            ets.append(store.edge_time.float().contiguous())
        return (
            xs,
            eis,
            ets,
            self.event.x.float().contiguous(),
            self.event.edge_index.long().contiguous(),
            self.event.edge_time.float().contiguous(),
            self.target_index.long().contiguous(),
            torch.tensor(self.query_time, dtype=torch.float32),
        )

    def onnx_feed(
        self,
        input_names: Sequence[str],
        node_types: Sequence[str],
        edge_types: Sequence[Sequence[str]],
    ) -> Dict[str, np.ndarray]:
        xs, eis, ets, ex, eei, eet, tgt, q = self.serving_args(node_types, edge_types)
        flat = [*xs, *eis, *ets, ex, eei, eet, tgt, q]
        if len(flat) != len(input_names):
            raise ValueError(f"Expected {len(input_names)} ONNX inputs, built {len(flat)}.")
        return {name: t.numpy() for name, t in zip(input_names, flat, strict=True)}


def coerce_raw_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cast raw transactions (CSV / JSON records) to the dtypes ``load_ieee_cis`` produces: ids and
    ``TransactionDT`` int64, categoricals as string categories, everything else float32. Rows are
    kept in the given order. ``id-XX`` headers (Kaggle test files) are renamed to ``id_XX``.
    """
    df = df.rename(columns={c: c.replace("id-", "id_") for c in df.columns if c.startswith("id-")})
    missing = [c for c in REQUIRED_RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Raw transactions are missing required columns {missing}.")
    categorical = set(TRANSACTION_CATEGORICAL) | set(IDENTITY_CATEGORICAL)
    out = {}
    for c, dtype in _dtype_map(list(df.columns)).items():
        s = df[c]
        if c in categorical:
            obj = s.astype("object")
            out[c] = obj.where(obj.isna(), obj.map(str)).astype("category")
        elif dtype == "int64":
            out[c] = pd.to_numeric(s, errors="raise").astype("int64")
        elif dtype == "int8":
            out[c] = pd.to_numeric(s, errors="coerce").fillna(0).astype("int8")
        else:
            out[c] = pd.to_numeric(s, errors="coerce").astype("float32")
    return pd.DataFrame(out, index=df.index)


class IEEECISPreprocessor:
    """Serializable preprocessing for :class:`~hybrid_fraud.models.RelationalTemporalFusionModel`.

    Built with :meth:`from_graph`, written with :meth:`save`, read with :meth:`load`.
    """

    def __init__(
        self,
        featurizer: TransactionFeaturizer,
        graph_config: Dict[str, Any],
        entity_vocab: Dict[str, List[str]],
        entity_features: Dict[str, np.ndarray],
    ):
        if not featurizer.fitted_:
            raise ValueError("featurizer must be fitted.")
        self.featurizer = featurizer
        self.graph_config = graph_config
        self.entity_vocab = {nt: list(keys) for nt, keys in entity_vocab.items()}
        self.entity_features = {
            nt: np.asarray(v, dtype=np.float32) for nt, v in entity_features.items()
        }
        self._index = {
            nt: {k: i for i, k in enumerate(keys)} for nt, keys in self.entity_vocab.items()
        }
        for nt, keys in self.entity_vocab.items():
            if self.entity_features[nt].shape[0] != len(keys):
                raise ValueError(f"entity_features[{nt!r}] does not match its vocabulary size.")

    # ------------------------------------------------------------------ properties
    @property
    def card_key(self) -> str:
        return str(self.graph_config["card_key"])

    @property
    def relations(self) -> List[Tuple[str, str]]:
        return [(str(r), str(n)) for r, n in self.graph_config["relations"]]

    @property
    def time_scale(self) -> float:
        return float(self.graph_config["time_scale"])

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_graph(
        cls, graph: IEEECISGraph, event: Optional[EventGraph] = None
    ) -> IEEECISPreprocessor:
        """Capture the preprocessing state of a graph built by ``build_ieee_cis_graph``."""
        data = graph.data
        event = event if event is not None else to_event_graph(data)
        span = (
            float(event.edge_time.max() - event.edge_time.min()) if event.edge_time.numel() else 1.0
        )
        vocab: Dict[str, List[str]] = {}
        for nt, mapping in graph.entity_index.items():
            keys = [""] * len(mapping)
            for k, i in mapping.items():
                keys[i] = k
            vocab[nt] = keys
        features = {nt: data[nt].x.numpy().astype(np.float32) for nt in vocab}
        f_tx = int(data["transaction"].x.size(1))
        f_ent = int(max((data[nt].x.size(1) for nt in event.node_types[1:]), default=0))
        graph_config = {
            "format_version": GRAPH_CONFIG_FORMAT,
            "builder": "hybrid_fraud.data.ieee_cis.build_ieee_cis_graph",
            "event_view": "hybrid_fraud.data.ieee_cis.to_event_graph",
            "card_key": graph.card_key,
            "relations": [list(r) for r in ieee_cis.RELATIONS],
            "entity_key_columns": {
                "uses_card": f"{graph.card_key} (pseudo-user / cardholder key)",
                "uses_device": "DeviceInfo",
                "p_email": "P_emaildomain",
                "r_email": "R_emaildomain",
                "at_address": "addr1_addr2",
                "is_product": "ProductCD",
            },
            "target_node_type": "transaction",
            "node_types": list(data.node_types),
            "edge_types": [list(et) for et in data.edge_types],
            "event_node_types": list(event.node_types),
            "event_layout": {
                "transaction_features": f_tx,
                "entity_features": f_ent,
                "node_type_one_hot": len(event.node_types),
                "event_in_dim": int(event.x.size(1)),
            },
            "entity_node_features": "[1, log1p(degree within the training period)]",
            "unseen_entity_features": list(UNSEEN_ENTITY_FEATURES),
            "edge_time": "TransactionDT (float32)",
            "time_scale": span or 1.0,
            "train_end": float(graph.split.train_end),
            "val_end": float(graph.split.val_end),
            "default_query_time": "max edge_time of the batch (newest transaction)",
            "num_transaction_features": f_tx,
        }
        return cls(graph.featurizer, graph_config, vocab, features)

    # ------------------------------------------------------------------ (de)serialisation
    def save(self, directory: Union[str, Path], include_source: bool = True) -> List[str]:
        """Write the preprocessing files into ``directory``; returns the relative paths written."""
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        (d / "featurizer.json").write_text(json.dumps(self.featurizer.to_dict(), indent=1))
        (d / "graph_config.json").write_text(json.dumps(self.graph_config, indent=2))
        (d / "entity_vocab.json").write_text(json.dumps(self.entity_vocab))
        np.savez(d / "entity_features.npz", **self.entity_features)
        written = [
            "featurizer.json",
            "graph_config.json",
            "entity_vocab.json",
            "entity_features.npz",
        ]
        if include_source:
            (d / "source").mkdir(exist_ok=True)
            shutil.copyfile(ieee_cis.__file__, d / "source" / "ieee_cis.py")
            written.append("source/ieee_cis.py")
        return written

    @classmethod
    def load(cls, directory: Union[str, Path]) -> IEEECISPreprocessor:
        d = Path(directory)
        featurizer = TransactionFeaturizer.from_dict(
            json.loads((d / "featurizer.json").read_text())
        )
        graph_config = json.loads((d / "graph_config.json").read_text())
        if graph_config.get("format_version") != GRAPH_CONFIG_FORMAT:
            raise ValueError(
                f"Unsupported graph_config format {graph_config.get('format_version')}."
            )
        vocab = json.loads((d / "entity_vocab.json").read_text())
        with np.load(d / "entity_features.npz", allow_pickle=False) as npz:
            features = {k: npz[k] for k in npz.files}
        return cls(featurizer, graph_config, vocab, features)

    # ------------------------------------------------------------------ inference inputs
    def build(
        self,
        transactions: pd.DataFrame,
        history: Optional[pd.DataFrame] = None,
        query_time: Optional[float] = None,
    ) -> PreparedBatch:
        """
        Build model inputs for ``transactions`` (raw IEEE-CIS columns; labels are not needed).

        ``history`` (optional) are earlier raw transactions that become graph context but are not
        scored. The rules are those of ``build_ieee_cis_graph``: same featurizer, same entity keys
        (``card_key``), same relations and reverse edges, ``edge_time = TransactionDT``.
        """
        new = coerce_raw_transactions(transactions)
        if history is not None and len(history):
            hist = coerce_raw_transactions(history)
            frame = pd.concat([hist, new], ignore_index=True)
            first = len(hist)
        else:
            frame = new.reset_index(drop=True)
            first = 0
        if len(new) == 0:
            raise ValueError("No transactions to score.")

        data = HeteroData()
        tx = data["transaction"]
        tx.x = torch.from_numpy(self.featurizer.transform(frame))
        n = len(frame)
        tx.y = torch.zeros(n, dtype=torch.long)  # unknown at inference; required by to_event_graph
        tx.time = torch.tensor(frame[TIME_COL].to_numpy(dtype=np.float64))
        tx.transaction_id = torch.tensor(frame[ID_COL].to_numpy(dtype=np.int64))
        for name in ("train_mask", "val_mask", "test_mask"):
            tx[name] = torch.zeros(n, dtype=torch.bool)

        keys = entity_keys(frame, self.card_key)
        local: Dict[str, Dict[str, int]] = {}
        for rel, ntype in self.relations:  # same first-appearance order as build_ieee_cis_graph
            vocab = local.setdefault(ntype, {})
            for k in keys[rel].dropna().unique():
                vocab.setdefault(str(k), len(vocab))

        edge_time = tx.time.to(torch.float32)
        for rel, ntype in self.relations:
            k = keys[rel]
            rows = np.flatnonzero(k.notna().to_numpy())
            vocab = local[ntype]
            cols = np.fromiter(
                (vocab[str(v)] for v in k.iloc[rows]), dtype=np.int64, count=len(rows)
            )
            ei = torch.from_numpy(np.stack([rows.astype(np.int64), cols]))
            et = edge_time[torch.from_numpy(rows)]
            data["transaction", rel, ntype].edge_index = ei
            data["transaction", rel, ntype].edge_time = et
            data[ntype, f"rev_{rel}", "transaction"].edge_index = ei.flip(0)
            data[ntype, f"rev_{rel}", "transaction"].edge_time = et.clone()

        unseen: Dict[str, int] = {}
        for ntype, vocab in local.items():
            stored = self.entity_features.get(ntype)
            index = self._index.get(ntype, {})
            width = stored.shape[1] if stored is not None else len(UNSEEN_ENTITY_FEATURES)
            x = np.empty((len(vocab), width), dtype=np.float32)
            x[:] = np.asarray(UNSEEN_ENTITY_FEATURES, dtype=np.float32)
            count = 0
            for key, i in vocab.items():
                j = index.get(key)
                if j is None:
                    count += 1
                else:
                    x[i] = stored[j]  # type: ignore[index]
            unseen[ntype] = count
            data[ntype].x = torch.from_numpy(x)
            data[ntype].num_nodes = len(vocab)

        self._check_schema(data)
        event = to_event_graph(data)
        if list(event.node_types) != list(self.graph_config["event_node_types"]):
            raise ValueError("Rebuilt event-view node types differ from training.")
        if query_time is None:
            times = [data[et].edge_time for et in data.edge_types if data[et].edge_time.numel()]
            query_time = float(torch.cat(times).max()) if times else float(edge_time.max())
        target = torch.arange(first, n, dtype=torch.long)
        return PreparedBatch(
            data=data,
            event=event,
            target_index=target,
            query_time=float(query_time),
            transaction_ids=frame[ID_COL].to_numpy(dtype=np.int64)[first:],
            unseen_entities=unseen,
        )

    def _check_schema(self, data: HeteroData) -> None:
        if [list(e) for e in data.edge_types] != self.graph_config["edge_types"]:
            raise ValueError("Rebuilt edge types differ from the training graph schema.")
        if int(data["transaction"].x.size(1)) != int(self.graph_config["num_transaction_features"]):
            raise ValueError("Rebuilt transaction features differ in size from training.")
