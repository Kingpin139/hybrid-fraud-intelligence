"""
Two-stage RB-GNN+ + LightGBM fusion pipeline for IBM Anti-Money Laundering (AML).

Architecture:
* Stage 1 - RB-GNN+ (RBGNNPlus): runs over chronological windows of the directed
  From Account -> To Account temporal money-flow graph (event -> src, event -> dst,
  src -> dst) and outputs a graph risk score + hidden_dim embedding per transaction.
* Stage 2 - LightGBM Fusion: combines pre-transaction tabular features, strictly causal
  past-only multi-hop money-flow graph features, and Stage 1 RB-GNN+ risk score + embeddings,
  followed by Platt calibration on validation, val-tuned non-SMS action tiers, and exact
  TreeSHAP reason codes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from ..data.ibm_aml import (
    IBM_AML_FEATURE_DESCRIPTIONS,
    IBM_AML_GRAPH_FEATURES,
    IBM_AML_TABULAR_FEATURES,
    IBMAMLPreprocessor,
    add_ibm_aml_tabular_features,
    compute_ibm_aml_causal_graph_features,
)
from .paysim_fusion import evaluate_threshold_bands
from .rbgnn_plus import RBGNNPlus

ActionTier = Literal[
    "approve",
    "step_up_callback_or_video_kyc",
    "hold_transfer_and_review",
]


@dataclass
class IBMAMLFusionConfig:
    """Hyperparameters for the IBM AML RB-GNN+ + LightGBM fusion pipeline."""

    hidden_dim: int = 16
    num_gnn_layers: int = 2
    gnn_dropout: float = 0.1
    gnn_epochs: int = 12
    gnn_lr: float = 3e-3
    gnn_window_size: int = 8192
    max_train_windows: int = 60
    lgbm_num_boost_round: int = 500
    lgbm_learning_rate: float = 0.05
    lgbm_num_leaves: int = 31
    lgbm_early_stopping_rounds: int = 40
    seed: int = 42


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_aml_event_graph_tensors(
    df: pd.DataFrame,
    gnn_feature_cols: Sequence[str],
    scaler_mean: np.ndarray,
    scaler_std: np.ndarray,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """
    Build a directed temporal event + account graph for a chronological window of IBM AML rows.
    Nodes 0..n-1 are transactions; nodes n..n+m-1 are bank:account entities.
    """
    n = len(df)
    raw_x = df[list(gnn_feature_cols)].to_numpy(dtype=np.float32, copy=True)
    scaled_x = (raw_x - scaler_mean) / scaler_std
    scaled_x = np.nan_to_num(scaled_x, nan=0.0, posinf=0.0, neginf=0.0)
    ev_flag = np.ones((n, 1), dtype=np.float32)
    x_events = np.concatenate([scaled_x, ev_flag], axis=1)

    src_str = df["_src_acct"].astype(str).to_numpy()
    dst_str = df["_dst_acct"].astype(str).to_numpy()
    all_entities = pd.Index(np.concatenate([src_str, dst_str])).unique()
    ent_to_idx = pd.Series(np.arange(len(all_entities), dtype=np.int64) + n, index=all_entities)

    src_nodes = ent_to_idx.loc[src_str].to_numpy(dtype=np.int64)
    dst_nodes = ent_to_idx.loc[dst_str].to_numpy(dtype=np.int64)
    event_nodes = np.arange(n, dtype=np.int64)

    x_entities = np.zeros((len(all_entities), x_events.shape[1]), dtype=np.float32)
    x_all = np.concatenate([x_events, x_entities], axis=0)

    edge_src = np.concatenate([event_nodes, event_nodes, src_nodes], axis=0)
    edge_dst = np.concatenate([src_nodes, dst_nodes, dst_nodes], axis=0)
    times = df["_event_time_hr"].to_numpy(dtype=np.float32)
    edge_time = np.concatenate([times, times, times], axis=0)

    return (
        torch.from_numpy(x_all),
        torch.from_numpy(np.stack([edge_src, edge_dst], axis=0)),
        torch.from_numpy(edge_time),
        n,
    )


def _compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    if len(np.unique(y_t)) < 2:
        return {"roc_auc": float("nan"), "pr_auc": float("nan")}
    return {
        "roc_auc": float(roc_auc_score(y_t, y_p)),
        "pr_auc": float(average_precision_score(y_t, y_p)),
    }


def _tune_thresholds_on_val(y_val: np.ndarray, p_val: np.ndarray) -> Tuple[float, float]:
    """Tune (step_up_threshold, hold_threshold) strictly on validation."""
    y_t = np.asarray(y_val, dtype=np.int64)
    y_p = np.asarray(p_val, dtype=np.float64)
    n_pos = max(1, int((y_t == 1).sum()))

    grid = np.unique(
        np.concatenate(
            [
                np.linspace(0.01, 0.95, 189),
                np.quantile(y_p, np.linspace(0.80, 0.9995, 60)),
            ]
        )
    )
    best_f1 = -1.0
    hold_thr = 0.25
    for thr in grid:
        if thr < 0.02 or thr > 0.98:
            continue
        pred = y_p >= thr
        tp = int((pred & (y_t == 1)).sum())
        fp = int((pred & (y_t == 0)).sum())
        fn = n_pos - tp
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            hold_thr = float(thr)

    step_up_thr = max(0.005, min(hold_thr * 0.4, hold_thr - 0.01))
    for thr in np.sort(grid)[::-1]:
        if thr >= hold_thr - 0.005 or thr < 0.005:
            continue
        rec = float(((y_p >= thr) & (y_t == 1)).sum()) / n_pos
        if rec >= 0.70:
            step_up_thr = float(thr)
            break

    return round(float(step_up_thr), 4), round(float(hold_thr), 4)


class IBMAMLFusionPipeline:
    """
    End-to-end Stage 1 RB-GNN+ + Stage 2 LightGBM fusion pipeline for IBM AML with
    Platt calibration and exact TreeSHAP reason codes.
    """

    def __init__(
        self,
        rbgnn: RBGNNPlus,
        lgbm_booster: Any,
        preprocessor: IBMAMLPreprocessor,
        gnn_feature_cols: Sequence[str],
        lgbm_feature_cols: Sequence[str],
        scaler_mean: np.ndarray,
        scaler_std: np.ndarray,
        calibrator_coef: float,
        calibrator_intercept: float,
        step_up_threshold: float,
        hold_threshold: float,
        config: IBMAMLFusionConfig,
        version: str = "ibm-aml-fusion-v1",
        metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.rbgnn = rbgnn
        self.rbgnn.eval()
        self.lgbm_booster = lgbm_booster
        self.preprocessor = preprocessor
        self.gnn_feature_cols = list(gnn_feature_cols)
        self.lgbm_feature_cols = list(lgbm_feature_cols)
        self.scaler_mean = np.asarray(scaler_mean, dtype=np.float32)
        self.scaler_std = np.asarray(scaler_std, dtype=np.float32)
        self.calibrator_coef = float(calibrator_coef)
        self.calibrator_intercept = float(calibrator_intercept)
        self.step_up_threshold = float(step_up_threshold)
        self.hold_threshold = float(hold_threshold)
        self.config = config
        self.version = version
        self.metrics = metrics or {}

    def _calibrate(self, raw_probs: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        logits = np.log(p / (1.0 - p))
        z = np.clip(self.calibrator_coef * logits + self.calibrator_intercept, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))

    def _rbgnn_infer_windows(
        self,
        df: pd.DataFrame,
        window_size: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        w = window_size or self.config.gnn_window_size
        n = len(df)
        probs = np.zeros(n, dtype=np.float32)
        embs = np.zeros((n, self.config.hidden_dim), dtype=np.float32)
        self.rbgnn.eval()
        with torch.no_grad():
            for start in range(0, n, w):
                end = min(n, start + w)
                sub = df.iloc[start:end]
                x, edge_index, edge_time, n_ev = _build_aml_event_graph_tensors(
                    sub, self.gnn_feature_cols, self.scaler_mean, self.scaler_std
                )
                h = self.rbgnn.encode(x, edge_index, edge_time)[:n_ev]
                logits = self.rbgnn.classifier(h)
                probs[start:end] = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
                embs[start:end] = h.cpu().numpy()
        return probs, embs

    def _build_stage2_matrix(
        self,
        df: pd.DataFrame,
        rbgnn_probs: np.ndarray,
        rbgnn_embs: np.ndarray,
    ) -> pd.DataFrame:
        base_cols = list(IBM_AML_TABULAR_FEATURES) + list(IBM_AML_GRAPH_FEATURES)
        mat = df[base_cols].reset_index(drop=True).astype(np.float32)
        mat["rbgnn_risk_score"] = rbgnn_probs.astype(np.float32)
        for j in range(rbgnn_embs.shape[1]):
            mat[f"rbgnn_emb_{j}"] = rbgnn_embs[:, j].astype(np.float32)
        return mat[self.lgbm_feature_cols]

    def decision_for_score(self, risk_score: float) -> ActionTier:
        if risk_score >= self.hold_threshold:
            return "hold_transfer_and_review"
        if risk_score >= self.step_up_threshold:
            return "step_up_callback_or_video_kyc"
        return "approve"

    def _reason_codes_from_shap(
        self,
        shap_row: np.ndarray,
        feat_row: np.ndarray,
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        contribs = shap_row[:-1]
        grouped: Dict[str, Tuple[float, float]] = {}
        for idx, name in enumerate(self.lgbm_feature_cols):
            val = float(contribs[idx])
            fval = float(feat_row[idx])
            if name.startswith("rbgnn_emb_"):
                prev_c, prev_v = grouped.get("rbgnn_risk_score", (0.0, fval))
                grouped["rbgnn_risk_score"] = (prev_c + val, prev_v)
            else:
                prev_c, _ = grouped.get(name, (0.0, fval))
                grouped[name] = (prev_c + val, fval)

        items = sorted(grouped.items(), key=lambda kv: kv[1][0], reverse=True)
        positives = [it for it in items if it[1][0] > 0.0]
        chosen = positives[:top_k] if len(positives) >= top_k else items[:top_k]

        return [
            {
                "feature": feat_name,
                "description": IBM_AML_FEATURE_DESCRIPTIONS.get(feat_name, f"Feature {feat_name}"),
                "contribution": round(float(c_val), 4),
                "value": round(float(raw_v), 4),
            }
            for feat_name, (c_val, raw_v) in chosen
        ]

    def predict_frame(
        self,
        df: pd.DataFrame,
        history: Optional[pd.DataFrame] = None,
        top_k_reasons: int = 3,
    ) -> List[Dict[str, Any]]:
        query = df.copy().reset_index(drop=True)
        query["_is_query"] = 1
        query["_query_pos"] = np.arange(len(query), dtype=np.int64)

        if history is not None and len(history) > 0:
            hist = history.copy().reset_index(drop=True)
            hist["_is_query"] = 0
            hist["_query_pos"] = -1
            combined = pd.concat([hist, query], ignore_index=True)
        else:
            combined = query

        combined = add_ibm_aml_tabular_features(combined, self.preprocessor)
        combined = combined.sort_values(["_ts_sec", "_is_query"], kind="mergesort").reset_index(
            drop=True
        )
        feat_df = compute_ibm_aml_causal_graph_features(combined)
        gnn_probs, gnn_embs = self._rbgnn_infer_windows(feat_df)

        q_mask = feat_df["_is_query"].to_numpy() == 1
        q_df = feat_df[q_mask].reset_index(drop=True)
        q_gnn_p = gnn_probs[q_mask]
        q_gnn_e = gnn_embs[q_mask]
        q_pos = q_df["_query_pos"].to_numpy(dtype=np.int64)

        X_stage2 = self._build_stage2_matrix(q_df, q_gnn_p, q_gnn_e)
        raw_probs = np.asarray(self.lgbm_booster.predict(X_stage2), dtype=np.float64)
        cal_probs = self._calibrate(raw_probs)
        shap_vals = np.asarray(
            self.lgbm_booster.predict(X_stage2, pred_contrib=True), dtype=np.float64
        )
        x_np = X_stage2.to_numpy(dtype=np.float64)

        results: List[Optional[Dict[str, Any]]] = [None] * len(df)
        for idx in range(len(q_df)):
            orig_i = int(q_pos[idx])
            score = float(cal_probs[idx])
            results[orig_i] = {
                "risk_score": round(score, 6),
                "rbgnn_risk_score": round(float(q_gnn_p[idx]), 6),
                "decision": self.decision_for_score(score),
                "reason_codes": self._reason_codes_from_shap(
                    shap_vals[idx], x_np[idx], top_k=top_k_reasons
                ),
            }
        return [r for r in results if r is not None]

    @classmethod
    def train(
        cls,
        full_df: pd.DataFrame,
        train_frac: float = 0.70,
        val_frac: float = 0.15,
        config: Optional[IBMAMLFusionConfig] = None,
        version: str = "ibm-aml-fusion-v1",
    ) -> Tuple[IBMAMLFusionPipeline, Dict[str, Any]]:
        """
        Train and benchmark (1) Tabular LightGBM only, (2) RB-GNN+ only, and
        (3) RB-GNN+ + LightGBM Fusion on the exact same strict chronological IBM AML split.
        """
        import lightgbm as lgb

        cfg = config or IBMAMLFusionConfig()
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        df_sorted = full_df.copy()
        if "_ts_sec" not in df_sorted.columns:
            from ..data.ibm_aml import _parse_timestamps_to_sec

            df_sorted["_ts_sec"] = _parse_timestamps_to_sec(df_sorted["Timestamp"])
        df_sorted = df_sorted.sort_values("_ts_sec", kind="mergesort").reset_index(drop=True)

        ts = df_sorted["_ts_sec"].to_numpy()
        t_train = int(np.quantile(ts, train_frac))
        t_val = int(np.quantile(ts, train_frac + val_frac))
        tr_mask = ts <= t_train
        va_mask = (ts > t_train) & (ts <= t_val)
        te_mask = ts > t_val
        if not (tr_mask.any() and va_mask.any() and te_mask.any()):
            raise ValueError("Empty temporal split in IBMAMLFusionPipeline.train")

        preprocessor = IBMAMLPreprocessor.fit(df_sorted[tr_mask])
        feat_df = compute_ibm_aml_causal_graph_features(
            add_ibm_aml_tabular_features(df_sorted, preprocessor)
        )

        train_df = feat_df[tr_mask].reset_index(drop=True)
        val_df = feat_df[va_mask].reset_index(drop=True)
        test_df = feat_df[te_mask].reset_index(drop=True)

        y_train = train_df["Is Laundering"].to_numpy(dtype=np.int64)
        y_val = val_df["Is Laundering"].to_numpy(dtype=np.int64)
        y_test = test_df["Is Laundering"].to_numpy(dtype=np.int64)

        tab_cols = list(IBM_AML_TABULAR_FEATURES)
        lgb_params = {
            "objective": "binary",
            "metric": "average_precision",
            "learning_rate": cfg.lgbm_learning_rate,
            "num_leaves": cfg.lgbm_num_leaves,
            "min_child_samples": 50,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "is_unbalance": False,
            "reg_lambda": 5.0,
            "seed": cfg.seed,
            "verbose": -1,
            "n_jobs": 4,
        }
        tab_model = lgb.train(
            lgb_params,
            lgb.Dataset(train_df[tab_cols], label=y_train),
            num_boost_round=cfg.lgbm_num_boost_round,
            valid_sets=[lgb.Dataset(val_df[tab_cols], label=y_val)],
            callbacks=[lgb.early_stopping(cfg.lgbm_early_stopping_rounds, verbose=False)],
        )
        val_tab_p = np.asarray(tab_model.predict(val_df[tab_cols]), dtype=np.float64)
        test_tab_p = np.asarray(tab_model.predict(test_df[tab_cols]), dtype=np.float64)

        gnn_cols = list(IBM_AML_TABULAR_FEATURES) + list(IBM_AML_GRAPH_FEATURES)
        train_gnn_x = train_df[gnn_cols].to_numpy(dtype=np.float32)
        scaler_mean = np.nanmean(train_gnn_x, axis=0).astype(np.float32)
        scaler_std = np.nanstd(train_gnn_x, axis=0).astype(np.float32)
        scaler_std = np.where(scaler_std < 1e-6, 1.0, scaler_std).astype(np.float32)

        rbgnn = RBGNNPlus(
            in_dim=len(gnn_cols) + 1,
            hidden_dim=cfg.hidden_dim,
            out_dim=2,
            num_layers=cfg.num_gnn_layers,
            dropout=cfg.gnn_dropout,
            bidirectional=True,
        )

        # Select chronological training windows (prioritizing laundering windows + clean windows).
        w = cfg.gnn_window_size
        all_starts = list(range(0, len(train_df), w))
        pos_starts = [
            s for s in all_starts if int(y_train[s : min(len(train_df), s + w)].sum()) > 0
        ]
        neg_starts = [s for s in all_starts if s not in set(pos_starts)]

        max_w = cfg.max_train_windows
        if len(pos_starts) > max_w:
            idx = np.linspace(0, len(pos_starts) - 1, max_w, dtype=int)
            selected_starts = [pos_starts[i] for i in idx]
        else:
            rem = max(0, max_w - len(pos_starts))
            if rem > 0 and len(neg_starts) > 0:
                idx = np.linspace(0, len(neg_starts) - 1, min(rem, len(neg_starts)), dtype=int)
                selected_starts = sorted(pos_starts + [neg_starts[i] for i in idx])
            else:
                selected_starts = sorted(pos_starts) if pos_starts else all_starts[:max_w]

        train_windows = []
        pos_total = 0
        neg_total = 0
        for s in selected_starts:
            sub = train_df.iloc[s : min(len(train_df), s + w)]
            y_sub = sub["Is Laundering"].to_numpy(dtype=np.int64)
            pos_total += int((y_sub == 1).sum())
            neg_total += int((y_sub == 0).sum())
            x_t, ei_t, et_t, n_ev = _build_aml_event_graph_tensors(
                sub, gnn_cols, scaler_mean, scaler_std
            )
            train_windows.append((x_t, ei_t, et_t, n_ev, torch.from_numpy(y_sub)))

        pos_weight = float(min(50.0, max(1.0, neg_total / max(1, pos_total))))
        criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, pos_weight], dtype=torch.float32))
        optimizer = torch.optim.AdamW(rbgnn.parameters(), lr=cfg.gnn_lr, weight_decay=1e-4)

        rbgnn.train()
        for _ in range(cfg.gnn_epochs):
            for x_t, ei_t, et_t, n_ev, y_t in train_windows:
                optimizer.zero_grad()
                logits = rbgnn(x_t, ei_t, et_t)[:n_ev]
                loss = criterion(logits, y_t)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(rbgnn.parameters(), 2.0)
                optimizer.step()

        lgbm_cols = (
            list(IBM_AML_TABULAR_FEATURES)
            + list(IBM_AML_GRAPH_FEATURES)
            + ["rbgnn_risk_score"]
            + [f"rbgnn_emb_{j}" for j in range(cfg.hidden_dim)]
        )
        temp = cls(
            rbgnn=rbgnn,
            lgbm_booster=None,
            preprocessor=preprocessor,
            gnn_feature_cols=gnn_cols,
            lgbm_feature_cols=lgbm_cols,
            scaler_mean=scaler_mean,
            scaler_std=scaler_std,
            calibrator_coef=1.0,
            calibrator_intercept=0.0,
            step_up_threshold=0.05,
            hold_threshold=0.25,
            config=cfg,
            version=version,
        )

        tr_gnn_p, tr_gnn_e = temp._rbgnn_infer_windows(train_df)
        val_gnn_p, val_gnn_e = temp._rbgnn_infer_windows(val_df)
        test_gnn_p, test_gnn_e = temp._rbgnn_infer_windows(test_df)

        X_tr = temp._build_stage2_matrix(train_df, tr_gnn_p, tr_gnn_e)
        X_va = temp._build_stage2_matrix(val_df, val_gnn_p, val_gnn_e)
        X_te = temp._build_stage2_matrix(test_df, test_gnn_p, test_gnn_e)

        fusion_model = lgb.train(
            lgb_params,
            lgb.Dataset(X_tr, label=y_train),
            num_boost_round=cfg.lgbm_num_boost_round,
            valid_sets=[lgb.Dataset(X_va, label=y_val)],
            callbacks=[lgb.early_stopping(cfg.lgbm_early_stopping_rounds, verbose=False)],
        )
        temp.lgbm_booster = fusion_model

        val_raw_p = np.asarray(fusion_model.predict(X_va), dtype=np.float64)
        test_raw_p = np.asarray(fusion_model.predict(X_te), dtype=np.float64)

        if len(np.unique(y_val)) >= 2:
            p_clip = np.clip(val_raw_p, 1e-6, 1.0 - 1e-6)
            logits_val = np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)
            lr_cal = LogisticRegression(C=10.0, solver="lbfgs")
            lr_cal.fit(logits_val, y_val)
            temp.calibrator_coef = float(lr_cal.coef_[0, 0])
            temp.calibrator_intercept = float(lr_cal.intercept_[0])

        val_cal_p = temp._calibrate(val_raw_p)
        test_cal_p = temp._calibrate(test_raw_p)

        step_up_thr, hold_thr = _tune_thresholds_on_val(y_val, val_cal_p)
        temp.step_up_threshold = step_up_thr
        temp.hold_threshold = hold_thr

        metrics: Dict[str, Any] = {
            "dataset": {
                "name": "IBM AML (HI-Small_Trans.csv)",
                "total_rows": int(len(df_sorted)),
                "train_rows": int(len(train_df)),
                "train_laundering": int(y_train.sum()),
                "val_rows": int(len(val_df)),
                "val_laundering": int(y_val.sum()),
                "test_rows": int(len(test_df)),
                "test_laundering": int(y_test.sum()),
                "train_time_range": [
                    str(train_df["Timestamp"].iloc[0]),
                    str(train_df["Timestamp"].iloc[-1]),
                ],
                "val_time_range": [
                    str(val_df["Timestamp"].iloc[0]),
                    str(val_df["Timestamp"].iloc[-1]),
                ],
                "test_time_range": [
                    str(test_df["Timestamp"].iloc[0]),
                    str(test_df["Timestamp"].iloc[-1]),
                ],
            },
            "benchmarks": {
                "tabular_lgbm_only": {
                    "val": _compute_binary_metrics(y_val, val_tab_p),
                    "test": _compute_binary_metrics(y_test, test_tab_p),
                },
                "rbgnn_plus_only": {
                    "val": _compute_binary_metrics(y_val, val_gnn_p),
                    "test": _compute_binary_metrics(y_test, test_gnn_p),
                },
                "rbgnn_plus_lgbm_fusion": {
                    "val": _compute_binary_metrics(y_val, val_cal_p),
                    "test": _compute_binary_metrics(y_test, test_cal_p),
                },
            },
            "thresholds": {
                "tuned_on": "validation_split",
                "step_up_threshold": step_up_thr,
                "hold_threshold": hold_thr,
                "val_bands": evaluate_threshold_bands(y_val, val_cal_p, step_up_thr, hold_thr),
                "test_bands": evaluate_threshold_bands(y_test, test_cal_p, step_up_thr, hold_thr),
            },
        }
        temp.metrics = metrics
        return temp, metrics

    def save(self, artifact_dir: str | Path) -> Path:
        """Save the IBM AML fusion artifact bundle with SHA-256 manifest (no pickle, no CSVs)."""
        out = Path(artifact_dir)
        out.mkdir(parents=True, exist_ok=True)

        gnn_path = out / "rbgnn_plus.pt"
        lgbm_path = out / "lgbm_model.txt"
        scaler_path = out / "scaler.json"
        cal_path = out / "calibrator.json"
        preproc_path = out / "preprocessor.json"
        schema_path = out / "schema.json"
        manifest_path = out / "manifest.json"

        torch.save(
            {
                "in_dim": int(self.rbgnn.in_dim),
                "hidden_dim": int(self.rbgnn.hidden_dim),
                "num_layers": int(len(self.rbgnn.layers)),
                "dropout": float(self.config.gnn_dropout),
                "bidirectional": bool(self.rbgnn.bidirectional),
                "state_dict": self.rbgnn.state_dict(),
            },
            gnn_path,
        )
        self.lgbm_booster.save_model(str(lgbm_path))
        scaler_path.write_text(
            json.dumps(
                {
                    "gnn_feature_cols": self.gnn_feature_cols,
                    "mean": [float(v) for v in self.scaler_mean],
                    "std": [float(v) for v in self.scaler_std],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        cal_path.write_text(
            json.dumps(
                {
                    "type": "platt_sigmoid",
                    "coef": self.calibrator_coef,
                    "intercept": self.calibrator_intercept,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        preproc_path.write_text(
            json.dumps(self.preprocessor.to_dict(), indent=2),
            encoding="utf-8",
        )
        schema_path.write_text(
            json.dumps(
                {
                    "gnn_feature_cols": self.gnn_feature_cols,
                    "lgbm_feature_cols": self.lgbm_feature_cols,
                    "step_up_threshold": self.step_up_threshold,
                    "hold_threshold": self.hold_threshold,
                    "config": asdict(self.config),
                    "feature_descriptions": IBM_AML_FEATURE_DESCRIPTIONS,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        tracked = [gnn_path, lgbm_path, scaler_path, cal_path, preproc_path, schema_path]
        manifest = {
            "artifact_type": "ibm_aml_rbgnn_plus_lgbm_fusion",
            "version": self.version,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset": (
                "IBM AML "
                "(ealtman2019/ibm-transactions-for-anti-money-laundering-aml, HI-Small_Trans.csv)"
            ),
            "files": {p.name: _sha256_file(p) for p in tracked},
            "metrics": self.metrics,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, artifact_dir: str | Path, verify: bool = True) -> IBMAMLFusionPipeline:
        """Load and SHA-256-verify a saved IBM AML fusion artifact bundle."""
        import lightgbm as lgb

        root = Path(artifact_dir)
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing manifest.json in {root}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        if verify:
            for fname, expected_sha in manifest.get("files", {}).items():
                fpath = root / fname
                if not fpath.is_file():
                    raise FileNotFoundError(f"Artifact file missing: {fpath}")
                actual = _sha256_file(fpath)
                if actual != expected_sha:
                    raise ValueError(
                        f"SHA-256 mismatch for {fname}: expected {expected_sha}, got {actual}"
                    )

        schema = json.loads((root / "schema.json").read_text(encoding="utf-8"))
        scaler = json.loads((root / "scaler.json").read_text(encoding="utf-8"))
        cal = json.loads((root / "calibrator.json").read_text(encoding="utf-8"))
        preproc = IBMAMLPreprocessor.from_dict(
            json.loads((root / "preprocessor.json").read_text(encoding="utf-8"))
        )
        ckpt = torch.load(root / "rbgnn_plus.pt", map_location="cpu", weights_only=True)

        rbgnn = RBGNNPlus(
            in_dim=int(ckpt["in_dim"]),
            hidden_dim=int(ckpt["hidden_dim"]),
            out_dim=2,
            num_layers=int(ckpt["num_layers"]),
            dropout=float(ckpt["dropout"]),
            bidirectional=bool(ckpt["bidirectional"]),
        )
        rbgnn.load_state_dict(ckpt["state_dict"])
        rbgnn.eval()

        booster = lgb.Booster(model_file=str(root / "lgbm_model.txt"))
        cfg = IBMAMLFusionConfig(**schema["config"])
        return cls(
            rbgnn=rbgnn,
            lgbm_booster=booster,
            preprocessor=preproc,
            gnn_feature_cols=schema["gnn_feature_cols"],
            lgbm_feature_cols=schema["lgbm_feature_cols"],
            scaler_mean=np.asarray(scaler["mean"], dtype=np.float32),
            scaler_std=np.asarray(scaler["std"], dtype=np.float32),
            calibrator_coef=float(cal["coef"]),
            calibrator_intercept=float(cal["intercept"]),
            step_up_threshold=float(schema["step_up_threshold"]),
            hold_threshold=float(schema["hold_threshold"]),
            config=cfg,
            version=str(manifest.get("version", "ibm-aml-fusion-v1")),
            metrics=manifest.get("metrics", {}),
        )
