"""
Two-stage RB-GNN+ + LightGBM fusion pipeline for mobile-money transfer & cash-out fraud (PaySim).

Architecture:
1. **Stage 1 — RB-GNN+** (hybrid_fraud.models.RBGNNPlus): temporal relational GNN over the
   directed nameOrig -> nameDest money-flow event graph (chronological windows so full
   multi-million-row PaySim trains cleanly on CPU). Outputs a per-event graph risk probability
   (rbgnn_risk_score) and compact node embedding (rbgnn_emb_*).
2. **Stage 2 — LightGBM**: combines strictly pre-transaction tabular features, strictly causal
   directed money-flow / mule-velocity graph features, and Stage 1 RB-GNN+ outputs. Trained
   out-of-time on the second half of the training split to prevent stacking leakage.
3. **Calibration & Reason Codes**: Platt/sigmoid calibration fit strictly on the validation split
   (never test), plus exact TreeSHAP (pred_contrib=True) top-3 human-readable reason codes.
4. **Non-SMS Action Tiers**: designed for RAT + SMS-OTP takeover resilience where SMS OTP is
   compromised:
   - approve (low risk)
   - step_up_callback_or_video_kyc (medium risk — out-of-band voice callback or video KYC)
   - hold_transfer_and_review (high risk — hold outgoing transfer / cash-out for fraud review)
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from hybrid_fraud.data.paysim import (
    PAYSIM_FEATURE_DESCRIPTIONS,
    PAYSIM_GRAPH_FEATURES,
    PAYSIM_TABULAR_FEATURES,
    add_paysim_tabular_features,
    compute_paysim_causal_graph_features,
)
from hybrid_fraud.models.rbgnn_plus import RBGNNPlus

ActionTier = Literal[
    "approve",
    "step_up_callback_or_video_kyc",
    "hold_transfer_and_review",
]

ACTION_RECOMMENDATIONS: Dict[str, str] = {
    "approve": "Proceed with transfer / cash-out.",
    "step_up_callback_or_video_kyc": (
        "Pause transfer and trigger out-of-band bank voice callback or video KYC "
        "(do NOT use SMS OTP, as RAT malware may intercept SMS on the victim's device)."
    ),
    "hold_transfer_and_review": (
        "Hold outgoing transfer / cash-out immediately and escalate to fraud operations review "
        "(do NOT rely on SMS OTP)."
    ),
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class PaySimFusionConfig:
    """Hyperparameters for the PaySim RB-GNN+ + LightGBM fusion pipeline."""

    hidden_dim: int = 16
    num_gnn_layers: int = 2
    gnn_dropout: float = 0.1
    gnn_epochs: int = 12
    gnn_lr: float = 3e-3
    gnn_window_size: int = 80_000
    stage1_train_frac: float = 0.55
    lgbm_num_leaves: int = 63
    lgbm_learning_rate: float = 0.05
    lgbm_n_estimators: int = 400
    lgbm_early_stopping_rounds: int = 30
    seed: int = 42


def _build_event_graph_tensors(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    mean: np.ndarray,
    std: np.ndarray,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """
    Build a homogeneous timestamped event graph for RBGNNPlus.

    Nodes 0 .. N-1 are transaction events; nodes N .. N+M-1 are shared account entities
    (nameOrig and nameDest share one ID space so 2-hop relay chains connect through a
    single entity node). Directed edges event -> nameOrig, event -> nameDest, and
    nameOrig -> nameDest all carry edge_time = step.
    """
    n = len(df)
    raw_x = df[list(feature_cols)].to_numpy(dtype=np.float32)
    raw_x = np.nan_to_num(raw_x, nan=0.0, posinf=0.0, neginf=0.0)
    scaled_x = np.clip((raw_x - mean) / std, -10.0, 10.0).astype(np.float32)

    ev_flag = np.ones((n, 1), dtype=np.float32)
    x_events = np.concatenate([scaled_x, ev_flag], axis=1)

    orig_str = df["nameOrig"].astype(str).to_numpy()
    dest_str = df["nameDest"].astype(str).to_numpy()
    all_entities = pd.Index(np.concatenate([orig_str, dest_str])).unique()
    ent_to_idx = pd.Series(np.arange(len(all_entities), dtype=np.int64) + n, index=all_entities)

    orig_nodes = ent_to_idx.loc[orig_str].to_numpy(dtype=np.int64)
    dest_nodes = ent_to_idx.loc[dest_str].to_numpy(dtype=np.int64)
    event_nodes = np.arange(n, dtype=np.int64)

    n_ent = len(all_entities)
    x_entities = np.zeros((n_ent, x_events.shape[1]), dtype=np.float32)
    x_all = np.concatenate([x_events, x_entities], axis=0)

    src = np.concatenate([event_nodes, event_nodes, orig_nodes], axis=0)
    dst = np.concatenate([orig_nodes, dest_nodes, dest_nodes], axis=0)
    steps = df["step"].to_numpy(dtype=np.float32)
    edge_time = np.concatenate([steps, steps, steps], axis=0)

    return (
        torch.from_numpy(x_all),
        torch.from_numpy(np.stack([src, dst], axis=0)),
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


def _tune_thresholds_on_val(
    y_val: np.ndarray,
    p_val: np.ndarray,
) -> Tuple[float, float]:
    """
    Tune (step_up_threshold, hold_threshold) strictly on the validation split.

    * hold_threshold maximizes F1 on validation (clamped to [0.20, 0.98]).
    * step_up_threshold targets >= 0.90 validation recall while staying strictly below
      hold_threshold (clamped to [0.02, hold_threshold - 0.05]).
    """
    prec, rec, thr = precision_recall_curve(y_val, p_val)
    if len(thr) == 0:
        return 0.20, 0.65
    f1 = (2.0 * prec[:-1] * rec[:-1]) / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    best_idx = int(np.argmax(f1))
    hold_thr = float(np.clip(thr[best_idx], 0.20, 0.98))

    valid = np.where((rec[:-1] >= 0.90) & (thr < hold_thr))[0]
    if len(valid) > 0:
        step_up_thr = float(np.clip(thr[int(valid[-1])], 0.02, max(0.03, hold_thr - 0.05)))
    else:
        step_up_thr = float(max(0.02, hold_thr * 0.45))
    return round(step_up_thr, 4), round(hold_thr, 4)


def evaluate_threshold_bands(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    step_up_threshold: float,
    hold_threshold: float,
) -> Dict[str, Any]:
    """Measure precision, recall, F1, FPR, and band volumes on a labeled split."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    n = max(1, len(y_t))
    n_pos = max(1, int(y_t.sum()))
    n_neg = max(1, int((y_t == 0).sum()))

    def _at_threshold(thr: float) -> Dict[str, float]:
        pred = y_p >= thr
        tp = int(((pred) & (y_t == 1)).sum())
        fp = int(((pred) & (y_t == 0)).sum())
        fn = int(((~pred) & (y_t == 1)).sum())
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = (2.0 * precision * recall) / max(1e-12, precision + recall)
        return {
            "threshold": float(thr),
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1": round(float(f1), 4),
            "fpr": round(float(fp / n_neg), 6),
            "flagged_rate": round(float(pred.mean()), 6),
        }

    m_app = y_p < step_up_threshold
    m_step = (y_p >= step_up_threshold) & (y_p < hold_threshold)
    m_hold = y_p >= hold_threshold

    def _band(mask: np.ndarray) -> Dict[str, float]:
        cnt = int(mask.sum())
        fraud_cnt = int((y_t[mask] == 1).sum()) if cnt > 0 else 0
        return {
            "count": cnt,
            "volume_pct": round(100.0 * cnt / n, 4),
            "fraud_count": fraud_cnt,
            "fraud_rate_pct": round(100.0 * fraud_cnt / max(1, cnt), 4),
            "fraud_capture_pct": round(100.0 * fraud_cnt / n_pos, 4),
        }

    return {
        "at_step_up_threshold": _at_threshold(step_up_threshold),
        "at_hold_threshold": _at_threshold(hold_threshold),
        "bands": {
            "approve": _band(m_app),
            "step_up_callback_or_video_kyc": _band(m_step),
            "hold_transfer_and_review": _band(m_hold),
        },
    }


class PaySimFusionPipeline:
    """
    End-to-end Stage 1 RB-GNN+ + Stage 2 LightGBM fusion pipeline with Platt calibration and
    exact TreeSHAP reason codes for mobile-money transfer & cash-out fraud.
    """

    def __init__(
        self,
        rbgnn: RBGNNPlus,
        lgbm_booster: Any,
        gnn_feature_cols: Sequence[str],
        lgbm_feature_cols: Sequence[str],
        scaler_mean: np.ndarray,
        scaler_std: np.ndarray,
        calibrator_coef: float,
        calibrator_intercept: float,
        step_up_threshold: float,
        hold_threshold: float,
        config: PaySimFusionConfig,
        version: str = "paysim-fusion-v1",
        metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.rbgnn = rbgnn
        self.rbgnn.eval()
        self.lgbm_booster = lgbm_booster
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
        """Run Stage 1 RB-GNN+ in chronological windows and return (probs, embeddings)."""
        w = window_size or self.config.gnn_window_size
        n = len(df)
        probs = np.zeros(n, dtype=np.float32)
        embs = np.zeros((n, self.config.hidden_dim), dtype=np.float32)
        self.rbgnn.eval()
        with torch.no_grad():
            for start in range(0, n, w):
                end = min(n, start + w)
                sub = df.iloc[start:end]
                x, edge_index, edge_time, n_ev = _build_event_graph_tensors(
                    sub, self.gnn_feature_cols, self.scaler_mean, self.scaler_std
                )
                h = self.rbgnn.encode(x, edge_index, edge_time)[:n_ev]
                logits = self.rbgnn.classifier(h)
                p = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
                probs[start:end] = p
                embs[start:end] = h.cpu().numpy()
        return probs, embs

    def _build_stage2_matrix(
        self,
        df: pd.DataFrame,
        rbgnn_probs: np.ndarray,
        rbgnn_embs: np.ndarray,
    ) -> pd.DataFrame:
        base_cols = list(PAYSIM_TABULAR_FEATURES) + list(PAYSIM_GRAPH_FEATURES)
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

        reasons: List[Dict[str, Any]] = []
        for feat_name, (c_val, raw_v) in chosen:
            reasons.append(
                {
                    "feature": feat_name,
                    "description": PAYSIM_FEATURE_DESCRIPTIONS.get(
                        feat_name, f"Feature {feat_name}"
                    ),
                    "contribution": round(float(c_val), 4),
                    "value": round(float(raw_v), 4),
                }
            )
        return reasons

    def predict_frame(
        self,
        df: pd.DataFrame,
        history: Optional[pd.DataFrame] = None,
        top_k_reasons: int = 3,
    ) -> List[Dict[str, Any]]:
        """
        Score one or more raw PaySim transactions (with optional earlier history rows as
        causal graph context). Returns calibrated risk scores, Stage 1 graph scores, non-SMS
        action decisions, and exact TreeSHAP reason codes.
        """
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

        combined = add_paysim_tabular_features(combined)
        combined = compute_paysim_causal_graph_features(combined)

        rbgnn_probs, rbgnn_embs = self._rbgnn_infer_windows(combined)
        q_mask = combined["_is_query"].to_numpy() == 1
        q_df = combined.loc[q_mask].copy()
        q_order = np.argsort(q_df["_query_pos"].to_numpy())
        q_indices = np.where(q_mask)[0][q_order]

        q_df = combined.iloc[q_indices].reset_index(drop=True)
        q_gnn_probs = rbgnn_probs[q_indices]
        q_gnn_embs = rbgnn_embs[q_indices]

        x_stage2 = self._build_stage2_matrix(q_df, q_gnn_probs, q_gnn_embs)
        raw_probs = np.asarray(self.lgbm_booster.predict(x_stage2), dtype=np.float64)
        cal_probs = self._calibrate(raw_probs)
        shap_vals = np.asarray(
            self.lgbm_booster.predict(x_stage2, pred_contrib=True), dtype=np.float64
        )
        x_np = x_stage2.to_numpy(dtype=np.float64)

        results: List[Dict[str, Any]] = []
        for i in range(len(q_df)):
            score = float(np.clip(cal_probs[i], 0.0, 1.0))
            decision = self.decision_for_score(score)
            results.append(
                {
                    "risk_score": round(score, 6),
                    "raw_fusion_score": round(float(raw_probs[i]), 6),
                    "graph_risk_score": round(float(q_gnn_probs[i]), 6),
                    "decision": decision,
                    "recommended_action": ACTION_RECOMMENDATIONS[decision],
                    "reason_codes": self._reason_codes_from_shap(
                        shap_vals[i], x_np[i], top_k=top_k_reasons
                    ),
                    "model_version": self.version,
                }
            )
        return results

    @classmethod
    def fit(
        cls,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        config: Optional[PaySimFusionConfig] = None,
        version: str = "paysim-fusion-v1",
    ) -> Tuple[PaySimFusionPipeline, Dict[str, Any]]:
        """
        Train the two-stage RB-GNN+ + LightGBM fusion pipeline and benchmark it against
        Tabular LightGBM only and RB-GNN+ only on the exact same held-out test split.
        """
        import lightgbm as lgb

        cfg = config or PaySimFusionConfig()
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        gnn_cols = list(PAYSIM_TABULAR_FEATURES) + list(PAYSIM_GRAPH_FEATURES)
        lgbm_cols = (
            list(PAYSIM_TABULAR_FEATURES)
            + list(PAYSIM_GRAPH_FEATURES)
            + ["rbgnn_risk_score"]
            + [f"rbgnn_emb_{j}" for j in range(cfg.hidden_dim)]
        )

        # Temporal internal split of train_df to prevent Stage 1 -> Stage 2 stacking overfitting
        split_idx = max(10, int(len(train_df) * cfg.stage1_train_frac))
        train_s1 = train_df.iloc[:split_idx].reset_index(drop=True)
        train_s2 = train_df.iloc[split_idx:].reset_index(drop=True)

        # Fit feature scaler strictly on train_s1
        s1_raw = train_s1[gnn_cols].to_numpy(dtype=np.float32)
        s1_raw = np.nan_to_num(s1_raw, nan=0.0, posinf=0.0, neginf=0.0)
        mean = s1_raw.mean(axis=0).astype(np.float32)
        std = s1_raw.std(axis=0).astype(np.float32)
        std = np.where(std < 1e-6, 1.0, std).astype(np.float32)

        # --- Stage 1: Train RBGNNPlus on chronological windows of train_s1 ---
        rbgnn = RBGNNPlus(
            in_dim=len(gnn_cols) + 1,
            hidden_dim=cfg.hidden_dim,
            out_dim=2,
            num_layers=cfg.num_gnn_layers,
            dropout=cfg.gnn_dropout,
            bidirectional=True,
        )
        y_s1 = train_s1["isFraud"].to_numpy(dtype=np.int64)
        pos_cnt = max(1, int(y_s1.sum()))
        neg_cnt = max(1, int((y_s1 == 0).sum()))
        pos_weight = min(50.0, float(math.sqrt(neg_cnt / pos_cnt)))
        criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, pos_weight], dtype=torch.float32))
        optimizer = torch.optim.Adam(rbgnn.parameters(), lr=cfg.gnn_lr, weight_decay=1e-4)

        w = cfg.gnn_window_size
        s1_windows: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor]] = []
        for start in range(0, len(train_s1), w):
            end = min(len(train_s1), start + w)
            sub = train_s1.iloc[start:end]
            x, ei, et, n_ev = _build_event_graph_tensors(sub, gnn_cols, mean, std)
            y_t = torch.from_numpy(sub["isFraud"].to_numpy(dtype=np.int64))
            s1_windows.append((x, ei, et, n_ev, y_t))

        rbgnn.train()
        for _epoch in range(cfg.gnn_epochs):
            for x, ei, et, n_ev, y_t in s1_windows:
                optimizer.zero_grad()
                logits = rbgnn(x, ei, et)[:n_ev]
                loss = criterion(logits, y_t)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(rbgnn.parameters(), 2.0)
                optimizer.step()

        temp = cls(
            rbgnn=rbgnn,
            lgbm_booster=None,
            gnn_feature_cols=gnn_cols,
            lgbm_feature_cols=lgbm_cols,
            scaler_mean=mean,
            scaler_std=std,
            calibrator_coef=1.0,
            calibrator_intercept=0.0,
            step_up_threshold=0.20,
            hold_threshold=0.65,
            config=cfg,
            version=version,
        )

        s2_gnn_p, s2_gnn_e = temp._rbgnn_infer_windows(train_s2)
        val_gnn_p, val_gnn_e = temp._rbgnn_infer_windows(val_df)
        test_gnn_p, test_gnn_e = temp._rbgnn_infer_windows(test_df)

        # --- Stage 2: Train LightGBM on out-of-time train_s2 + early stop on val_df ---
        x_s2 = temp._build_stage2_matrix(train_s2, s2_gnn_p, s2_gnn_e)
        y_s2 = train_s2["isFraud"].to_numpy(dtype=np.int64)
        x_val = temp._build_stage2_matrix(val_df, val_gnn_p, val_gnn_e)
        y_val = val_df["isFraud"].to_numpy(dtype=np.int64)
        x_test = temp._build_stage2_matrix(test_df, test_gnn_p, test_gnn_e)
        y_test = test_df["isFraud"].to_numpy(dtype=np.int64)

        lgb_params: Dict[str, Any] = {
            "objective": "binary",
            "metric": "average_precision",
            "boosting_type": "gbdt",
            "num_leaves": cfg.lgbm_num_leaves,
            "learning_rate": cfg.lgbm_learning_rate,
            "feature_fraction": 0.85,
            "bagging_fraction": 0.85,
            "bagging_freq": 1,
            "min_child_samples": 30,
            "is_unbalance": True,
            "verbose": -1,
            "seed": cfg.seed,
            "n_jobs": -1,
        }

        dtrain_f = lgb.Dataset(x_s2, label=y_s2)
        dval_f = lgb.Dataset(x_val, label=y_val, reference=dtrain_f)
        booster = lgb.train(
            lgb_params,
            dtrain_f,
            num_boost_round=cfg.lgbm_n_estimators,
            valid_sets=[dval_f],
            callbacks=[lgb.early_stopping(cfg.lgbm_early_stopping_rounds, verbose=False)],
        )

        # --- Platt calibration strictly on val_df ---
        val_raw_p = np.asarray(booster.predict(x_val), dtype=np.float64)
        clipped_v = np.clip(val_raw_p, 1e-6, 1.0 - 1e-6)
        val_logits = np.log(clipped_v / (1.0 - clipped_v))
        cal_lr = LogisticRegression(C=1.0, solver="lbfgs")
        if len(np.unique(y_val)) >= 2:
            cal_lr.fit(val_logits.reshape(-1, 1), y_val)
            cal_coef = float(cal_lr.coef_[0, 0])
            cal_intercept = float(cal_lr.intercept_[0])
        else:
            cal_coef, cal_intercept = 1.0, 0.0

        temp.lgbm_booster = booster
        temp.calibrator_coef = cal_coef
        temp.calibrator_intercept = cal_intercept

        val_cal_p = temp._calibrate(val_raw_p)
        test_raw_p = np.asarray(booster.predict(x_test), dtype=np.float64)
        test_cal_p = temp._calibrate(test_raw_p)

        step_up_thr, hold_thr = _tune_thresholds_on_val(y_val, val_cal_p)
        temp.step_up_threshold = step_up_thr
        temp.hold_threshold = hold_thr

        # --- Baseline 1: Tabular LightGBM only (trained on FULL train_df) ---
        tab_cols = list(PAYSIM_TABULAR_FEATURES)
        dtrain_t = lgb.Dataset(
            train_df[tab_cols].astype(np.float32),
            label=train_df["isFraud"].to_numpy(dtype=np.int64),
        )
        dval_t = lgb.Dataset(val_df[tab_cols].astype(np.float32), label=y_val, reference=dtrain_t)
        tab_booster = lgb.train(
            lgb_params,
            dtrain_t,
            num_boost_round=cfg.lgbm_n_estimators,
            valid_sets=[dval_t],
            callbacks=[lgb.early_stopping(cfg.lgbm_early_stopping_rounds, verbose=False)],
        )
        val_tab_p = np.asarray(
            tab_booster.predict(val_df[tab_cols].astype(np.float32)), dtype=np.float64
        )
        test_tab_p = np.asarray(
            tab_booster.predict(test_df[tab_cols].astype(np.float32)), dtype=np.float64
        )

        metrics: Dict[str, Any] = {
            "dataset": {
                "source": "Kaggle PaySim (ealaxi/paysim1)",
                "filter": (
                    "TRANSFER and CASH_OUT only "
                    "(pre-transaction features; no post-settlement balances)"
                ),
                "train_rows": int(len(train_df)),
                "train_fraud": int(train_df["isFraud"].sum()),
                "val_rows": int(len(val_df)),
                "val_fraud": int(y_val.sum()),
                "test_rows": int(len(test_df)),
                "test_fraud": int(y_test.sum()),
                "train_step_range": [int(train_df["step"].min()), int(train_df["step"].max())],
                "val_step_range": [int(val_df["step"].min()), int(val_df["step"].max())],
                "test_step_range": [int(test_df["step"].min()), int(test_df["step"].max())],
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
        """Save the fusion pipeline artifact bundle with SHA-256 manifest (no pickle, no CSVs)."""
        out = Path(artifact_dir)
        out.mkdir(parents=True, exist_ok=True)

        gnn_path = out / "rbgnn_plus.pt"
        lgbm_path = out / "lgbm_model.txt"
        scaler_path = out / "scaler.json"
        cal_path = out / "calibrator.json"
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
        schema_path.write_text(
            json.dumps(
                {
                    "gnn_feature_cols": self.gnn_feature_cols,
                    "lgbm_feature_cols": self.lgbm_feature_cols,
                    "step_up_threshold": self.step_up_threshold,
                    "hold_threshold": self.hold_threshold,
                    "config": asdict(self.config),
                    "feature_descriptions": PAYSIM_FEATURE_DESCRIPTIONS,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        tracked = [gnn_path, lgbm_path, scaler_path, cal_path, schema_path]
        manifest = {
            "artifact_type": "paysim_rbgnn_plus_lgbm_fusion",
            "version": self.version,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset": "Kaggle PaySim (ealaxi/paysim1)",
            "files": {p.name: _sha256_file(p) for p in tracked},
            "metrics": self.metrics,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, artifact_dir: str | Path, verify: bool = True) -> PaySimFusionPipeline:
        """Load and SHA-256-verify a saved PaySim fusion artifact bundle."""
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
        cfg = PaySimFusionConfig(**schema["config"])

        return cls(
            rbgnn=rbgnn,
            lgbm_booster=booster,
            gnn_feature_cols=schema["gnn_feature_cols"],
            lgbm_feature_cols=schema["lgbm_feature_cols"],
            scaler_mean=np.asarray(scaler["mean"], dtype=np.float32),
            scaler_std=np.asarray(scaler["std"], dtype=np.float32),
            calibrator_coef=float(cal["coef"]),
            calibrator_intercept=float(cal["intercept"]),
            step_up_threshold=float(schema["step_up_threshold"]),
            hold_threshold=float(schema["hold_threshold"]),
            config=cfg,
            version=str(manifest.get("version", "paysim-fusion-v1")),
            metrics=manifest.get("metrics", {}),
        )
