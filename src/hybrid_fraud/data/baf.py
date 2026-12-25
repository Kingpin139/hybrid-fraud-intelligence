"""
Feedzai Bank Account Fraud (BAF) NeurIPS 2022 dataset loader & strictly causal temporal
cohort graph featurizer.

Dataset: Feedzai BAF (sgpjesus/bank-account-fraud-dataset-neurips-2022 on Kaggle,
Base.csv), 1,000,000 bank account applications across 8 months (months 0-7) with
11,029 fraud cases (1.1029%) and real temporal drift.

Leakage-prevention guarantees:
* Official NeurIPS 2022 temporal split: train = months 0-5, val = month 6, test = month 7.
* Train-only preprocessing: categorical vocabularies and -1 missing-sentinel medians are
  fit strictly on the training split and applied to validation/test without refitting.
* Strictly causal cohort graph features: every entity/cohort statistic for application i
  is computed using strictly earlier applications j < i in chronological order (shifted by 1,
  never reading fraud_bool).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

BAF_CATEGORICAL_COLUMNS: Tuple[str, ...] = (
    "payment_type",
    "employment_status",
    "housing_status",
    "source",
    "device_os",
)

BAF_SENTINEL_COLUMNS: Tuple[str, ...] = (
    "prev_address_months_count",
    "current_address_months_count",
    "credit_risk_score",
    "bank_months_count",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
)

BAF_NUMERIC_COLUMNS: Tuple[str, ...] = (
    "income",
    "name_email_similarity",
    "prev_address_months_count",
    "current_address_months_count",
    "customer_age",
    "days_since_request",
    "intended_balcon_amount",
    "zip_count_4w",
    "velocity_6h",
    "velocity_24h",
    "velocity_4w",
    "bank_branch_count_8w",
    "date_of_birth_distinct_emails_4w",
    "credit_risk_score",
    "email_is_free",
    "phone_home_valid",
    "phone_mobile_valid",
    "bank_months_count",
    "has_other_cards",
    "proposed_credit_limit",
    "foreign_request",
    "session_length_in_minutes",
    "keep_alive_session",
    "device_distinct_emails_8w",
    "device_fraud_count",
)

BAF_RAW_REQUIRED_COLUMNS: Tuple[str, ...] = (
    ("fraud_bool", "month") + BAF_NUMERIC_COLUMNS + BAF_CATEGORICAL_COLUMNS
)

BAF_TABULAR_FEATURES: Tuple[str, ...] = (
    BAF_NUMERIC_COLUMNS
    + tuple(f"{c}_is_missing" for c in BAF_SENTINEL_COLUMNS)
    + tuple(f"{c}_code" for c in BAF_CATEGORICAL_COLUMNS)
    + (
        "credit_to_income_ratio",
        "vel_6h_to_24h_ratio",
        "vel_24h_to_4w_ratio",
    )
)

BAF_GRAPH_FEATURES: Tuple[str, ...] = (
    "dev_cohort_prior_count",
    "dev_cohort_vel6h_diff",
    "dev_cohort_credit_diff",
    "dev_cohort_session_diff",
    "dev_cohort_email_sim_diff",
    "demo_cohort_prior_count",
    "demo_cohort_credit_diff",
    "demo_cohort_vel24h_diff",
    "demo_cohort_distinct_emails_diff",
    "dev_cohort_recent_share",
)

BAF_FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "income": "Applicant declared income quantile",
    "name_email_similarity": "Similarity score between applicant name and email address",
    "prev_address_months_count": "Months at previous address (imputed if missing)",
    "current_address_months_count": "Months at current address (imputed if missing)",
    "customer_age": "Applicant age bucket",
    "days_since_request": "Days since initial account application request",
    "intended_balcon_amount": "Intended initial balance transfer amount",
    "zip_count_4w": "Applications from same ZIP code in last 4 weeks",
    "velocity_6h": "Application velocity in last 6 hours",
    "velocity_24h": "Application velocity in last 24 hours",
    "velocity_4w": "Application velocity in last 4 weeks",
    "bank_branch_count_8w": "Applications at same bank branch in last 8 weeks",
    "date_of_birth_distinct_emails_4w": "Distinct emails for same DOB in last 4 weeks",
    "credit_risk_score": "Internal credit risk score",
    "email_is_free": "Free email domain indicator",
    "phone_home_valid": "Home phone validity indicator",
    "phone_mobile_valid": "Mobile phone validity indicator",
    "bank_months_count": "Months with previous bank (imputed if missing)",
    "has_other_cards": "Applicant holds other cards at institution",
    "proposed_credit_limit": "Requested / proposed credit limit",
    "foreign_request": "Application originated from a foreign country",
    "session_length_in_minutes": "Application session duration in minutes",
    "keep_alive_session": "Keep-alive session option selected",
    "device_distinct_emails_8w": "Distinct emails seen on device in last 8 weeks",
    "device_fraud_count": "Prior fraud count flagged on device",
    "payment_type_code": "Encoded payment type category",
    "employment_status_code": "Encoded employment status category",
    "housing_status_code": "Encoded housing status category",
    "source_code": "Encoded application channel (INTERNET vs TELEAPP)",
    "device_os_code": "Encoded device operating system",
    "credit_to_income_ratio": "Proposed credit limit relative to declared income",
    "vel_6h_to_24h_ratio": "Short-term 6h-to-24h application velocity ratio",
    "vel_24h_to_4w_ratio": "Medium-term 24h-to-4w application velocity ratio",
    "dev_cohort_prior_count": (
        "Causal prior application count in device/channel/payment/housing cohort"
    ),
    "dev_cohort_vel6h_diff": "6h velocity deviation from device/profile cohort causal mean",
    "dev_cohort_credit_diff": (
        "Proposed credit limit deviation from device/profile cohort causal mean"
    ),
    "dev_cohort_session_diff": "Session length deviation from device/profile cohort causal mean",
    "dev_cohort_email_sim_diff": (
        "Name-email similarity deviation from device/profile cohort causal mean"
    ),
    "demo_cohort_prior_count": "Causal prior application count in demographic/risk cohort",
    "demo_cohort_credit_diff": (
        "Proposed credit limit deviation from demographic/risk cohort causal mean"
    ),
    "demo_cohort_vel24h_diff": "24h velocity deviation from demographic/risk cohort causal mean",
    "demo_cohort_distinct_emails_diff": (
        "Device distinct-email count deviation from demographic cohort causal mean"
    ),
    "dev_cohort_recent_share": (
        "Causal share of recent 2,000 applications from the same device/profile cohort"
    ),
    "rbgnn_risk_score": "Stage 1 RB-GNN+ temporal cohort graph risk score",
}


@dataclass
class BAFPreprocessor:
    """Train-only preprocessor for BAF categorical codes and -1 sentinel medians."""

    cat_maps: Dict[str, Dict[str, int]]
    sentinel_medians: Dict[str, float]

    @classmethod
    def fit(cls, train_df: pd.DataFrame) -> BAFPreprocessor:
        cat_maps: Dict[str, Dict[str, int]] = {}
        for col in BAF_CATEGORICAL_COLUMNS:
            vals = sorted(train_df[col].astype(str).unique().tolist())
            # Reserve 0 for unseen categories at inference time.
            cat_maps[col] = {v: i + 1 for i, v in enumerate(vals)}

        sentinel_medians: Dict[str, float] = {}
        for col in BAF_SENTINEL_COLUMNS:
            s = pd.to_numeric(train_df[col], errors="coerce")
            valid = s[s != -1]
            sentinel_medians[col] = float(valid.median()) if len(valid) > 0 else 0.0

        return cls(cat_maps=cat_maps, sentinel_medians=sentinel_medians)

    def to_dict(self) -> Dict[str, object]:
        return {
            "cat_maps": self.cat_maps,
            "sentinel_medians": self.sentinel_medians,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> BAFPreprocessor:
        return cls(
            cat_maps={
                str(k): {str(ck): int(cv) for ck, cv in dict(v).items()}
                for k, v in dict(data["cat_maps"]).items()
            },
            sentinel_medians={str(k): float(v) for k, v in dict(data["sentinel_medians"]).items()},
        )


def load_baf_dataset(
    csv_path: str | Path,
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    """
    Load Feedzai BAF Base.csv preserving chronological month order (stable sort by month).
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"BAF CSV not found: {path}")

    df = pd.read_csv(path, nrows=max_rows)
    missing = [c for c in BAF_RAW_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"BAF CSV is missing required columns: {missing}")

    df["fraud_bool"] = df["fraud_bool"].astype(np.int64)
    df["month"] = df["month"].astype(np.int64)
    df = df.sort_values("month", kind="mergesort").reset_index(drop=True)
    return df


def temporal_split_baf(
    df: pd.DataFrame,
    train_max_month: int = 5,
    val_month: int = 6,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Official NeurIPS 2022 BAF temporal split:
    train = months <= 5, val = month 6, test = month >= 7.
    """
    months = df["month"].to_numpy()
    train_df = df[months <= train_max_month].reset_index(drop=True)
    val_df = df[months == val_month].reset_index(drop=True)
    test_df = df[months > val_month].reset_index(drop=True)
    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
        raise ValueError(
            f"Empty BAF temporal split "
            f"(train={len(train_df)}, val={len(val_df)}, test={len(test_df)})."
        )
    return train_df, val_df, test_df


def add_baf_tabular_features(
    df: pd.DataFrame,
    preprocessor: BAFPreprocessor,
) -> pd.DataFrame:
    """Apply train-fit sentinel imputation, categorical encoding, and domain ratios."""
    out = df.copy()
    for col in BAF_SENTINEL_COLUMNS:
        raw = pd.to_numeric(out[col], errors="coerce").astype(np.float32)
        is_miss = (raw == -1.0) | raw.isna()
        out[f"{col}_is_missing"] = is_miss.astype(np.float32)
        med = float(preprocessor.sentinel_medians.get(col, 0.0))
        out[col] = np.where(is_miss, med, raw).astype(np.float32)

    for col in BAF_NUMERIC_COLUMNS:
        if col not in BAF_SENTINEL_COLUMNS:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0).astype(np.float32)

    for col in BAF_CATEGORICAL_COLUMNS:
        cmap = preprocessor.cat_maps.get(col, {})
        out[f"{col}_code"] = out[col].astype(str).map(cmap).fillna(0).astype(np.float32)

    income = np.maximum(out["income"].to_numpy(dtype=np.float32), 0.0)
    credit = np.maximum(out["proposed_credit_limit"].to_numpy(dtype=np.float32), 0.0)
    v6 = np.maximum(out["velocity_6h"].to_numpy(dtype=np.float32), 0.0)
    v24 = np.maximum(out["velocity_24h"].to_numpy(dtype=np.float32), 0.0)
    v4w = np.maximum(out["velocity_4w"].to_numpy(dtype=np.float32), 0.0)

    out["credit_to_income_ratio"] = (credit / (income + 0.05)).astype(np.float32)
    out["vel_6h_to_24h_ratio"] = (v6 / (v24 + 1.0)).astype(np.float32)
    out["vel_24h_to_4w_ratio"] = (v24 / (v4w + 1.0)).astype(np.float32)

    out["_dev_cohort"] = (
        out["device_os"].astype(str)
        + "|"
        + out["source"].astype(str)
        + "|"
        + out["payment_type"].astype(str)
        + "|"
        + out["housing_status"].astype(str)
    )
    out["_demo_cohort"] = (
        out["employment_status"].astype(str)
        + "|"
        + out["customer_age"].astype(int).astype(str)
        + "|"
        + out["email_is_free"].astype(int).astype(str)
        + "|"
        + out["foreign_request"].astype(int).astype(str)
    )
    return out


def compute_baf_causal_graph_features(
    df: pd.DataFrame,
    recent_window: int = 2000,
) -> pd.DataFrame:
    """
    Compute strictly causal past-only cohort graph features on a chronologically ordered
    BAF DataFrame. Row i uses only earlier rows 0..i-1 (never fraud_bool).
    """
    out = df.copy()
    n = len(out)
    if "_dev_cohort" not in out.columns or "_demo_cohort" not in out.columns:
        raise ValueError("Call add_baf_tabular_features before compute_baf_causal_graph_features.")

    dev_grp = out.groupby("_dev_cohort", sort=False)
    dev_cnt = dev_grp.cumcount().to_numpy(dtype=np.float32)
    out["dev_cohort_prior_count"] = np.log1p(dev_cnt).astype(np.float32)

    for src_col, dst_col in (
        ("velocity_6h", "dev_cohort_vel6h_diff"),
        ("proposed_credit_limit", "dev_cohort_credit_diff"),
        ("session_length_in_minutes", "dev_cohort_session_diff"),
        ("name_email_similarity", "dev_cohort_email_sim_diff"),
    ):
        vals = out[src_col].to_numpy(dtype=np.float64)
        csum = dev_grp[src_col].cumsum().to_numpy(dtype=np.float64) - vals
        prior_mean = np.where(dev_cnt > 0.0, csum / np.maximum(dev_cnt, 1.0), vals)
        out[dst_col] = (vals - prior_mean).astype(np.float32)

    demo_grp = out.groupby("_demo_cohort", sort=False)
    demo_cnt = demo_grp.cumcount().to_numpy(dtype=np.float32)
    out["demo_cohort_prior_count"] = np.log1p(demo_cnt).astype(np.float32)

    for src_col, dst_col in (
        ("proposed_credit_limit", "demo_cohort_credit_diff"),
        ("velocity_24h", "demo_cohort_vel24h_diff"),
        ("device_distinct_emails_8w", "demo_cohort_distinct_emails_diff"),
    ):
        vals = out[src_col].to_numpy(dtype=np.float64)
        csum = demo_grp[src_col].cumsum().to_numpy(dtype=np.float64) - vals
        prior_mean = np.where(demo_cnt > 0.0, csum / np.maximum(demo_cnt, 1.0), vals)
        out[dst_col] = (vals - prior_mean).astype(np.float32)

    dev_codes, _ = pd.factorize(out["_dev_cohort"], sort=False)
    num_codes = int(dev_codes.max()) + 1 if n > 0 else 1
    counts = np.zeros(num_codes, dtype=np.int32)
    recent_share = np.zeros(n, dtype=np.float32)
    w = max(1, int(recent_window))
    for i in range(n):
        c = int(dev_codes[i])
        denom = min(i, w)
        recent_share[i] = float(counts[c]) / float(denom) if denom > 0 else 0.0
        counts[c] += 1
        if i >= w:
            counts[int(dev_codes[i - w])] -= 1
    out["dev_cohort_recent_share"] = recent_share

    month_vals = out["month"].to_numpy(dtype=np.float32)
    intra_pos = out.groupby("month", sort=False).cumcount().to_numpy(dtype=np.float32)
    month_sizes = (
        out.groupby("month", sort=False)["month"].transform("count").to_numpy(dtype=np.float32)
    )
    out["_event_time"] = (month_vals + intra_pos / np.maximum(month_sizes, 1.0)).astype(np.float32)
    return out
