"""Unit & integration tests for Feedzai BAF causal cohort graph and RB-GNN+ + LightGBM fusion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hybrid_fraud.data.baf import (
    BAF_GRAPH_FEATURES,
    BAF_TABULAR_FEATURES,
    BAFPreprocessor,
    add_baf_tabular_features,
    compute_baf_causal_graph_features,
    temporal_split_baf,
)
from hybrid_fraud.models.baf_fusion import BAFFusionConfig, BAFFusionPipeline


def _make_toy_baf(n: int = 320, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    months = np.repeat(np.arange(8), n // 8)
    if len(months) < n:
        months = np.concatenate([months, np.full(n - len(months), 7)])

    payment_types = rng.choice(["AA", "AB", "AC", "AD"], size=n)
    emp_status = rng.choice(["CA", "CB", "CC"], size=n)
    housing = rng.choice(["BA", "BB", "BC"], size=n)
    source = rng.choice(["INTERNET", "TELEAPP"], size=n, p=[0.95, 0.05])
    device_os = rng.choice(["windows", "linux", "other", "macintosh"], size=n)

    vel_6h = rng.uniform(0, 12000, size=n)
    credit = rng.choice([200.0, 500.0, 1000.0, 1500.0, 2000.0], size=n)
    email_sim = rng.uniform(0.0, 1.0, size=n)
    # Fraud correlates with high credit limit, low name_email_similarity, and windows/AA cohort.
    score = (
        0.0012 * credit
        - 1.8 * email_sim
        + 0.7 * (device_os == "windows").astype(float)
        + rng.normal(0, 0.4, size=n)
    )
    fraud = (score > np.quantile(score, 0.85)).astype(np.int64)

    prev_addr = rng.integers(0, 120, size=n)
    prev_addr[rng.random(n) < 0.5] = -1
    bank_m = rng.integers(0, 30, size=n)
    bank_m[rng.random(n) < 0.25] = -1

    return pd.DataFrame(
        {
            "fraud_bool": fraud,
            "income": rng.uniform(0.1, 0.9, size=n),
            "name_email_similarity": email_sim,
            "prev_address_months_count": prev_addr,
            "current_address_months_count": rng.integers(1, 200, size=n),
            "customer_age": rng.choice([20, 30, 40, 50, 60], size=n),
            "days_since_request": rng.uniform(0, 20, size=n),
            "intended_balcon_amount": rng.uniform(-1, 50, size=n),
            "payment_type": payment_types,
            "zip_count_4w": rng.integers(100, 5000, size=n),
            "velocity_6h": vel_6h,
            "velocity_24h": vel_6h * 1.2 + rng.uniform(100, 1000, size=n),
            "velocity_4w": vel_6h * 2.0 + rng.uniform(1000, 5000, size=n),
            "bank_branch_count_8w": rng.integers(0, 1000, size=n),
            "date_of_birth_distinct_emails_4w": rng.integers(0, 25, size=n),
            "employment_status": emp_status,
            "credit_risk_score": rng.integers(50, 300, size=n),
            "email_is_free": rng.integers(0, 2, size=n),
            "housing_status": housing,
            "phone_home_valid": rng.integers(0, 2, size=n),
            "phone_mobile_valid": rng.integers(0, 2, size=n),
            "bank_months_count": bank_m,
            "has_other_cards": rng.integers(0, 2, size=n),
            "proposed_credit_limit": credit,
            "foreign_request": rng.integers(0, 2, size=n),
            "source": source,
            "session_length_in_minutes": rng.uniform(1.0, 45.0, size=n),
            "device_os": device_os,
            "keep_alive_session": rng.integers(0, 2, size=n),
            "device_distinct_emails_8w": rng.integers(0, 3, size=n),
            "device_fraud_count": np.zeros(n, dtype=np.int64),
            "month": months,
        }
    )


def test_baf_temporal_split_and_causal_features() -> None:
    df = _make_toy_baf(160)
    tr, va, te = temporal_split_baf(df)
    assert tr["month"].max() == 5
    assert set(va["month"].unique()) == {6}
    assert set(te["month"].unique()) == {7}

    pre = BAFPreprocessor.fit(tr)
    feat = compute_baf_causal_graph_features(add_baf_tabular_features(df, pre))
    for col in BAF_TABULAR_FEATURES + BAF_GRAPH_FEATURES:
        assert col in feat.columns
        assert not feat[col].isna().any()

    # Strict causality: mutating the last row must not change earlier rows' graph features.
    df_mut = df.copy()
    df_mut.loc[len(df_mut) - 1, "velocity_6h"] = 999999.0
    df_mut.loc[len(df_mut) - 1, "proposed_credit_limit"] = 999999.0
    feat_mut = compute_baf_causal_graph_features(add_baf_tabular_features(df_mut, pre))
    for col in BAF_GRAPH_FEATURES:
        np.testing.assert_allclose(
            feat[col].to_numpy()[:-1],
            feat_mut[col].to_numpy()[:-1],
            atol=1e-6,
        )


def test_baf_fusion_train_save_load_and_predict(tmp_path: Path) -> None:
    pytest.importorskip("lightgbm")
    df = _make_toy_baf(320)
    cfg = BAFFusionConfig(
        hidden_dim=8,
        gnn_epochs=2,
        gnn_window_size=80,
        max_train_windows=4,
        lgbm_num_boost_round=25,
        lgbm_early_stopping_rounds=10,
    )
    pipeline, metrics = BAFFusionPipeline.train(df, config=cfg)
    assert set(metrics["benchmarks"].keys()) == {
        "tabular_lgbm_only",
        "rbgnn_plus_only",
        "rbgnn_plus_lgbm_fusion",
    }

    out_dir = pipeline.save(tmp_path / "baf-fusion")
    loaded = BAFFusionPipeline.load(out_dir, verify=True)

    preds = loaded.predict_frame(df.tail(5), history=df.head(50), top_k_reasons=3)
    assert len(preds) == 5
    for r in preds:
        assert 0.0 <= r["risk_score"] <= 1.0
        assert r["decision"] in {
            "approve",
            "step_up_callback_or_video_kyc",
            "hold_application_and_review",
        }
        assert len(r["reason_codes"]) == 3

    # Tampering must fail SHA-256 verification.
    (out_dir / "scaler.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        BAFFusionPipeline.load(out_dir, verify=True)
