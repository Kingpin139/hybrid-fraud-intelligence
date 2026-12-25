"""Unit & integration tests for IBM AML causal multi-hop graph and RB-GNN+ + LightGBM fusion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hybrid_fraud.data.ibm_aml import (
    IBM_AML_GRAPH_FEATURES,
    IBM_AML_TABULAR_FEATURES,
    IBMAMLPreprocessor,
    add_ibm_aml_tabular_features,
    compute_ibm_aml_causal_graph_features,
    temporal_split_ibm_aml,
)
from hybrid_fraud.models.ibm_aml_fusion import IBMAMLFusionConfig, IBMAMLFusionPipeline


def _make_toy_ibm_aml(n: int = 360, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_ts = pd.Timestamp("2022-09-01 00:00")
    timestamps = [
        (base_ts + pd.Timedelta(minutes=5 * i)).strftime("%Y/%m/%d %H:%M") for i in range(n)
    ]

    from_banks = rng.integers(1, 20, size=n)
    to_banks = rng.integers(1, 20, size=n)
    src_accts = [f"A{rng.integers(0, 40):04d}" for _ in range(n)]
    dst_accts = [f"A{rng.integers(0, 40):04d}" for _ in range(n)]
    amt_paid = rng.uniform(50.0, 5000.0, size=n)
    amt_recv = amt_paid.copy()
    pay_curr = rng.choice(["US Dollar", "Euro", "UK Pound"], size=n)
    recv_curr = pay_curr.copy()
    pay_fmt = rng.choice(["ACH", "Wire", "Cheque", "Bitcoin", "Cash"], size=n)
    labels = np.zeros(n, dtype=np.int64)

    # Inject laundering relay chains into a shared mule account A0001 -> A0002.
    for idx in range(20, n, 12):
        src_accts[idx] = "A0001"
        dst_accts[idx] = "A0002"
        from_banks[idx] = 1
        to_banks[idx] = 2
        amt_paid[idx] = 9500.0
        amt_recv[idx] = 9500.0
        pay_fmt[idx] = "ACH"
        labels[idx] = 1

    return pd.DataFrame(
        {
            "Timestamp": timestamps,
            "From Bank": from_banks,
            "Account": src_accts,
            "To Bank": to_banks,
            "Account.1": dst_accts,
            "Amount Received": amt_recv,
            "Receiving Currency": recv_curr,
            "Amount Paid": amt_paid,
            "Payment Currency": pay_curr,
            "Payment Format": pay_fmt,
            "Is Laundering": labels,
        }
    )


def test_ibm_aml_temporal_split_and_causal_graph() -> None:
    df = _make_toy_ibm_aml(240)
    tr, va, te = temporal_split_ibm_aml(df)
    assert tr["_ts_sec"].max() < va["_ts_sec"].min()
    assert va["_ts_sec"].max() < te["_ts_sec"].min()

    pre = IBMAMLPreprocessor.fit(tr)
    feat = compute_ibm_aml_causal_graph_features(add_ibm_aml_tabular_features(df, pre))
    for col in IBM_AML_TABULAR_FEATURES + IBM_AML_GRAPH_FEATURES:
        assert col in feat.columns
        assert not feat[col].isna().any()

    # Strict causality: mutating the last transaction must not alter earlier rows.
    df_mut = df.copy()
    df_mut.loc[len(df_mut) - 1, "Amount Paid"] = 9_999_999.0
    feat_mut = compute_ibm_aml_causal_graph_features(add_ibm_aml_tabular_features(df_mut, pre))
    for col in IBM_AML_GRAPH_FEATURES:
        np.testing.assert_allclose(
            feat[col].to_numpy()[:-1],
            feat_mut[col].to_numpy()[:-1],
            atol=1e-6,
        )


def test_ibm_aml_fusion_train_save_load_and_predict(tmp_path: Path) -> None:
    pytest.importorskip("lightgbm")
    df = _make_toy_ibm_aml(360)
    cfg = IBMAMLFusionConfig(
        hidden_dim=8,
        gnn_epochs=2,
        gnn_window_size=90,
        max_train_windows=4,
        lgbm_num_boost_round=25,
        lgbm_early_stopping_rounds=10,
    )
    pipeline, metrics = IBMAMLFusionPipeline.train(df, config=cfg)
    assert set(metrics["benchmarks"].keys()) == {
        "tabular_lgbm_only",
        "rbgnn_plus_only",
        "rbgnn_plus_lgbm_fusion",
    }

    out_dir = pipeline.save(tmp_path / "ibm-aml-fusion")
    loaded = IBMAMLFusionPipeline.load(out_dir, verify=True)

    preds = loaded.predict_frame(df.tail(5), history=df.head(60), top_k_reasons=3)
    assert len(preds) == 5
    for r in preds:
        assert 0.0 <= r["risk_score"] <= 1.0
        assert r["decision"] in {
            "approve",
            "step_up_callback_or_video_kyc",
            "hold_transfer_and_review",
        }
        assert len(r["reason_codes"]) == 3

    (out_dir / "calibrator.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        IBMAMLFusionPipeline.load(out_dir, verify=True)
