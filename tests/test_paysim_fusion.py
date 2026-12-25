"""Unit and integration tests for the Kaggle PaySim RB-GNN+ + LightGBM fusion pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hybrid_fraud.api.main import (
    PAYSIM_ARTIFACT_DIR_ENV,
    app,
    reset_paysim_pipeline,
)
from hybrid_fraud.data.paysim import (
    PAYSIM_GRAPH_FEATURES,
    PAYSIM_TABULAR_FEATURES,
    add_paysim_tabular_features,
    compute_paysim_causal_graph_features,
    temporal_split_paysim,
)
from hybrid_fraud.models.paysim_fusion import (
    PaySimFusionConfig,
    PaySimFusionPipeline,
)

pytest.importorskip("lightgbm")


def _make_paysim_fixture(n: int = 360, seed: int = 7) -> pd.DataFrame:
    """Tiny PaySim-schema DataFrame for fast CI unit/integration tests."""
    rng = np.random.default_rng(seed)
    rows = []
    mules = [f"C_MULE_{i}" for i in range(6)]
    for i in range(n):
        step = 1 + (i // 6)
        is_fraud = 1 if (i % 12 == 0) else 0
        tx_type = "TRANSFER" if (i % 2 == 0) else "CASH_OUT"
        if is_fraud:
            old_org = float(rng.uniform(50_000, 300_000))
            amt = old_org
            old_dest = 0.0
            dest = mules[i % len(mules)]
            orig = f"C_VIC_{i}"
        else:
            old_org = float(rng.uniform(10_000, 400_000))
            amt = float(rng.uniform(500, min(old_org * 0.7, 90_000)))
            old_dest = float(rng.uniform(0, 200_000))
            dest = f"C_LEG_{i % 40}"
            orig = f"C_USR_{i}"
        rows.append(
            {
                "step": step,
                "type": tx_type,
                "amount": round(amt, 2),
                "nameOrig": orig,
                "oldbalanceOrg": round(old_org, 2),
                "newbalanceOrig": 0.0 if is_fraud else round(old_org - amt, 2),
                "nameDest": dest,
                "oldbalanceDest": round(old_dest, 2),
                "newbalanceDest": 0.0 if is_fraud else round(old_dest + amt, 2),
                "isFraud": is_fraud,
                "isFlaggedFraud": 0,
            }
        )
    return pd.DataFrame(rows)


def test_pre_transaction_features_ignore_post_settlement_columns() -> None:
    df = _make_paysim_fixture(60)
    f1 = add_paysim_tabular_features(df)

    df_mut = df.copy()
    df_mut["newbalanceOrig"] = 999_999.0
    df_mut["newbalanceDest"] = 888_888.0
    df_mut["isFlaggedFraud"] = 1
    f2 = add_paysim_tabular_features(df_mut)

    pd.testing.assert_frame_equal(
        f1[list(PAYSIM_TABULAR_FEATURES)],
        f2[list(PAYSIM_TABULAR_FEATURES)],
    )


def test_causal_graph_features_no_future_leakage_and_relay_detection() -> None:
    base = pd.DataFrame(
        [
            {
                "step": 1,
                "type": "TRANSFER",
                "amount": 10_000.0,
                "nameOrig": "C_A",
                "oldbalanceOrg": 10_000.0,
                "nameDest": "C_MULE",
                "oldbalanceDest": 0.0,
            },
            {
                "step": 2,
                "type": "CASH_OUT",
                "amount": 10_000.0,
                "nameOrig": "C_MULE",
                "oldbalanceOrg": 10_000.0,
                "nameDest": "C_AGENT",
                "oldbalanceDest": 5_000.0,
            },
            {
                "step": 3,
                "type": "TRANSFER",
                "amount": 25_000.0,
                "nameOrig": "C_B",
                "oldbalanceOrg": 25_000.0,
                "nameDest": "C_MULE",
                "oldbalanceDest": 0.0,
            },
        ]
    )
    g1 = compute_paysim_causal_graph_features(base)
    # Row 1 (C_MULE cashing out after receiving at step 1) must trigger 2-hop relay
    assert g1.loc[1, "orig_was_prev_dest"] == 1.0
    assert g1.loc[1, "orig_prev_in_amount_7d"] > 0.0
    # Row 2 (C_B -> C_MULE) sees 1 prior sender (C_A) in last 24h
    assert g1.loc[2, "dest_unique_senders_24h"] == 1.0

    # Mutate row 2 (future) and confirm rows 0 and 1 are bit-for-bit identical
    mut = base.copy()
    mut.loc[2, "amount"] = 999_999.0
    mut.loc[2, "nameDest"] = "C_OTHER"
    g2 = compute_paysim_causal_graph_features(mut)
    pd.testing.assert_frame_equal(
        g1.iloc[:2][list(PAYSIM_GRAPH_FEATURES)],
        g2.iloc[:2][list(PAYSIM_GRAPH_FEATURES)],
    )


def test_temporal_split_paysim_is_strictly_ordered() -> None:
    df = compute_paysim_causal_graph_features(_make_paysim_fixture(300))
    tr, va, te = temporal_split_paysim(df)
    assert len(tr) > 0 and len(va) > 0 and len(te) > 0
    assert tr["step"].max() < va["step"].min()
    assert va["step"].max() < te["step"].min()


def test_paysim_fusion_fit_save_load_verify_and_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    df = compute_paysim_causal_graph_features(_make_paysim_fixture(360))
    tr, va, te = temporal_split_paysim(df)
    cfg = PaySimFusionConfig(
        hidden_dim=8,
        num_gnn_layers=2,
        gnn_epochs=2,
        gnn_window_size=200,
        lgbm_num_leaves=15,
        lgbm_n_estimators=25,
        lgbm_early_stopping_rounds=10,
        seed=42,
    )
    pipe, metrics = PaySimFusionPipeline.fit(tr, va, te, config=cfg)

    assert "tabular_lgbm_only" in metrics["benchmarks"]
    assert "rbgnn_plus_only" in metrics["benchmarks"]
    assert "rbgnn_plus_lgbm_fusion" in metrics["benchmarks"]
    assert 0.0 <= pipe.step_up_threshold < pipe.hold_threshold <= 1.0

    art_dir = tmp_path / "paysim-fusion"
    pipe.save(art_dir)
    reloaded = PaySimFusionPipeline.load(art_dir, verify=True)

    sample = te[
        ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "nameDest", "oldbalanceDest"]
    ].head(3)
    preds = reloaded.predict_frame(sample)
    assert len(preds) == 3
    for p in preds:
        assert 0.0 <= p["risk_score"] <= 1.0
        assert 0.0 <= p["graph_risk_score"] <= 1.0
        assert p["decision"] in {
            "approve",
            "step_up_callback_or_video_kyc",
            "hold_transfer_and_review",
        }
        assert len(p["reason_codes"]) == 3

    # Verify SHA-256 tamper detection
    (art_dir / "calibrator.json").write_text('{"tampered": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        PaySimFusionPipeline.load(art_dir, verify=True)

    # Re-save clean artifact for FastAPI endpoint tests
    pipe.save(art_dir)
    client = TestClient(app)

    # Unconfigured -> 503
    monkeypatch.delenv(PAYSIM_ARTIFACT_DIR_ENV, raising=False)
    reset_paysim_pipeline()
    r_unconf = client.post(
        "/score/paysim",
        json={
            "transaction_id": "t1",
            "step": 65,
            "type": "TRANSFER",
            "amount": 120000.0,
            "nameOrig": "C_X",
            "oldbalanceOrg": 120000.0,
            "nameDest": "C_MULE_0",
            "oldbalanceDest": 0.0,
        },
    )
    assert r_unconf.status_code == 503

    # Configured -> 200 with calibrated risk score, non-SMS action tier, and reason codes
    monkeypatch.setenv(PAYSIM_ARTIFACT_DIR_ENV, str(art_dir))
    reset_paysim_pipeline()
    r_ok = client.post(
        "/score/paysim",
        json={
            "transaction_id": "t2",
            "step": 65,
            "type": "TRANSFER",
            "amount": 120000.0,
            "nameOrig": "C_X",
            "oldbalanceOrg": 120000.0,
            "nameDest": "C_MULE_0",
            "oldbalanceDest": 0.0,
            "history": [
                {
                    "step": 64,
                    "type": "TRANSFER",
                    "amount": 95000.0,
                    "nameOrig": "C_Y",
                    "oldbalanceOrg": 95000.0,
                    "nameDest": "C_MULE_0",
                    "oldbalanceDest": 0.0,
                }
            ],
        },
    )
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["transaction_id"] == "t2"
    assert 0.0 <= body["risk_score"] <= 1.0
    assert len(body["reason_codes"]) == 3
    assert body["decision"] in {
        "approve",
        "step_up_callback_or_video_kyc",
        "hold_transfer_and_review",
    }
    reset_paysim_pipeline()
