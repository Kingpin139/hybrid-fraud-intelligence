"""FastAPI model mode: /score and /batch_score with a saved ONNX artifact."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hybrid_fraud.api import main as api
from hybrid_fraud.data import load_ieee_cis
from hybrid_fraud.data.fake_ieee_cis import write_fake_ieee_cis
from hybrid_fraud.serving import FraudPipeline

HAS_ORT = importlib.util.find_spec("onnxruntime") is not None and (
    importlib.util.find_spec("onnx") is not None
)
pytestmark = pytest.mark.skipif(not HAS_ORT, reason="onnx / onnxruntime not installed")
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _save_model():
    spec = importlib.util.spec_from_file_location("save_model", SCRIPTS / "save_model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BASE = {"user_id": "u", "timestamp": "2026-11-27T00:00:00Z"}


def _features(row: pd.Series) -> dict:
    feats = {}
    for k, v in row.drop(labels=["isFraud"]).items():
        if pd.isna(v):
            continue
        feats[k] = v.item() if hasattr(v, "item") else v
    return feats


def _request(row: pd.Series) -> dict:
    feats = _features(row)
    return {
        **BASE,
        "transaction_id": str(int(row.TransactionID)),
        "amount": float(row.TransactionAmt),
        "features": feats,
    }


@pytest.fixture(scope="module")
def artifact(tmp_path_factory):
    root = tmp_path_factory.mktemp("api_artifacts")
    out = _save_model().main(
        ["--fake-data", "300", "--epochs", "2", "--hidden", "8", "--artifacts-root", str(root)]
    )
    data = write_fake_ieee_cis(tmp_path_factory.mktemp("api_rows") / "ieee", n=300, seed=0)
    df = load_ieee_cis(data)
    return out, df


@pytest.fixture
def model_client(artifact, monkeypatch):
    out, _ = artifact
    monkeypatch.setenv(api.ARTIFACT_DIR_ENV, str(out))
    api.reset_pipeline()
    with TestClient(api.app) as client:  # runs the lifespan (loads the ONNX session)
        yield client
    api.reset_pipeline()


def test_health_reports_model_mode(model_client, artifact):
    body = model_client.get("/health").json()
    assert body["mode"] == "model" and body["model_version"] == artifact[0].name


def test_score_returns_onnx_probability(model_client, artifact):
    out, df = artifact
    row = df.iloc[-1]
    r = model_client.post("/score", json=_request(row))
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "model" and body["model_version"] == out.name
    expected = FraudPipeline.load(out, backend="onnx").predict(
        df.iloc[[-1]].drop(columns="isFraud")
    )
    assert body["risk_score"] == pytest.approx(float(expected.fraud_probability.iloc[0]), abs=1e-6)
    assert set(body["fusion_weights"]) == {"alpha_graph", "beta_temporal", "gamma_static"}
    assert sum(body["fusion_weights"].values()) == pytest.approx(1.0, abs=1e-5)
    # the placeholder is linear in amount; the model score must not be that value in general
    assert body["decision"] in {"approve", "review", "decline"}


def test_score_depends_on_features_not_only_amount(model_client, artifact):
    _, df = artifact
    scores = [
        model_client.post("/score", json=_request(r)).json()["risk_score"]
        for _, r in df.iloc[-20:].iterrows()
    ]
    assert len(set(scores)) > 1  # different transactions get different model scores
    a = _request(df.iloc[-1])
    b = _request(df.iloc[-2])
    b["amount"] = a["amount"]
    b["features"]["TransactionAmt"] = a["amount"]
    sa = model_client.post("/score", json=a).json()["risk_score"]
    sb = model_client.post("/score", json=b).json()["risk_score"]
    placeholder = min(0.95, max(0.05, (a["amount"] / 1000.0) * 0.3 + 0.15))
    assert sa != pytest.approx(placeholder, abs=1e-4) or sb != pytest.approx(placeholder, abs=1e-4)


def test_score_missing_optional_features_and_non_numeric_id(model_client, artifact):
    _, df = artifact
    row = df.iloc[-1]
    req = {
        **BASE,
        "transaction_id": "tx_abc",
        "amount": float(row.TransactionAmt),
        "features": {"TransactionDT": int(row.TransactionDT), "card1": int(row.card1)},
    }
    r = model_client.post("/score", json=req)
    assert r.status_code == 200 and r.json()["mode"] == "model"
    assert 0.0 <= r.json()["risk_score"] <= 1.0


def test_score_requires_time_and_card(model_client):
    r = model_client.post("/score", json={**BASE, "transaction_id": "tx_1", "amount": 10.0})
    assert r.status_code == 422
    assert "TransactionDT" in r.json()["detail"]


def test_batch_score_matches_pipeline(model_client, artifact):
    out, df = artifact
    rows = df.iloc[-20:]
    reqs = [_request(r) for _, r in rows.iterrows()]
    r = model_client.post("/batch_score", json=reqs)
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 20 and all(x["mode"] == "model" for x in body["results"])
    expected = FraudPipeline.load(out, backend="onnx").predict(rows.drop(columns="isFraud"))
    got = [x["risk_score"] for x in body["results"]]
    assert got == pytest.approx(expected.fraud_probability.tolist(), abs=1e-6)
    assert [x["transaction_id"] for x in body["results"]] == [q["transaction_id"] for q in reqs]


def test_batch_score_with_history_object(model_client, artifact):
    out, df = artifact
    hist = [_features(r) for _, r in df.iloc[-60:-20].iterrows()]
    rows = df.iloc[-20:]
    payload = {"transactions": [_request(r) for _, r in rows.iterrows()], "history": hist}
    body = model_client.post("/batch_score", json=payload).json()
    expected = FraudPipeline.load(out, backend="onnx").predict(
        rows.drop(columns="isFraud"), history=df.iloc[-60:-20].drop(columns="isFraud")
    )
    assert [x["risk_score"] for x in body["results"]] == pytest.approx(
        expected.fraud_probability.tolist(), abs=1e-6
    )


def test_placeholder_mode_without_artifact_dir(monkeypatch):
    monkeypatch.delenv(api.ARTIFACT_DIR_ENV, raising=False)
    api.reset_pipeline()
    client = TestClient(api.app)
    tx = {**BASE, "transaction_id": "tx_001", "amount": 149.99}
    assert client.post("/score", json=tx).json()["mode"] == "placeholder"
    assert client.get("/health").json()["mode"] == "placeholder"
    r = client.post("/batch_score", json={"transactions": [tx], "history": [{"card1": 1}]})
    assert r.status_code == 422
