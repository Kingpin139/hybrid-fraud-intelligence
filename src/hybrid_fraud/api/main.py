"""
FastAPI scoring service for Hybrid Fraud Intelligence.

Two modes:

* **model** - if ``HYBRID_FRAUD_ARTIFACT_DIR`` points to a saved artifact version directory
  (``.../vN`` containing ``manifest.json``) or to an artifacts root (then
  ``HYBRID_FRAUD_ARTIFACT_VERSION``, default ``latest``, selects the version), the ONNX export
  ``serving/model.onnx`` and the saved preprocessing in ``preprocessing/`` are loaded once
  (sha256-verified against the manifest). ``/score`` and ``/batch_score`` then return the
  model's fraud probability (``"mode": "model"``).
* **placeholder** - if no artifact directory is configured, the service keeps the transparent
  amount-based heuristic (``"mode": "placeholder"``).

Model-mode input: the model was trained on raw IEEE-CIS columns, so a request carries them in
``features`` (e.g. ``{"TransactionDT": 1189349, "card1": 8088, "ProductCD": "W"}``).
``amount`` is used as ``TransactionAmt`` and a numeric ``transaction_id`` as ``TransactionID``
when those are not given in ``features``. ``TransactionDT`` and ``card1`` are required (time axis
and card / pseudo-user key); every other IEEE-CIS column is optional and is imputed by the saved
featurizer exactly as at training time. ``/score`` scores the transaction on its own subgraph;
``/batch_score`` scores the transactions of one call together as one subgraph (optionally with
earlier ``history`` rows as graph context, like ``--history`` in ``scripts/load_model.py``).

Threshold status: the decision thresholds (approve < 0.30 <= review < 0.65 <= decline) are the
configured defaults from ``config/config.yaml``; see ``THRESHOLD_STATUS`` and the README.
"""

from __future__ import annotations

import logging
import math
import os
import threading
from contextlib import asynccontextmanager
from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple, Union

import pandas as pd
from fastapi import Body, FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from hybrid_fraud import __version__
from hybrid_fraud.config import get_thresholds, load_config
from hybrid_fraud.scoring.risk_engine import risk_to_decision

logger = logging.getLogger(__name__)

ARTIFACT_DIR_ENV = "HYBRID_FRAUD_ARTIFACT_DIR"
ARTIFACT_VERSION_ENV = "HYBRID_FRAUD_ARTIFACT_VERSION"

CONFIG = load_config()
THRESHOLDS = get_thresholds(CONFIG)
MAX_BATCH_SIZE = 1000

# Decision-threshold status. Set from the measured v2 test-split results (see README).
THRESHOLD_STATUS = (
    "measured on the v2 test split (88,581 rows): at 0.30 precision 0.0938, recall 0.8223, "
    "F1 0.1684, FPR 28.65%, 30.52% flagged; at 0.65 precision 0.2020, recall 0.5988, "
    "F1 0.3021, FPR 8.53%, 10.32% flagged; not tuned"
)


class TransactionRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "transaction_id": "3037000",
                "user_id": "user_123",
                "amount": 453.75,
                "timestamp": "2026-11-27T00:00:00Z",
                "features": {"TransactionDT": 1189349, "card1": 8088, "ProductCD": "W"},
            }
        }
    )

    transaction_id: str
    user_id: str
    amount: float = Field(ge=0, description="Transaction amount (non-negative).")
    merchant_id: Optional[str] = None
    device_id: Optional[str] = None
    ip_address: Optional[str] = None
    card_id: Optional[str] = None
    timestamp: str = Field(description="ISO-8601 timestamp, e.g. 2026-11-27T00:00:00Z")
    features: Dict[str, Any] = Field(
        default_factory=dict,
        description="Model mode: raw IEEE-CIS columns (TransactionDT and card1 required).",
    )


class ScoreResponse(BaseModel):
    transaction_id: str
    risk_score: float
    decision: Literal["approve", "review", "decline"]
    mode: Literal["placeholder", "model"] = "placeholder"
    confidence: Optional[float] = None
    explanation: Optional[str] = None
    fusion_weights: Dict[str, float] = Field(default_factory=dict)
    components: Dict[str, float] = Field(default_factory=dict)
    model_version: Optional[str] = None


class BatchScoreRequest(BaseModel):
    transactions: List[TransactionRequest]
    history: List[Dict[str, Any]] = Field(
        default_factory=list,
        description=(
            "Model mode only: earlier raw IEEE-CIS rows used as graph context (not scored), "
            "like --history in scripts/load_model.py."
        ),
    )


class BatchScoreResponse(BaseModel):
    results: List[ScoreResponse]
    count: int


# --------------------------------------------------------------------------- model loading
_PIPELINE: Any = None
_PIPELINE_KEY: Optional[Tuple[str, Optional[str]]] = None
_LOCK = threading.Lock()


def _configured_artifact() -> Optional[Tuple[str, Optional[str]]]:
    path = os.environ.get(ARTIFACT_DIR_ENV, "").strip()
    if not path:
        return None
    return path, (os.environ.get(ARTIFACT_VERSION_ENV, "").strip() or None)


def get_pipeline() -> Any:
    """
    The loaded ONNX :class:`~hybrid_fraud.serving.FraudPipeline`, or ``None`` in placeholder mode.

    Loaded on first use (or at startup through the lifespan) and cached; reloaded if the
    environment variables change.
    """
    global _PIPELINE, _PIPELINE_KEY
    key = _configured_artifact()
    if key is None:
        return None
    with _LOCK:
        if _PIPELINE is None or _PIPELINE_KEY != key:
            from hybrid_fraud.serving import FraudPipeline

            _PIPELINE = FraudPipeline.load(key[0], version=key[1], backend="onnx", verify=True)
            _PIPELINE_KEY = key
            logger.info("Loaded artifact %s (onnx) from %s", _PIPELINE.version, key[0])
        return _PIPELINE


def reset_pipeline() -> None:
    """Drop the cached pipeline (used by tests)."""
    global _PIPELINE, _PIPELINE_KEY
    with _LOCK:
        _PIPELINE, _PIPELINE_KEY = None, None


@asynccontextmanager
async def lifespan(_: FastAPI):
    if _configured_artifact() is not None:
        get_pipeline()  # fail fast at startup if the artifact is missing or corrupted
    yield
    reset_pipeline()


app = FastAPI(
    title="Hybrid Fraud Intelligence API",
    description=(
        "RB-GNN + RBGNN+ hybrid fraud scoring. With HYBRID_FRAUD_ARTIFACT_DIR set, /score and "
        "/batch_score return the saved ONNX model's fraud probability; otherwise a placeholder "
        "heuristic (see README)."
    ),
    version=__version__,
    lifespan=lifespan,
)


# --------------------------------------------------------------------------- placeholder
def _placeholder_risk(amount: float) -> float:
    """Heuristic stand-in for the model: linear in amount, clipped to [0.05, 0.95]."""
    return min(0.95, max(0.05, (amount / 1000.0) * 0.3 + 0.15))


def _placeholder_score(tx: TransactionRequest) -> ScoreResponse:
    risk = _placeholder_risk(tx.amount)
    return ScoreResponse(
        transaction_id=tx.transaction_id,
        risk_score=round(risk, 4),
        decision=risk_to_decision(risk, THRESHOLDS["approve"], THRESHOLDS["review"]),
        mode="placeholder",
        explanation=(
            "Placeholder heuristic based on transaction amount only; set "
            f"{ARTIFACT_DIR_ENV} to a saved artifact to score with the trained model."
        ),
    )


# --------------------------------------------------------------------------- model mode
def _as_int(value: Any) -> Optional[int]:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return int(f) if math.isfinite(f) and f == int(f) else None


def _to_raw_row(tx: TransactionRequest, row_index: int) -> Dict[str, Any]:
    """Map an API request to one raw IEEE-CIS row (missing optional columns stay missing)."""
    row: Dict[str, Any] = {k: v for k, v in tx.features.items() if v is not None}
    row.setdefault("TransactionAmt", tx.amount)
    if "TransactionID" not in row:
        tid = _as_int(tx.transaction_id)
        # TransactionID is not a model feature; it is only echoed. Non-numeric ids get a
        # positional stand-in so the saved preprocessing (int64 ids) accepts them.
        row["TransactionID"] = tid if tid is not None else row_index
    missing = [c for c in ("TransactionDT", "card1") if c not in row]
    if missing:
        raise HTTPException(
            status_code=422,
            detail=(
                f"transaction {tx.transaction_id!r}: model mode needs raw IEEE-CIS columns "
                f"{missing} in 'features'."
            ),
        )
    return row


def _history_frame(history: List[Dict[str, Any]]) -> Optional[pd.DataFrame]:
    if not history:
        return None
    rows = []
    for i, h in enumerate(history):
        r = {k: v for k, v in h.items() if v is not None}
        r.setdefault("TransactionID", -(i + 1))
        rows.append(r)
    frame = pd.DataFrame(rows)
    missing = [c for c in ("TransactionDT", "card1") if c not in frame.columns]
    if missing:
        raise HTTPException(status_code=422, detail=f"history rows are missing {missing}.")
    return frame


def _model_scores(
    pipeline: Any, txs: List[TransactionRequest], history: Optional[List[Dict[str, Any]]] = None
) -> List[ScoreResponse]:
    frame = pd.DataFrame([_to_raw_row(tx, i) for i, tx in enumerate(txs)])
    try:
        preds = pipeline.predict(frame, history=_history_frame(history or []))
    except HTTPException:
        raise
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=f"Could not preprocess request: {exc}") from exc
    out = []
    for tx, (_, p) in zip(txs, preds.iterrows(), strict=True):
        risk = float(p["fraud_probability"])
        out.append(
            ScoreResponse(
                transaction_id=tx.transaction_id,
                risk_score=risk,
                decision=risk_to_decision(risk, THRESHOLDS["approve"], THRESHOLDS["review"]),
                mode="model",
                explanation=(
                    f"Fraud probability from artifact {pipeline.version} (ONNX). Decision "
                    f"thresholds {THRESHOLDS['approve']:.2f}/{THRESHOLDS['review']:.2f}: "
                    f"{THRESHOLD_STATUS}."
                ),
                fusion_weights={
                    "alpha_graph": float(p["alpha_graph"]),
                    "beta_temporal": float(p["beta_temporal"]),
                    "gamma_static": float(p["gamma_static"]),
                },
                model_version=str(pipeline.version),
            )
        )
    return out


def _score_many(
    txs: List[TransactionRequest], history: Optional[List[Dict[str, Any]]] = None
) -> List[ScoreResponse]:
    pipeline = get_pipeline()
    if pipeline is None:
        if history:
            raise HTTPException(
                status_code=422, detail=f"'history' needs model mode ({ARTIFACT_DIR_ENV})."
            )
        return [_placeholder_score(tx) for tx in txs]
    return _model_scores(pipeline, txs, history)


# --------------------------------------------------------------------------- endpoints
@app.get("/health")
async def health() -> Dict[str, Any]:
    pipeline = get_pipeline()
    return {
        "status": "healthy",
        "service": "hybrid-fraud-intelligence",
        "version": __version__,
        "mode": "model" if pipeline is not None else "placeholder",
        "model_version": str(pipeline.version) if pipeline is not None else None,
        "paysim_mode": "model" if _configured_paysim_artifact() is not None else "unconfigured",
    }


@app.post("/score", response_model=ScoreResponse)
async def score(tx: TransactionRequest) -> ScoreResponse:
    """
    Score a single transaction.

    Model mode (``HYBRID_FRAUD_ARTIFACT_DIR`` set): the saved preprocessing rebuilds the
    transaction's inputs and the ONNX model returns its fraud probability. Without it, a
    placeholder heuristic based on the amount is returned.
    """
    return _score_many([tx])[0]


@app.post("/batch_score", response_model=BatchScoreResponse)
async def batch_score(
    payload: Annotated[Union[List[TransactionRequest], BatchScoreRequest], Body(...)],
) -> BatchScoreResponse:
    """
    Batch scoring endpoint (up to ``MAX_BATCH_SIZE`` transactions per call).

    Accepts a JSON list of transactions (the original format) or an object
    ``{"transactions": [...], "history": [...]}``. In model mode the transactions of one call
    are scored together as one subgraph, plus the optional earlier ``history`` rows as context.
    """
    if isinstance(payload, BatchScoreRequest):
        txs, history = payload.transactions, payload.history
    else:
        txs, history = payload, []
    if len(txs) > MAX_BATCH_SIZE:
        raise HTTPException(status_code=413, detail=f"Batch too large (max {MAX_BATCH_SIZE}).")
    if not txs:
        if history:
            raise HTTPException(status_code=422, detail="No transactions to score.")
        return BatchScoreResponse(results=[], count=0)
    results = _score_many(txs, history)
    return BatchScoreResponse(results=results, count=len(results))


# --------------------------------------------------------------------------- PaySim fusion mode
PAYSIM_ARTIFACT_DIR_ENV = "HYBRID_FRAUD_PAYSIM_ARTIFACT_DIR"
_PAYSIM_PIPELINE: Any = None
_PAYSIM_KEY: Optional[str] = None


class PaySimHistoryRow(BaseModel):
    step: int = Field(ge=0, description="Hourly time step.")
    type: Literal["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"] = "TRANSFER"
    amount: float = Field(ge=0)
    nameOrig: str  # noqa: N815
    oldbalanceOrg: float = Field(ge=0)  # noqa: N815
    nameDest: str  # noqa: N815
    oldbalanceDest: float = Field(ge=0)  # noqa: N815


class PaySimScoreRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "transaction_id": "ps_tx_001",
                "step": 412,
                "type": "TRANSFER",
                "amount": 185000.0,
                "nameOrig": "C10001234",
                "oldbalanceOrg": 185000.0,
                "nameDest": "C99998888",
                "oldbalanceDest": 0.0,
                "history": [],
            }
        }
    )

    transaction_id: str
    step: int = Field(ge=0, description="Hourly time step.")
    type: Literal["TRANSFER", "CASH_OUT"] = "TRANSFER"
    amount: float = Field(ge=0, description="Pre-transaction transfer / cash-out amount.")
    nameOrig: str = Field(description="Origin account ID.")  # noqa: N815
    oldbalanceOrg: float = Field(ge=0, description="Origin pre-transaction balance.")  # noqa: N815
    nameDest: str = Field(description="Destination account / wallet ID.")  # noqa: N815
    oldbalanceDest: float = Field(ge=0, description="Destination pre-transaction balance.")  # noqa: N815
    history: List[PaySimHistoryRow] = Field(
        default_factory=list,
        description="Optional earlier PaySim rows used strictly as causal graph context.",
    )


class ReasonCode(BaseModel):
    feature: str
    description: str
    contribution: float
    value: float


class PaySimScoreResponse(BaseModel):
    transaction_id: str
    risk_score: float
    raw_fusion_score: float
    graph_risk_score: float
    decision: Literal[
        "approve",
        "step_up_callback_or_video_kyc",
        "hold_transfer_and_review",
    ]
    recommended_action: str
    reason_codes: List[ReasonCode]
    model_version: str


def _configured_paysim_artifact() -> Optional[str]:
    path = os.environ.get(PAYSIM_ARTIFACT_DIR_ENV, "").strip()
    return path or None


def get_paysim_pipeline() -> Any:
    """Load and cache the PaySim RB-GNN+ + LightGBM fusion pipeline if configured."""
    global _PAYSIM_PIPELINE, _PAYSIM_KEY
    key = _configured_paysim_artifact()
    if key is None:
        return None
    with _LOCK:
        if _PAYSIM_PIPELINE is None or _PAYSIM_KEY != key:
            from hybrid_fraud.models.paysim_fusion import PaySimFusionPipeline

            _PAYSIM_PIPELINE = PaySimFusionPipeline.load(key, verify=True)
            _PAYSIM_KEY = key
            logger.info("Loaded PaySim fusion artifact %s from %s", _PAYSIM_PIPELINE.version, key)
        return _PAYSIM_PIPELINE


def reset_paysim_pipeline() -> None:
    """Drop the cached PaySim fusion pipeline (used by tests)."""
    global _PAYSIM_PIPELINE, _PAYSIM_KEY
    with _LOCK:
        _PAYSIM_PIPELINE, _PAYSIM_KEY = None, None


@app.post("/score/paysim", response_model=PaySimScoreResponse)
async def score_paysim(req: PaySimScoreRequest) -> PaySimScoreResponse:
    """
    Score a mobile-money TRANSFER or CASH_OUT transaction using the Kaggle PaySim
    RB-GNN+ + LightGBM fusion model (requires HYBRID_FRAUD_PAYSIM_ARTIFACT_DIR).

    Returns calibrated fraud probability, Stage 1 RB-GNN+ graph risk score, non-SMS action tier
    (approve / step_up_callback_or_video_kyc / hold_transfer_and_review), and top-3 exact
    TreeSHAP reason codes.
    """
    pipeline = get_paysim_pipeline()
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "PaySim fusion model is not configured. Set "
                f"{PAYSIM_ARTIFACT_DIR_ENV} to a saved paysim-fusion artifact directory."
            ),
        )
    query_df = pd.DataFrame(
        [
            {
                "step": req.step,
                "type": req.type,
                "amount": req.amount,
                "nameOrig": req.nameOrig,
                "oldbalanceOrg": req.oldbalanceOrg,
                "nameDest": req.nameDest,
                "oldbalanceDest": req.oldbalanceDest,
            }
        ]
    )
    hist_df = pd.DataFrame([h.model_dump() for h in req.history]) if req.history else None
    pred = pipeline.predict_frame(query_df, history=hist_df)[0]
    return PaySimScoreResponse(
        transaction_id=req.transaction_id,
        risk_score=float(pred["risk_score"]),
        raw_fusion_score=float(pred["raw_fusion_score"]),
        graph_risk_score=float(pred["graph_risk_score"]),
        decision=pred["decision"],
        recommended_action=str(pred["recommended_action"]),
        reason_codes=[ReasonCode(**r) for r in pred["reason_codes"]],
        model_version=str(pred["model_version"]),
    )
