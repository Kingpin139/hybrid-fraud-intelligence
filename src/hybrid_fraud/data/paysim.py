"""
Kaggle PaySim mobile-money dataset loader & strictly causal directed money-flow graph featurizer.

Dataset: PaySim (``ealaxi/paysim1`` on Kaggle, ``PS_20174392719_1491204439457_log.csv``), a mobile-
money transaction dataset of 6.36M transactions across 743 hourly steps. Only ``TRANSFER`` and
``CASH_OUT`` transactions contain fraud (2,770,409 rows; 8,213 fraud = 0.2965%).

Leakage-prevention guarantees:
* **No post-settlement balance columns:** ``newbalanceOrig``, ``newbalanceDest``, and
  ``isFlaggedFraud`` are explicitly excluded. At pre-authorization / transfer-hold decision time,
  a lender or mobile-money risk engine only observes pre-transaction balances (``oldbalanceOrg``,
  ``oldbalanceDest``), ``amount``, ``type``, ``step``, and entity IDs (``nameOrig``, ``nameDest``).
* **Strictly causal graph features:** every directed ``nameOrig -> nameDest`` money-flow and
  mule-velocity feature for row ``i`` uses only earlier rows ``j < i`` in chronological order
  (and never reads ``isFraud`` labels).
* **Strict temporal split:** train / val / test are split by ``step`` quantiles (no shuffling).
"""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path
from typing import Deque, Dict, Optional, Tuple

import numpy as np
import pandas as pd

PAYSIM_RAW_REQUIRED_COLUMNS: Tuple[str, ...] = (
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "nameDest",
    "oldbalanceDest",
)

PAYSIM_TABULAR_FEATURES: Tuple[str, ...] = (
    "is_transfer",
    "amount",
    "log_amount",
    "oldbalanceOrg",
    "log_oldbalanceOrg",
    "oldbalanceDest",
    "log_oldbalanceDest",
    "amount_to_orig_balance_ratio",
    "orig_balance_minus_amount",
    "is_exact_full_drain",
    "is_orig_balance_zero",
    "is_dest_balance_zero",
    "hour_of_day",
    "day_of_month",
    "dest_is_merchant",
)

PAYSIM_GRAPH_FEATURES: Tuple[str, ...] = (
    "dest_in_degree_24h",
    "dest_in_degree_7d",
    "dest_unique_senders_24h",
    "dest_unique_senders_7d",
    "dest_in_amount_24h",
    "dest_in_amount_7d",
    "dest_first_seen_age_steps",
    "dest_avg_drain_ratio_7d",
    "dest_transfer_ratio_7d",
    "orig_out_degree_24h",
    "orig_was_prev_dest",
    "orig_prev_in_amount_7d",
)

PAYSIM_FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "is_transfer": "Transaction type is wallet-to-wallet TRANSFER (vs CASH_OUT)",
    "amount": "Transaction amount",
    "log_amount": "High log-scaled transaction amount",
    "oldbalanceOrg": "Origin account pre-transaction balance",
    "log_oldbalanceOrg": "Origin account pre-transaction balance (log scale)",
    "oldbalanceDest": "Destination account pre-transaction balance",
    "log_oldbalanceDest": "Destination account pre-transaction balance (log scale)",
    "amount_to_orig_balance_ratio": "Transfer amount consumes nearly all origin balance",
    "orig_balance_minus_amount": "Remaining origin balance after requested transfer",
    "is_exact_full_drain": "Exact full-balance drain (amount equals origin balance)",
    "is_orig_balance_zero": "Origin account had zero pre-transaction balance",
    "is_dest_balance_zero": "Destination account had zero pre-transaction balance",
    "hour_of_day": "Transaction hour of day (step mod 24)",
    "day_of_month": "Day index within observation window",
    "dest_is_merchant": "Destination is a merchant wallet (M-prefix)",
    "dest_in_degree_24h": "Destination received multiple incoming transfers in last 24h",
    "dest_in_degree_7d": "Destination received multiple incoming transfers in last 7d",
    "dest_unique_senders_24h": "Fan-in: multiple distinct senders to destination in 24h",
    "dest_unique_senders_7d": "Fan-in: multiple distinct senders transferred to destination in 7d",
    "dest_in_amount_24h": "High incoming transfer volume to destination in last 24h",
    "dest_in_amount_7d": "High incoming transfer volume to destination in last 7d",
    "dest_first_seen_age_steps": "Newly seen destination account/wallet",
    "dest_avg_drain_ratio_7d": "Destination repeatedly receives funds from drained accounts",
    "dest_transfer_ratio_7d": "Destination primarily receives wallet-to-wallet transfers",
    "orig_out_degree_24h": "Elevated outgoing transfer velocity from origin account (24h)",
    "orig_was_prev_dest": "2-hop relay: origin account recently received incoming transfer",
    "orig_prev_in_amount_7d": "Pass-through volume previously received by origin account (7d)",
    "rbgnn_risk_score": "High relational-temporal graph risk (RB-GNN+ money-flow signal)",
}


def add_paysim_tabular_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive strictly pre-transaction tabular features from raw PaySim columns.

    Explicitly ignores ``newbalanceOrig``, ``newbalanceDest``, and ``isFlaggedFraud`` to prevent
    post-settlement target leakage.
    """
    missing = [c for c in PAYSIM_RAW_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"PaySim DataFrame is missing required columns: {missing}")

    work = df.copy()
    amount = work["amount"].astype(np.float64).clip(lower=0.0)
    old_org = work["oldbalanceOrg"].astype(np.float64).clip(lower=0.0)
    old_dest = work["oldbalanceDest"].astype(np.float64).clip(lower=0.0)
    step = work["step"].astype(np.float64)

    work["is_transfer"] = (work["type"].astype(str).str.upper() == "TRANSFER").astype(np.float32)
    work["amount"] = amount.astype(np.float32)
    work["log_amount"] = np.log1p(amount).astype(np.float32)
    work["oldbalanceOrg"] = old_org.astype(np.float32)
    work["log_oldbalanceOrg"] = np.log1p(old_org).astype(np.float32)
    work["oldbalanceDest"] = old_dest.astype(np.float32)
    work["log_oldbalanceDest"] = np.log1p(old_dest).astype(np.float32)
    work["amount_to_orig_balance_ratio"] = (
        (amount / (old_org + 1.0)).clip(0.0, 100.0).astype(np.float32)
    )
    work["orig_balance_minus_amount"] = (old_org - amount).astype(np.float32)
    work["is_exact_full_drain"] = ((old_org > 0.0) & (np.abs(old_org - amount) < 1e-2)).astype(
        np.float32
    )
    work["is_orig_balance_zero"] = (old_org <= 0.0).astype(np.float32)
    work["is_dest_balance_zero"] = (old_dest <= 0.0).astype(np.float32)
    work["hour_of_day"] = (step % 24.0).astype(np.float32)
    work["day_of_month"] = (step // 24.0).astype(np.float32)
    work["dest_is_merchant"] = work["nameDest"].astype(str).str.startswith("M").astype(np.float32)
    return work


def compute_paysim_causal_graph_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute strictly causal (past-only) directed ``nameOrig -> nameDest`` money-flow features.

    Rows are processed in stable chronological order by ``step``. For row ``i``, only prior rows
    ``j < i`` within the trailing 24-step (24h) or 168-step (7d) window are aggregated.
    """
    if "amount_to_orig_balance_ratio" not in df.columns:
        work = add_paysim_tabular_features(df)
    else:
        work = df.copy()
    work = work.sort_values("step", kind="mergesort").reset_index(drop=True)
    n = len(work)

    # Queues keyed by integer-encoded entity IDs for speed on multi-million-row PaySim tables
    orig_codes, _ = pd.factorize(work["nameOrig"].astype(str), sort=False)
    dest_codes, dest_uniques = pd.factorize(work["nameDest"].astype(str), sort=False)
    dest_lookup = {name: int(idx) for idx, name in enumerate(dest_uniques)}
    orig_as_dest = np.array(
        [dest_lookup.get(str(name), -1) for name in work["nameOrig"].astype(str)],
        dtype=np.int64,
    )

    step_arr = work["step"].to_numpy(dtype=np.int64)
    amt_arr = work["amount"].to_numpy(dtype=np.float64)
    drain_arr = work["amount_to_orig_balance_ratio"].to_numpy(dtype=np.float64)
    is_tr_arr = work["is_transfer"].to_numpy(dtype=np.float64)

    dest_q24: Dict[int, Deque[Tuple[int, int, float]]] = defaultdict(deque)
    dest_q7d: Dict[int, Deque[Tuple[int, int, float, float, float]]] = defaultdict(deque)
    dest_sum24: Dict[int, float] = defaultdict(float)
    dest_sum7d: Dict[int, float] = defaultdict(float)
    dest_drain_sum7d: Dict[int, float] = defaultdict(float)
    dest_tr_sum7d: Dict[int, float] = defaultdict(float)
    dest_sender_cnt24: Dict[int, Dict[int, int]] = defaultdict(dict)
    dest_sender_cnt7d: Dict[int, Dict[int, int]] = defaultdict(dict)
    dest_first_step: Dict[int, int] = {}

    orig_q24: Dict[int, Deque[int]] = defaultdict(deque)

    out_d_deg24 = np.zeros(n, dtype=np.float32)
    out_d_deg7d = np.zeros(n, dtype=np.float32)
    out_d_uniq24 = np.zeros(n, dtype=np.float32)
    out_d_uniq7d = np.zeros(n, dtype=np.float32)
    out_d_amt24 = np.zeros(n, dtype=np.float32)
    out_d_amt7d = np.zeros(n, dtype=np.float32)
    out_d_age = np.zeros(n, dtype=np.float32)
    out_d_drain7d = np.zeros(n, dtype=np.float32)
    out_d_tr7d = np.zeros(n, dtype=np.float32)
    out_o_deg24 = np.zeros(n, dtype=np.float32)
    out_o_prev_dest = np.zeros(n, dtype=np.float32)
    out_o_prev_in = np.zeros(n, dtype=np.float32)

    for i in range(n):
        st = int(step_arr[i])
        oc = int(orig_codes[i])
        dc = int(dest_codes[i])
        amt = float(amt_arr[i])
        dr = float(drain_arr[i])
        itr = float(is_tr_arr[i])

        q24 = dest_q24[dc]
        sc24 = dest_sender_cnt24[dc]
        while q24 and st - q24[0][0] > 24:
            _, old_o, old_a = q24.popleft()
            dest_sum24[dc] -= old_a
            rem = sc24[old_o] - 1
            if rem <= 0:
                del sc24[old_o]
            else:
                sc24[old_o] = rem

        q7d = dest_q7d[dc]
        sc7d = dest_sender_cnt7d[dc]
        while q7d and st - q7d[0][0] > 168:
            _, old_o, old_a, old_dr, old_tr = q7d.popleft()
            dest_sum7d[dc] -= old_a
            dest_drain_sum7d[dc] -= old_dr
            dest_tr_sum7d[dc] -= old_tr
            rem = sc7d[old_o] - 1
            if rem <= 0:
                del sc7d[old_o]
            else:
                sc7d[old_o] = rem

        oq = orig_q24[oc]
        while oq and st - oq[0] > 24:
            oq.popleft()

        out_d_deg24[i] = float(len(q24))
        out_d_deg7d[i] = float(len(q7d))
        out_d_uniq24[i] = float(len(sc24))
        out_d_uniq7d[i] = float(len(sc7d))
        out_d_amt24[i] = float(np.log1p(max(0.0, dest_sum24[dc])))
        out_d_amt7d[i] = float(np.log1p(max(0.0, dest_sum7d[dc])))
        first_st = dest_first_step.get(dc)
        out_d_age[i] = 0.0 if first_st is None else float(max(0, st - first_st))
        if q7d:
            inv = 1.0 / len(q7d)
            out_d_drain7d[i] = float(dest_drain_sum7d[dc] * inv)
            out_d_tr7d[i] = float(dest_tr_sum7d[dc] * inv)
        out_o_deg24[i] = float(len(oq))

        oad = int(orig_as_dest[i])
        if oad >= 0:
            rq7d = dest_q7d.get(oad)
            if rq7d:
                rsc7d = dest_sender_cnt7d[oad]
                while rq7d and st - rq7d[0][0] > 168:
                    _, old_o, old_a, old_dr, old_tr = rq7d.popleft()
                    dest_sum7d[oad] -= old_a
                    dest_drain_sum7d[oad] -= old_dr
                    dest_tr_sum7d[oad] -= old_tr
                    rem = rsc7d[old_o] - 1
                    if rem <= 0:
                        del rsc7d[old_o]
                    else:
                        rsc7d[old_o] = rem
                if rq7d:
                    out_o_prev_dest[i] = 1.0
                    out_o_prev_in[i] = float(np.log1p(max(0.0, dest_sum7d[oad])))

        q24.append((st, oc, amt))
        dest_sum24[dc] += amt
        sc24[oc] = sc24.get(oc, 0) + 1

        q7d.append((st, oc, amt, dr, itr))
        dest_sum7d[dc] += amt
        dest_drain_sum7d[dc] += dr
        dest_tr_sum7d[dc] += itr
        sc7d[oc] = sc7d.get(oc, 0) + 1

        if dc not in dest_first_step:
            dest_first_step[dc] = st
        oq.append(st)

    work["dest_in_degree_24h"] = out_d_deg24
    work["dest_in_degree_7d"] = out_d_deg7d
    work["dest_unique_senders_24h"] = out_d_uniq24
    work["dest_unique_senders_7d"] = out_d_uniq7d
    work["dest_in_amount_24h"] = out_d_amt24
    work["dest_in_amount_7d"] = out_d_amt7d
    work["dest_first_seen_age_steps"] = out_d_age
    work["dest_avg_drain_ratio_7d"] = out_d_drain7d
    work["dest_transfer_ratio_7d"] = out_d_tr7d
    work["orig_out_degree_24h"] = out_o_deg24
    work["orig_was_prev_dest"] = out_o_prev_dest
    work["orig_prev_in_amount_7d"] = out_o_prev_in
    return work


def load_paysim_dataset(
    csv_path: str | Path,
    transfer_and_cashout_only: bool = True,
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    """
    Load the Kaggle PaySim CSV, filter to fraud-bearing types if requested, and compute strictly
    pre-transaction tabular + causal directed money-flow graph features.
    """
    usecols = [
        "step",
        "type",
        "amount",
        "nameOrig",
        "oldbalanceOrg",
        "nameDest",
        "oldbalanceDest",
        "isFraud",
    ]
    df = pd.read_csv(csv_path, usecols=usecols)
    if transfer_and_cashout_only:
        df = df[df["type"].isin(["TRANSFER", "CASH_OUT"])].reset_index(drop=True)
    if max_rows is not None and len(df) > max_rows:
        df = df.iloc[:max_rows].reset_index(drop=True)
    df = add_paysim_tabular_features(df)
    return compute_paysim_causal_graph_features(df)


def temporal_split_paysim(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split a PaySim DataFrame strictly by ``step`` quantiles (no shuffling, zero temporal overlap).

    Returns ``(train_df, val_df, test_df)`` with ``max(train.step) < min(val.step)`` and
    ``max(val.step) < min(test.step)`` whenever distinct steps exist.
    """
    ordered = df.sort_values("step", kind="mergesort").reset_index(drop=True)
    s_train = ordered["step"].quantile(train_frac)
    s_val = ordered["step"].quantile(train_frac + val_frac)
    train_df = ordered[ordered["step"] <= s_train].reset_index(drop=True)
    val_df = ordered[(ordered["step"] > s_train) & (ordered["step"] <= s_val)].reset_index(
        drop=True
    )
    test_df = ordered[ordered["step"] > s_val].reset_index(drop=True)
    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
        n = len(ordered)
        i1 = max(1, int(n * train_frac))
        i2 = max(i1 + 1, int(n * (train_frac + val_frac)))
        train_df = ordered.iloc[:i1].reset_index(drop=True)
        val_df = ordered.iloc[i1:i2].reset_index(drop=True)
        test_df = ordered.iloc[i2:].reset_index(drop=True)
    return train_df, val_df, test_df
