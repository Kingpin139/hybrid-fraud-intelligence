"""
IBM Transactions for Anti-Money Laundering (AML) dataset loader & strictly causal
directed multi-hop money-flow graph featurizer.

Dataset: IBM AML (ealtman2019/ibm-transactions-for-anti-money-laundering-aml on Kaggle,
HI-Small_Trans.csv), 5,078,345 multi-bank, multi-currency financial transactions with
5,177 laundering events (0.1019%).

Leakage-prevention guarantees:
* Strict chronological ordering by parsed Timestamp (stable sort).
* Strict temporal split (70% train / 15% val / 15% test) with zero timestamp overlap.
* Train-only categorical encoders for Payment Format, Payment Currency, and Receiving Currency.
* Strictly causal past-only multi-hop graph features: every directed From Account -> To Account
  statistic (fan-in, fan-out, round-tripping, pass-through relay timing, 2-hop upstream fan-in,
  downstream dispersion, and cross-currency hops) for row i uses strictly earlier rows j < i
  and never reads Is Laundering labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

IBM_AML_RAW_REQUIRED_COLUMNS: Tuple[str, ...] = (
    "Timestamp",
    "From Bank",
    "Account",
    "To Bank",
    "Account.1",
    "Amount Received",
    "Receiving Currency",
    "Amount Paid",
    "Payment Currency",
    "Payment Format",
    "Is Laundering",
)

IBM_AML_CATEGORICAL_COLUMNS: Tuple[str, ...] = (
    "Payment Format",
    "Payment Currency",
    "Receiving Currency",
)

IBM_AML_TABULAR_FEATURES: Tuple[str, ...] = (
    "log_amount_paid",
    "log_amount_received",
    "amount_diff_ratio",
    "same_bank",
    "self_transfer",
    "cross_currency",
    "hour_of_day",
    "day_of_week",
    "payment_format_code",
    "payment_currency_code",
    "receiving_currency_code",
)

IBM_AML_GRAPH_FEATURES: Tuple[str, ...] = (
    "src_out_count",
    "src_out_amount_sum",
    "src_in_count",
    "src_in_amount_sum",
    "dst_in_count",
    "dst_in_amount_sum",
    "dst_out_count",
    "dst_out_amount_sum",
    "src_unique_dst_count",
    "dst_unique_src_count",
    "pair_prior_count",
    "reverse_pair_prior_count",
    "src_time_since_last_in_log",
    "src_last_in_amount_ratio",
    "src_in_out_ratio",
    "src_2hop_upstream_fanin",
    "dst_2hop_downstream_fanout",
    "src_currency_hop",
)

IBM_AML_FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "log_amount_paid": "Log-scaled outgoing payment amount",
    "log_amount_received": "Log-scaled received payment amount",
    "amount_diff_ratio": "Relative spread between Amount Paid and Amount Received",
    "same_bank": "Intra-bank transfer indicator (From Bank == To Bank)",
    "self_transfer": "Self-transfer indicator (source account == destination account)",
    "cross_currency": "Cross-currency conversion indicator (Payment != Receiving Currency)",
    "hour_of_day": "Transaction hour of day (0-23)",
    "day_of_week": "Transaction day of week (0-6)",
    "payment_format_code": "Encoded payment rail (ACH, Wire, Bitcoin, Cheque, Cash, etc.)",
    "payment_currency_code": "Encoded outgoing payment currency",
    "receiving_currency_code": "Encoded receiving currency",
    "src_out_count": "Causal prior outgoing transaction count from source account",
    "src_out_amount_sum": "Log-scaled causal prior outgoing volume from source account",
    "src_in_count": "Causal prior incoming transaction count to source account",
    "src_in_amount_sum": "Log-scaled causal prior incoming volume to source account",
    "dst_in_count": "Causal prior incoming transaction count to destination account",
    "dst_in_amount_sum": "Log-scaled causal prior incoming volume to destination account",
    "dst_out_count": "Causal prior outgoing transaction count from destination account",
    "dst_out_amount_sum": "Log-scaled causal prior outgoing volume from destination account",
    "src_unique_dst_count": "Prior unique counterparties paid by source (fan-out / smurfing)",
    "dst_unique_src_count": "Prior unique senders to destination (fan-in / mule aggregation)",
    "pair_prior_count": "Prior transfers along the exact same source -> destination edge",
    "reverse_pair_prior_count": "Prior reverse transfers (destination -> source; 2-hop cycle)",
    "src_time_since_last_in_log": "Log seconds since source last received funds (relay speed)",
    "src_last_in_amount_ratio": "Outgoing amount divided by source's most recent incoming amount",
    "src_in_out_ratio": "Source cumulative outgoing-to-incoming volume ratio (pass-through)",
    "src_2hop_upstream_fanin": "Log max fan-in of accounts that previously funded source (2-hop)",
    "dst_2hop_downstream_fanout": "Log prior fan-out degree of destination account (dispersion)",
    "src_currency_hop": "Source previously received in a different currency (currency layering)",
    "rbgnn_risk_score": "Stage 1 RB-GNN+ directed temporal money-flow graph risk score",
}


@dataclass
class IBMAMLPreprocessor:
    """Train-only categorical encoder for IBM AML payment rails and currencies."""

    cat_maps: Dict[str, Dict[str, int]]

    @classmethod
    def fit(cls, train_df: pd.DataFrame) -> IBMAMLPreprocessor:
        cat_maps: Dict[str, Dict[str, int]] = {}
        for col in IBM_AML_CATEGORICAL_COLUMNS:
            vals = sorted(train_df[col].astype(str).unique().tolist())
            cat_maps[col] = {v: i + 1 for i, v in enumerate(vals)}
        return cls(cat_maps=cat_maps)

    def to_dict(self) -> Dict[str, object]:
        return {"cat_maps": self.cat_maps}

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> IBMAMLPreprocessor:
        return cls(
            cat_maps={
                str(k): {str(ck): int(cv) for ck, cv in dict(v).items()}
                for k, v in dict(data["cat_maps"]).items()
            }
        )


def _parse_timestamps_to_sec(ts_series: pd.Series) -> np.ndarray:
    dt = pd.to_datetime(ts_series, format="%Y/%m/%d %H:%M", errors="coerce")
    if dt.isna().any():
        dt = pd.to_datetime(ts_series, errors="coerce")
    if dt.isna().any():
        raise ValueError("Unable to parse one or more IBM AML Timestamp values.")
    # Convert datetime64 to epoch seconds cleanly across pandas versions.
    ns = dt.astype("int64").to_numpy()
    # pandas 2.x may store datetime64[us] or datetime64[ns]; normalize to seconds.
    unit = np.datetime_data(dt.dtype)[0]
    scale = {"ns": 1_000_000_000, "us": 1_000_000, "ms": 1_000, "s": 1}.get(unit, 1_000_000_000)
    return (ns // scale).astype(np.int64)


def load_ibm_aml_dataset(
    csv_path: str | Path,
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    """
    Load IBM AML HI-Small_Trans.csv, parse Timestamp, and stably sort chronologically.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"IBM AML CSV not found: {path}")

    df = pd.read_csv(path, nrows=max_rows)
    missing = [c for c in IBM_AML_RAW_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"IBM AML CSV is missing required columns: {missing}")

    df["Is Laundering"] = df["Is Laundering"].astype(np.int64)
    df["_ts_sec"] = _parse_timestamps_to_sec(df["Timestamp"])
    df = df.sort_values("_ts_sec", kind="mergesort").reset_index(drop=True)
    return df


def temporal_split_ibm_aml(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Strict chronological 70/15/15 split by Timestamp with zero temporal overlap.
    Rows sharing the exact boundary timestamp stay on the earlier side.
    """
    if "_ts_sec" not in df.columns:
        df = df.copy()
        df["_ts_sec"] = _parse_timestamps_to_sec(df["Timestamp"])
        df = df.sort_values("_ts_sec", kind="mergesort").reset_index(drop=True)

    ts = df["_ts_sec"].to_numpy()
    t_train = int(np.quantile(ts, train_frac))
    t_val = int(np.quantile(ts, train_frac + val_frac))

    train_df = df[ts <= t_train].reset_index(drop=True)
    val_df = df[(ts > t_train) & (ts <= t_val)].reset_index(drop=True)
    test_df = df[ts > t_val].reset_index(drop=True)
    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
        raise ValueError(
            f"Empty IBM AML temporal split "
            f"(train={len(train_df)}, val={len(val_df)}, test={len(test_df)})."
        )
    return train_df, val_df, test_df


def add_ibm_aml_tabular_features(
    df: pd.DataFrame,
    preprocessor: IBMAMLPreprocessor,
) -> pd.DataFrame:
    """Compute pre-transaction tabular features for IBM AML."""
    out = df.copy()
    if "_ts_sec" not in out.columns:
        out["_ts_sec"] = _parse_timestamps_to_sec(out["Timestamp"])

    amt_paid = np.maximum(
        pd.to_numeric(out["Amount Paid"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64),
        0.0,
    )
    amt_recv = np.maximum(
        pd.to_numeric(out["Amount Received"], errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=np.float64),
        0.0,
    )
    out["log_amount_paid"] = np.log1p(amt_paid).astype(np.float32)
    out["log_amount_received"] = np.log1p(amt_recv).astype(np.float32)
    out["amount_diff_ratio"] = ((amt_paid - amt_recv) / (amt_paid + 1.0)).astype(np.float32)

    from_bank = out["From Bank"].astype(str)
    to_bank = out["To Bank"].astype(str)
    src_acct = from_bank + ":" + out["Account"].astype(str)
    dst_acct = to_bank + ":" + out["Account.1"].astype(str)
    out["_src_acct"] = src_acct
    out["_dst_acct"] = dst_acct

    out["same_bank"] = (from_bank == to_bank).astype(np.float32)
    out["self_transfer"] = (src_acct == dst_acct).astype(np.float32)
    out["cross_currency"] = (
        out["Payment Currency"].astype(str) != out["Receiving Currency"].astype(str)
    ).astype(np.float32)

    ts_sec = out["_ts_sec"].to_numpy(dtype=np.int64)
    out["hour_of_day"] = ((ts_sec // 3600) % 24).astype(np.float32)
    out["day_of_week"] = (((ts_sec // 86400) + 3) % 7).astype(np.float32)

    col_to_feat = {
        "Payment Format": "payment_format_code",
        "Payment Currency": "payment_currency_code",
        "Receiving Currency": "receiving_currency_code",
    }
    for raw_col, feat_col in col_to_feat.items():
        cmap = preprocessor.cat_maps.get(raw_col, {})
        out[feat_col] = out[raw_col].astype(str).map(cmap).fillna(0).astype(np.float32)

    # Relative hours from first timestamp for RB-GNN+ edge_time.
    t0 = int(ts_sec[0]) if len(ts_sec) > 0 else 0
    out["_event_time_hr"] = ((ts_sec - t0) / 3600.0).astype(np.float32)
    return out


def compute_ibm_aml_causal_graph_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute strictly causal past-only multi-hop money-flow graph features on a
    chronologically ordered IBM AML DataFrame. Row i uses only earlier rows 0..i-1
    and never reads Is Laundering.
    """
    out = df.copy()
    n = len(out)
    if "_src_acct" not in out.columns or "_dst_acct" not in out.columns:
        raise ValueError(
            "Call add_ibm_aml_tabular_features before compute_ibm_aml_causal_graph_features."
        )

    # Map all unique accounts to dense integer IDs for O(1) array lookups.
    all_accts = pd.concat([out["_src_acct"], out["_dst_acct"]], ignore_index=True)
    codes, uniques = pd.factorize(all_accts, sort=False)
    src_ids = codes[:n].astype(np.int64)
    dst_ids = codes[n:].astype(np.int64)
    num_accts = max(1, len(uniques))

    amt_paid = np.maximum(
        pd.to_numeric(out["Amount Paid"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64),
        0.0,
    )
    amt_recv = np.maximum(
        pd.to_numeric(out["Amount Received"], errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=np.float64),
        0.0,
    )
    ts_sec = out["_ts_sec"].to_numpy(dtype=np.int64)
    pay_curr = out["payment_currency_code"].to_numpy(dtype=np.int32)
    recv_curr = out["receiving_currency_code"].to_numpy(dtype=np.int32)

    # Per-account causal state arrays.
    out_cnt = np.zeros(num_accts, dtype=np.int32)
    out_amt = np.zeros(num_accts, dtype=np.float64)
    in_cnt = np.zeros(num_accts, dtype=np.int32)
    in_amt = np.zeros(num_accts, dtype=np.float64)
    uniq_dst = np.zeros(num_accts, dtype=np.int32)
    uniq_src = np.zeros(num_accts, dtype=np.int32)
    last_in_ts = np.full(num_accts, -1, dtype=np.int64)
    last_in_amt = np.zeros(num_accts, dtype=np.float64)
    last_in_curr = np.zeros(num_accts, dtype=np.int32)
    max_up_fanin = np.zeros(num_accts, dtype=np.int32)

    pair_counts: Dict[int, int] = {}
    shift = 28

    f_src_out_cnt = np.zeros(n, dtype=np.float32)
    f_src_out_amt = np.zeros(n, dtype=np.float32)
    f_src_in_cnt = np.zeros(n, dtype=np.float32)
    f_src_in_amt = np.zeros(n, dtype=np.float32)
    f_dst_in_cnt = np.zeros(n, dtype=np.float32)
    f_dst_in_amt = np.zeros(n, dtype=np.float32)
    f_dst_out_cnt = np.zeros(n, dtype=np.float32)
    f_dst_out_amt = np.zeros(n, dtype=np.float32)
    f_src_uniq_dst = np.zeros(n, dtype=np.float32)
    f_dst_uniq_src = np.zeros(n, dtype=np.float32)
    f_pair_cnt = np.zeros(n, dtype=np.float32)
    f_rev_pair_cnt = np.zeros(n, dtype=np.float32)
    f_src_dt_in = np.zeros(n, dtype=np.float32)
    f_src_last_in_ratio = np.zeros(n, dtype=np.float32)
    f_src_in_out_ratio = np.zeros(n, dtype=np.float32)
    f_src_2hop_in = np.zeros(n, dtype=np.float32)
    f_dst_2hop_out = np.zeros(n, dtype=np.float32)
    f_curr_hop = np.zeros(n, dtype=np.float32)

    pair_get = pair_counts.get
    log1p = np.log1p

    for i in range(n):
        u = int(src_ids[i])
        v = int(dst_ids[i])
        ap = float(amt_paid[i])
        ar = float(amt_recv[i])
        t = int(ts_sec[i])
        pc = int(pay_curr[i])
        rc = int(recv_curr[i])

        # --- Read strictly causal past state ---
        u_oc = out_cnt[u]
        u_oa = out_amt[u]
        u_ic = in_cnt[u]
        u_ia = in_amt[u]
        v_ic = in_cnt[v]
        v_ia = in_amt[v]
        v_oc = out_cnt[v]
        v_oa = out_amt[v]

        f_src_out_cnt[i] = float(u_oc)
        f_src_out_amt[i] = float(log1p(u_oa))
        f_src_in_cnt[i] = float(u_ic)
        f_src_in_amt[i] = float(log1p(u_ia))
        f_dst_in_cnt[i] = float(v_ic)
        f_dst_in_amt[i] = float(log1p(v_ia))
        f_dst_out_cnt[i] = float(v_oc)
        f_dst_out_amt[i] = float(log1p(v_oa))

        u_ud = uniq_dst[u]
        v_us = uniq_src[v]
        f_src_uniq_dst[i] = float(u_ud)
        f_dst_uniq_src[i] = float(v_us)

        pk = (u << shift) | v
        rpk = (v << shift) | u
        pcnt = pair_get(pk, 0)
        rpcnt = pair_get(rpk, 0)
        f_pair_cnt[i] = float(pcnt)
        f_rev_pair_cnt[i] = float(rpcnt)

        lt = last_in_ts[u]
        if lt >= 0:
            dt = t - lt
            if dt < 0:
                dt = 0
            f_src_dt_in[i] = float(log1p(dt))
            f_src_last_in_ratio[i] = float(min(ap / (last_in_amt[u] + 1.0), 100.0))
            lc = last_in_curr[u]
            f_curr_hop[i] = 1.0 if (lc != 0 and pc != 0 and lc != pc) else 0.0
        else:
            f_src_dt_in[i] = 18.0  # Sentinel for no prior incoming funds
            f_src_last_in_ratio[i] = 0.0
            f_curr_hop[i] = 0.0

        f_src_in_out_ratio[i] = float(min((u_oa + ap) / (u_ia + 1.0), 100.0))
        f_src_2hop_in[i] = float(log1p(max_up_fanin[u]))
        f_dst_2hop_out[i] = float(log1p(uniq_dst[v]))

        # --- Update causal state after reading ---
        out_cnt[u] = u_oc + 1
        out_amt[u] = u_oa + ap
        in_cnt[v] = v_ic + 1
        in_amt[v] = v_ia + ar
        last_in_ts[v] = t
        last_in_amt[v] = ar
        last_in_curr[v] = rc

        if pcnt == 0:
            uniq_dst[u] = u_ud + 1
            uniq_src[v] = v_us + 1
        pair_counts[pk] = pcnt + 1

        # Propagate 2-hop upstream fan-in from u to v.
        u_fanin = uniq_src[u]
        if u_fanin > max_up_fanin[v]:
            max_up_fanin[v] = u_fanin

    out["src_out_count"] = f_src_out_cnt
    out["src_out_amount_sum"] = f_src_out_amt
    out["src_in_count"] = f_src_in_cnt
    out["src_in_amount_sum"] = f_src_in_amt
    out["dst_in_count"] = f_dst_in_cnt
    out["dst_in_amount_sum"] = f_dst_in_amt
    out["dst_out_count"] = f_dst_out_cnt
    out["dst_out_amount_sum"] = f_dst_out_amt
    out["src_unique_dst_count"] = f_src_uniq_dst
    out["dst_unique_src_count"] = f_dst_uniq_src
    out["pair_prior_count"] = f_pair_cnt
    out["reverse_pair_prior_count"] = f_rev_pair_cnt
    out["src_time_since_last_in_log"] = f_src_dt_in
    out["src_last_in_amount_ratio"] = f_src_last_in_ratio
    out["src_in_out_ratio"] = f_src_in_out_ratio
    out["src_2hop_upstream_fanin"] = f_src_2hop_in
    out["dst_2hop_downstream_fanout"] = f_dst_2hop_out
    out["src_currency_hop"] = f_curr_hop
    return out
