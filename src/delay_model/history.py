"""Time-aware supplier history features.

For every shipment: the late rate of earlier shipments with the same key (e.g. vendor),
counting only shipments that were already delivered `horizon_days` before this one's
scheduled date. That is the information a planner has when the order is reviewed,
so the feature never looks into the future.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HISTORY_SPECS: list[tuple[tuple[str, ...], int]] = [
    (("vendor",), 365),
    (("vendor", "shipment_mode"), 365),
    (("country",), 365),
    ((), 90),  # all shipments: recent overall delivery situation
]


def rolling_late_rate(
    df: pd.DataFrame, key: tuple[str, ...], window_days: int, horizon_days: int = 30
) -> tuple[np.ndarray, np.ndarray]:
    sched = df["scheduled_delivery_date"]
    cutoff = (sched - pd.Timedelta(days=horizon_days)).to_numpy()
    start = (sched - pd.Timedelta(days=horizon_days + window_days)).to_numpy()
    delivered = df["delivered_to_client_date"].to_numpy()
    # open orders (no delivery yet) sort last and are never counted
    late = df["is_late"].fillna(0).to_numpy(dtype=float)

    rate = np.full(len(df), np.nan)
    count = np.zeros(len(df))
    groups = df.groupby(list(key), observed=True, dropna=False).indices if key else {"all": np.arange(len(df))}
    for pos in groups.values():
        order = np.argsort(delivered[pos])
        dv, y = delivered[pos][order], late[pos][order]
        csum = np.concatenate([[0], np.cumsum(y)])
        hi = np.searchsorted(dv, cutoff[pos], side="left")
        lo = np.searchsorted(dv, start[pos], side="left")
        n = hi - lo
        rate[pos] = np.where(n > 0, (csum[hi] - csum[lo]) / np.maximum(n, 1), np.nan)
        count[pos] = n
    return rate, count


def history_feature_names() -> list[str]:
    names = []
    for key, window in HISTORY_SPECS:
        base = f"hist_{'_'.join(key) or 'all'}_{window}d"
        names += [f"{base}_late_rate", f"{base}_n"]
    return names


def add_history_features(df: pd.DataFrame, X: pd.DataFrame, horizon_days: int = 30) -> pd.DataFrame:
    """Needs the delivered history in `df` (training data or full log), positional alignment with X."""
    X = X.copy()
    names = iter(history_feature_names())
    for key, window in HISTORY_SPECS:
        rate, count = rolling_late_rate(df.reset_index(drop=True), key, window, horizon_days)
        X[next(names)] = rate
        X[next(names)] = count
    return X
