"""
trend_features.py

Time-series feature engineering for search trend / volume signals:
  - rolling z-score anomaly score vs trailing baseline
  - exponentially weighted moving average (EWMA) deviation
  - simple rate-of-change (7-day slope)

These are the classic "statistical anomaly detection" building blocks used in
syndromic surveillance systems before you ever reach for a neural net.
"""

import numpy as np
import pandas as pd


def rolling_zscore(series: pd.Series, window: int = 14, min_periods: int = 7) -> pd.Series:
    roll_mean = series.rolling(window, min_periods=min_periods).mean()
    roll_std = series.rolling(window, min_periods=min_periods).std().replace(0, np.nan)
    z = (series - roll_mean) / roll_std
    return z.fillna(0)


def ewma_deviation(series: pd.Series, span: int = 14) -> pd.Series:
    ewma = series.ewm(span=span, adjust=False).mean()
    return (series - ewma).fillna(0)


def rate_of_change(series: pd.Series, window: int = 7) -> pd.Series:
    return series.diff(window).fillna(0) / window


def add_trend_features(df: pd.DataFrame, value_col: str, group_col: str = "location") -> pd.DataFrame:
    """Adds z-score, ewma deviation, and rate-of-change columns, computed
    independently per location (group_col) so one location's baseline doesn't
    leak into another's."""
    df = df.sort_values([group_col, "date"]).copy()
    out_parts = []
    for location, g in df.groupby(group_col, sort=False):
        g = g.copy()
        g[f"{value_col}_zscore"] = rolling_zscore(g[value_col])
        g[f"{value_col}_ewma_dev"] = ewma_deviation(g[value_col])
        g[f"{value_col}_roc7"] = rate_of_change(g[value_col])
        out_parts.append(g)
    return pd.concat(out_parts).sort_values([group_col, "date"]).reset_index(drop=True)
