from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import pandas as pd
import numpy as np
import yfinance as yf
from tabulate import tabulate


def fetch_aapl_history(start, end) -> pd.DataFrame:
    # Ask for column-grouped output to avoid MultiIndex where possible
    df = yf.download(
        "AAPL", start=start, end=end, auto_adjust=True, progress=False, group_by="column"
    )
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)

    # Flatten potential MultiIndex columns defensively
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [
            "_".join([str(p) for p in col if p is not None and str(p) != ""]).strip("_") for col in df.columns
        ]
    else:
        df.columns = [str(c) for c in df.columns]

    return df


def _find_close_column(df: pd.DataFrame) -> str:
    normalized = {
        col: str(col).lower().replace(" ", "").replace("_", "") for col in df.columns
    }
    # Preferred order
    candidates = [
        "close",
        "adjclose",
        "adjustedclose",
    ]
    for wanted in candidates:
        for col, norm in normalized.items():
            if norm == wanted:
                return col
    # Fallback: any column containing 'close'
    for col, norm in normalized.items():
        if "close" in norm:
            return col
    raise ValueError("Could not locate a Close/Adj Close column in downloaded data")


def compute_kpis(df: pd.DataFrame) -> Dict[str, float]:
    close_col = _find_close_column(df)
    close = df[close_col].dropna()
    returns = close.pct_change().dropna()

    annualized_return = (1 + returns.mean()) ** 252 - 1 if not returns.empty else np.nan
    annualized_vol = returns.std() * np.sqrt(252) if not returns.empty else np.nan
    sharpe = (annualized_return / annualized_vol) if annualized_vol not in (0, np.nan) else np.nan

    max_drawdown = _max_drawdown(close)

    kpis = {
        "period_start": str(df.index.min().date()),
        "period_end": str(df.index.max().date()),
        "annualized_return": float(annualized_return) if pd.notna(annualized_return) else None,
        "annualized_vol": float(annualized_vol) if pd.notna(annualized_vol) else None,
        "sharpe_ratio": float(sharpe) if pd.notna(sharpe) else None,
        "max_drawdown": float(max_drawdown) if pd.notna(max_drawdown) else None,
        "latest_close": float(close.iloc[-1]) if not close.empty else None,
    }
    return kpis


def _max_drawdown(series: pd.Series) -> float:
    running_max = series.cummax()
    drawdown = (series - running_max) / running_max
    return float(drawdown.min())


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    return tabulate(df, headers="keys", tablefmt="github", showindex=True)


