from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

CACHE_TTL_SECONDS = 300


@dataclass
class TechnicalSnapshot:
    symbol: str
    close: float | None
    volume: float | None
    avg_volume_30d: float | None
    volume_ratio: float | None
    rsi14: float | None
    ma50: float | None
    atr14: float | None


_cache: dict[str, tuple[float, TechnicalSnapshot]] = {}


def _safe(value) -> float | None:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(f):
        return None
    return f


def _compute_rsi(series: pd.Series, length: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / length, adjust=False, min_periods=length).mean()
    avg_loss = loss.ewm(alpha=1 / length, adjust=False, min_periods=length).mean()
    rs = avg_gain / avg_loss.replace(0, pd.NA)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def _compute_atr(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr_components = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    )
    true_range = tr_components.max(axis=1)
    atr = true_range.ewm(alpha=1 / length, adjust=False, min_periods=length).mean()
    return atr


async def fetch_technical_snapshot(symbol: str) -> TechnicalSnapshot:
    key = symbol.upper()
    now = time.monotonic()
    cached = _cache.get(key)
    if cached and (now - cached[0]) < CACHE_TTL_SECONDS:
        return cached[1]

    snap = TechnicalSnapshot(
        symbol=key,
        close=None,
        volume=None,
        avg_volume_30d=None,
        volume_ratio=None,
        rsi14=None,
        ma50=None,
        atr14=None,
    )

    ticker = f"{key}.IS"
    try:
        # auto_adjust=False to keep standard OHLC required by ATR.
        df = yf.download(ticker, period="6mo", interval="1d", auto_adjust=False, progress=False)
        if df is None or df.empty:
            _cache[key] = (now, snap)
            return snap

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] for c in df.columns]

        close = pd.to_numeric(df.get("Close"), errors="coerce")
        high = pd.to_numeric(df.get("High"), errors="coerce")
        low = pd.to_numeric(df.get("Low"), errors="coerce")
        volume = pd.to_numeric(df.get("Volume"), errors="coerce")

        last_close = _safe(close.dropna().iloc[-1] if close.dropna().shape[0] else None)
        last_volume = _safe(volume.dropna().iloc[-1] if volume.dropna().shape[0] else None)

        avg_volume_30d = None
        valid_volume = volume.dropna()
        if valid_volume.shape[0] > 0:
            avg_volume_30d = _safe(valid_volume.tail(30).mean())

        volume_ratio = None
        if last_volume is not None and avg_volume_30d and avg_volume_30d > 0:
            volume_ratio = last_volume / avg_volume_30d

        rsi_series = _compute_rsi(close, length=14)
        ma50_series = close.rolling(window=50, min_periods=50).mean()
        atr_series = _compute_atr(high=high, low=low, close=close, length=14)

        snap = TechnicalSnapshot(
            symbol=key,
            close=last_close,
            volume=last_volume,
            avg_volume_30d=avg_volume_30d,
            volume_ratio=volume_ratio,
            rsi14=_safe(rsi_series.dropna().iloc[-1] if rsi_series is not None and rsi_series.dropna().shape[0] else None),
            ma50=_safe(ma50_series.dropna().iloc[-1] if ma50_series is not None and ma50_series.dropna().shape[0] else None),
            atr14=_safe(atr_series.dropna().iloc[-1] if atr_series is not None and atr_series.dropna().shape[0] else None),
        )
    except Exception:
        logger.warning("Failed to fetch technical snapshot for %s", key, exc_info=True)

    _cache[key] = (now, snap)
    return snap
