from __future__ import annotations

import logging
import math
import time
import asyncio
from dataclasses import dataclass
from datetime import date, datetime, timezone

import httpx

logger = logging.getLogger(__name__)

YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}.IS"
YAHOO_CHART_URL_FALLBACK = "https://query2.finance.yahoo.com/v8/finance/chart/{symbol}.IS"
CACHE_TTL_SECONDS = 300


@dataclass
class SymbolMarketMetrics:
    symbol: str
    latest_close: float | None
    latest_volume: float | None
    avg_volume_30d: float | None
    volume_ratio: float | None
    atr14_pct: float | None
    close_by_date: dict[date, float]


_cache: dict[str, tuple[float, SymbolMarketMetrics]] = {}


def _safe_float(value: float | int | None) -> float | None:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(f):
        return None
    return f


def _latest_non_null(values: list[float | None]) -> float | None:
    for v in reversed(values):
        if v is not None:
            return v
    return None


def _mean_last(values: list[float], count: int) -> float | None:
    if not values:
        return None
    slice_values = values[-count:]
    if not slice_values:
        return None
    return sum(slice_values) / len(slice_values)


def _compute_atr_pct(high: list[float | None], low: list[float | None], close: list[float | None]) -> float | None:
    tr_values: list[float] = []
    prev_close: float | None = None

    for h, l, c in zip(high, low, close):
        if h is None or l is None:
            prev_close = c if c is not None else prev_close
            continue
        if prev_close is None:
            tr = h - l
        else:
            tr = max(h - l, abs(h - prev_close), abs(l - prev_close))
        tr_values.append(tr)
        if c is not None:
            prev_close = c

    if len(tr_values) < 5:
        return None

    atr = _mean_last(tr_values, 14)
    last_close = _latest_non_null(close)
    if atr is None or last_close is None or last_close <= 0:
        return None
    return (atr / last_close) * 100.0


async def fetch_symbol_market_metrics(symbol: str) -> SymbolMarketMetrics:
    now = time.monotonic()
    cached = _cache.get(symbol)
    if cached and (now - cached[0]) < CACHE_TTL_SECONDS:
        return cached[1]

    urls = [
        YAHOO_CHART_URL.format(symbol=symbol.upper()),
        YAHOO_CHART_URL_FALLBACK.format(symbol=symbol.upper()),
    ]
    params = {
        "range": "6mo",
        "interval": "1d",
        "includePrePost": "false",
        "events": "div,splits",
    }

    empty = SymbolMarketMetrics(
        symbol=symbol.upper(),
        latest_close=None,
        latest_volume=None,
        avg_volume_30d=None,
        volume_ratio=None,
        atr14_pct=None,
        close_by_date={},
    )

    payload = None
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; BistBorsaBot/1.0)",
        "Accept": "application/json,text/plain,*/*",
    }
    for url in urls:
        for attempt in range(2):
            try:
                async with httpx.AsyncClient(timeout=20.0, follow_redirects=True, headers=headers) as client:
                    response = await client.get(url, params=params)
                    if response.status_code == 429 and attempt == 0:
                        await asyncio.sleep(0.7)
                        continue
                    response.raise_for_status()
                payload = response.json()
                break
            except Exception:
                if attempt == 1:
                    logger.debug("Market data fetch failed for %s from %s", symbol, url, exc_info=True)
                continue
        if payload is not None:
            break

    if payload is None:
        logger.warning("Failed to fetch market data for %s", symbol)
        _cache[symbol] = (now, empty)
        return empty

    result = payload.get("chart", {}).get("result")
    if not result:
        _cache[symbol] = (now, empty)
        return empty

    data = result[0]
    timestamps: list[int] = data.get("timestamp") or []
    quote = (data.get("indicators") or {}).get("quote") or [{}]
    q0 = quote[0] if quote else {}

    closes = [_safe_float(v) for v in (q0.get("close") or [])]
    highs = [_safe_float(v) for v in (q0.get("high") or [])]
    lows = [_safe_float(v) for v in (q0.get("low") or [])]
    volumes = [_safe_float(v) for v in (q0.get("volume") or [])]

    close_by_date: dict[date, float] = {}
    for ts, c in zip(timestamps, closes):
        if c is None:
            continue
        dt = datetime.fromtimestamp(ts, tz=timezone.utc).date()
        close_by_date[dt] = c

    latest_close = _latest_non_null(closes)
    latest_volume = _latest_non_null(volumes)
    valid_volumes = [v for v in volumes if v is not None and v > 0]
    avg_volume_30d = _mean_last(valid_volumes, 30)
    volume_ratio = None
    if latest_volume is not None and avg_volume_30d and avg_volume_30d > 0:
        volume_ratio = latest_volume / avg_volume_30d

    atr14_pct = _compute_atr_pct(highs, lows, closes)

    metrics = SymbolMarketMetrics(
        symbol=symbol.upper(),
        latest_close=latest_close,
        latest_volume=latest_volume,
        avg_volume_30d=avg_volume_30d,
        volume_ratio=volume_ratio,
        atr14_pct=atr14_pct,
        close_by_date=close_by_date,
    )
    _cache[symbol] = (now, metrics)
    return metrics
