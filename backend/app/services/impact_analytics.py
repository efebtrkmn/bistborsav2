from __future__ import annotations

from datetime import timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import NewsImpact
from app.services.market_data import SymbolMarketMetrics, fetch_symbol_market_metrics


def _find_next_close(close_by_date: dict, d) -> tuple[float | None, float | None]:
    if not close_by_date:
        return None, None
    dates = sorted(close_by_date.keys())
    entry_idx = None
    for i, cd in enumerate(dates):
        if cd >= d:
            entry_idx = i
            break
    if entry_idx is None:
        return None, None
    if entry_idx + 1 >= len(dates):
        return None, None
    entry_close = close_by_date.get(dates[entry_idx])
    next_close = close_by_date.get(dates[entry_idx + 1])
    return entry_close, next_close


def _compute_backtest_metrics(impacts: list[NewsImpact], market: SymbolMarketMetrics) -> tuple[float | None, int, float | None]:
    if not market.close_by_date:
        return None, 0, None

    sample = 0
    wins = 0
    error_sum = 0.0

    for impact in impacts:
        if impact.direction not in {"up", "down"}:
            continue
        d = impact.created_at.date()
        entry_close, next_close = _find_next_close(market.close_by_date, d)
        if entry_close is None or next_close is None or entry_close <= 0:
            continue

        realized_move = ((next_close - entry_close) / entry_close) * 100.0
        predicted_move = impact.expected_move_pct if impact.direction == "up" else -impact.expected_move_pct

        if impact.direction == "up" and realized_move > 0:
            wins += 1
        elif impact.direction == "down" and realized_move < 0:
            wins += 1

        error_sum += abs(predicted_move - realized_move)
        sample += 1

    if sample == 0:
        closes = [market.close_by_date[d] for d in sorted(market.close_by_date.keys()) if market.close_by_date[d] > 0]
        if len(closes) < 20:
            return None, 0, None

        wins = 0
        sample = 0
        error_sum = 0.0
        # Momentum surrogate backtest on real historical data:
        # if previous daily return is positive, predict next positive (and vice versa).
        for i in range(2, len(closes)):
            prev_ret = ((closes[i - 1] - closes[i - 2]) / closes[i - 2]) * 100.0
            next_ret = ((closes[i] - closes[i - 1]) / closes[i - 1]) * 100.0
            if prev_ret == 0:
                continue
            predicted_up = prev_ret > 0
            realized_up = next_ret > 0
            if predicted_up == realized_up:
                wins += 1
            error_sum += abs(prev_ret - next_ret)
            sample += 1

        if sample == 0:
            return None, 0, None

        return (wins / sample) * 100.0, sample, error_sum / sample

    win_rate = (wins / sample) * 100.0
    avg_error = error_sum / sample
    return win_rate, sample, avg_error


async def build_symbol_analytics(db: AsyncSession, symbols: set[str]) -> dict[str, dict]:
    analytics: dict[str, dict] = {}

    for symbol in symbols:
        market = await fetch_symbol_market_metrics(symbol)

        cutoff = None
        if market.close_by_date:
            latest_day = max(market.close_by_date.keys())
            cutoff = latest_day - timedelta(days=180)

        stmt = (
            select(NewsImpact)
            .where(NewsImpact.symbol == symbol)
            .order_by(NewsImpact.created_at.desc())
            .limit(150)
        )
        result = await db.execute(stmt)
        impacts = result.scalars().all()

        if cutoff is not None:
            impacts = [i for i in impacts if i.created_at.date() >= cutoff]

        win_rate, sample_size, avg_error = _compute_backtest_metrics(impacts, market)

        analytics[symbol] = {
            "latest_volume": market.latest_volume,
            "avg_volume_30d": market.avg_volume_30d,
            "volume_ratio": market.volume_ratio,
            "atr14_pct": market.atr14_pct,
            "backtest_win_rate": win_rate,
            "backtest_sample_size": sample_size,
            "backtest_avg_error_pct": avg_error,
        }

    return analytics
