"""Impact (signal) generation service.

For each news item that has no impacts yet, this service:
1. Detects themes from the title + summary.
2. Looks up the corresponding stock symbols.
3. Fetches the current price for each symbol (up to MAX_SYMBOLS_PER_THEME).
4. Calculates expected move, take-profit, and stop levels.
5. Persists the results in the ``news_impacts`` table.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.models import NewsImpact, NewsItem
from app.services.kap import extract_symbols_from_text, map_company_codes_to_symbols
from app.services.price_provider import MAX_SYMBOLS_PER_THEME, get_default_provider
from app.services.sentiment import analyze_sentiment
from app.services.technicals import fetch_technical_snapshot
from app.services.theme_detector import detect_themes

logger = logging.getLogger(__name__)

DEFAULT_ERROR_MARGIN_PCT = 5.0
DEFAULT_SAFETY_BUFFER_PCT = 1.0
MIN_STOP_FLOOR_PCT = 0.35
ATR_PROXY_RATIO = 0.10


def _protection_pct_from_expected(
    expected_move_pct: float,
    error_margin_pct: float,
    safety_buffer_pct: float,
) -> float:
    """Convert margin/buffer ratios into percentage points on expected move.

    Example: expected=10, error=5, buffer=1 -> protection=0.6 percentage points.
    """
    return expected_move_pct * ((error_margin_pct + safety_buffer_pct) / 100.0)


def _atr_proxy_stop_pct(expected_move_pct: float) -> float:
    """Fallback volatility stop when real ATR data is unavailable.

    Keeps stops from collapsing into a few kurus on very small expected moves.
    """
    return max(MIN_STOP_FLOOR_PCT, expected_move_pct * ATR_PROXY_RATIO)


def calculate_impact_fields(
    symbol: str,
    theme: str,
    sentiment_label: str,
    sentiment_score: float,
    current_price: float | None,
    atr_value: float | None = None,
    error_margin_pct: float = DEFAULT_ERROR_MARGIN_PCT,
    safety_buffer_pct: float = DEFAULT_SAFETY_BUFFER_PCT,
) -> dict:
    """Compute all impact fields for a single symbol.

    Rules:
    - ``direction``: up / down / neutral based on sentiment label.
    - ``expected_move_pct``: ``abs(sentiment_score) * 10``, clipped to [0, 12].
        - ``take_profit_pct``:
            ``max(0, expected_move_pct - expected_move_pct * ((error_margin_pct + safety_buffer_pct) / 100))``.
    - ``take_profit_price``:
        - UP  → ``current_price * (1 + take_profit_pct / 100)``
        - DOWN → ``current_price * (1 - take_profit_pct / 100)``
    - ``stop_price``:
        - UP  → ``current_price * (1 - stop_pct / 100)``
        - DOWN → ``current_price * (1 + stop_pct / 100)``
    where ``stop_pct = expected_move_pct * ((error_margin_pct + safety_buffer_pct) / 100)``.
    """
    if sentiment_label == "positive":
        direction = "up"
    elif sentiment_label == "negative":
        direction = "down"
    else:
        direction = "neutral"

    expected_move_pct = round(min(abs(sentiment_score) * 10, 12.0), 4)
    protection_pct = _protection_pct_from_expected(
        expected_move_pct,
        error_margin_pct,
        safety_buffer_pct,
    )
    take_profit_pct = round(max(0.0, expected_move_pct - protection_pct), 4)
    stop_pct = max(protection_pct, _atr_proxy_stop_pct(expected_move_pct))

    take_profit_price: float | None = None
    stop_price: float | None = None

    if current_price is not None and current_price > 0:
        if direction == "up":
            if take_profit_pct > 0:
                take_profit_price = round(current_price * (1 + take_profit_pct / 100), 4)
            if atr_value is not None and atr_value > 0:
                stop_price = round(current_price - (1.5 * atr_value), 4)
            else:
                stop_price = round(current_price * (1 - stop_pct / 100), 4)
        elif direction == "down":
            if take_profit_pct > 0:
                take_profit_price = round(current_price * (1 - take_profit_pct / 100), 4)
            if atr_value is not None and atr_value > 0:
                stop_price = round(current_price + (1.5 * atr_value), 4)
            else:
                stop_price = round(current_price * (1 + stop_pct / 100), 4)

    return {
        "symbol": symbol,
        "theme": theme,
        "direction": direction,
        "current_price": current_price,
        "expected_move_pct": expected_move_pct,
        "error_margin_pct": error_margin_pct,
        "safety_buffer_pct": safety_buffer_pct,
        "take_profit_pct": take_profit_pct,
        "take_profit_price": take_profit_price,
        "stop_price": stop_price,
    }


async def generate_impacts_for_new_items(db: AsyncSession) -> int:
    """Find recently ingested news items without impacts and generate them.

    Only considers items created within the last
    ``INGEST_INTERVAL_MINUTES * 3`` minutes (to be safe against slow runs)
    that have no corresponding rows in ``news_impacts`` yet.

    Returns the number of impact rows inserted.
    """
    lookback = timedelta(minutes=settings.INGEST_INTERVAL_MINUTES * 3)
    cutoff = datetime.now(timezone.utc) - lookback

    # Items created recently that have no impacts yet
    stmt = (
        select(NewsItem)
        .outerjoin(NewsImpact, NewsItem.id == NewsImpact.news_id)
        .where(NewsImpact.id.is_(None))
        .where(NewsItem.created_at >= cutoff)
    )
    result = await db.execute(stmt)
    news_items = result.scalars().all()

    if not news_items:
        return 0

    provider = get_default_provider()
    total_inserted = 0

    for item in news_items:
        text = f"{item.title} {item.summary or ''}"
        themes = detect_themes(text)
        source_weight = 2.0 if item.source.lower() == "kap" else 1.0
        weighted_sentiment_score = max(-1.0, min(1.0, item.sentiment_score * source_weight))
        weighted_sentiment_label = item.sentiment_label
        if item.source.lower() == "kap":
            if weighted_sentiment_score > 0:
                weighted_sentiment_label = "positive"
            elif weighted_sentiment_score < 0:
                weighted_sentiment_label = "negative"
            else:
                weighted_sentiment_label = "neutral"
        raw = item.raw or {}
        direct_symbols: list[str] = []

        raw_stock_codes = raw.get("kap_stock_codes") if isinstance(raw, dict) else None
        if isinstance(raw_stock_codes, list):
            direct_symbols.extend(str(s).upper() for s in raw_stock_codes if s)

        raw_company_codes = raw.get("kap_company_codes") if isinstance(raw, dict) else None
        if isinstance(raw_company_codes, list) and raw_company_codes:
            mapped = await map_company_codes_to_symbols([str(c) for c in raw_company_codes if c])
            direct_symbols.extend(mapped)

        extracted_from_text = await extract_symbols_from_text(text)
        direct_symbols.extend(extracted_from_text)
        direct_symbols = list(dict.fromkeys(direct_symbols))

        if not themes and not direct_symbols:
            continue

        impact_rows = []
        if direct_symbols:
            for symbol in direct_symbols[:MAX_SYMBOLS_PER_THEME * 2]:
                try:
                    price = await provider.get_price(symbol)
                except Exception:
                    logger.warning("Price lookup failed for %s", symbol, exc_info=True)
                    price = None

                technicals = await fetch_technical_snapshot(symbol)
                if price is None:
                    price = technicals.close

                fields = calculate_impact_fields(
                    symbol=symbol,
                    theme="kap-priority" if item.source.lower() == "kap" else "kap-direct",
                    sentiment_label=weighted_sentiment_label,
                    sentiment_score=weighted_sentiment_score,
                    current_price=price,
                    atr_value=technicals.atr14,
                )
                impact_rows.append(
                    {
                        "id": uuid.uuid4(),
                        "news_id": item.id,
                        **fields,
                        "created_at": datetime.now(timezone.utc),
                    }
                )

        for theme_name, symbols in themes:
            for symbol in symbols[:MAX_SYMBOLS_PER_THEME]:
                if symbol in direct_symbols:
                    continue
                try:
                    price = await provider.get_price(symbol)
                except Exception:
                    logger.warning("Price lookup failed for %s", symbol, exc_info=True)
                    price = None

                technicals = await fetch_technical_snapshot(symbol)
                if price is None:
                    price = technicals.close

                fields = calculate_impact_fields(
                    symbol=symbol,
                    theme=f"kap-priority:{theme_name}" if item.source.lower() == "kap" else theme_name,
                    sentiment_label=weighted_sentiment_label,
                    sentiment_score=weighted_sentiment_score,
                    current_price=price,
                    atr_value=technicals.atr14,
                )
                impact_rows.append(
                    {
                        "id": uuid.uuid4(),
                        "news_id": item.id,
                        **fields,
                        "created_at": datetime.now(timezone.utc),
                    }
                )

        if not impact_rows:
            continue

        try:
            insert_stmt = insert(NewsImpact).values(impact_rows).on_conflict_do_nothing()
            insert_result = await db.execute(insert_stmt)
            await db.commit()
            inserted = insert_result.rowcount or 0
            total_inserted += inserted
            logger.info("Generated %d impacts for news %s", inserted, item.id)
        except Exception:
            logger.exception("Failed to insert impacts for news %s", item.id)
            await db.rollback()

    return total_inserted


async def backfill_missing_impact_prices(db: AsyncSession) -> int:
    """Refresh existing impact rows with current price and recalculated levels.

    This is useful after fixing/changing price and impact formulas so older
    rows can be brought in sync.
    """
    provider = get_default_provider()
    result = await db.execute(select(NewsImpact))
    impacts = result.scalars().all()

    if not impacts:
        return 0

    updated = 0
    for impact in impacts:
        price = impact.current_price
        if price is None or price <= 0:
            try:
                price = await provider.get_price(impact.symbol)
            except Exception:
                logger.warning("Price lookup failed during backfill for %s", impact.symbol, exc_info=True)
                continue

            if price is None or price <= 0:
                continue

        protection_pct = _protection_pct_from_expected(
            impact.expected_move_pct,
            impact.error_margin_pct,
            impact.safety_buffer_pct,
        )
        stop_pct = max(protection_pct, _atr_proxy_stop_pct(impact.expected_move_pct))
        impact.take_profit_pct = round(max(0.0, impact.expected_move_pct - protection_pct), 4)
        impact.current_price = price
        technicals = await fetch_technical_snapshot(impact.symbol)
        atr_value = technicals.atr14

        if impact.direction == "up":
            if impact.take_profit_pct > 0:
                impact.take_profit_price = round(price * (1 + impact.take_profit_pct / 100), 4)
            else:
                impact.take_profit_price = None
            if atr_value is not None and atr_value > 0:
                impact.stop_price = round(price - (1.5 * atr_value), 4)
            else:
                impact.stop_price = round(price * (1 - stop_pct / 100), 4)
        elif impact.direction == "down":
            if impact.take_profit_pct > 0:
                impact.take_profit_price = round(price * (1 - impact.take_profit_pct / 100), 4)
            else:
                impact.take_profit_price = None
            if atr_value is not None and atr_value > 0:
                impact.stop_price = round(price + (1.5 * atr_value), 4)
            else:
                impact.stop_price = round(price * (1 + stop_pct / 100), 4)
        else:
            impact.take_profit_price = None
            impact.stop_price = None

        updated += 1

    if updated > 0:
        await db.commit()

    return updated


async def recompute_news_sentiment_and_impacts(db: AsyncSession) -> tuple[int, int]:
    """Recompute sentiment for existing news and refresh dependent impact rows."""
    news_result = await db.execute(select(NewsItem))
    news_items = news_result.scalars().all()

    changed_news = 0
    news_map: dict[uuid.UUID, NewsItem] = {}
    for item in news_items:
        sentiment_label, sentiment_score = analyze_sentiment(f"{item.title} {item.summary or ''}")
        if item.sentiment_label != sentiment_label or abs(item.sentiment_score - sentiment_score) > 1e-9:
            item.sentiment_label = sentiment_label
            item.sentiment_score = sentiment_score
            changed_news += 1
        news_map[item.id] = item

    impacts_result = await db.execute(select(NewsImpact))
    impacts = impacts_result.scalars().all()

    updated_impacts = 0
    for impact in impacts:
        news = news_map.get(impact.news_id)
        if news is None:
            continue

        fields = calculate_impact_fields(
            symbol=impact.symbol,
            theme=impact.theme,
            sentiment_label=news.sentiment_label,
            sentiment_score=news.sentiment_score,
            current_price=impact.current_price,
            error_margin_pct=impact.error_margin_pct,
            safety_buffer_pct=impact.safety_buffer_pct,
        )
        impact.direction = fields["direction"]
        impact.expected_move_pct = fields["expected_move_pct"]
        impact.take_profit_pct = fields["take_profit_pct"]
        impact.take_profit_price = fields["take_profit_price"]
        impact.stop_price = fields["stop_price"]
        updated_impacts += 1

    if changed_news > 0 or updated_impacts > 0:
        await db.commit()

    return changed_news, updated_impacts
