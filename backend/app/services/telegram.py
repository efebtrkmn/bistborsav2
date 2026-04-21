from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.models import NewsImpact, NewsItem
from app.services.historical_scoring import get_success_rate, record_signal, signal_exists
from app.services.technicals import fetch_technical_snapshot

logger = logging.getLogger(__name__)


def _telegram_ready() -> bool:
    if settings.is_telegram_configured:
        return True

    logger.info("Telegram notifications are disabled: missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID")
    return False


def _escape_markdown(text: str) -> str:
    # Telegram MarkdownV2 escapes.
    return re.sub(r"([_\*\[\]\(\)~`>#+\-=|{}\.!])", r"\\\1", text)


def compute_confidence(sentiment_score: float, expected_move_pct: float, has_price: bool, source: str) -> float:
    base = 42.0
    sentiment_strength = min(30.0, abs(sentiment_score) * 380.0)
    move_strength = min(20.0, expected_move_pct * 4.5)
    price_bonus = 10.0 if has_price else 0.0
    kap_bonus = 14.0 if source.lower() == "kap" else 0.0
    return max(0.0, min(99.0, base + sentiment_strength + move_strength + price_bonus + kap_bonus))


async def _send_markdown_message(message: str) -> bool:
    if not _telegram_ready():
        return False

    url = f"https://api.telegram.org/bot{settings.telegram_bot_token}/sendMessage"
    payload = {
        "chat_id": settings.telegram_chat_id,
        "text": message,
        "parse_mode": "MarkdownV2",
        "disable_web_page_preview": False,
    }
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
        return True
    except Exception:
        logger.warning("Failed to send Telegram Markdown message, retrying as plain text", exc_info=True)

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.post(
                url,
                json={
                    "chat_id": settings.telegram_chat_id,
                    "text": message.replace("\\", ""),
                    "disable_web_page_preview": False,
                },
            )
            response.raise_for_status()
        return True
    except Exception:
        logger.warning("Failed to send Telegram message", exc_info=True)
        return False


def _is_recent(created_at: datetime) -> bool:
    now = datetime.now(timezone.utc)
    return created_at >= now - timedelta(minutes=settings.SIGNAL_LOOKBACK_MINUTES)


def _format_message(
    item: NewsItem,
    impact: NewsImpact,
    confidence: float,
    rsi14: float | None,
    ma50: float | None,
    atr14: float | None,
    success_rate: float | None,
) -> str:
    lines = [
        "*Yuksek Guvenli Sinyal*",
        f"Kaynak: {_escape_markdown(item.source.upper())}",
        f"Baslik: {_escape_markdown(item.title[:180])}",
        f"Hisse: *{_escape_markdown(impact.symbol)}*",
        f"Yon: {_escape_markdown(impact.direction)}",
        f"Guven: *%{confidence:.1f}*",
        f"Beklenen Hareket: %{impact.expected_move_pct:.2f}",
    ]

    if impact.current_price is not None:
        lines.append(f"Guncel Fiyat: {impact.current_price:.2f}")
    if impact.stop_price is not None:
        lines.append(f"Stop: {impact.stop_price:.2f}")
    if impact.take_profit_price is not None:
        lines.append(f"Hedef: {impact.take_profit_price:.2f}")

    if rsi14 is not None:
        lines.append(f"RSI\(14\): {rsi14:.2f}")
    if ma50 is not None:
        lines.append(f"MA\(50\): {ma50:.2f}")
    if atr14 is not None:
        lines.append(f"ATR\(14\): {atr14:.2f}")

    if item.sentiment_label == "positive" and rsi14 is not None and rsi14 > 70:
        lines.append("DİKKAT: Hisse teknik olarak asiri alim bolgesinde, haber etkisi sinirli kalabilir")

    if success_rate is not None:
        lines.append(f"Gecmis Basari Orani: %{success_rate:.1f}")

    lines.append(f"Link: {_escape_markdown(item.url)}")
    return "\n".join(lines)


async def notify_high_confidence_signals(db: AsyncSession) -> int:
    if not _telegram_ready():
        return 0

    stmt = (
        select(NewsImpact, NewsItem)
        .join(NewsItem, NewsItem.id == NewsImpact.news_id)
        .order_by(NewsImpact.created_at.desc())
        .limit(300)
    )
    result = await db.execute(stmt)

    sent = 0
    for impact, item in result.all():
        if signal_exists(str(item.id), impact.symbol):
            continue

        if settings.STATELESS_MODE and not _is_recent(impact.created_at):
            continue

        confidence = compute_confidence(
            sentiment_score=item.sentiment_score,
            expected_move_pct=impact.expected_move_pct,
            has_price=impact.current_price is not None,
            source=item.source,
        )
        if confidence <= settings.TELEGRAM_CONFIDENCE_THRESHOLD:
            continue

        snapshot = await fetch_technical_snapshot(impact.symbol)
        success_rate = get_success_rate(impact.symbol)

        message = _format_message(
            item=item,
            impact=impact,
            confidence=confidence,
            rsi14=snapshot.rsi14,
            ma50=snapshot.ma50,
            atr14=snapshot.atr14,
            success_rate=success_rate,
        )

        sent_ok = await _send_markdown_message(message)
        if not sent_ok:
            continue

        record_signal(
            news_id=str(item.id),
            symbol=impact.symbol,
            sentiment_label=item.sentiment_label,
            created_at=impact.created_at,
            entry_price=impact.current_price or snapshot.close,
            confidence=confidence,
        )
        sent += 1

    return sent
