import asyncio
import hashlib
import logging
from datetime import datetime, timezone

import feedparser
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.models import NewsItem
from app.services.kap import fetch_kap_disclosures
from app.services.sentiment import analyze_sentiment

logger = logging.getLogger(__name__)


async def fetch_feed(source_name: str, source_url: str) -> list[dict]:
    if source_name.lower() == "kap" or "kap.org.tr" in source_url.lower() or source_url.startswith("kap://"):
        entries = await fetch_kap_disclosures()
        output: list[dict] = []
        for item in entries:
            url = item["url"]
            source_id = hashlib.sha256(url.encode()).hexdigest()
            title = item["title"]
            summary = item.get("summary", "")
            sentiment_label, sentiment_score = analyze_sentiment(f"{title} {summary}")
            raw = dict(item.get("raw") or {})
            raw["kap_stock_codes"] = item.get("kap_stock_codes", [])
            raw["kap_company_codes"] = item.get("kap_company_codes", [])
            output.append(
                {
                    "source": source_name,
                    "source_id": source_id,
                    "title": title,
                    "url": url,
                    "published_at": item["published_at"],
                    "summary": summary or None,
                    "raw": raw,
                    "sentiment_label": sentiment_label,
                    "sentiment_score": sentiment_score,
                }
            )
        return output

    loop = asyncio.get_event_loop()
    feed = await loop.run_in_executor(None, feedparser.parse, source_url)
    entries = []
    for entry in feed.entries:
        url = entry.get("link", "")
        if not url:
            continue
        source_id = hashlib.sha256(url.encode()).hexdigest()
        title = entry.get("title", "")
        summary = entry.get("summary", "") or entry.get("description", "")

        published_at = None
        if hasattr(entry, "published_parsed") and entry.published_parsed:
            published_at = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
        elif hasattr(entry, "updated_parsed") and entry.updated_parsed:
            published_at = datetime(*entry.updated_parsed[:6], tzinfo=timezone.utc)
        else:
            published_at = datetime.now(timezone.utc)

        sentiment_label, sentiment_score = analyze_sentiment(f"{title} {summary}")

        entries.append(
            {
                "source": source_name,
                "source_id": source_id,
                "title": title,
                "url": url,
                "published_at": published_at,
                "summary": summary or None,
                "raw": dict(entry),
                "sentiment_label": sentiment_label,
                "sentiment_score": sentiment_score,
            }
        )
    return entries


async def ingest_all_sources(db: AsyncSession) -> int:
    from app.services.impact import generate_impacts_for_new_items
    from app.services.historical_scoring import evaluate_due_signals
    from app.services.telegram import notify_high_confidence_signals

    sources = settings.get_rss_sources()
    total_new = 0

    for source_name, source_url in sources:
        try:
            entries = await fetch_feed(source_name, source_url)
            if not entries:
                continue
            stmt = (
                insert(NewsItem)
                .values(entries)
                .on_conflict_do_nothing(index_elements=["source", "source_id"])
            )
            result = await db.execute(stmt)
            await db.commit()
            total_new += result.rowcount or 0
        except Exception:
            logger.exception("Error ingesting source %s", source_name)
            await db.rollback()

    if total_new > 0:
        try:
            impact_count = await generate_impacts_for_new_items(db)
            logger.info("Generated %d impact records for new news items", impact_count)
        except Exception:
            logger.exception("Error generating impacts after ingestion")

    try:
        notified = await notify_high_confidence_signals(db)
        if notified:
            logger.info("Sent %d Telegram high-confidence signals", notified)
    except Exception:
        logger.exception("Error sending Telegram signals")

    try:
        evaluated = await evaluate_due_signals()
        if evaluated:
            logger.info("Evaluated %d historical signal events", evaluated)
    except Exception:
        logger.exception("Error evaluating historical signals")

    return total_new
