from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.services.cleanup import cleanup_old_news
from app.services.historical_scoring import evaluate_due_signals
from app.services.ingestion import ingest_all_sources
from app.services.impact import backfill_missing_impact_prices, recompute_news_sentiment_and_impacts
from app.services.telegram import notify_high_confidence_signals

router = APIRouter()


@router.post("/api/admin/ingest")
async def trigger_ingest(db: AsyncSession = Depends(get_db)) -> dict:
    count = await ingest_all_sources(db)
    return {"new_items": count}


@router.post("/api/admin/cleanup")
async def trigger_cleanup(db: AsyncSession = Depends(get_db)) -> dict:
    count = await cleanup_old_news(db)
    return {"deleted_items": count}


@router.post("/api/admin/refresh-prices")
async def trigger_refresh_prices(db: AsyncSession = Depends(get_db)) -> dict:
    count = await backfill_missing_impact_prices(db)
    return {"updated_impacts": count}


@router.post("/api/admin/recompute-sentiment")
async def trigger_recompute_sentiment(db: AsyncSession = Depends(get_db)) -> dict:
    changed_news, updated_impacts = await recompute_news_sentiment_and_impacts(db)
    return {"updated_news": changed_news, "updated_impacts": updated_impacts}


@router.post("/api/admin/notify-telegram")
async def trigger_telegram_notifications(db: AsyncSession = Depends(get_db)) -> dict:
    sent = await notify_high_confidence_signals(db)
    return {"sent_messages": sent}


@router.post("/api/admin/evaluate-history")
async def trigger_evaluate_history() -> dict:
    count = await evaluate_due_signals()
    return {"evaluated_signals": count}
