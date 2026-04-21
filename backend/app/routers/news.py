import uuid
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models import NewsImpact, NewsItem
from app.schemas import NewsImpactSchema, NewsItemSchema, NewsListResponse
from app.services.impact_analytics import build_symbol_analytics

router = APIRouter()


def _to_impact_schema(impact: NewsImpact, analytics: dict | None) -> NewsImpactSchema:
    payload = {
        "id": impact.id,
        "news_id": impact.news_id,
        "symbol": impact.symbol,
        "theme": impact.theme,
        "direction": impact.direction,
        "current_price": impact.current_price,
        "expected_move_pct": impact.expected_move_pct,
        "error_margin_pct": impact.error_margin_pct,
        "safety_buffer_pct": impact.safety_buffer_pct,
        "take_profit_pct": impact.take_profit_pct,
        "take_profit_price": impact.take_profit_price,
        "stop_price": impact.stop_price,
        "created_at": impact.created_at,
        "latest_volume": analytics.get("latest_volume") if analytics else None,
        "avg_volume_30d": analytics.get("avg_volume_30d") if analytics else None,
        "volume_ratio": analytics.get("volume_ratio") if analytics else None,
        "atr14_pct": analytics.get("atr14_pct") if analytics else None,
        "backtest_win_rate": analytics.get("backtest_win_rate") if analytics else None,
        "backtest_sample_size": analytics.get("backtest_sample_size") if analytics else None,
        "backtest_avg_error_pct": analytics.get("backtest_avg_error_pct") if analytics else None,
    }
    return NewsImpactSchema(**payload)


@router.get("/api/news", response_model=NewsListResponse)
async def list_news(
    source: Optional[str] = Query(None),
    sentiment: Optional[str] = Query(None),
    from_date: Optional[datetime] = Query(None, alias="from"),
    to_date: Optional[datetime] = Query(None, alias="to"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db),
) -> NewsListResponse:
    base_query = select(NewsItem)

    if source:
        # Escape LIKE wildcards to prevent unintended wildcard injection
        escaped = source.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        base_query = base_query.where(NewsItem.source.ilike(f"%{escaped}%"))
    if sentiment:
        base_query = base_query.where(NewsItem.sentiment_label == sentiment)
    if from_date:
        base_query = base_query.where(NewsItem.published_at >= from_date)
    if to_date:
        base_query = base_query.where(NewsItem.published_at <= to_date)

    count_query = select(func.count()).select_from(base_query.subquery())
    total_result = await db.execute(count_query)
    total = total_result.scalar_one()

    data_query = (
        base_query.order_by(NewsItem.published_at.desc()).offset(offset).limit(limit)
    )
    result = await db.execute(data_query)
    items = result.scalars().all()

    return NewsListResponse(
        total=total,
        offset=offset,
        limit=limit,
        items=[NewsItemSchema.model_validate(item) for item in items],
    )


@router.get("/api/news/{news_id}/impacts", response_model=list[NewsImpactSchema])
async def get_news_impacts(
    news_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
) -> list[NewsImpactSchema]:
    """Return all impact/signal records for a given news item."""
    # Verify the news item exists
    news_result = await db.execute(select(NewsItem).where(NewsItem.id == news_id))
    if news_result.scalar_one_or_none() is None:
        raise HTTPException(status_code=404, detail="News item not found")

    impacts_result = await db.execute(
        select(NewsImpact)
        .where(NewsImpact.news_id == news_id)
        .order_by(NewsImpact.symbol)
    )
    impacts = impacts_result.scalars().all()
    analytics = await build_symbol_analytics(db, {i.symbol for i in impacts})
    return [_to_impact_schema(i, analytics.get(i.symbol)) for i in impacts]


@router.get("/api/impacts", response_model=list[NewsImpactSchema])
async def list_impacts(
    symbol: Optional[str] = Query(None),
    theme: Optional[str] = Query(None),
    from_date: Optional[datetime] = Query(None, alias="from"),
    to_date: Optional[datetime] = Query(None, alias="to"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db),
) -> list[NewsImpactSchema]:
    """List impact/signal records with optional filters."""
    query = select(NewsImpact)

    if symbol:
        query = query.where(NewsImpact.symbol == symbol.upper())
    if theme:
        query = query.where(NewsImpact.theme == theme)
    if from_date:
        query = query.where(NewsImpact.created_at >= from_date)
    if to_date:
        query = query.where(NewsImpact.created_at <= to_date)

    query = query.order_by(NewsImpact.created_at.desc()).offset(offset).limit(limit)
    result = await db.execute(query)
    impacts = result.scalars().all()
    analytics = await build_symbol_analytics(db, {i.symbol for i in impacts})
    return [_to_impact_schema(i, analytics.get(i.symbol)) for i in impacts]

