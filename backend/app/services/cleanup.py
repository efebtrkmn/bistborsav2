from datetime import datetime, timedelta, timezone

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.models import NewsImpact, NewsItem


async def cleanup_old_news(db: AsyncSession) -> int:
    cutoff = datetime.now(timezone.utc) - timedelta(days=settings.NEWS_TTL_DAYS)

    # Clean up old impacts first (the FK has CASCADE DELETE, but explicit
    # cleanup handles the case where news items are removed independently).
    impacts_stmt = delete(NewsImpact).where(NewsImpact.created_at < cutoff)
    impacts_result = await db.execute(impacts_stmt)

    news_stmt = delete(NewsItem).where(NewsItem.published_at < cutoff)
    news_result = await db.execute(news_stmt)

    await db.commit()
    return (impacts_result.rowcount or 0) + (news_result.rowcount or 0)

