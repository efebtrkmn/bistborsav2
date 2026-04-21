from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.sentiment import analyze_sentiment


def test_sentiment_positive():
    label, score = analyze_sentiment("Borsa rekor kırdı, büyüme devam ediyor")
    assert label == "positive"
    assert score > 0


def test_sentiment_negative():
    label, score = analyze_sentiment("Borsa düşüş yaşadı, büyük kayıp var")
    assert label == "negative"
    assert score < 0


def test_sentiment_neutral():
    label, score = analyze_sentiment("Borsa bugün açıldı")
    assert label == "neutral"
    assert score == 0.0


def test_newsitem_model_fields():
    from app.models import NewsItem

    mapper = NewsItem.__mapper__
    columns = {col.key for col in mapper.columns}
    required_fields = {
        "id", "source", "source_id", "title", "url",
        "published_at", "summary", "raw",
        "sentiment_label", "sentiment_score", "created_at",
    }
    assert required_fields.issubset(columns)


@pytest.mark.asyncio
async def test_cleanup_deletes_old_news():
    from app.services.cleanup import cleanup_old_news

    mock_db = AsyncMock()
    mock_result = MagicMock()
    mock_result.rowcount = 5
    mock_db.execute = AsyncMock(return_value=mock_result)
    mock_db.commit = AsyncMock()

    with patch("app.services.cleanup.settings") as mock_settings:
        mock_settings.NEWS_TTL_DAYS = 3
        count = await cleanup_old_news(mock_db)

    # Now cleanup deletes both news_impacts and news_items (2 execute calls × 5 rows = 10)
    assert count == 10
    assert mock_db.execute.call_count == 2
    mock_db.commit.assert_called_once()
