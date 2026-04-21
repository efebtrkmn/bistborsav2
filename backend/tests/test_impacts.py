"""Tests for impact signal generation.

Covers:
- take_profit_pct calculation rule
- stop_price calculation (UP and DOWN scenarios)
- TTL cleanup removes both news_items and news_impacts
- Price parser with fixture HTML (no network calls)
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.impact import calculate_impact_fields
from app.services.price_provider import parse_prices_from_html


# ---------------------------------------------------------------------------
# Impact calculation tests
# ---------------------------------------------------------------------------

class TestCalculateImpactFields:
    def test_take_profit_rule_example(self):
        """expected=10, error=5%, buffer=1% of expected => take_profit_pct=9.4."""
        result = calculate_impact_fields(
            symbol="TUPRS",
            theme="petrol",
            sentiment_label="positive",
            sentiment_score=1.0,  # abs(1.0) * 10 = 10
            current_price=100.0,
            error_margin_pct=5.0,
            safety_buffer_pct=1.0,
        )
        assert result["expected_move_pct"] == 10.0
        assert result["take_profit_pct"] == 9.4

    def test_take_profit_price_up(self):
        """UP direction: take_profit_price = current * (1 + take_profit_pct/100)."""
        result = calculate_impact_fields(
            symbol="GARAN",
            theme="banka",
            sentiment_label="positive",
            sentiment_score=1.0,
            current_price=100.0,
            error_margin_pct=5.0,
            safety_buffer_pct=1.0,
        )
        assert result["direction"] == "up"
        assert result["take_profit_price"] == pytest.approx(109.4, rel=1e-4)

    def test_stop_price_up(self):
        """UP direction stop uses max(protection, ATR-like floor) -> 1.0% -> 99.0."""
        result = calculate_impact_fields(
            symbol="TUPRS",
            theme="petrol",
            sentiment_label="positive",
            sentiment_score=1.0,
            current_price=100.0,
            error_margin_pct=5.0,
            safety_buffer_pct=1.0,
        )
        assert result["stop_price"] == pytest.approx(99.0, rel=1e-4)

    def test_stop_price_down(self):
        """DOWN direction: stop_price = current * (1 + stop_pct/100)."""
        result = calculate_impact_fields(
            symbol="GARAN",
            theme="banka",
            sentiment_label="negative",
            sentiment_score=-1.0,
            current_price=100.0,
            error_margin_pct=5.0,
            safety_buffer_pct=1.0,
        )
        assert result["direction"] == "down"
        assert result["stop_price"] == pytest.approx(101.0, rel=1e-4)

    def test_stop_floor_prevents_too_tight_levels(self):
        """Very small expected moves still keep at least 0.35% stop distance."""
        result = calculate_impact_fields(
            symbol="AKBNK",
            theme="banka",
            sentiment_label="positive",
            sentiment_score=0.01,  # expected_move_pct=0.1
            current_price=100.0,
            error_margin_pct=5.0,
            safety_buffer_pct=1.0,
        )
        assert result["stop_price"] == pytest.approx(99.65, rel=1e-4)

    def test_take_profit_pct_floor_zero(self):
        """take_profit_pct cannot be negative (clamped to 0)."""
        result = calculate_impact_fields(
            symbol="ASELS",
            theme="savunma",
            sentiment_label="positive",
            sentiment_score=0.1,  # expected=1.0; protection ratio > 100% so TP clamps to 0
            current_price=50.0,
            error_margin_pct=90.0,
            safety_buffer_pct=20.0,
        )
        assert result["take_profit_pct"] == 0.0
        assert result["take_profit_price"] is None

    def test_no_price_no_derived_prices(self):
        """When current_price is None, take_profit_price and stop_price are None."""
        result = calculate_impact_fields(
            symbol="TUPRS",
            theme="petrol",
            sentiment_label="positive",
            sentiment_score=1.0,
            current_price=None,
        )
        assert result["take_profit_price"] is None
        assert result["stop_price"] is None
        assert result["current_price"] is None

    def test_neutral_sentiment(self):
        """Neutral sentiment results in direction=neutral and no price levels."""
        result = calculate_impact_fields(
            symbol="KOZAL",
            theme="altin",
            sentiment_label="neutral",
            sentiment_score=0.0,
            current_price=200.0,
        )
        assert result["direction"] == "neutral"
        assert result["take_profit_price"] is None
        assert result["stop_price"] is None

    def test_expected_move_capped_at_12(self):
        """expected_move_pct is capped at 12 regardless of sentiment_score."""
        result = calculate_impact_fields(
            symbol="GARAN",
            theme="banka",
            sentiment_label="positive",
            sentiment_score=5.0,  # 5.0 * 10 = 50 -> capped at 12
            current_price=100.0,
        )
        assert result["expected_move_pct"] == 12.0


# ---------------------------------------------------------------------------
# Price parser tests (no network calls)
# ---------------------------------------------------------------------------

FIXTURE_HTML_TABLE = """
<html>
<body>
<table>
  <thead>
    <tr><th>Hisse</th><th>Son</th><th>Değişim</th></tr>
  </thead>
  <tbody>
    <tr><td>TUPRS</td><td>150,50</td><td>+1,20%</td></tr>
    <tr><td>GARAN</td><td>42,20</td><td>-0,50%</td></tr>
    <tr><td>KOZAL</td><td>1.234,56</td><td>+2,30%</td></tr>
    <tr><td>ASELS</td><td>87,40</td><td>+0,80%</td></tr>
  </tbody>
</table>
</body>
</html>
"""

FIXTURE_HTML_WITH_LINKS = """
<html>
<body>
<table>
  <tbody>
    <tr>
      <td><a href="/hisse/aygaz">AYGAZ</a></td>
      <td>95,00</td>
    </tr>
    <tr>
      <td><a href="/hisse/akbnk">AKBNK</a></td>
      <td>38,75</td>
    </tr>
  </tbody>
</table>
</body>
</html>
"""


class TestParsePricesFromHtml:
    def test_basic_table_parsing(self):
        prices = parse_prices_from_html(FIXTURE_HTML_TABLE)
        assert prices["TUPRS"] == pytest.approx(150.50)
        assert prices["GARAN"] == pytest.approx(42.20)
        assert prices["ASELS"] == pytest.approx(87.40)

    def test_thousands_separator(self):
        """Turkish thousands separator (dot) should be handled correctly."""
        prices = parse_prices_from_html(FIXTURE_HTML_TABLE)
        assert prices["KOZAL"] == pytest.approx(1234.56)

    def test_table_with_links(self):
        """Symbols wrapped in anchor tags should still be parsed."""
        prices = parse_prices_from_html(FIXTURE_HTML_WITH_LINKS)
        assert prices["AYGAZ"] == pytest.approx(95.00)
        assert prices["AKBNK"] == pytest.approx(38.75)

    def test_empty_html(self):
        prices = parse_prices_from_html("<html><body></body></html>")
        assert prices == {}

    def test_no_valid_symbols(self):
        html = "<html><body><table><tr><td>123</td><td>50,00</td></tr></table></body></html>"
        prices = parse_prices_from_html(html)
        assert prices == {}


# ---------------------------------------------------------------------------
# Cleanup TTL tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_cleanup_deletes_old_impacts():
    """cleanup_old_news should delete both news_impacts and news_items."""
    from app.services.cleanup import cleanup_old_news

    mock_db = AsyncMock()
    mock_result_impacts = MagicMock()
    mock_result_impacts.rowcount = 3
    mock_result_news = MagicMock()
    mock_result_news.rowcount = 2

    # Return different results for the two delete calls
    mock_db.execute = AsyncMock(side_effect=[mock_result_impacts, mock_result_news])
    mock_db.commit = AsyncMock()

    with patch("app.services.cleanup.settings") as mock_settings:
        mock_settings.NEWS_TTL_DAYS = 3
        count = await cleanup_old_news(mock_db)

    # Total should be impacts (3) + news (2) = 5
    assert count == 5
    assert mock_db.execute.call_count == 2
    mock_db.commit.assert_called_once()


@pytest.mark.asyncio
async def test_cleanup_called_twice():
    """Verify cleanup calls execute for both tables (impacts first, then news)."""
    from app.services.cleanup import cleanup_old_news

    mock_db = AsyncMock()
    mock_r1 = MagicMock(rowcount=0)
    mock_r2 = MagicMock(rowcount=0)
    mock_db.execute = AsyncMock(side_effect=[mock_r1, mock_r2])
    mock_db.commit = AsyncMock()

    with patch("app.services.cleanup.settings") as mock_settings:
        mock_settings.NEWS_TTL_DAYS = 3
        await cleanup_old_news(mock_db)

    assert mock_db.execute.call_count == 2


# ---------------------------------------------------------------------------
# Sentiment tests
# ---------------------------------------------------------------------------

class TestSentimentAnalyzer:
    def test_license_cancellation_is_not_positive(self):
        from app.services.sentiment import analyze_sentiment

        label, score = analyze_sentiment("BDDK iki yatirim bankasinin kurulus iznini iptal etti")
        assert label in {"negative", "neutral"}
        assert score <= 0

    def test_punctuation_does_not_break_tokens(self):
        from app.services.sentiment import analyze_sentiment

        label, _ = analyze_sentiment("Sirket rekor! kar acikladi.")
        assert label == "positive"


# ---------------------------------------------------------------------------
# Theme detector tests
# ---------------------------------------------------------------------------

class TestThemeDetector:
    def test_detects_petrol_theme(self):
        from app.services.theme_detector import detect_themes

        themes = detect_themes("Ham petrol fiyatları yükselişe geçti")
        theme_names = [t for t, _ in themes]
        assert "petrol" in theme_names

    def test_detects_banka_theme(self):
        from app.services.theme_detector import detect_themes

        themes = detect_themes("Merkez Bankası faiz kararı açıklandı")
        theme_names = [t for t, _ in themes]
        assert "banka" in theme_names

    def test_no_theme_match(self):
        from app.services.theme_detector import detect_themes

        themes = detect_themes("Hava durumu güneşli olacak")
        assert themes == []

    def test_multiple_themes(self):
        from app.services.theme_detector import detect_themes

        themes = detect_themes("Petrol ve altın piyasaları aynı anda hareketlendi")
        theme_names = [t for t, _ in themes]
        assert "petrol" in theme_names
        assert "altin" in theme_names

    def test_petrol_returns_symbols(self):
        from app.services.theme_detector import detect_themes

        themes = detect_themes("Tüpraş petrol rafinerisinde kapasite arttı")
        symbol_map = dict(themes)
        assert "TUPRS" in symbol_map.get("petrol", [])
        assert "AYGAZ" in symbol_map.get("petrol", [])
