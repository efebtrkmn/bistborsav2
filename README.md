# BIST Borsa Haberleri 📈

A full-stack news aggregator for Borsa İstanbul (BIST) — automatically fetches, deduplicates, and sentiment-analyses Turkish financial news from RSS feeds. For each news item, the system detects related stock themes, fetches live prices, and generates take-profit and stop-loss signals.

## Architecture

```
┌─────────────────┐     ┌──────────────────────┐     ┌──────────────┐
│  Next.js 15      │────▶│  FastAPI Backend       │────▶│  PostgreSQL   │
│  (port 3000)     │     │  (port 8000)           │     │  (port 5432)  │
└─────────────────┘     └──────────────────────┘     └──────────────┘
                              │ APScheduler
                              │ ├─ Ingest RSS feeds (every 10 min)
                              │ │   └─ Detect themes → symbols → impacts
                              └─ Cleanup old news + impacts (every 60 min)
```

## Prerequisites

- [Docker](https://docs.docker.com/get-docker/) & Docker Compose v2
- (Optional) Node.js 20+ for local frontend dev
- (Optional) Python 3.11+ for local backend dev

## Quick Start

```bash
docker compose up --build
```

- Frontend: http://localhost:3000
- Backend API: http://localhost:8000
- API Docs: http://localhost:8000/docs

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | `postgresql+asyncpg://bist:bist@localhost:5432/bistdb` | PostgreSQL async connection URL |
| `RSS_SOURCES` | `iha:https://www.iha.com.tr/rss,...` | Comma-separated `name:url` pairs |
| `NEWS_TTL_DAYS` | `3` | Days to keep news items and impacts |
| `INGEST_INTERVAL_MINUTES` | `10` | RSS fetch interval |
| `CLEANUP_INTERVAL_MINUTES` | `60` | Old news/impacts cleanup interval |
| `TELEGRAM_BOT_TOKEN` | `` | Telegram bot token (set via env or GitHub Actions secret) |
| `TELEGRAM_CHAT_ID` | `` | Telegram target chat ID (set via env or GitHub Actions secret) |
| `TELEGRAM_CONFIDENCE_THRESHOLD` | `70` | Send only signals above this confidence |
| `OPENAI_API_KEY` | `` | Optional key for future OpenAI integrations |
| `GEMINI_API_KEY` | `` | Optional key for future Gemini integrations |
| `NEXT_PUBLIC_API_URL` | `http://localhost:8000` | Backend URL for frontend |

### GitHub Secrets (for scheduled signal bot)

Set these in **Settings > Secrets and variables > Actions > New repository secret**:

- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_CHAT_ID`

Optional (if you add AI provider integrations later):

- `OPENAI_API_KEY`
- `GEMINI_API_KEY`

Do not commit tokens or chat IDs into source files.

## API Documentation

### `GET /api/news`

| Parameter | Type | Description |
|---|---|---|
| `source` | string | Filter by source name (case-insensitive contains) |
| `sentiment` | string | Filter by sentiment: `positive`, `negative`, `neutral` |
| `from` | datetime | Filter news published after this datetime (ISO 8601) |
| `to` | datetime | Filter news published before this datetime (ISO 8601) |
| `limit` | int (1–200) | Max results per page (default: 50) |
| `offset` | int | Pagination offset (default: 0) |

**Response:**
```json
{
  "total": 120,
  "offset": 0,
  "limit": 50,
  "items": [{ "id": "...", "source": "iha", "title": "...", ... }]
}
```

### `GET /api/news/{news_id}/impacts`
Returns all impact/signal records for a given news item.

**Response:**
```json
[
  {
    "id": "...",
    "news_id": "...",
    "symbol": "TUPRS",
    "theme": "petrol",
    "direction": "up",
    "current_price": 150.50,
    "expected_move_pct": 8.0,
    "error_margin_pct": 5.0,
    "safety_buffer_pct": 1.0,
    "take_profit_pct": 2.0,
    "take_profit_price": 153.51,
    "stop_price": 141.47,
    "created_at": "..."
  }
]
```

### `GET /api/impacts`
List all impact records with optional filters: `symbol`, `theme`, `from`, `to`, `limit`, `offset`.

### `POST /api/admin/ingest`
Triggers immediate RSS ingestion (and impact generation). Returns `{"new_items": N}`.

### `POST /api/admin/cleanup`
Deletes news and impacts older than `NEWS_TTL_DAYS`. Returns `{"deleted_items": N}`.

### `GET /`
Health check. Returns `{"status": "ok"}`.

## Impact / Signal Generation

After each RSS ingestion, the pipeline:

1. Detects themes in each news item (keyword matching against `backend/app/data/theme_symbols.json`).
2. Maps each detected theme to a list of BIST stock symbols (up to 5 per theme).
3. Fetches the current price for each symbol (see **Price Source** below).
4. Calculates trading signals using the following rules:

| Field | Formula |
|---|---|
| `expected_move_pct` | `min(abs(sentiment_score) * 10, 12)` |
| `protection_pct` | `expected_move_pct * ((error_margin_pct + safety_buffer_pct) / 100)` |
| `take_profit_pct` | `max(0, expected_move_pct - protection_pct)` |
| `take_profit_price` (UP) | `current_price * (1 + take_profit_pct / 100)` |
| `stop_price` (UP) | `current_price * (1 - protection_pct / 100)` |

Default values: `error_margin_pct = 5`, `safety_buffer_pct = 1`.

**Example:** Expected move +10%, error ±5% (of expected), buffer 1% (of expected) → protection = 0.6 puan, take-profit = +9.4%.

All impact records are kept for 3 days (same TTL as news items) and then removed automatically.

## Price Source (Scraping Risk Notice)

> ⚠️ **Price data is scraped from `uzmanpara.milliyet.com.tr/canli-borsa/`.**  
> This is **not** an official API. The scraper may break if the site's HTML structure changes.  
> If the scraper fails, the pipeline logs a warning and continues — impacts are created with `current_price = null` (price levels will be absent but signals are still stored).

A 60-second in-memory cache reduces the number of HTTP requests per ingestion run.

### Plugging in a different price provider

The price subsystem uses a provider pattern (`BasePriceProvider` in `backend/app/services/price_provider.py`). To use a commercial or API-based data source:

1. Subclass `BasePriceProvider` and implement `async def get_price(self, symbol: str) -> float | None`.
2. Call `set_default_provider(MyProvider())` at startup (e.g. in `app/main.py` lifespan).

## Theme → Symbol Mapping

Themes are configured in `backend/app/data/theme_symbols.json` and are easily extensible. Built-in themes:

| Theme | Keywords (sample) | Symbols |
|---|---|---|
| `petrol` | petrol, akaryakıt, enerji | TUPRS, AYGAZ |
| `altin` | altın, ons, madencilik | KOZAL, KOZAA |
| `banka` | banka, faiz, kredi | GARAN, AKBNK, YKBNK, ISCTR, HALKB |
| `savunma` | savunma, askeri, aselsan | ASELS, OTKAR |
| `teknoloji` | teknoloji, yapay zeka | ASELS, LOGO, TTKOM |
| `insaat` | inşaat, konut, gayrimenkul | ENKAI, TOASO, TKFEN |
| `otomotiv` | otomotiv, ford, tofaş | TOASO, FROTO, TTRAK |

## RSS Sources

Default sources (configurable via `RSS_SOURCES` env var):

| Name | URL |
|---|---|
| `trthaber` | https://www.trthaber.com/sondakika_articles.rss |
| `aa` | https://www.aa.com.tr/tr/rss/default?cat=ekonomi |
| `kap` | `kap://disclosures` (KAP disclosure adapter) |

Add more sources: `RSS_SOURCES="iha:https://...,mysite:https://..."`

### KAP Mapping & Symbol Matching

- KAP şirket kodu (`companyCode`) -> hisse kodu (`stockCode`) eşleşmesi `https://www.kap.org.tr/tr/bildirim-sorgu` sayfasındaki şirket datasından çıkarılır.
- KAP duyurularında gelen şirket/hisse kodları doğrudan impact üretiminde kullanılır (`theme = kap-direct`).
- Genel haber metninde geçen BIST ticker kodları da KAP şirket listesiyle doğrulanarak sembol eşleşmesine eklenir.

### Volume / Backtest Analytics

- `api/news/{id}/impacts` ve `api/impacts` yanıtları artık piyasa metrikleri içerir:
  - `latest_volume`, `avg_volume_30d`, `volume_ratio`
  - `atr14_pct`
  - `backtest_win_rate`, `backtest_sample_size`, `backtest_avg_error_pct`
- Bu metrikler Yahoo Finance chart verisinden (6 ay, günlük) türetilir ve kısa süreli cache'lenir.

## Development

### Backend (local)
```bash
cd backend
pip install -r requirements.txt
DATABASE_URL=postgresql+asyncpg://bist:bist@localhost:5432/bistdb uvicorn app.main:app --reload
```

### Frontend (local)
```bash
cd frontend
npm install
NEXT_PUBLIC_API_URL=http://localhost:8000 npm run dev
```

### Run Tests
```bash
cd backend
pip install pytest pytest-asyncio
pytest tests/
```

