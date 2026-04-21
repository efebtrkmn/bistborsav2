import uuid
from datetime import datetime

from pydantic import BaseModel


class NewsItemSchema(BaseModel):
    id: uuid.UUID
    source: str
    source_id: str
    title: str
    url: str
    published_at: datetime
    summary: str | None = None
    sentiment_label: str
    sentiment_score: float
    created_at: datetime

    model_config = {"from_attributes": True}


class NewsListResponse(BaseModel):
    total: int
    offset: int
    limit: int
    items: list[NewsItemSchema]


class NewsImpactSchema(BaseModel):
    id: uuid.UUID
    news_id: uuid.UUID
    symbol: str
    theme: str
    direction: str
    current_price: float | None = None
    expected_move_pct: float
    error_margin_pct: float
    safety_buffer_pct: float
    take_profit_pct: float
    take_profit_price: float | None = None
    stop_price: float | None = None
    latest_volume: float | None = None
    avg_volume_30d: float | None = None
    volume_ratio: float | None = None
    atr14_pct: float | None = None
    backtest_win_rate: float | None = None
    backtest_sample_size: int | None = None
    backtest_avg_error_pct: float | None = None
    created_at: datetime

    model_config = {"from_attributes": True}

