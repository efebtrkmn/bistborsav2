"""
Duygu Skoru Köprü Modülü.

Mevcut sistemdeki ``news_impacts`` PostgreSQL tablosundan
hisse bazlı duygu skorlarını çeker ve özellik vektörüne ekler.

Mevcut tablo yapısı (models.py'dan):
    NewsImpact.symbol        : hisse sembolü (örn. THYAO)
    NewsImpact.sentiment     : 'positive' | 'neutral' | 'negative'
    NewsImpact.impact_score  : -1.0 ← 0.0 → +1.0 (float)
    NewsImpact.published_at  : datetime

Bu modül:
    1. Son 24 saatin ortalama duygu skorunu hesaplar.
    2. Son 4 saatin momentum duygu skorunu hesaplar (hızlı sinyal).
    3. Haber sayısını bir güven ağırlığı olarak döndürür.
    4. Veritabanı yoksa veya hata oluşursa nötr (0.0) döner.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

logger = logging.getLogger(__name__)


class FundamentalFeatures:
    """
    Duygu skoru ve temel veri köprüsü.

    Kullanım:
        ff = FundamentalFeatures(db_session=session)
        scores = await ff.get_scores(["THYAO", "AKBNK"])
        # {"THYAO": {"sentiment_24h": 0.35, "sentiment_4h": 0.52, "news_count": 3}}
    """

    def __init__(self, db_session=None) -> None:
        """
        Args:
            db_session : SQLAlchemy AsyncSession. None ise DB çağrısı yapılmaz,
                         nötr skorlar döner (feature engineering testleri için uygun).
        """
        self.db = db_session

    async def get_scores(
        self,
        symbols: list[str],
        window_hours: int = 24,
        fast_window_hours: int = 4,
    ) -> dict[str, dict[str, float]]:
        """
        Semboller için duygu özelliklerini toplu döndürür.

        Returns:
            {
                "THYAO": {
                    "sentiment_24h" : float,  # [-1, +1] ağırlıklı ortalama
                    "sentiment_4h"  : float,  # son 4 saat (hızlı sinyal)
                    "news_count"    : float,  # normalize haber sayısı [0,1]
                }
            }
        """
        result: dict[str, dict[str, float]] = {}

        for symbol in symbols:
            if self.db is None:
                result[symbol] = self._neutral()
            else:
                try:
                    result[symbol] = await self._fetch_from_db(
                        symbol, window_hours, fast_window_hours
                    )
                except Exception as exc:
                    logger.warning(
                        "[FundamentalFeatures] %s DB sorgusu başarısız: %s", symbol, exc
                    )
                    result[symbol] = self._neutral()

        return result

    async def enrich_dataframe(
        self,
        df,  # pd.DataFrame
        symbol: str,
    ):
        """
        Tek sembol için DataFrame'e duygu sütunları ekler.

        Her satıra aynı duygu skoru eklenir (yayın modeli:
        24 saatlik pencere bar frekansından çok daha uzun).

        Returns:
            pd.DataFrame — 3 yeni sütun eklenmiş.
        """
        import pandas as pd

        scores = await self.get_scores([symbol])
        s = scores[symbol]

        df = df.copy()
        df["sentiment_24h"] = s["sentiment_24h"]
        df["sentiment_4h"]  = s["sentiment_4h"]
        df["news_count"]    = s["news_count"]

        return df

    # ------------------------------------------------------------------
    # Dahili metodlar
    # ------------------------------------------------------------------
    @staticmethod
    def _neutral() -> dict[str, float]:
        """DB yokken veya hata durumunda döndürülen nötr değerler."""
        return {
            "sentiment_24h": 0.0,
            "sentiment_4h":  0.0,
            "news_count":    0.0,
        }

    async def _fetch_from_db(
        self,
        symbol: str,
        window_hours: int,
        fast_window_hours: int,
    ) -> dict[str, float]:
        """
        SQLAlchemy ile ``news_impacts`` tablosunu sorgular.

        NewsImpact modeli:
            symbol, impact_score (-1..+1), published_at (datetime)
        """
        from sqlalchemy import select, func
        from ..models import NewsItem, NewsImpact  # type: ignore

        now = datetime.now(tz=timezone.utc)
        cutoff_24h = now - timedelta(hours=window_hours)
        cutoff_4h  = now - timedelta(hours=fast_window_hours)

        # 24 saatlik pencere
        q24 = (
            select(func.avg(NewsItem.sentiment_score), func.count())
            .join(NewsItem, NewsImpact.news_id == NewsItem.id)
            .where(NewsImpact.symbol == symbol.upper())
            .where(NewsItem.published_at >= cutoff_24h)
        )
        row24 = (await self.db.execute(q24)).one()
        avg_24h    = float(row24[0] or 0.0)
        news_count = int(row24[1] or 0)

        # 4 saatlik hızlı pencere
        q4h = (
            select(func.avg(NewsItem.sentiment_score))
            .join(NewsItem, NewsImpact.news_id == NewsItem.id)
            .where(NewsImpact.symbol == symbol.upper())
            .where(NewsItem.published_at >= cutoff_4h)
        )
        row4h  = (await self.db.execute(q4h)).one()
        avg_4h = float(row4h[0] or 0.0)

        # Haber sayısını [0, 1] aralığına normalize et
        # 10+ haber → 1.0 güven; 0 haber → 0.0
        normalized_count = min(news_count / 10.0, 1.0)

        return {
            "sentiment_24h": float(avg_24h),
            "sentiment_4h":  float(avg_4h),
            "news_count":    normalized_count,
        }


# ------------------------------------------------------------------
# CLI testi (DB olmadan nötr mod)
# ------------------------------------------------------------------
if __name__ == "__main__":
    import asyncio

    async def _test() -> None:
        ff = FundamentalFeatures(db_session=None)  # DB yok, nötr mod
        scores = await ff.get_scores(["THYAO", "AKBNK", "GARAN"])
        print("Duygu skorları (nötr mod — DB bağlantısı yok):")
        for sym, s in scores.items():
            print(f"  {sym}: {s}")

    asyncio.run(_test())
