"""
Price Provider — ML Geçişi Adaptörü.

Bu modül, eski ``UzmanparaScraper`` tabanlı fiyat sistemini
``YFinanceProvider`` üzerine taşıyan uyumluluk katmanıdır.

Eski arayüz (``get_price(symbol)``) korunmuştur — sistemdeki tüm
``impact.py``, ``ingestion.py`` vb. çağrılar kırılmadan çalışmaya
devam eder. Dahili olarak artık gerçek OHLCV verisinin son kapanışı
döndürülmektedir.

Mimari Not:
    get_price()   → anlık "son kapanış" fiyatı — eski sistemle uyumlu.
    YFinanceProvider.get_ohlcv() → ML pipeline için tam OHLCV DataFrame.

DEĞİŞİKLİK KAYDI (Nisan 2026):
    - UzmanparaScraper (uzmanpara.milliyet.com.tr scraper) devre dışı bırakıldı.
    - YFinanceProvider ana sağlayıcı olarak atandı.
    - Eski arayüz (BasePriceProvider, get_default_provider) korundu.
"""
from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Eski arayüz — geriye dönük uyumluluk için korundu
# ---------------------------------------------------------------------------

class BasePriceProvider(ABC):
    """Fiyat sağlayıcı soyut temel sınıfı (değişmedi)."""

    @abstractmethod
    async def get_price(self, symbol: str) -> Optional[float]:
        """Sembol için en güncel fiyatı döndürür; alınamazsa None."""


class NoopPriceProvider(BasePriceProvider):
    """Test ortamında kullanılır; her zaman None döner."""

    async def get_price(self, symbol: str) -> Optional[float]:
        return None


# ---------------------------------------------------------------------------
# YFinance tabanlı yeni sağlayıcı (eski arayüzle uyumlu)
# ---------------------------------------------------------------------------

class YFinancePriceProvider(BasePriceProvider):
    """
    YFinanceProvider üzerine sarılmış, eski ``get_price()`` arayüzüyle uyumlu
    fiyat sağlayıcısı.

    Her sembol için yalnızca ``close`` sütununun son değeri döndürülür.
    ML pipeline için tam OHLCV verisi ``YFinanceProvider.get_ohlcv()``
    üzerinden alınmalıdır.
    """

    def __init__(self) -> None:
        # Lazy import — modül yüklendiğinde NumPy/yfinance start etmez
        from ..data_pipeline.providers.yfinance_provider import YFinanceProvider as _YFP
        self._provider = _YFP()
        self._cache: dict[str, float] = {}

    async def get_price(self, symbol: str) -> Optional[float]:
        """
        Sembolün son 15 dakikalık kapanış fiyatını döndürür.
        Önbellekte varsa (aynı event-loop turu) doğrudan döner.
        """
        key = symbol.strip().upper()
        if key in self._cache:
            return self._cache[key]

        try:
            latest = await self._provider.get_latest(key, interval="15m")
            price = float(latest["close"])
            self._cache[key] = price
            return price
        except Exception as exc:
            logger.warning("[PriceProvider] %s fiyatı alınamadı: %s", key, exc)
            return None

    def clear_cache(self) -> None:
        """Her seans başında önbelleği temizle."""
        self._cache.clear()


# ---------------------------------------------------------------------------
# DEVRE DIŞI — Eski scraper (referans için saklandı, çalıştırılmıyor)
# ---------------------------------------------------------------------------

class _DeprecatedUzmanparaScraper(BasePriceProvider):
    """
    [DEVRE DIŞI] uzmanpara.milliyet.com.tr scraper.

    Nisan 2026 itibarıyla YFinancePriceProvider ile değiştirildi.
    Bu sınıf yalnızca git geçmişi için referans olarak bırakıldı;
    üretim ortamında kullanılmamalıdır.
    """

    async def get_price(self, symbol: str) -> Optional[float]:
        raise NotImplementedError(
            "UzmanparaScraper devre dışı bırakıldı. "
            "Lütfen YFinancePriceProvider kullanın."
        )


# ---------------------------------------------------------------------------
# Singleton yönetimi (eski API ile uyumlu)
# ---------------------------------------------------------------------------

_default_provider: Optional[BasePriceProvider] = None


def get_default_provider() -> BasePriceProvider:
    """
    Modül düzeyinde singleton fiyat sağlayıcısını döndürür.
    Artık varsayılan olarak ``YFinancePriceProvider`` kullanılır.
    """
    global _default_provider
    if _default_provider is None:
        _default_provider = YFinancePriceProvider()
    return _default_provider


def set_default_provider(provider: BasePriceProvider) -> None:
    """
    Varsayılan sağlayıcıyı değiştirir (test ve ileride aracı kurum
    entegrasyonu için kullanılacak).
    """
    global _default_provider
    _default_provider = provider
    logger.info("[PriceProvider] Sağlayıcı değiştirildi: %s", type(provider).__name__)


# ---------------------------------------------------------------------------
# CLI testi
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

    async def _test() -> None:
        provider = get_default_provider()
        for sym in ("THYAO", "AKBNK", "GARAN", "FROTO", "KCHOL"):
            price = await provider.get_price(sym)
            print(f"{sym:10s}  {price:.2f} TL" if price else f"{sym:10s}  ALINAMADI")

    asyncio.run(_test())
