"""
Soyut OHLCV veri sağlayıcı temel sınıfı.

Tüm sağlayıcılar bu sınıftan türetilmeli ve
get_ohlcv() metodu implemente edilmelidir.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

import pandas as pd


class AsyncOHLCVProvider(ABC):
    """
    Asenkron OHLCV veri sağlayıcı sözleşmesi.

    Alt sınıflar:
        - YFinanceProvider  : yfinance üzerinden 15 dk gecikmeli BIST verisi

    Döndürülen DataFrame sütunları (küçük harf, zorunlu):
        open, high, low, close, volume

    Index: UTC tabanlı DatetimeIndex (tz-aware).
    """

    @abstractmethod
    async def get_ohlcv(
        self,
        symbol: str,
        interval: str,
        start: datetime,
        end: datetime,
    ) -> pd.DataFrame:
        """
        Belirtilen sembol için OHLCV verisi döndürür.

        Args:
            symbol   : BIST sembolü — sağlayıcıya göre format farklılık
                       gösterebilir (örn. 'THYAO' veya 'THYAO.IS').
            interval : Zaman aralığı ('15m', '1h', '1d' vb.)
            start    : Başlangıç tarihi (tz-aware UTC önerilir)
            end      : Bitiş tarihi (tz-aware UTC önerilir)

        Returns:
            pd.DataFrame ile sütunlar: open, high, low, close, volume
            Index: UTC tz-aware DatetimeIndex
        """

    @abstractmethod
    async def get_latest(self, symbol: str, interval: str = "15m") -> pd.Series:
        """
        Sembolün en güncel tamamlanmış barını döndürür.

        Returns:
            pd.Series: open, high, low, close, volume + name=timestamp
        """

    async def health_check(self) -> bool:
        """
        Sağlayıcı erişilebilirliğini kontrol eder.
        Alt sınıflar override edebilir; varsayılan True döner.
        """
        return True
