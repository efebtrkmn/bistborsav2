"""
Veri sağlayıcıları paketi.

Mevcut sağlayıcılar:
    YFinanceProvider : yfinance üzerinden 15 dk gecikmeli BIST OHLCV verisi.
                       Paper trading aşaması için birincil sağlayıcı.

Yeni sağlayıcı eklemek için:
    1. base_provider.AsyncOHLCVProvider'ı miras alın.
    2. get_ohlcv() metodunu implemente edin.
    3. Bu dosyada dışa aktarın.
"""
from .base_provider import AsyncOHLCVProvider
from .yfinance_provider import YFinanceProvider

__all__ = ["AsyncOHLCVProvider", "YFinanceProvider"]
