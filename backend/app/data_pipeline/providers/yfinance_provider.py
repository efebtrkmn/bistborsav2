"""
YFinance OHLCV Sağlayıcı — BIST 100 için ana veri kaynağı.

Özellikler:
    - yfinance üzerinden 15 dakikalık BIST verisi çeker (15 dk gecikmeli).
    - asyncio.to_thread ile asenkron sarmalama (event loop bloklanmaz).
    - '.IS' takısını otomatik ekler/kaldırır.
    - Seans filtresi: yalnızca 10:00–17:55 UTC+3 saatleri arasındaki barları döndürür.
    - Toplu çekme: download() ile 100 hissesi tek seferde çekilir (verimli).
    - Circuit breaker: 3 ardışık hata sonrası geçici devre dışı bırakma.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
import yfinance as yf

from .base_provider import AsyncOHLCVProvider
from ..bist100_symbols import to_yfinance, to_bist, BIST100_YF

logger = logging.getLogger(__name__)

# BIST seans saatleri (UTC+3 = UTC+3 → UTC'ye çevrilmiş)
_BIST_OPEN_UTC_HOUR = 7   # 10:00 TRT = 07:00 UTC
_BIST_CLOSE_UTC_HOUR = 15  # 18:00 TRT = 15:00 UTC


def _filter_session_hours(df: pd.DataFrame) -> pd.DataFrame:
    """
    DataFrame'den BIST seans saatleri dışındaki barları filtreler.
    İndex UTC tz-aware olmalıdır.
    """
    if df.empty:
        return df
    # UTC'ye normalize et
    idx = df.index
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    mask = (idx.hour >= _BIST_OPEN_UTC_HOUR) & (idx.hour < _BIST_CLOSE_UTC_HOUR)
    return df[mask]


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Sütun isimlerini küçük harfe normalize eder."""
    df.columns = [c.lower() if isinstance(c, str) else c[0].lower() for c in df.columns]
    return df


class YFinanceProvider(AsyncOHLCVProvider):
    """
    yfinance tabanlı OHLCV sağlayıcı.

    Kullanım:
        provider = YFinanceProvider()
        df = await provider.get_ohlcv("THYAO", "15m", start, end)
        latest = await provider.get_latest("THYAO")
    """

    def __init__(self, filter_session: bool = True, timeout: int = 30) -> None:
        """
        Args:
            filter_session : True ise sadece BIST seans barlarını döndürür.
            timeout        : yfinance HTTP timeout süresi (saniye).
        """
        self.filter_session = filter_session
        self.timeout = timeout
        self._error_count: dict[str, int] = {}  # sembol bazlı hata sayacı
        self._disabled: set[str] = set()        # devre dışı semboller

    # ------------------------------------------------------------------
    # Yardımcı metodlar
    # ------------------------------------------------------------------
    def _check_disabled(self, symbol: str) -> None:
        bist = to_bist(symbol)
        if bist in self._disabled:
            raise RuntimeError(
                f"{bist} geçici olarak devre dışı (3 ardışık hata). "
                "reset_errors() ile sıfırlayın."
            )

    def _register_error(self, symbol: str) -> None:
        bist = to_bist(symbol)
        self._error_count[bist] = self._error_count.get(bist, 0) + 1
        if self._error_count[bist] >= 3:
            self._disabled.add(bist)
            logger.warning(
                "[YFinanceProvider] %s 3 ardışık hata sonrası devre dışı bırakıldı.", bist
            )

    def _register_success(self, symbol: str) -> None:
        bist = to_bist(symbol)
        self._error_count.pop(bist, None)

    def reset_errors(self, symbol: Optional[str] = None) -> None:
        """Hata sayaçlarını ve devre dışı listesini sıfırlar."""
        if symbol:
            bist = to_bist(symbol)
            self._error_count.pop(bist, None)
            self._disabled.discard(bist)
        else:
            self._error_count.clear()
            self._disabled.clear()

    # ------------------------------------------------------------------
    # Temel sağlayıcı arayüzü
    # ------------------------------------------------------------------
    async def get_ohlcv(
        self,
        symbol: str,
        interval: str = "15m",
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """
        Tek sembol için OHLCV verisi çeker.

        Args:
            symbol   : BIST ('THYAO') veya yfinance ('THYAO.IS') formatı.
            interval : '15m', '1h', '1d' vb.
            start    : Başlangıç (None ise son 5 gün).
            end      : Bitiş (None ise şu an).

        Returns:
            DataFrame: sütunlar=open,high,low,close,volume; index=UTC DatetimeIndex
        """
        yf_symbol = to_yfinance(symbol)
        self._check_disabled(symbol)

        def _fetch() -> pd.DataFrame:
            period = None
            if start is None:
                period = "5d"
            ticker = yf.Ticker(yf_symbol)
            if period:
                df = ticker.history(interval=interval, period=period)
            else:
                df = ticker.history(interval=interval, start=start, end=end)
            return df

        try:
            df: pd.DataFrame = await asyncio.to_thread(_fetch)
        except Exception as exc:
            self._register_error(symbol)
            logger.error("[YFinanceProvider] %s veri çekme hatası: %s", yf_symbol, exc)
            raise

        if df.empty:
            logger.warning("[YFinanceProvider] %s için veri dönmedi.", yf_symbol)
            self._register_error(symbol)
            return pd.DataFrame()

        df = _normalize_columns(df)
        # Gerekli sütunları seç
        cols = [c for c in ("open", "high", "low", "close", "volume") if c in df.columns]
        df = df[cols]

        if self.filter_session:
            df = _filter_session_hours(df)

        self._register_success(symbol)
        logger.debug("[YFinanceProvider] %s → %d bar döndü.", yf_symbol, len(df))
        return df

    async def get_latest(self, symbol: str, interval: str = "15m") -> pd.Series:
        """
        Sembolün en güncel tamamlanmış barını döndürür.

        Returns:
            pd.Series: open, high, low, close, volume
        """
        df = await self.get_ohlcv(symbol, interval)
        if df.empty:
            raise ValueError(f"{symbol} için güncel veri alınamadı.")
        return df.iloc[-1]

    async def get_bulk_latest(
        self,
        symbols: Optional[list[str]] = None,
        interval: str = "15m",
    ) -> pd.DataFrame:
        """
        BIST 100 hisselerinin tamamı (veya verilen liste) için
        son barı tek bir yf.download() çağrısıyla toplu çeker.

        Returns:
            DataFrame: MultiIndex sütunlar flatten edilmiş,
                       index=semboller, columns=open,high,low,close,volume
        """
        if symbols is None:
            symbols = BIST100_YF
        else:
            symbols = [to_yfinance(s) for s in symbols]

        def _bulk_fetch() -> pd.DataFrame:
            # group_by="ticker" her hissenin OHLCV'sini ayrı tutar
            return yf.download(
                tickers=symbols,
                interval=interval,
                period="2d",       # son 2 gün yeterli (son bar için)
                group_by="ticker",
                auto_adjust=True,
                threads=True,      # paralel HTTP istekleri
                progress=False,
            )

        try:
            raw: pd.DataFrame = await asyncio.to_thread(_bulk_fetch)
        except Exception as exc:
            logger.error("[YFinanceProvider] Toplu çekme hatası: %s", exc)
            raise

        if raw.empty:
            logger.warning("[YFinanceProvider] Toplu çekme boş döndü.")
            return pd.DataFrame()

        # Her hisse için son barı çıkar
        records = []
        for yf_sym in symbols:
            try:
                if yf_sym in raw.columns.get_level_values(0):
                    sub = raw[yf_sym].dropna(how="all")
                elif to_bist(yf_sym) in raw.columns.get_level_values(0):
                    sub = raw[to_bist(yf_sym)].dropna(how="all")
                else:
                    continue

                if sub.empty:
                    continue

                sub.columns = [c.lower() for c in sub.columns]
                if self.filter_session:
                    sub = _filter_session_hours(sub)
                if not sub.empty:
                    row = sub.iloc[-1].copy()
                    row.name = to_bist(yf_sym)
                    records.append(row)
            except Exception as exc:
                logger.warning("[YFinanceProvider] %s toplu parse hatası: %s", yf_sym, exc)

        if not records:
            return pd.DataFrame()

        result = pd.DataFrame(records)
        result.index.name = "symbol"
        return result

    async def health_check(self) -> bool:
        """THYAO üzerinden bağlantı testi."""
        try:
            df = await self.get_ohlcv("THYAO", "15m")
            return not df.empty
        except Exception:
            return False


# ------------------------------------------------------------------
# CLI test (python -m app.data_pipeline.providers.yfinance_provider)
# ------------------------------------------------------------------
if __name__ == "__main__":
    import asyncio

    async def _test() -> None:
        provider = YFinanceProvider()

        print("=== Tekli çekme: THYAO ===")
        df = await provider.get_ohlcv("THYAO", "15m")
        print(df.tail())

        print("\n=== Son bar: THYAO ===")
        latest = await provider.get_latest("THYAO")
        print(latest)

        print("\n=== Sağlık kontrolü ===")
        ok = await provider.health_check()
        print("Bağlantı:", "OK" if ok else "HATA")

    asyncio.run(_test())
