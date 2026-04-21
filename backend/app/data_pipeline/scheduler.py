"""
Veri Zamanlayıcısı — BIST seans saatlerinde periyodik veri çekme.

APScheduler üzerinde çalışır; her 15 dakikada bir:
    1. YFinanceProvider üzerinden BIST 100 barlarını çeker.
    2. DataCleaner üzerinden temizler.
    3. Bellek içi son-bar cache'ini günceller (diğer modüller buradan okur).
    4. Opsiyonel callback'leri tetikler (örn. feature pipeline, OMS).

Entegrasyon:
    FastAPI app.on_event("startup") içinde DataScheduler.start() çağrılır.
    app.on_event("shutdown") içinde DataScheduler.stop() çağrılır.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone, time as dt_time
from typing import Callable, Awaitable, Optional

import pandas as pd
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from .providers.yfinance_provider import YFinanceProvider
from .cleaner import DataCleaner
from .bist100_symbols import BIST100_SYMBOLS, BIST100_YF

logger = logging.getLogger(__name__)

# BIST seans: 10:00–18:00 Istanbul (UTC+3)
# UTC karşılığı: 07:00–15:00
_BIST_TZ = "Europe/Istanbul"
_SESSION_START = dt_time(10, 0)
_SESSION_END   = dt_time(18, 0)


def _is_session_active() -> bool:
    """Şu anki Istanbul saatinin BIST seans aralığında olup olmadığını döndürür."""
    try:
        import zoneinfo
        tz = zoneinfo.ZoneInfo(_BIST_TZ)
    except ImportError:
        import pytz
        tz = pytz.timezone(_BIST_TZ)

    now_local = datetime.now(tz=tz).time()
    return _SESSION_START <= now_local <= _SESSION_END


# Callback type: async fonksiyon, son bar DataFrame'ini alır
BarCallback = Callable[[pd.DataFrame], Awaitable[None]]


class DataScheduler:
    """
    BIST 100 için periyodik veri çekme zamanlayıcısı.

    Attributes:
        latest_bars  : {sembol (BIST): en son temiz bar (pd.Series)} cache'i
        last_update  : Son başarılı güncelleme zamanı (UTC)
        is_running   : Zamanlayıcının aktif olup olmadığı

    Kullanım:
        scheduler = DataScheduler()
        scheduler.add_callback(my_async_handler)
        scheduler.start()
        # ...
        scheduler.stop()
    """

    def __init__(
        self,
        symbols: Optional[list[str]] = None,
        interval_minutes: int = 15,
        provider: Optional[YFinanceProvider] = None,
        cleaner: Optional[DataCleaner] = None,
    ) -> None:
        """
        Args:
            symbols            : Ham BIST sembol listesi. None ise BIST 100 kullanılır.
            interval_minutes   : Bar periyodu (dakika). Varsayılan 15.
            provider           : YFinanceProvider örneği. None ise yeni oluşturulur.
            cleaner            : DataCleaner örneği. None ise yeni oluşturulur.
        """
        self.symbols = symbols or BIST100_SYMBOLS
        self.interval_minutes = interval_minutes
        self.provider = provider or YFinanceProvider()
        self.cleaner = cleaner or DataCleaner()

        # Bellek cache'i: {bist_sembol: pd.Series}
        self.latest_bars: dict[str, pd.Series] = {}
        self.last_update: Optional[datetime] = None
        self.is_running: bool = False

        # Yeni bar geldiğinde tetiklenecek async callback listesi
        self._callbacks: list[BarCallback] = []

        # APScheduler (asyncio eventloop'u kullanır)
        self._scheduler = AsyncIOScheduler(timezone=_BIST_TZ)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def add_callback(self, callback: BarCallback) -> None:
        """
        Her yeni bar güncellemesinde çağrılacak async fonksiyon ekler.
        callback imzası: async def handler(bars: pd.DataFrame) -> None
        """
        self._callbacks.append(callback)
        logger.info("[Scheduler] Callback eklendi: %s", callback.__name__)

    def start(self) -> None:
        """Zamanlayıcıyı başlatır. FastAPI startup event'inde çağrılmalı."""
        if self.is_running:
            logger.warning("[Scheduler] Zaten çalışıyor.")
            return

        # Her 15 dakikada bir, saat :00, :15, :30, :45 — seans içinde
        trigger = CronTrigger(
            minute=f"*/{self.interval_minutes}",
            hour="10-17",          # Istanbul 10:00–17:xx (son bar 17:45)
            day_of_week="mon-fri", # Hafta içi
            timezone=_BIST_TZ,
        )
        self._scheduler.add_job(
            self._fetch_and_notify,
            trigger=trigger,
            id="bist_bar_fetch",
            name="BIST Bar Fetch",
            replace_existing=True,
            misfire_grace_time=60,  # 1 dk gecikmeye tolerans
        )
        self._scheduler.start()
        self.is_running = True
        logger.info("[Scheduler] Başlatıldı — her %d dakikada bir veri çekilecek.", self.interval_minutes)

    def stop(self) -> None:
        """Zamanlayıcıyı durdurur. FastAPI shutdown event'inde çağrılmalı."""
        if self._scheduler.running:
            self._scheduler.shutdown(wait=False)
        self.is_running = False
        logger.info("[Scheduler] Durduruldu.")

    def get_latest(self, symbol: str) -> Optional[pd.Series]:
        """
        Belirtilen sembolün önbellekteki son barını döndürür.
        Sembol yoksa (henüz güncellenmemişse) None döner.
        """
        return self.latest_bars.get(symbol.strip().upper())

    async def fetch_now(self) -> pd.DataFrame:
        """
        Zamanlamayı beklemeden anlık veri çeker.
        Test ve başlangıç için kullanışlı.
        """
        return await self._fetch_and_notify()

    # ------------------------------------------------------------------
    # Dahili metodlar
    # ------------------------------------------------------------------
    async def _fetch_and_notify(self) -> pd.DataFrame:
        """Veri çekme + temizleme + cache güncelleme + callback tetikleme."""
        if not _is_session_active():
            logger.debug("[Scheduler] Seans dışı, veri çekilmiyor.")
            return pd.DataFrame()

        logger.info("[Scheduler] Bar çekiliyor — %s", datetime.now(_tz_utc()).isoformat())

        try:
            bulk_df = await self.provider.get_bulk_latest(
                symbols=self.symbols,
                interval=f"{self.interval_minutes}m",
            )
        except Exception as exc:
            logger.error("[Scheduler] Veri çekme hatası: %s", exc)
            return pd.DataFrame()

        if bulk_df.empty:
            logger.warning("[Scheduler] Boş DataFrame döndü.")
            return pd.DataFrame()

        # Cache'i güncelle
        for symbol in bulk_df.index:
            self.latest_bars[symbol] = bulk_df.loc[symbol]

        self.last_update = datetime.now(tz=timezone.utc)
        logger.info("[Scheduler] %d sembol güncellendi.", len(bulk_df))

        # Callback'leri tetikle (paralel)
        if self._callbacks:
            await asyncio.gather(
                *[cb(bulk_df) for cb in self._callbacks],
                return_exceptions=True,
            )

        return bulk_df


def _tz_utc():
    return timezone.utc


# ------------------------------------------------------------------
# CLI testi
# ------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    async def _test_callback(bars: pd.DataFrame) -> None:
        print(f"[Callback] {len(bars)} sembol güncellendi")

    async def _test() -> None:
        sched = DataScheduler(symbols=["THYAO", "AKBNK", "GARAN"])
        sched.add_callback(_test_callback)
        print("Anlık veri çekme testi...")
        bars = await sched.fetch_now()
        print(bars)

    asyncio.run(_test())
