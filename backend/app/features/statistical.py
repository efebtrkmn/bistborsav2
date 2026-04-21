"""
İstatistiksel Özellik Modülü.

Teknik indikatörlerin tamamlayıcısı olarak:
    - Gecikmeli log-getiri değişkenleri     (t-1 ... t-10)
    - Kayan pencere istatistikleri           (varyans, çarpıklık, basıklık)
    - Fiyat momentumu                        (çeşitli periyotlarda return)
    - Volatilite rejimleri                   (ATR normalize kayan ort.)
    - Özgün BIST özellikleri                 (limit-up/down yakınlığı, yüksek-düşük aralığı)

Bu özellikler, LSTM'in sekans bağlamını desteklemek ve XGBoost'a
ek sinyal sağlamak amacıyla hesaplanır.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats  # type: ignore

logger = logging.getLogger(__name__)

# SciPy yoksa gracefully degrade
try:
    from scipy import stats as _scipy_stats
    _SCIPY_AVAILABLE = True
except ImportError:
    _SCIPY_AVAILABLE = False
    logger.warning("[StatisticalFeatures] scipy bulunamadı. Çarpıklık/basıklık atlanacak.")


class StatisticalFeatures:
    """
    OHLCV + teknik indikatör DataFrame'ine istatistiksel özellikler ekler.

    Kullanım:
        sf = StatisticalFeatures(lags=10, rolling_windows=[10, 20, 30])
        enriched_df = sf.compute(tech_df)
    """

    def __init__(
        self,
        lags: int = 10,
        rolling_windows: Optional[list[int]] = None,
        bist_limit_pct: float = 0.10,  # BIST günlük devre kesici eşiği (%10)
    ) -> None:
        """
        Args:
            lags             : Kaç bar geriye gecikmeli getiri eklenecek.
            rolling_windows  : Kayan istatistik pencere boyutları (bar).
            bist_limit_pct   : BIST devre kesici eşiği (fiyat limitine yakınlık özelliği için).
        """
        self.lags = lags
        self.rolling_windows = rolling_windows or [10, 20, 30]
        self.bist_limit_pct = bist_limit_pct

    def compute(self, df: pd.DataFrame, symbol: str = "") -> pd.DataFrame:
        """
        Özellikler ekler ve genişletilmiş DataFrame döndürür.

        Args:
            df     : OHLCV + teknik indikatör sütunlarını içeren DataFrame.
                     'close' ve 'log_return' sütunları zorunludur.
            symbol : Log için.

        Returns:
            pd.DataFrame — istatistiksel özellikler eklenmiş.
        """
        if df.empty:
            return df

        if "close" not in df.columns:
            raise ValueError("'close' sütunu zorunludur.")

        out = df.copy()

        # log_return yoksa hesapla
        if "log_return" not in out.columns:
            out["log_return"] = np.log(out["close"] / out["close"].shift(1))

        out = self._add_lagged_returns(out)
        out = self._add_rolling_stats(out)
        out = self._add_return_windows(out)
        out = self._add_volatility_regime(out)
        out = self._add_bist_features(out)

        logger.debug(
            "[StatisticalFeatures] %s: %d özellik eklendi.",
            symbol,
            out.shape[1] - df.shape[1],
        )
        return out

    # ------------------------------------------------------------------
    # Gecikmeli getiriler
    # ------------------------------------------------------------------
    def _add_lagged_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """log_return t-1 ... t-{lags} gecikmeli değişkenleri."""
        for lag in range(1, self.lags + 1):
            df[f"ret_lag_{lag}"] = df["log_return"].shift(lag)
        return df

    # ------------------------------------------------------------------
    # Kayan pencere istatistikleri
    # ------------------------------------------------------------------
    def _add_rolling_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Her pencere için:
            - Kayan varyans (realized volatility)
            - Çarpıklık (skewness)
            - Basıklık (kurtosis)
        """
        ret = df["log_return"]

        for w in self.rolling_windows:
            df[f"rv_{w}"]  = ret.rolling(w).std() * np.sqrt(252 * 26)  # yıllık. 26 bar/gün
            df[f"var_{w}"] = ret.rolling(w).var()

            if _SCIPY_AVAILABLE:
                df[f"skew_{w}"] = ret.rolling(w).apply(
                    lambda x: float(stats.skew(x, nan_policy="omit")), raw=True
                )
                df[f"kurt_{w}"] = ret.rolling(w).apply(
                    lambda x: float(stats.kurtosis(x, nan_policy="omit")), raw=True
                )

        return df

    # ------------------------------------------------------------------
    # Çok periyotlu getiri
    # ------------------------------------------------------------------
    def _add_return_windows(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Farklı pencere boyutlarında kümülatif log-getiri.
        Örn. ret_5 = log(close_t / close_{t-5})
        """
        for w in [5, 10, 20]:
            df[f"ret_{w}"] = np.log(df["close"] / df["close"].shift(w))
        return df

    # ------------------------------------------------------------------
    # Volatilite rejimi
    # ------------------------------------------------------------------
    def _add_volatility_regime(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        ATR14 kayan ortalamasına göre volatilite rejim skoru:
            - atr_ratio: güncel ATR / 20 bar ATR ortalaması
            - high_vol_regime: atr_ratio > 1.5 ise 1 (yüksek volatilite)
        """
        if "atr_14" in df.columns:
            atr_ma = df["atr_14"].rolling(20).mean()
            df["atr_ratio"]        = df["atr_14"] / atr_ma.replace(0, np.nan)
            df["high_vol_regime"]  = (df["atr_ratio"] > 1.5).astype(int)
        return df

    # ------------------------------------------------------------------
    # BIST özgü özellikler
    # ------------------------------------------------------------------
    def _add_bist_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        BIST'e özgü özellikler:
            - seans_progress: Bar'ın seans içindeki konumu [0,1]
                              (öğleden sonra hacim artışı pattern'ı için)
            - open_gap: Gün başında fiyat farkı (bir önceki kapanışa göre).
        """
        idx = df.index
        if hasattr(idx, "hour"):
            try:
                local_idx = idx.tz_convert("Europe/Istanbul")
            except Exception:
                local_idx = idx
            # Index'i numpy'a çevirip hesapla (clip Index'te yok)
            hours   = np.array(local_idx.hour, dtype=float)
            minutes = np.array(local_idx.minute, dtype=float)
            session_minute = (hours - 10) * 60 + minutes
            progress = session_minute / (8 * 60)
            progress = np.clip(progress, 0, 1)
            df["seans_progress"] = progress

        # Açılış boşluğu (gap)
        df["open_gap"] = (df["open"] - df["close"].shift(1)) / df["close"].shift(1)

        return df


# ------------------------------------------------------------------
# CLI testi
# ------------------------------------------------------------------
if __name__ == "__main__":
    import asyncio, sys
    sys.path.insert(0, ".")
    from app.data_pipeline.providers.yfinance_provider import YFinanceProvider
    from app.features.technical import TechnicalFeatures

    async def _test() -> None:
        provider = YFinanceProvider()
        df = await provider.get_ohlcv("THYAO", "15m")

        tf = TechnicalFeatures()
        tech_df = tf.compute(df, symbol="THYAO")

        sf = StatisticalFeatures()
        full_df = sf.compute(tech_df, symbol="THYAO")

        print(f"Toplam sutun: {full_df.shape[1]}")
        stat_cols = [c for c in full_df.columns if c not in tech_df.columns]
        print(f"Istatistiksel ozellikler ({len(stat_cols)}): {stat_cols}")
        print(full_df.dropna().tail(2))

    asyncio.run(_test())
