"""
Teknik İndikatör Özellik Modülü.

pandas-ta kullanarak 25+ teknik gösterge hesaplar.
Tüm hesaplamalar vektörize edilmiştir (döngü yoktur).

Özellik Grupları:
    Trend      : EMA9, EMA21, MACD, MACD_signal, ADX14, DMP, DMN
    Momentum   : RSI14, Stoch_K, Stoch_D, CCI20, Williams_R14, ROC10
    Volatilite : BB_upper, BB_lower, BB_width, BB_pct, ATR14, NATR14
    Hacim      : OBV, VWAP, Volume_ratio (20 bar ortalamaya oranı)
    Fiyat      : Log_return, Price_vs_EMA9, Price_vs_EMA21

Toplam: ~27 özellik
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# pandas-ta yüklü değilse uyarı ver, gracefully degrade et
try:
    import pandas_ta as ta  # type: ignore
    _TA_AVAILABLE = True
except ImportError:
    logger.warning(
        "[TechnicalFeatures] pandas-ta bulunamadı. "
        "Lütfen: pip install pandas-ta"
    )
    _TA_AVAILABLE = False


class TechnicalFeatures:
    """
    OHLCV DataFrame'inden teknik indikatör özellik sütunları üretir.

    Kullanım:
        tf = TechnicalFeatures()
        features_df = tf.compute(ohlcv_df)
    """

    def __init__(self, dropna: bool = True) -> None:
        """
        Args:
            dropna: True ise indikatör ısınma periyodundan kaynaklanan
                    NaN satırlarını düşürür. Varsayılan True.
        """
        self.dropna = dropna

    # ------------------------------------------------------------------
    # Ana hesaplama metodu
    # ------------------------------------------------------------------
    def compute(self, df: pd.DataFrame, symbol: str = "") -> pd.DataFrame:
        """
        Ham OHLCV DataFrame'ini alır; orijinal sütunlar + indikatör
        sütunlarından oluşan genişletilmiş DataFrame döndürür.

        Args:
            df     : Sütunlar: open, high, low, close, volume.
                     Index: tz-aware DatetimeIndex.
            symbol : Log mesajları için.

        Returns:
            pd.DataFrame — indikatörler eklenmiş; eğer dropna=True
            ise NaN olan ilk satırlar düşürülmüştür.
        """
        if df.empty:
            logger.warning("[TechnicalFeatures] %s boş DataFrame geldi.", symbol)
            return df

        required = {"open", "high", "low", "close", "volume"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Eksik sütunlar: {missing}")

        if not _TA_AVAILABLE:
            logger.warning("[TechnicalFeatures] pandas-ta yok — temel özellikler hesaplanıyor.")
            return self._fallback_features(df)

        out = df.copy()

        # --- Trend ---
        out = self._add_trend(out)

        # --- Momentum ---
        out = self._add_momentum(out)

        # --- Volatilite ---
        out = self._add_volatility(out)

        # --- Hacim ---
        out = self._add_volume(out)

        # --- Fiyat türevleri ---
        out = self._add_price_derived(out)

        if self.dropna:
            before = len(out)
            out = out.dropna()
            dropped = before - len(out)
            if dropped > 0:
                logger.debug(
                    "[TechnicalFeatures] %s: %d satır ısınma periyodu nedeniyle düşürüldü.",
                    symbol, dropped,
                )

        logger.debug(
            "[TechnicalFeatures] %s: %d bar, %d özellik hesaplandı.",
            symbol, len(out), out.shape[1],
        )
        return out

    # ------------------------------------------------------------------
    # Özellik grupları
    # ------------------------------------------------------------------
    def _add_trend(self, df: pd.DataFrame) -> pd.DataFrame:
        # EMA
        df["ema_9"]  = ta.ema(df["close"], length=9)
        df["ema_21"] = ta.ema(df["close"], length=21)
        df["ema_50"] = ta.ema(df["close"], length=50)

        # MACD
        macd = ta.macd(df["close"], fast=12, slow=26, signal=9)
        if macd is not None and not macd.empty:
            df["macd"]        = macd.iloc[:, 0]   # MACD_12_26_9
            df["macd_signal"] = macd.iloc[:, 2]   # MACDs_12_26_9
            df["macd_hist"]   = macd.iloc[:, 1]   # MACDh_12_26_9

        # ADX
        adx = ta.adx(df["high"], df["low"], df["close"], length=14)
        if adx is not None and not adx.empty:
            df["adx"]  = adx.iloc[:, 0]   # ADX_14
            df["dmp"]  = adx.iloc[:, 1]   # DMP_14 (+ yön)
            df["dmn"]  = adx.iloc[:, 2]   # DMN_14 (- yön)

        return df

    def _add_momentum(self, df: pd.DataFrame) -> pd.DataFrame:
        # RSI
        df["rsi_14"] = ta.rsi(df["close"], length=14)

        # Stochastic
        stoch = ta.stoch(df["high"], df["low"], df["close"], k=14, d=3)
        if stoch is not None and not stoch.empty:
            df["stoch_k"] = stoch.iloc[:, 0]
            df["stoch_d"] = stoch.iloc[:, 1]

        # CCI
        df["cci_20"] = ta.cci(df["high"], df["low"], df["close"], length=20)

        # Williams %R
        df["williams_r"] = ta.willr(df["high"], df["low"], df["close"], length=14)

        # Rate of Change
        df["roc_10"] = ta.roc(df["close"], length=10)

        return df

    def _add_volatility(self, df: pd.DataFrame) -> pd.DataFrame:
        # Bollinger Bands
        bb = ta.bbands(df["close"], length=20, std=2.0)
        if bb is not None and not bb.empty:
            df["bb_lower"] = bb.iloc[:, 0]   # BBL_20_2.0
            df["bb_mid"]   = bb.iloc[:, 1]   # BBM_20_2.0
            df["bb_upper"] = bb.iloc[:, 2]   # BBU_20_2.0
            df["bb_width"] = bb.iloc[:, 3]   # BBB_20_2.0
            df["bb_pct"]   = bb.iloc[:, 4]   # BBP_20_2.0

        # ATR — hem ham hem normalize edilmiş
        df["atr_14"]  = ta.atr(df["high"], df["low"], df["close"], length=14)
        df["natr_14"] = ta.natr(df["high"], df["low"], df["close"], length=14)

        return df

    def _add_volume(self, df: pd.DataFrame) -> pd.DataFrame:
        # OBV
        df["obv"] = ta.obv(df["close"], df["volume"])

        # VWAP (pandas-ta VWAP gruplandırılmış gün bazlı çalışır)
        try:
            df["vwap"] = ta.vwap(df["high"], df["low"], df["close"], df["volume"])
        except Exception:
            # DatetimeIndex gerektiriyor; fallback: basit VWAP hesabı
            tp = (df["high"] + df["low"] + df["close"]) / 3
            df["vwap"] = (tp * df["volume"]).cumsum() / df["volume"].cumsum()

        # Hacim oranı: son hacim / 20 bar ortalaması
        vol_ma20 = df["volume"].rolling(20).mean()
        df["volume_ratio"] = df["volume"] / vol_ma20.replace(0, np.nan)

        return df

    def _add_price_derived(self, df: pd.DataFrame) -> pd.DataFrame:
        # Log getiri
        df["log_return"] = np.log(df["close"] / df["close"].shift(1))

        # Kapanışın EMA'ya uzaklığı (normalize)
        if "ema_9" in df.columns:
            df["price_vs_ema9"]  = (df["close"] - df["ema_9"])  / df["ema_9"]
        if "ema_21" in df.columns:
            df["price_vs_ema21"] = (df["close"] - df["ema_21"]) / df["ema_21"]

        # Bar içi range (normalize)
        df["intrabar_range"] = (df["high"] - df["low"]) / df["close"]

        return df

    # ------------------------------------------------------------------
    # Fallback (pandas-ta yoksa)
    # ------------------------------------------------------------------
    def _fallback_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """pandas-ta olmadan minimal özellik hesabı."""
        out = df.copy()
        out["log_return"]   = np.log(out["close"] / out["close"].shift(1))
        out["ema_9"]        = out["close"].ewm(span=9, adjust=False).mean()
        out["ema_21"]       = out["close"].ewm(span=21, adjust=False).mean()
        out["price_vs_ema9"] = (out["close"] - out["ema_9"]) / out["ema_9"]

        # Basit RSI
        delta = out["close"].diff()
        gain  = delta.clip(lower=0).rolling(14).mean()
        loss  = (-delta.clip(upper=0)).rolling(14).mean()
        rs    = gain / loss.replace(0, np.nan)
        out["rsi_14"] = 100 - (100 / (1 + rs))

        if self.dropna:
            out = out.dropna()
        return out

    # ------------------------------------------------------------------
    # Özellik adları
    # ------------------------------------------------------------------
    @property
    def feature_names(self) -> list[str]:
        """Model girdisine dahil edilecek özellik sütun adları."""
        return [
            # Trend
            "ema_9", "ema_21", "ema_50",
            "macd", "macd_signal", "macd_hist",
            "adx", "dmp", "dmn",
            # Momentum
            "rsi_14", "stoch_k", "stoch_d",
            "cci_20", "williams_r", "roc_10",
            # Volatilite
            "bb_lower", "bb_mid", "bb_upper", "bb_width", "bb_pct",
            "atr_14", "natr_14",
            # Hacim
            "obv", "vwap", "volume_ratio",
            # Fiyat türevleri
            "log_return", "price_vs_ema9", "price_vs_ema21",
            "intrabar_range",
        ]


# ------------------------------------------------------------------
# CLI testi
# ------------------------------------------------------------------
if __name__ == "__main__":
    import asyncio, sys
    sys.path.insert(0, ".")
    from app.data_pipeline.providers.yfinance_provider import YFinanceProvider

    async def _test() -> None:
        provider = YFinanceProvider()
        df = await provider.get_ohlcv("THYAO", "15m")
        print(f"Ham: {len(df)} bar, {df.shape[1]} sutun")

        tf = TechnicalFeatures()
        feat_df = tf.compute(df, symbol="THYAO")
        print(f"Ozellik: {len(feat_df)} bar, {feat_df.shape[1]} sutun")
        print("\nOzellik listesi:")
        print([c for c in feat_df.columns if c not in df.columns])
        print(feat_df.tail(2))

    asyncio.run(_test())
