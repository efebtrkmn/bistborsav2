"""
Veri Temizleme Modülü — OHLCV DataFrame'leri için kalite kontrol araçları.

Fonksiyonlar:
    forward_fill()     : Eksik tikleri son bilinen fiyatla doldurur.
    remove_outliers()  : 5 sigma dışındaki anlık fiyat anomalilerini temizler.
    validate_ohlcv()   : Mantık hatalarını tespit eder (high < low, negatif hacim vb.)
    clean()            : Tüm temizleme adımlarını sırayla uygular (pipeline kolaylığı).
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def forward_fill(
    df: pd.DataFrame,
    max_gap: int = 5,
    symbol: str = "",
) -> pd.DataFrame:
    """
    Eksik barları forward-fill ile doldurur — BIST seans aralarında (lunch, devre dışı)
    oluşan boşluklar için zorunludur.

    Args:
        df      : OHLCV DataFrame (DatetimeIndex).
        max_gap : Ardışık kaç eksik bar doldurulabilir? Bu sınırı aşarsa
                  uyarı verilir (büyük boşluklar olağandışı durumlara işaret eder).
        symbol  : Log mesajları için sembol adı.

    Returns:
        Doldurulmuş DataFrame.
    """
    if df.empty:
        return df

    # Kaç NaN var? Logla
    nan_count = df.isnull().any(axis=1).sum()
    if nan_count > 0:
        logger.debug("[Cleaner] %s → %d eksik bar bulundu, forward-fill uygulanıyor.", symbol, nan_count)

    filled = df.ffill(limit=max_gap)

    # max_gap'i aşan ardışık boşluklar kalan NaN olarak görünür → düşür
    remaining = filled.isnull().any(axis=1).sum()
    if remaining > 0:
        logger.warning(
            "[Cleaner] %s → %d bar hâlâ boş (max_gap=%d aşıldı), düşürülüyor.",
            symbol, remaining, max_gap,
        )
        filled = filled.dropna()

    return filled


def remove_outliers(
    df: pd.DataFrame,
    sigma_threshold: float = 5.0,
    symbol: str = "",
) -> pd.DataFrame:
    """
    Log-getiri bazlı z-score ile aşırı değerleri (outlier) temizler.

    5 sigma dışı bir bar genellikle veri hatasıdır (yanlış tick, split vb.).
    Tespit edilen barlar forward-fill ile değiştirilir.

    Args:
        df              : close sütunu içermeli.
        sigma_threshold : Eşik; varsayılan 5.0 (çok konservatif).
        symbol          : Log için.

    Returns:
        Temizlenmiş DataFrame.
    """
    if df.empty or "close" not in df.columns:
        return df

    log_ret = np.log(df["close"] / df["close"].shift(1)).dropna()
    mean = log_ret.mean()
    std = log_ret.std()

    if std == 0:
        return df

    z_scores = (log_ret - mean) / std
    outlier_mask = z_scores.abs() > sigma_threshold
    outlier_count = outlier_mask.sum()

    if outlier_count > 0:
        logger.warning(
            "[Cleaner] %s → %d aşırı değer tespit edildi (|z| > %.1f), değiştiriliyor.",
            symbol, outlier_count, sigma_threshold,
        )
        df = df.copy()
        df.loc[outlier_mask.index[outlier_mask], "close"] = np.nan
        # Aynı zamanda diğer OHLCV sütunlarını da patched close'a uyarla
        for col in ("open", "high", "low"):
            if col in df.columns:
                df.loc[outlier_mask.index[outlier_mask], col] = np.nan
        df = df.ffill()

    return df


def validate_ohlcv(
    df: pd.DataFrame,
    symbol: str = "",
    drop_invalid: bool = True,
) -> pd.DataFrame:
    """
    Mantık hatalarını tespit eder:
        - high < low
        - close > high veya close < low
        - volume <= 0
        - close <= 0

    Args:
        df           : OHLCV DataFrame.
        symbol       : Log için.
        drop_invalid : True ise hatalı barları düşürür; False ise sadece loglar.

    Returns:
        Temizlenmiş (veya uyarılmış) DataFrame.
    """
    if df.empty:
        return df

    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        logger.warning("[Cleaner] %s → Eksik sütunlar: %s", symbol, missing)
        return df

    invalid_mask = (
        (df["high"] < df["low"]) |
        (df["close"] > df["high"]) |
        (df["close"] < df["low"]) |
        (df["volume"] <= 0) |
        (df["close"] <= 0) |
        (df["open"] <= 0)
    )

    invalid_count = invalid_mask.sum()
    if invalid_count > 0:
        logger.warning(
            "[Cleaner] %s → %d geçersiz bar" + (" düşürülüyor." if drop_invalid else " tespit edildi."),
            symbol, invalid_count,
        )
        if drop_invalid:
            df = df[~invalid_mask]

    return df


def clean(
    df: pd.DataFrame,
    symbol: str = "",
    sigma_threshold: float = 5.0,
    max_gap: int = 5,
    drop_invalid: bool = True,
) -> pd.DataFrame:
    """
    Tam temizleme pipeline'ı: validate → remove_outliers → forward_fill.

    Kullanım:
        clean_df = DataCleaner.clean(raw_df, symbol="THYAO")
    """
    df = validate_ohlcv(df, symbol=symbol, drop_invalid=drop_invalid)
    df = remove_outliers(df, sigma_threshold=sigma_threshold, symbol=symbol)
    df = forward_fill(df, max_gap=max_gap, symbol=symbol)
    return df


class DataCleaner:
    """
    Nesne tabanlı arayüz — birden fazla sağlayıcıyla kullanmak için.

    Kullanım:
        cleaner = DataCleaner(sigma_threshold=4.0)
        df = cleaner(raw_df, symbol="THYAO")
    """

    def __init__(
        self,
        sigma_threshold: float = 5.0,
        max_gap: int = 5,
        drop_invalid: bool = True,
    ) -> None:
        self.sigma_threshold = sigma_threshold
        self.max_gap = max_gap
        self.drop_invalid = drop_invalid

    def __call__(self, df: pd.DataFrame, symbol: str = "") -> pd.DataFrame:
        return clean(
            df,
            symbol=symbol,
            sigma_threshold=self.sigma_threshold,
            max_gap=self.max_gap,
            drop_invalid=self.drop_invalid,
        )


# ------------------------------------------------------------------
# CLI testi
# ------------------------------------------------------------------
if __name__ == "__main__":
    import yfinance as yf

    print("THYAO verisi üzerinde temizleme testi...")
    raw = yf.Ticker("THYAO.IS").history(interval="15m", period="5d")
    raw.columns = [c.lower() for c in raw.columns]

    cleaner = DataCleaner()
    cleaned = cleaner(raw, symbol="THYAO")
    print(f"Kaba veri: {len(raw)} bar  →  Temiz veri: {len(cleaned)} bar")
    print(cleaned.tail())
