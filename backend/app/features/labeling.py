"""
Triple-Barrier Etiketleme Modülü.

Makine öğrenmesi tabanlı algoritmik ticarette standart etketleme yöntemi.
Marcos López de Prado'nun "Advances in Financial Machine Learning" kitabından.

Üç bariyer:
    +1 : Fiyat, kâr alma bariyerini (entry + ATR * pt_mult) aşarsa YUKARI sinyal.
    -1 : Fiyat, zarar kesme bariyerini (entry - ATR * sl_mult) aşarsa ASAGI sinyal.
     0 : h bar içinde hiçbir bariyer aşılmazsa NÖTR (tarafsız).

BIST 100 için kalibrasyon:
    ATR14 tabanlı dinamik bariyer → her hissede volatiliteye uyum sağlar.
    h=20 bar (15 dk bar) = 5 saatlik maksimum bekleme süresi.
    pt_mult=1.5, sl_mult=1.0 → asimetrik ödül/risk = 1.5/1.0
"""
from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def triple_barrier_label(
    prices: pd.Series,
    atr: pd.Series,
    h: int = 20,
    pt_mult: float = 1.5,
    sl_mult: float = 1.0,
    min_return: float = 0.0,
) -> pd.Series:
    """
    Her bar için triple-barrier etiketi hesaplar.

    Args:
        prices    : Kapanış fiyat serisi (DatetimeIndex).
        atr       : ATR14 serisi (prices ile aynı index).
        h         : Maksimum bekleme süresi (bar sayısı). Varsayılan 20.
        pt_mult   : Kâr alma bariyeri = ATR * pt_mult. Varsayılan 1.5.
        sl_mult   : Zarar kesme bariyeri = ATR * sl_mult. Varsayılan 1.0.
        min_return: Bu eşiğin altında kalan barlar 0 etiketini alır
                    (gürültü filtreleme). Varsayılan 0.0 (devre dışı).

    Returns:
        pd.Series — {-1, 0, +1} etiketleri; aynı index.
        Son h bar için NaN döner (ileriki fiyat yok).
    """
    if len(prices) != len(atr):
        raise ValueError("prices ve atr aynı uzunlukta olmalıdır.")

    n = len(prices)
    labels = np.full(n, np.nan)

    prices_arr = prices.values.astype(float)
    atr_arr    = atr.values.astype(float)

    for i in range(n - h):
        entry      = prices_arr[i]
        atr_i      = atr_arr[i]

        if np.isnan(entry) or np.isnan(atr_i) or atr_i <= 0:
            labels[i] = 0
            continue

        pt_barrier = entry + atr_i * pt_mult   # kâr alma (üst)
        sl_barrier = entry - atr_i * sl_mult   # zarar kesme (alt)

        label = 0  # varsayılan: zaman aşımı
        for j in range(i + 1, min(i + h + 1, n)):
            p = prices_arr[j]
            if np.isnan(p):
                continue
            if p >= pt_barrier:
                label = 1
                break
            if p <= sl_barrier:
                label = -1
                break

        # min_return filtresi
        if min_return > 0 and label != 0:
            net_return = abs(prices_arr[i + 1] - entry) / entry if i + 1 < n else 0
            if net_return < min_return:
                label = 0

        labels[i] = label

    return pd.Series(labels, index=prices.index, name="label", dtype="float64")


def compute_labels(
    df: pd.DataFrame,
    h: int = 20,
    pt_mult: float = 1.5,
    sl_mult: float = 1.0,
) -> pd.DataFrame:
    """
    DataFrame'e 'label' sütunu ekler.

    Gerekli sütunlar: 'close', 'atr_14'

    Args:
        df     : TechnicalFeatures.compute() çıktısı.
        h      : Maksimum bekleme süresi (bar).
        pt_mult: Kâr alma çarpanı.
        sl_mult: Zarar kesme çarpanı.

    Returns:
        DataFrame + 'label' sütunu (NaN'lar düşürülür).
    """
    required = {"close", "atr_14"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Eksik sütunlar: {missing}. "
            "Önce TechnicalFeatures.compute() çalıştırın."
        )

    labels = triple_barrier_label(
        prices=df["close"],
        atr=df["atr_14"],
        h=h,
        pt_mult=pt_mult,
        sl_mult=sl_mult,
    )

    df = df.copy()
    df["label"] = labels

    # NaN etiketleri düşür (son h bar)
    before = len(df)
    df = df.dropna(subset=["label"])
    dropped = before - len(df)

    if dropped > 0:
        logger.debug("[Labeling] %d satır düşürüldü (son %d barlık ileriki veri yok).", dropped, h)

    # Etiket dağılımı log
    dist = df["label"].value_counts().to_dict()
    total = len(df)
    logger.info(
        "[Labeling] Etiket dağılımı — "
        "Yükseliş (+1): %.1f%%, Nötr (0): %.1f%%, Düşüş (-1): %.1f%%",
        dist.get(1.0, 0) / total * 100,
        dist.get(0.0, 0) / total * 100,
        dist.get(-1.0, 0) / total * 100,
    )

    return df


def label_statistics(labels: pd.Series) -> dict:
    """
    Etiket dağılım istatistiklerini döndürür.

    Returns:
        {
            "total": int,
            "buy": int,    "buy_pct": float,
            "sell": int,   "sell_pct": float,
            "neutral": int,"neutral_pct": float,
            "imbalance_ratio": float  # max_class / min_class (>3 → ciddi dengesizlik)
        }
    """
    vc = labels.value_counts()
    total = len(labels)
    buy     = int(vc.get(1.0, 0))
    sell    = int(vc.get(-1.0, 0))
    neutral = int(vc.get(0.0, 0))
    min_cls = min(buy, sell, neutral) or 1
    max_cls = max(buy, sell, neutral)

    return {
        "total":          total,
        "buy":            buy,
        "buy_pct":        round(buy / total * 100, 2),
        "sell":           sell,
        "sell_pct":       round(sell / total * 100, 2),
        "neutral":        neutral,
        "neutral_pct":    round(neutral / total * 100, 2),
        "imbalance_ratio": round(max_cls / min_cls, 2),
    }


# ------------------------------------------------------------------
# CLI testi
# ------------------------------------------------------------------
if __name__ == "__main__":
    import asyncio, sys
    sys.path.insert(0, ".")
    from app.data_pipeline.providers.yfinance_provider import YFinanceProvider
    from app.features.technical import TechnicalFeatures
    import logging
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    async def _test() -> None:
        provider = YFinanceProvider()
        # Daha fazla tarihsel veri (1 yıl günlük → labeling için)
        df = await provider.get_ohlcv("THYAO", "1d")
        print(f"Ham: {len(df)} bar")

        tf = TechnicalFeatures()
        feat_df = tf.compute(df, symbol="THYAO")
        print(f"Teknik: {len(feat_df)} bar")

        labeled = compute_labels(feat_df, h=5, pt_mult=1.5, sl_mult=1.0)
        print(f"Etiketli: {len(labeled)} bar")
        stats = label_statistics(labeled["label"])
        print(f"Dagılım: {stats}")
        print(labeled[["close", "atr_14", "label"]].tail(10))

    asyncio.run(_test())
