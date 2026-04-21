"""
features — Özellik Mühendisliği Paketi.

Bu paket, ham OHLCV verisini ML modeli için hazır
özellik matrisine dönüştüren modülleri içerir.

Ana akış:
    raw OHLCV
        → technical.py   (teknik indikatörler, ~25 özellik)
        → statistical.py (istatistiksel özellikler, gecikmeli değişkenler)
        → fundamental.py (duygu skoru köprüsü, PostgreSQL)
        → labeling.py    (Triple-Barrier etiketleme)
        → pipeline.py    (ölçekleme + PCA + final array)

Kullanım:
    from app.features.pipeline import FeaturePipeline
    pipe = FeaturePipeline()
    X, y = pipe.fit_transform(ohlcv_df, symbol="THYAO")
"""
from .technical import TechnicalFeatures
from .statistical import StatisticalFeatures
from .labeling import triple_barrier_label

__all__ = [
    "TechnicalFeatures",
    "StatisticalFeatures",
    "triple_barrier_label",
]
