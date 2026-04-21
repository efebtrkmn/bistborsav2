"""
Özellik Pipeline Orkestrasyonu.

Tüm özellik mühendisliği adımlarını tek bir sınıfta toplar:
    1. TechnicalFeatures  : 27 teknik indikatör
    2. StatisticalFeatures: Gecikmeli returns, istatistikler
    3. FundamentalFeatures: Duygu skoru (opsiyonel, DB gerekir)
    4. Triple-Barrier      : Etiket üretimi (eğitim için)
    5. StandardScaler      : Özellik ölçekleme
    6. PCA                 : Boyut azaltma (varyansın %95'ini koru)

Model Eğitimi için (fit_transform):
    X_train, y_train = pipeline.fit_transform(df, symbol="THYAO")
    pipeline.save("models/pipeline_v1.pkl")

Canlı Çıkarım için (transform):
    X_live = pipeline.transform(latest_df)
    # → model.predict(X_live)
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Gerekli importlar — yüklü değilse hata mesajı
try:
    from sklearn.preprocessing import StandardScaler  # type: ignore
    from sklearn.decomposition import PCA             # type: ignore
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False
    logger.error(
        "[FeaturePipeline] scikit-learn bulunamadı! "
        "pip install scikit-learn"
    )

from .technical import TechnicalFeatures
from .statistical import StatisticalFeatures
from .fundamental import FundamentalFeatures
from .labeling import compute_labels, label_statistics


class FeaturePipeline:
    """
    Uçtan uca özellik dönüşüm pipeline'ı.

    Kullanım (Eğitim):
        pipeline = FeaturePipeline()
        X, y = await pipeline.fit_transform_async(df, symbol="THYAO")
        pipeline.save("models/pipeline_v1.pkl")

    Kullanım (Canlı Çıkarım):
        pipeline = FeaturePipeline.load("models/pipeline_v1.pkl")
        X = await pipeline.transform_async(latest_df, symbol="THYAO")
        pred = model.predict(X)
    """

    def __init__(
        self,
        pca_variance: float = 0.95,
        label_h: int = 20,
        label_pt_mult: float = 1.5,
        label_sl_mult: float = 1.0,
        use_pca: bool = True,
        db_session=None,
    ) -> None:
        """
        Args:
            pca_variance  : PCA'nın koruyacağı varyans oranı. Varsayılan 0.95.
            label_h       : Triple-Barrier bekleme süresi (bar). Varsayılan 20.
            label_pt_mult : Kâr alma çarpanı. Varsayılan 1.5.
            label_sl_mult : Zarar kesme çarpanı. Varsayılan 1.0.
            use_pca       : PCA uygulansın mı? False → scikit-learn daha az gereksinim.
            db_session    : FundamentalFeatures için SQLAlchemy session.
        """
        self.pca_variance  = pca_variance
        self.label_h       = label_h
        self.label_pt_mult = label_pt_mult
        self.label_sl_mult = label_sl_mult
        self.use_pca       = use_pca

        # Alt modüller
        self.tech   = TechnicalFeatures(dropna=True)
        self.stat   = StatisticalFeatures()
        self.fund   = FundamentalFeatures(db_session=db_session)

        # sklearn dönüştürücüleri (fit sonrası dolu olur)
        self.scaler: Optional["StandardScaler"] = None
        self.pca:    Optional["PCA"] = None
        self._feature_cols: Optional[list[str]] = None
        self._is_fitted: bool = False

    # ------------------------------------------------------------------
    # Eğitim
    # ------------------------------------------------------------------
    async def fit_transform_async(
        self,
        df: pd.DataFrame,
        symbol: str = "",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Pipeline'ı veri üzerinde fit eder ve dönüştürülmüş X, y döndürür.

        Args:
            df     : Ham OHLCV DataFrame.
            symbol : Sembol adı (log + duygu sorgusu için).

        Returns:
            X : np.ndarray, shape (n_samples, n_components)
            y : np.ndarray, shape (n_samples,) — {-1, 0, +1}
        """
        if not _SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn gerekli: pip install scikit-learn")

        # 1. Teknik indikatörler
        df_tech = self.tech.compute(df.copy(), symbol=symbol)

        # 2. İstatistiksel özellikler
        df_stat = self.stat.compute(df_tech, symbol=symbol)

        # 3. Duygu skoru
        df_full = await self.fund.enrich_dataframe(df_stat, symbol=symbol)

        # 3.5. Makro özellikler
        from app.features.macro import macro_engine
        df_full = await macro_engine.enrich_dataframe(df_full)

        # 4. Triple-Barrier etiket
        df_labeled = compute_labels(
            df_full,
            h=self.label_h,
            pt_mult=self.label_pt_mult,
            sl_mult=self.label_sl_mult,
        )
        stats = label_statistics(df_labeled["label"])
        logger.info("[FeaturePipeline] %s etiket dağılımı: %s", symbol, stats)

        # 5. Özellik matrisi oluştur
        X_raw, y = self._extract_X_y(df_labeled)

        if len(X_raw) == 0:
            raise ValueError(f"{symbol}: Yeterli veri yok (dropna sonrası boş).")

        # 6. Ölçekleme
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X_raw)

        # 7. PCA
        if self.use_pca:
            self.pca = PCA(n_components=self.pca_variance)
            X_final = self.pca.fit_transform(X_scaled)
            logger.info(
                "[FeaturePipeline] PCA: %d → %d bileşen (%.1f%% varyans)",
                X_raw.shape[1],
                X_final.shape[1],
                self.pca_variance * 100,
            )
        else:
            X_final = X_scaled

        self._is_fitted = True
        logger.info(
            "[FeaturePipeline] Fit tamamlandı: %d örnek, %d özellik.",
            X_final.shape[0], X_final.shape[1],
        )
        return X_final, y

    # ------------------------------------------------------------------
    # Canlı dönüşüm (fit sonrası)
    # ------------------------------------------------------------------
    async def transform_async(
        self,
        df: pd.DataFrame,
        symbol: str = "",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Eğitilmiş pipeline ile yeni veriyi dönüştürür.
        Etiket üretilmez (canlı çıkarım).

        Returns:
            Tuple[X, y_empty] — orchestrator X, _ = pipe.transform_async(df)
            şeklinde kullanabilir. y boş dizidir.
        """
        if not self._is_fitted:
            raise RuntimeError("Pipeline henüz fit edilmedi. fit_transform_async() önce çağrılmalı.")

        df_tech = self.tech.compute(df.copy(), symbol=symbol)
        df_stat = self.stat.compute(df_tech, symbol=symbol)
        df_full = await self.fund.enrich_dataframe(df_stat, symbol=symbol)
        
        from app.features.macro import macro_engine
        df_full = await macro_engine.enrich_dataframe(df_full)

        df_clean = df_full.dropna(subset=self._feature_cols)
        X_raw = df_clean[self._feature_cols].values.astype(float)

        X_scaled = self.scaler.transform(X_raw)
        if self.use_pca and self.pca is not None:
            X_final = self.pca.transform(X_scaled)
        else:
            X_final = X_scaled

        return X_final, np.empty(0)

    # ------------------------------------------------------------------
    # Kaydet / yükle
    # ------------------------------------------------------------------
    def save(self, path: str) -> None:
        """Pipeline'ı pickle olarak kaydeder."""
        obj = {
            "scaler": self.scaler,
            "pca": self.pca,
            "feature_cols": self._feature_cols,
            "params": {
                "pca_variance": self.pca_variance,
                "label_h": self.label_h,
                "label_pt_mult": self.label_pt_mult,
                "label_sl_mult": self.label_sl_mult,
                "use_pca": self.use_pca,
            },
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(obj, f)
        logger.info("[FeaturePipeline] Kaydedildi: %s", path)

    @classmethod
    def load(cls, path: str) -> "FeaturePipeline":
        """Kaydedilmiş pipeline'ı yükler."""
        with open(path, "rb") as f:
            obj = pickle.load(f)
        params = obj["params"]
        pipeline = cls(**params)
        pipeline.scaler = obj["scaler"]
        pipeline.pca    = obj["pca"]
        pipeline._feature_cols = obj["feature_cols"]
        pipeline._is_fitted = True
        logger.info("[FeaturePipeline] Yüklendi: %s", path)
        return pipeline

    # ------------------------------------------------------------------
    # Yardımcı
    # ------------------------------------------------------------------
    def _extract_X_y(
        self,
        df: pd.DataFrame,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        DataFrame'den özellik matrisi ve etiket vektörü çıkarır.
        NaN içeren satırları ve OHLCV + raw sütunlarını dışarıda bırakır.
        """
        # Dışlanacak sütunlar (ham veri, meta)
        exclude = {"open", "high", "low", "close", "volume", "label",
                   "dividends", "stock splits", "capital gains"}

        feature_cols = [
            c for c in df.columns
            if c.lower() not in exclude
            and df[c].dtype in (np.float64, np.float32, np.int64, np.int32, float, int)
        ]
        self._feature_cols = feature_cols

        df_clean = df.dropna(subset=feature_cols + ["label"])
        X = df_clean[feature_cols].values.astype(float)
        y = df_clean["label"].values.astype(float)
        return X, y


# ------------------------------------------------------------------
# CLI testi
# ------------------------------------------------------------------
if __name__ == "__main__":
    import asyncio, sys
    sys.path.insert(0, ".")
    import logging
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    async def _test() -> None:
        from app.data_pipeline.providers.yfinance_provider import YFinanceProvider

        provider = YFinanceProvider()
        # Günlük veri (daha fazla örnek)
        df = await provider.get_ohlcv("THYAO", "1d")
        print(f"Ham veri: {len(df)} bar")

        pipeline = FeaturePipeline(use_pca=True, label_h=5)
        X, y = await pipeline.fit_transform_async(df, symbol="THYAO")

        print(f"\nX shape: {X.shape}")
        print(f"y shape: {y.shape}")
        print(f"Özellik sütunları ({len(pipeline._feature_cols)}): {pipeline._feature_cols[:5]}...")
        print(f"\ny dağılımı: {dict(zip(*np.unique(y, return_counts=True)))}")

    asyncio.run(_test())
