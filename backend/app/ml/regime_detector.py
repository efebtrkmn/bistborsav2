import os
import pickle
import logging
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.mixture import GaussianMixture

logger = logging.getLogger(__name__)

class RegimeDetector:
    """
    Gaussian Mixture Model tabanlı Piyasa Rejimi tespiti.
    BIST 100 verisi üzerinde 3 gizli durumu öğrenir: Yatay (Sideways), Trend (Uptrend/Downtrend), Yüksek Volatilite.
    
    Özellikler:
        - 14 günlük log-return
        - 14 günlük volatilite (std)
    """

    def __init__(self, n_components: int = 3, model_path: str = "models/regime_gmm.pkl"):
        self.n_components = n_components
        self.model_path = model_path
        self.model = None
        self.regime_map = {} # Küme ID'si -> Rejim Adı
        self._is_fitted = False

    def _extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fiyat verisinden rejim özelliklerini çıkartır."""
        dff = pd.DataFrame(index=df.index)
        
        # Log getiri
        dff["log_ret"] = np.log(df["close"] / df["close"].shift(1))
        
        # 14 günlük momentum (getiri toplamı)
        dff["mom_14"]  = dff["log_ret"].rolling(14).sum()
        
        # 14 günlük volatilite
        dff["vol_14"]  = dff["log_ret"].rolling(14).std()
        
        return dff.dropna()

    def fit(self, df: pd.DataFrame):
        """BIST 100 geçmiş verisi ile GMM modelini eğitir ve durumları etiketler."""
        features = self._extract_features(df)
        if len(features) < 50:
            logger.warning("[Regime] Fit için yetersiz veri.")
            return

        X = features[["mom_14", "vol_14"]].values

        # Modeli kur ve eğit
        self.model = GaussianMixture(n_components=self.n_components, covariance_type="full", random_state=42)
        self.model.fit(X)
        self._is_fitted = True

        # Kümeleri anlamlandır (Hangi küme ne anlama geliyor?)
        # Ortalamaları al:
        # X: [mom_14, vol_14]
        means = self.model.means_
        
        # Yüksek vola tespit: vol_14 değeri en yüksek olan
        high_vol_idx = int(np.argmax(means[:, 1]))
        
        # Geriye kalanlar arasından mom_14'ün mutlak değeri en küçük olan yatay, diğeri trend
        remaining = [i for i in range(self.n_components) if i != high_vol_idx]
        
        if abs(means[remaining[0], 0]) < abs(means[remaining[1], 0]):
            sideways_idx = remaining[0]
            trend_idx = remaining[1]
        else:
            sideways_idx = remaining[1]
            trend_idx = remaining[0]

        self.regime_map = {
            sideways_idx: "Sideways",
            trend_idx: "Trend",
            high_vol_idx: "HighVol"
        }
        
        logger.info(f"[Regime] Model eğitildi. Harita: {self.regime_map}")
        self.save()

    def predict(self, df: pd.DataFrame) -> dict:
        """Son bar için piyasa rejimini tahmin eder."""
        if not self._is_fitted:
            self.load()
            
        if not self._is_fitted:
            logger.warning("[Regime] Model yüklü değil, nötr dönülüyor.")
            return {"regime": -1, "label": "Unknown", "confidence": 0.0}

        features = self._extract_features(df)
        if len(features) == 0:
            return {"regime": -1, "label": "Unknown", "confidence": 0.0}

        X_latest = features[["mom_14", "vol_14"]].iloc[-1:].values
        
        probas = self.model.predict_proba(X_latest)[0]
        regime_idx = int(np.argmax(probas))
        confidence = float(probas[regime_idx])
        
        return {
            "regime": regime_idx,
            "label": self.regime_map.get(regime_idx, "Unknown"),
            "confidence": confidence
        }

    def save(self):
        obj = {
            "model": self.model,
            "map": self.regime_map
        }
        Path(self.model_path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.model_path, "wb") as f:
            pickle.dump(obj, f)
        logger.info(f"[Regime] Model kaydedildi: {self.model_path}")

    def load(self):
        if not os.path.exists(self.model_path):
            return False
        with open(self.model_path, "rb") as f:
            obj = pickle.load(f)
        self.model = obj["model"]
        self.regime_map = obj["map"]
        self._is_fitted = True
        return True
