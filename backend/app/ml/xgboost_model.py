"""
XGBoost Sınıflandırıcı.

Giriş: [LSTM latent (16) | ham özellikler (N)] birleştirilmiş vektör.
Çıkış: {-1=Sat, 0=Nötr, +1=Al} sınıf olasılıkları.

Neden LSTM + XGBoost?
    - LSTM: Zaman serisinin sıralı (sekans) kalıplarını öğrenir.
    - XGBoost: Latent temsil + ham özellik kombinasyonlarından
               non-linear kararlar üretir; yorumlanabilirlik sunar.
    Bu hibrit, tek LSTM'in overfitting riskini ve tek XGBoost'un
    sekansı anlamamasını beraber telafi eder.

Sınıf etiketleri (iç gösterim):
    0 → Sat (-1), 1 → Nötr (0), 2 → Al (+1)
    (XGBoost sıfırdan başlayan sınıf indeksleri ister.)
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

try:
    import xgboost as xgb  # type: ignore
    _XGB_AVAILABLE = True
    logger.debug("[XGBoostClassifier] XGBoost %s yüklendi.", xgb.__version__)
except ImportError:
    _XGB_AVAILABLE = False
    logger.warning("[XGBoostClassifier] XGBoost bulunamadı. pip install xgboost")


class XGBoostClassifier:
    """
    BIST 100 ticaret sinyali üreteci — XGBoost tabanlı.

    Kullanım (Eğitim):
        clf = XGBoostClassifier()
        clf.fit(X_train, y_train)
        metrics = clf.evaluate(X_val, y_val)
        clf.save("models/xgb_v1.json")

    Kullanım (Çıkarım):
        clf = XGBoostClassifier.load("models/xgb_v1.json")
        proba = clf.predict_proba(X)   # (n, 3)
        signal = clf.predict_signal(X) # {-1, 0, +1}
    """

    # Varsayılan hiperparametreler (Optuna optimize etmeden önce)
    DEFAULT_PARAMS = {
        "objective":        "multi:softprob",
        "num_class":        3,
        "eval_metric":      "mlogloss",
        "learning_rate":    0.05,
        "max_depth":        6,
        "n_estimators":     500,
        "subsample":        0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
        "gamma":            0.1,
        "reg_alpha":        0.1,
        "reg_lambda":       1.0,
        "use_label_encoder": False,
        "tree_method":      "hist",   # GPU varsa "gpu_hist" yap
        "verbosity":        0,
    }

    def __init__(self, params: Optional[dict] = None, random_state: int = 42) -> None:
        if not _XGB_AVAILABLE:
            raise ImportError("XGBoost gerekli: pip install xgboost")

        self.params = {**self.DEFAULT_PARAMS, **(params or {})}
        self.params["seed"] = random_state
        self._model: Optional[xgb.XGBClassifier] = None
        self._is_fitted: bool = False
        self._feature_importances: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Eğitim
    # ------------------------------------------------------------------
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val:   Optional[np.ndarray] = None,
        y_val:   Optional[np.ndarray] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "XGBoostClassifier":
        """
        XGBoost modelini eğitir.

        Args:
            X_train       : (n, n_features) — float array.
            y_train       : (n,) — {0, 1, 2} (XGB formatı).
            X_val / y_val : Erken durdurma için doğrulama seti.
            sample_weight : Sınıf ağırlıkları için örnek ağırlıkları.
        """
        n_est = self.params.pop("n_estimators", 500)
        self._model = xgb.XGBClassifier(
            n_estimators=n_est,
            **{k: v for k, v in self.params.items() if k not in ("num_class",)},
            n_jobs=-1,
        )

        fit_kwargs: dict = {"sample_weight": sample_weight}
        if X_val is not None and y_val is not None:
            fit_kwargs["eval_set"] = [(X_val, y_val)]
            fit_kwargs["verbose"] = False

        self._model.fit(X_train, y_train, **fit_kwargs)
        self._is_fitted = True
        self._feature_importances = self._model.feature_importances_

        logger.info(
            "[XGBoostClassifier] Eğitim tamamlandı — %d ağaç, %d özellik.",
            self._model.n_estimators, X_train.shape[1],
        )
        return self

    # ------------------------------------------------------------------
    # Çıkarım
    # ------------------------------------------------------------------
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Sınıf olasılıkları döndürür.

        Returns:
            (n, 3) — [P(Sat), P(Nötr), P(Al)]
        """
        self._check_fitted()
        return self._model.predict_proba(X)

    def predict_signal(
        self,
        X: np.ndarray,
        buy_threshold:  float = 0.45,
        sell_threshold: float = 0.45,
    ) -> np.ndarray:
        """
        İşlem sinyali üretir: {-1, 0, +1}

        Bir sınıfın olasılığı eşiği aşmazsa → 0 (Nötr / pozisyonsuz kal).
        Bu "confidence filter" düşük güvenilirlikte işlemi önler.

        Args:
            buy_threshold  : Al sinyali için min P(Al). Varsayılan 0.45.
            sell_threshold : Sat sinyali için min P(Sat). Varsayılan 0.45.

        Returns:
            (n,) — {-1, 0, +1}
        """
        proba = self.predict_proba(X)  # [P(Sat), P(Nötr), P(Al)]
        p_sell = proba[:, 0]
        p_buy  = proba[:, 2]

        signals = np.zeros(len(X), dtype=float)
        signals[p_buy  >= buy_threshold]  = +1.0
        signals[p_sell >= sell_threshold] = -1.0
        # Çakışırsa (her ikisi eşiği geçerse) → nötr kal
        both = (p_buy >= buy_threshold) & (p_sell >= sell_threshold)
        signals[both] = 0.0

        return signals

    # ------------------------------------------------------------------
    # Değerlendirme
    # ------------------------------------------------------------------
    def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> dict:
        """
        Test seti üzerinde performans metriklerini döndürür.

        Returns:
            {accuracy, f1_macro, f1_weighted, logloss,
             class_report, confusion_matrix}
        """
        from sklearn.metrics import (  # type: ignore
            accuracy_score, f1_score, log_loss, classification_report,
            confusion_matrix,
        )
        self._check_fitted()

        y_pred  = self._model.predict(X)
        y_proba = self.predict_proba(X)

        acc     = accuracy_score(y_true, y_pred)
        f1_mac  = f1_score(y_true, y_pred, average="macro", zero_division=0)
        f1_wt   = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ll      = log_loss(y_true, y_proba, labels=[0, 1, 2])

        report  = classification_report(
            y_true, y_pred,
            target_names=["Sat(-1)", "Nötr(0)", "Al(+1)"],
            zero_division=0,
        )
        cm = confusion_matrix(y_true, y_pred).tolist()

        metrics = {
            "accuracy":    round(acc, 4),
            "f1_macro":    round(f1_mac, 4),
            "f1_weighted": round(f1_wt, 4),
            "logloss":     round(ll, 4),
            "class_report": report,
            "confusion_matrix": cm,
        }

        logger.info(
            "[XGBoostClassifier] Değerlendirme — Acc: %.4f, F1_macro: %.4f, LogLoss: %.4f",
            acc, f1_mac, ll,
        )
        return metrics

    def top_features(self, n: int = 20) -> list[Tuple[int, float]]:
        """Top-N en önemli özelliğin (index, importance) listesi."""
        self._check_fitted()
        imp = self._feature_importances
        top_idx = np.argsort(imp)[::-1][:n]
        return [(int(i), float(imp[i])) for i in top_idx]

    # ------------------------------------------------------------------
    # Kaydet / Yükle
    # ------------------------------------------------------------------
    def save(self, path: str) -> None:
        """Model + parametreler JSON formatında kaydedilir."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._check_fitted()
        self._model.save_model(path)
        meta_path = path.replace(".json", "_meta.json")
        with open(meta_path, "w") as f:
            json.dump({
                "params": self.params,
                "n_features": int(self._model.n_features_in_),
            }, f, indent=2)
        logger.info("[XGBoostClassifier] Kaydedildi: %s", path)

    @classmethod
    def load(cls, path: str) -> "XGBoostClassifier":
        """Kaydedilmiş modeli yükler."""
        if not _XGB_AVAILABLE:
            raise ImportError("XGBoost gerekli.")
        meta_path = path.replace(".json", "_meta.json")
        params = {}
        if Path(meta_path).exists():
            with open(meta_path) as f:
                meta = json.load(f)
                params = meta.get("params", {})

        obj = cls(params=params)
        obj._model = xgb.XGBClassifier()
        obj._model.load_model(path)
        obj._is_fitted = True
        obj._feature_importances = obj._model.feature_importances_
        logger.info("[XGBoostClassifier] Yüklendi: %s", path)
        return obj

    def _check_fitted(self) -> None:
        if not self._is_fitted or self._model is None:
            raise RuntimeError("Model henüz eğitilmedi.")
