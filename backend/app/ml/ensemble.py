"""
Hibrit Topluluk Modeli — LSTM + XGBoost.

Akış:
    X (özellik matrisi)
        → create_sequences(lookback)   [LSTM formatı]
        → LSTMEncoder.encode()         [16-dim latent]
        → concat([latent, X_last])     [latent + son adım özellikleri]
        → XGBoostClassifier.predict_signal()  [+1 / 0 / -1]

Bu sınıf, bağımsız LSTM ve XGBoost modelleri arasında koordinasyonu sağlar.
Eğitilmiş bir ensemble'ı kaydetmek/yüklemek için tek bir dizin (model directory) kullanır.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .lstm_model import LSTMEncoder, create_sequences, labels_to_classes, compute_class_weights
from .xgboost_model import XGBoostClassifier

logger = logging.getLogger(__name__)


class HybridEnsemble:
    """
    LSTM-XGBoost hibrit ticaret sinyali üreteci.

    Kullanım (Eğitim):
        ensemble = HybridEnsemble()
        results = ensemble.fit(X_train, y_train, X_val, y_val)
        ensemble.save("models/hybrid_v1/")

    Kullanım (Canlı Çıkarım):
        ensemble = HybridEnsemble.load("models/hybrid_v1/")
        signal = ensemble.predict_signal(X_live)  # +1 / 0 / -1
    """

    def __init__(
        self,
        lookback:       int   = 40,
        latent_dim:     int   = 16,
        buy_threshold:  float = 0.45,
        sell_threshold: float = 0.45,
        lstm_params:    Optional[dict] = None,
        xgb_params:     Optional[dict] = None,
    ) -> None:
        """
        Args:
            lookback        : LSTM sekans uzunluğu (bar). Varsayılan 40.
            latent_dim      : LSTM latent boyutu. Varsayılan 16.
            buy_threshold   : Al sinyali için min güven. Varsayılan 0.45.
            sell_threshold  : Sat sinyali için min güven. Varsayılan 0.45.
            lstm_params     : LSTMEncoder override parametreleri.
            xgb_params      : XGBoostClassifier override parametreleri.
        """
        self.lookback       = lookback
        self.latent_dim     = latent_dim
        self.buy_threshold  = buy_threshold
        self.sell_threshold = sell_threshold

        self._lstm:     Optional[LSTMEncoder]     = None
        self._xgb:      Optional[XGBoostClassifier] = None
        self._lstm_params = lstm_params or {}
        self._xgb_params  = xgb_params  or {}
        self._n_features:  Optional[int] = None
        self._is_fitted:   bool = False
        self._train_meta:  dict = {}

    # ------------------------------------------------------------------
    # Eğitim
    # ------------------------------------------------------------------
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val:   Optional[np.ndarray] = None,
        y_val:   Optional[np.ndarray] = None,
        lstm_epochs: int = 50,
    ) -> dict:
        """
        Hibrit modeli eğitir.

        Args:
            X_train      : (n, n_features) — FeaturePipeline çıktısı (PCA sonrası).
            y_train      : (n,) — {-1, 0, +1} Triple-Barrier etiketleri.
            X_val / y_val: Doğrulama seti (None ise train'in son %15'i kullanılır).
            lstm_epochs  : LSTM maksimum epoch sayısı.

        Returns:
            {
                "lstm_val_accuracy": float,
                "xgb_metrics": dict,
                "n_train": int, "n_val": int,
            }
        """
        n, n_feat = X_train.shape
        self._n_features = n_feat

        # Doğrulama seti yoksa son %15'i ayır
        if X_val is None:
            split = int(n * 0.85)
            X_val, y_val = X_train[split:], y_train[split:]
            X_train, y_train = X_train[:split], y_train[:split]

        # Etiketleri {0,1,2} formatına çevir (Keras için)
        y_train_cls = labels_to_classes(y_train)
        y_val_cls   = labels_to_classes(y_val)

        # --- 1. LSTM eğitimi ---
        logger.info("[HybridEnsemble] LSTM eğitimi başlıyor...")
        X_train_seq, y_train_seq = create_sequences(X_train, y_train_cls, self.lookback)
        X_val_seq,   y_val_seq   = create_sequences(X_val,   y_val_cls,   self.lookback)

        cw = compute_class_weights(y_train_seq)

        self._lstm = LSTMEncoder(
            lookback=self.lookback,
            n_features=n_feat,
            latent_dim=self.latent_dim,
            **self._lstm_params,
        )
        history = self._lstm.fit(
            X_train_seq, y_train_seq,
            epochs=lstm_epochs,
            class_weight=cw,
        )
        lstm_val_acc = max(history.history.get("val_accuracy", [0]))

        # --- 2. Latent vektör çıkar + concat ---
        z_train = self._lstm.encode(X_train_seq)
        z_val   = self._lstm.encode(X_val_seq)

        # Son adımın ham özellikleri ile birleştir
        X_tr_flat  = X_train_seq[:, -1, :]
        X_vl_flat  = X_val_seq[:, -1, :]
        X_tr_joint = np.hstack([z_train, X_tr_flat])
        X_vl_joint = np.hstack([z_val,   X_vl_flat])

        # Sekans kaydırmadan kaynaklanan etiket hizalaması
        y_tr_seq_final = y_train_seq
        y_vl_seq_final = y_val_seq

        # --- 3. XGBoost eğitimi ---
        logger.info("[HybridEnsemble] XGBoost eğitimi başlıyor...")
        self._xgb = XGBoostClassifier(params=self._xgb_params)

        # Sample weight = class balance
        cw_arr = np.array([cw.get(int(c), 1.0) for c in y_tr_seq_final])
        self._xgb.fit(
            X_tr_joint, y_tr_seq_final,
            X_vl_joint, y_vl_seq_final,
            sample_weight=cw_arr,
        )

        xgb_metrics = self._xgb.evaluate(X_vl_joint, y_vl_seq_final)
        self._is_fitted = True

        self._train_meta = {
            "trained_at":       datetime.now(tz=timezone.utc).isoformat(),
            "n_train":          len(y_tr_seq_final),
            "n_val":            len(y_vl_seq_final),
            "n_features":       n_feat,
            "lookback":         self.lookback,
            "latent_dim":       self.latent_dim,
            "lstm_val_accuracy": float(lstm_val_acc),
            "xgb_f1_macro":     xgb_metrics["f1_macro"],
            "xgb_accuracy":     xgb_metrics["accuracy"],
        }

        logger.info(
            "[HybridEnsemble] Eğitim tamamlandı — "
            "LSTM val_acc: %.4f | XGB F1_macro: %.4f | XGB acc: %.4f",
            lstm_val_acc, xgb_metrics["f1_macro"], xgb_metrics["accuracy"],
        )
        return self._train_meta

    # ------------------------------------------------------------------
    # Canlı çıkarım
    # ------------------------------------------------------------------
    def predict_signal(self, X: np.ndarray) -> float:
        """
        Son N barın özellik matrisini alır; tek bir sinyal döndürür.

        Args:
            X : Son (lookback + 1, n_features) bar vektörü.
                Minimum lookback + 1 satır gereklidir.

        Returns:
            float — {+1.0, 0.0, -1.0}
        """
        self._check_fitted()
        X_seq, _ = create_sequences(X, lookback=self.lookback)
        if len(X_seq) == 0:
            logger.warning("[HybridEnsemble] Yeterli bar yok (min %d gerekli).", self.lookback + 1)
            return 0.0

        # Son sekansı kullan
        X_last = X_seq[[-1]]  # (1, lookback, n_features)
        z = self._lstm.encode(X_last)
        flat = X_last[:, -1, :]
        X_joint = np.hstack([z, flat])

        signals = self._xgb.predict_signal(
            X_joint,
            buy_threshold=self.buy_threshold,
            sell_threshold=self.sell_threshold,
        )
        return float(signals[0])

    def predict_proba_latest(self, X: np.ndarray) -> np.ndarray:
        """Son sekans için [P(Sat), P(Nötr), P(Al)] döndürür."""
        self._check_fitted()
        X_seq, _ = create_sequences(X, lookback=self.lookback)
        X_last = X_seq[[-1]]
        z = self._lstm.encode(X_last)
        flat = X_last[:, -1, :]
        X_joint = np.hstack([z, flat])
        return self._xgb.predict_proba(X_joint)[0]

    # ------------------------------------------------------------------
    # Kaydet / Yükle
    # ------------------------------------------------------------------
    def save(self, directory: str) -> None:
        """
        Tüm modeli kaydet:
        directory/
            lstm/          ← LSTMEncoder
            xgb.json       ← XGBoost
            ensemble.json  ← meta + eşikler
        """
        self._check_fitted()
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)

        self._lstm.save(str(path / "lstm"))
        self._xgb.save(str(path / "xgb.json"))

        meta = {
            **self._train_meta,
            "buy_threshold":  self.buy_threshold,
            "sell_threshold": self.sell_threshold,
        }
        (path / "ensemble.json").write_text(json.dumps(meta, indent=2))
        logger.info("[HybridEnsemble] Kaydedildi: %s", path)

    @classmethod
    def load(cls, directory: str) -> "HybridEnsemble":
        """Kaydedilmiş modeli yükler."""
        path = Path(directory)
        meta = json.loads((path / "ensemble.json").read_text())

        obj = cls(
            lookback=meta.get("lookback", 40),
            latent_dim=meta.get("latent_dim", 16),
            buy_threshold=meta.get("buy_threshold", 0.45),
            sell_threshold=meta.get("sell_threshold", 0.45),
        )
        obj._lstm = LSTMEncoder.load(str(path / "lstm"))
        obj._xgb  = XGBoostClassifier.load(str(path / "xgb.json"))
        obj._is_fitted    = True
        obj._n_features   = meta.get("n_features")
        obj._train_meta   = meta
        logger.info("[HybridEnsemble] Yüklendi: %s", path)
        return obj

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("Model henüz eğitilmedi. fit() önce çağrılmalı.")
