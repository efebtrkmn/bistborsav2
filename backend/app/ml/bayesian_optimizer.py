"""
Bayesian Hiperparametre Optimizasyonu — Optuna.

LSTM ve XGBoost hiperparametrelerini eş zamanlı optimize eder.
Arama stratejisi: Tree-structured Parzen Estimator (TPE) — Bayesian yöntem.

Optimize edilen metrik: Out-of-sample (OOS) F1-macro skoru (üç sınıf).

LSTM arama uzayı:
    lstm_units_1    : [64, 256]
    lstm_units_2    : [32, 128]
    dropout_rate    : [0.1, 0.4]
    learning_rate   : [1e-4, 1e-2]
    batch_size      : {32, 64, 128}

XGBoost arama uzayı:
    learning_rate   : [0.01, 0.3]
    max_depth       : [3, 10]
    n_estimators    : [100, 1000]
    subsample       : [0.6, 1.0]
    colsample_bytree: [0.6, 1.0]
    min_child_weight: [1, 10]
    gamma           : [0, 0.5]
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

try:
    import optuna  # type: ignore
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    _OPTUNA_AVAILABLE = True
except ImportError:
    _OPTUNA_AVAILABLE = False
    logger.warning("[BayesianOptimizer] Optuna bulunamadı. pip install optuna")


class BayesianOptimizer:
    """
    Optuna tabanlı Bayesian hiperparametre optimizasyonu.

    Kullanım:
        optimizer = BayesianOptimizer(n_trials=50)
        best_params = optimizer.optimize(
            X_train_seq, y_train,
            X_val_seq,   y_val,
        )
        # best_params: {"lstm": {...}, "xgb": {...}}
    """

    def __init__(
        self,
        n_trials: int = 50,
        direction: str = "maximize",
        metric: str = "f1_macro",
        study_name: str = "bist_hybrid",
    ) -> None:
        self.n_trials   = n_trials
        self.direction  = direction
        self.metric     = metric
        self.study_name = study_name
        self.best_params: Optional[dict] = None
        self._study: Optional[object] = None

    # ------------------------------------------------------------------
    # Ana optimizasyon
    # ------------------------------------------------------------------
    def optimize(
        self,
        X_train_seq: np.ndarray,
        y_train_cls: np.ndarray,
        X_val_seq:   np.ndarray,
        y_val_cls:   np.ndarray,
    ) -> dict:
        """
        n_trials boyunca en iyi hiperparametre kombinasyonunu arar.

        Args:
            X_train_seq : (n, lookback, n_features) — LSTM formatında.
            y_train_cls : (n,) — {0,1,2} sınıf etiketleri.
            X_val_seq   : Doğrulama seti.
            y_val_cls   : Doğrulama etiketleri.

        Returns:
            {
                "lstm": { LSTM hiperparametreleri },
                "xgb":  { XGBoost hiperparametreleri },
                "score": float   (val F1-macro)
            }
        """
        if not _OPTUNA_AVAILABLE:
            logger.warning("[BayesianOptimizer] Optuna yok, varsayılan parametreler kullanılıyor.")
            return self._default_params()

        study = optuna.create_study(
            study_name=self.study_name,
            direction=self.direction,
            sampler=optuna.samplers.TPESampler(seed=42),
        )
        self._study = study

        objective_fn = self._make_objective(
            X_train_seq, y_train_cls, X_val_seq, y_val_cls
        )

        logger.info(
            "[BayesianOptimizer] Optimizasyon başlıyor: %d deneme...", self.n_trials
        )
        study.optimize(
            objective_fn,
            n_trials=self.n_trials,
            show_progress_bar=False,
        )

        best = study.best_trial
        self.best_params = best.user_attrs.get("full_params", {})
        logger.info(
            "[BayesianOptimizer] En iyi trial #%d — %s: %.4f",
            best.number, self.metric, best.value,
        )
        return {**self.best_params, "score": best.value}

    # ------------------------------------------------------------------
    # Objective fonksiyon
    # ------------------------------------------------------------------
    def _make_objective(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val:   np.ndarray,
        y_val:   np.ndarray,
    ) -> Callable:
        """Optuna trial → f1_macro skoru döndüren closure."""

        def objective(trial) -> float:
            # --- LSTM parametreleri ---
            lstm_params = {
                "lstm_units_1":  trial.suggest_int("lstm_units_1", 64, 256, step=32),
                "lstm_units_2":  trial.suggest_int("lstm_units_2", 32, 128, step=16),
                "dropout_rate":  trial.suggest_float("dropout_rate", 0.1, 0.4),
                "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
                "batch_size":    trial.suggest_categorical("batch_size", [32, 64, 128]),
            }

            # --- XGBoost parametreleri ---
            xgb_params = {
                "learning_rate":    trial.suggest_float("xgb_lr", 0.01, 0.3, log=True),
                "max_depth":        trial.suggest_int("max_depth", 3, 10),
                "n_estimators":     trial.suggest_int("n_estimators", 100, 1000, step=100),
                "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "gamma":            trial.suggest_float("gamma", 0.0, 0.5),
            }

            try:
                score = self._evaluate_trial(
                    X_train, y_train, X_val, y_val,
                    lstm_params, xgb_params,
                )
            except Exception as exc:
                logger.debug("[BayesianOptimizer] Trial başarısız: %s", exc)
                return 0.0

            trial.set_user_attr("full_params", {
                "lstm": lstm_params, "xgb": xgb_params
            })
            return score

        return objective

    def _evaluate_trial(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val:   np.ndarray,
        y_val:   np.ndarray,
        lstm_params: dict,
        xgb_params:  dict,
    ) -> float:
        """Bir deneme kombinasyonuyla eğit → val F1-macro döndür."""
        from .lstm_model import LSTMEncoder, compute_class_weights
        from .xgboost_model import XGBoostClassifier
        from sklearn.metrics import f1_score  # type: ignore

        n_features = X_train.shape[2]

        # LSTM (hafif versiyon, hızlı trial için epoch kısıtlı)
        encoder = LSTMEncoder(
            lookback=X_train.shape[1],
            n_features=n_features,
            latent_dim=16,
            dropout_rate=lstm_params["dropout_rate"],
        )
        cw = compute_class_weights(y_train)
        encoder.fit(
            X_train, y_train,
            epochs=20,  # trial'da hızlı değerlendirme
            batch_size=lstm_params["batch_size"],
            class_weight=cw,
        )

        # Latent vektör çıkar
        z_train = encoder.encode(X_train)
        z_val   = encoder.encode(X_val)

        # LSTM latent + ham özellikler (son adım)
        X_train_seq_flat = X_train[:, -1, :]  # son adımın özellikleri
        X_val_seq_flat   = X_val[:, -1, :]
        X_train_concat = np.hstack([z_train, X_train_seq_flat])
        X_val_concat   = np.hstack([z_val,   X_val_seq_flat])

        # XGBoost
        clf = XGBoostClassifier(params=xgb_params)
        clf.fit(X_train_concat, y_train, X_val_concat, y_val)

        y_pred = clf._model.predict(X_val_concat)
        return float(f1_score(y_val, y_pred, average="macro", zero_division=0))

    # ------------------------------------------------------------------
    # Kaydet / Yükle
    # ------------------------------------------------------------------
    def save_best_params(self, path: str) -> None:
        if not self.best_params:
            raise ValueError("Henüz optimizasyon çalıştırılmadı.")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.best_params, f, indent=2)
        logger.info("[BayesianOptimizer] En iyi parametreler kaydedildi: %s", path)

    @staticmethod
    def load_params(path: str) -> dict:
        with open(path) as f:
            return json.load(f)

    @staticmethod
    def _default_params() -> dict:
        """Optuna yoksa ya da hızlı test için makul başlangıç parametreleri."""
        return {
            "lstm": {
                "lstm_units_1":  128,
                "lstm_units_2":  64,
                "dropout_rate":  0.2,
                "learning_rate": 1e-3,
                "batch_size":    64,
            },
            "xgb": {
                "learning_rate":    0.05,
                "max_depth":        6,
                "n_estimators":     500,
                "subsample":        0.8,
                "colsample_bytree": 0.8,
                "min_child_weight": 3,
                "gamma":            0.1,
            },
            "score": 0.0,
        }
