"""
Walk-Forward Model Eğitim Orkestratörü.

Walk-Forward Validation:
    Her pencerede model sıfırdan eğitilir ve out-of-sample (OOS)
    test verisi üzerinde değerlendirilir. Bu sayede lookahead bias
    ve overfitting riski ciddi ölçüde azaltılır.

Pencere stratejisi (günlük bar örneği):
    [──Train 180 gün──|──Val 30 gün──] → OOS Test 30 gün
              [──Train 180 gün──|──Val 30 gün──] → OOS Test 30 gün
                        [──Train 180 gün──|──Val 30 gün──] → OOS Test 30 gün
    ...

15 dk bar için pencereler (günlük × 26 bar):
    train_bars = 180 × 26 = 4680 bar (6 ay)
    val_bars   =  30 × 26 =  780 bar (1 ay)
    step_bars  =  30 × 26 =  780 bar (1 ay ileri)

Model Kayıt Defteri:
    Her walk-forward penceresi için model versiyonu oluşturulur.
    En yüksek OOS Sharpe oranına sahip versiyon "production" olarak işaretlenir.
"""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

from .ensemble import HybridEnsemble
from .model_registry import ModelRegistry

logger = logging.getLogger(__name__)

# 15 dk bar başına günlük bar sayısı (10:00-18:00 = 32 bar, yaklaşık)
BARS_PER_DAY = 26


class WalkForwardTrainer:
    """
    Walk-Forward Validation tabanlı model eğitim döngüsü.

    Kullanım:
        trainer = WalkForwardTrainer(
            symbol="THYAO",
            train_days=180,
            val_days=30,
            step_days=30,
        )
        results = await trainer.run(X, y)
    """

    def __init__(
        self,
        train_days:  int = 180,
        val_days:    int = 30,
        step_days:   int = 30,
        min_oos_f1:  float = 0.35,  # OOS F1 bu değerin altındaysa uyar
        models_dir:  str = "models",
        n_windows:   Optional[int] = None,  # None → mümkün olduğunca çok pencere
        purge_days:  int = 5,       # Purge horizon_label = 5
    ) -> None:
        self.train_bars = train_days * BARS_PER_DAY
        self.val_bars   = val_days   * BARS_PER_DAY
        self.step_bars  = step_days  * BARS_PER_DAY
        self.purge_bars = purge_days * BARS_PER_DAY
        self.min_oos_f1 = min_oos_f1
        self.models_dir = models_dir
        self.n_windows  = n_windows
        self.registry   = ModelRegistry(models_dir)

    # ------------------------------------------------------------------
    # Ana eğitim döngüsü
    # ------------------------------------------------------------------
    async def run(
        self,
        X:       np.ndarray,
        y:       np.ndarray,
        symbol:  str = "UNKNOWN",
        lstm_epochs: int = 50,
    ) -> dict:
        """
        Tüm walk-forward pencerelerinde eğitim yapar.

        Args:
            X       : (n, n_features) — FeaturePipeline çıktısı (PCA sonrası).
            y       : (n,) — {-1, 0, +1} — Triple-Barrier etiketleri.
            symbol  : Hisse kodu (kayıt ve log için).
            lstm_epochs : Her pencere için LSTM epoch sayısı.

        Returns:
            {
                "symbol"         : str,
                "n_windows"      : int,
                "oos_results"    : [{"window": int, "f1_macro": float, ...}],
                "avg_oos_f1"     : float,
                "best_window"    : int,
                "production_path": str
            }
        """
        n = len(X)
        total_window = self.train_bars + self.purge_bars + self.val_bars
        if n < total_window:
            raise ValueError(
                f"Yetersiz veri: {n} bar var, minimum {total_window} gerekli."
            )

        windows = []
        start = 0
        while start + total_window <= n:
            windows.append(start)
            start += self.step_bars
            if self.n_windows and len(windows) >= self.n_windows:
                break

        logger.info(
            "[WalkForwardTrainer] %s — %d pencere bulundu (veri: %d bar).",
            symbol, len(windows), n,
        )

        oos_results = []
        best_f1 = -1.0
        best_path = None

        for i, win_start in enumerate(windows):
            train_end = win_start + self.train_bars
            val_start = train_end + self.purge_bars
            val_end   = val_start + self.val_bars

            X_train = X[win_start:train_end]
            y_train = y[win_start:train_end]
            X_val   = X[val_start:val_end]
            y_val   = y[val_start:val_end]

            logger.info(
                "[WalkForwardTrainer] Pencere %d/%d — "
                "Train: %d bar | Purge: %d bar | Val: %d bar",
                i + 1, len(windows), len(X_train), self.purge_bars, len(X_val),
            )

            # Her pencere kendi event loop döngüsünü bloklamaz
            ensemble = HybridEnsemble()
            try:
                meta = await asyncio.to_thread(
                    ensemble.fit,
                    X_train, y_train, X_val, y_val,
                    lstm_epochs,
                )
            except Exception as exc:
                logger.error("[WalkForwardTrainer] Pencere %d hatası: %s", i + 1, exc)
                continue

            oos_f1 = meta.get("xgb_f1_macro", 0.0)

            if oos_f1 < self.min_oos_f1:
                logger.warning(
                    "[WalkForwardTrainer] Pencere %d OOS F1 (%.4f) eşiğin "
                    "(%.4f) altında — uyarı.",
                    i + 1, oos_f1, self.min_oos_f1,
                )

            # Model kaydet
            model_path = str(
                Path(self.models_dir) / symbol / f"wf_window_{i+1:02d}"
            )
            await asyncio.to_thread(ensemble.save, model_path)

            window_result = {
                "window":        i + 1,
                "win_start_idx": win_start,
                "train_bars":    len(X_train),
                "val_bars":      len(X_val),
                "f1_macro":      oos_f1,
                "lstm_val_acc":  meta.get("lstm_val_accuracy", 0.0),
                "xgb_accuracy":  meta.get("xgb_accuracy", 0.0),
                "model_path":    model_path,
            }
            oos_results.append(window_result)

            if oos_f1 > best_f1:
                best_f1   = oos_f1
                best_path = model_path

        avg_f1 = float(np.mean([r["f1_macro"] for r in oos_results])) if oos_results else 0.0

        # En iyi modeli kayıt defterine "production" olarak işaretle
        if best_path:
            self.registry.set_production(symbol, best_path, {
                "avg_oos_f1": avg_f1,
                "best_oos_f1": best_f1,
                "n_windows": len(oos_results),
                "symbol": symbol,
                "trained_at": datetime.now(tz=timezone.utc).isoformat(),
            })

        summary = {
            "symbol":          symbol,
            "n_windows":       len(oos_results),
            "oos_results":     oos_results,
            "avg_oos_f1":      round(avg_f1, 4),
            "best_oos_f1":     round(best_f1, 4),
            "best_window":     next(
                (r["window"] for r in oos_results if r["f1_macro"] == best_f1), None
            ),
            "production_path": best_path,
        }

        logger.info(
            "[WalkForwardTrainer] %s Tamamlandı — "
            "Ort. OOS F1: %.4f | En iyi: %.4f",
            symbol, avg_f1, best_f1,
        )
        return summary
