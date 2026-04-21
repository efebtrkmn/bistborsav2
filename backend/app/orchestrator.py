"""
ML Orkestratör — Tüm Sistemin Koordinasyon Merkezi.

Her çalışma döngüsünde (default: 15 dakika):
    1. Seans kontrolü (BIST 10:00-18:00 arası aktif)
    2. BIST 100 sembolleri için OHLCV çek (yfinance)
    3. Özellik pipeline uygula
    4. Eğitilmiş model yoksa eğit (WalkForwardTrainer)
    5. ML ile sinyal üret
    6. PaperTrader üzerinden pozisyonu güncelle
    7. Önemli olayları Telegram'a gönder

Model Yaşam Döngüsü:
    • Sistem başlarken production modeli yükle.
    • Her Pazar 00:00'da yeniden eğit (walk-forward yeni pencere).
    • Modeli ModelRegistry'e kaydet.

Singleton:
    Orchestrator tek instance olarak FastAPI lifespan'i içinde
    BackgroundScheduler tarafından çalıştırılır.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone, time as dtime
from pathlib import Path
from typing import Optional

import numpy as np

from app.config import settings
from app.data_pipeline.providers.yfinance_provider import YFinanceProvider
from app.features.pipeline import FeaturePipeline
from app.ml.ensemble import HybridEnsemble
from app.ml.model_registry import ModelRegistry
from app.ml.trainer import WalkForwardTrainer
from app.trading.paper_trader import PaperTrader
from app.trading.telegram_notifier import notifier as telegram
from app.backtest.risk import RiskParameters

logger = logging.getLogger(__name__)

MODELS_DIR   = "models"
DATA_DIR     = "data"
BIST_OPEN    = dtime(7, 0, 0)   # UTC = 10:00 TRT
BIST_CLOSE   = dtime(15, 0, 0)  # UTC = 18:00 TRT

# BIST 100 — yüksek hacimli 20 sembol (production'da BIST100_SYMBOLS kullanılabilir)
WATCH_SYMBOLS = [
    # Bankacılık
    "AKBNK.IS", "GARAN.IS", "HALKB.IS", "ISCTR.IS", "VAKBN.IS",
    # Sanayi / Enerji
    "THYAO.IS", "EREGL.IS", "TUPRS.IS", "PETKM.IS", "ENKAI.IS",
    # Otomotiv / Teknoloji
    "FROTO.IS", "TOASO.IS", "ARCLK.IS", "TCELL.IS", "ASELS.IS",
    # Holding / Perakende
    "KCHOL.IS", "SAHOL.IS", "SISE.IS",  "BIMAS.IS", "MGROS.IS",
]

# Eş zamanlı eğitim limiti — 7700X için 4 paralel eğitim dengeli
TRAIN_CONCURRENT = 4


class MLOrchestrator:
    """
    Ana orkestratör. FastAPI lifespan'i içinde başlatılır.

    Kullanım:
        orchestrator = MLOrchestrator()
        await orchestrator.start()    # Arka plan döngüsünü başlatır
        await orchestrator.stop()
    """

    def __init__(
        self,
        watch_symbols: Optional[list[str]] = None,
        scan_interval: int = 900,   # saniye (15 dk)
        retrain_day:   int = 6,     # 6 = Pazar
    ) -> None:
        self.symbols       = watch_symbols or WATCH_SYMBOLS
        self.scan_interval = scan_interval
        self.retrain_day   = retrain_day

        self._provider  = YFinanceProvider(filter_session=False)
        self._registry  = ModelRegistry(MODELS_DIR)
        self._trader    = PaperTrader(
            initial_capital=10_000.0,
            risk_params=RiskParameters(initial_capital=10_000.0),
        )
        self._models:   dict[str, HybridEnsemble] = {}
        self._pipelines: dict[str, FeaturePipeline] = {}
        self._running   = False
        self._task: Optional[asyncio.Task] = None
        
        from app.ml.regime_detector import RegimeDetector
        self._regime_detector = RegimeDetector()
        self.current_regime = {"regime": -1, "label": "Unknown", "confidence": 0.0}

    # ------------------------------------------------------------------
    # Başlatma / Durdurma
    # ------------------------------------------------------------------
    async def start(self) -> None:
        """Arka plan tarama döngüsünü başlatır."""
        self._running = True
        await self._load_or_train_all()
        await telegram.send_system_start()
        self._task = asyncio.create_task(self._loop())
        logger.info("[Orchestrator] Başlatıldı. %d sembol izleniyor.", len(self.symbols))

    async def stop(self) -> None:
        """Döngüyü durdurur."""
        self._running = False
        if self._task:
            self._task.cancel()
        logger.info("[Orchestrator] Durduruldu.")

    # ------------------------------------------------------------------
    # Ana döngü
    # ------------------------------------------------------------------
    async def _loop(self) -> None:
        while self._running:
            try:
                await self._scan_cycle()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.error("[Orchestrator] Döngü hatası: %s", exc, exc_info=True)
                await telegram.send_error(str(exc))

            await asyncio.sleep(self.scan_interval)

    async def _scan_cycle(self) -> None:
        """Tek tarama döngüsü."""
        now_utc = datetime.now(tz=timezone.utc)

        # Seans dışında çalışma
        if not self._is_session_active(now_utc):
            logger.debug("[Orchestrator] Seans dışı, bekleniyor.")
            return

        # Pazar günü yeniden eğitim
        if now_utc.weekday() == self.retrain_day and now_utc.hour == 7:
            logger.info("[Orchestrator] Haftalık yeniden eğitim başlıyor...")
            await self._load_or_train_all(force_retrain=True)

        # Güncel Piyasa Rejimi
        await self._update_regime()

    async def _update_regime(self) -> None:
        """BIST 100 endeksini çekerek GMM ile güncel piyasa rejimini belirler."""
        from datetime import timedelta
        end = datetime.now(tz=timezone.utc)
        start = end - timedelta(days=365*2)
        df_bist = await self._provider.get_ohlcv("XU100.IS", "1d", start=start, end=end)
        
        if df_bist is None or len(df_bist) < 50:
            return
            
        if not self._regime_detector._is_fitted:
            if not self._regime_detector.load():
                logger.info("[Orchestrator] Regime model eğitiliyor (XU100)...")
                await asyncio.to_thread(self._regime_detector.fit, df_bist)
                
        self.current_regime = await asyncio.to_thread(self._regime_detector.predict, df_bist)
        logger.info("[Orchestrator] Güncel Piyasa Rejimi: %s (Güven: %.1f%%)", 
                    self.current_regime.get("label", "Unknown"), 
                    self.current_regime.get("confidence", 0.0) * 100)

        # Sembol tarama
        events = await asyncio.gather(
            *[self._process_symbol(sym) for sym in self.symbols],
            return_exceptions=True,
        )

        # 18:00 TRT yakını → Günlük özet gönder
        now_utc = datetime.now(tz=timezone.utc)
        if now_utc.hour == 14 and now_utc.minute < 16:
            summary = self._trader.portfolio_summary()
            await telegram.send_daily_summary(summary)

        errors = [e for e in events if isinstance(e, Exception)]
        if errors:
            logger.warning("[Orchestrator] %d sembol hatası.", len(errors))

    # ------------------------------------------------------------------
    # Sembol işleme
    # ------------------------------------------------------------------
    async def _process_symbol(self, symbol: str) -> None:
        """
        Tek sembol için veri çek → sinyal üret → paper trade.
        """
        sym_clean = symbol.replace(".IS", "")

        # --- Veri (günlük bar — 15m veri yfinance kısıtı var) ---
        from datetime import timedelta
        end   = datetime.now(tz=timezone.utc)
        start = end - timedelta(days=180)
        df_raw = await self._provider.get_ohlcv(symbol, "1d", start=start, end=end)
        if df_raw is None or len(df_raw) < 30:
            logger.debug("[Orchestrator] %s yetersiz veri.", sym_clean)
            return

        # --- Özellik ---
        pipe = self._pipelines.get(sym_clean)
        if pipe is None:
            logger.debug("[Orchestrator] %s pipeline yok, atlanıyor.", sym_clean)
            return

        try:
            X, _ = await pipe.transform_async(df_raw)
        except Exception as exc:
            logger.warning("[Orchestrator] %s transform hatası: %s", sym_clean, exc)
            return

        if len(X) < 25:
            return

        # --- Sinyal ---
        model = self._models.get(sym_clean)
        if model is None:
            return

        signal = model.predict_signal(X)
        proba  = model.predict_proba_latest(X)
        confidence = float(max(proba) * 100)

        close = float(df_raw["close"].iloc[-1])

        # ATR (teknik özellikler içinden çek ya da yaklaşık hesapla)
        from app.features.technical import TechnicalFeatures
        df_tech = TechnicalFeatures().compute(df_raw.copy(), symbol=sym_clean)
        atr_val = float(df_tech["atr_14"].iloc[-1]) if "atr_14" in df_tech.columns else close * 0.015

        # --- Rejim Filtresi ---
        regime_label = self.current_regime.get("label", "Unknown")
        if signal == 1.0:
            if regime_label == "Sideways" and confidence < 70.0:
                logger.debug("[%s] Rejim: Sideways, Confidence %.1f yetersiz (min 70)", sym_clean, confidence)
                signal = 0.0
            elif regime_label == "Trend" and confidence < 55.0:
                logger.debug("[%s] Rejim: Trend, Confidence %.1f yetersiz (min 55)", sym_clean, confidence)
                signal = 0.0
            elif regime_label == "HighVol" and confidence < 80.0:
                logger.debug("[%s] Rejim: HighVol, Confidence %.1f yetersiz (min 80)", sym_clean, confidence)
                signal = 0.0

        # --- Paper Trade ---
        event = self._trader.on_bar(sym_clean, close, atr_val, signal, proba=float(max(proba)))

        # --- Bildirim ---
        if event and confidence >= settings.TELEGRAM_CONFIDENCE_THRESHOLD:
            await self._notify_event(event, close, atr_val, confidence)

        # Devre kesici kontrolü
        if self._trader.risk.circuit_open:
            pnl = self._trader.risk.daily_pnl
            await telegram.send_circuit_breaker(pnl)

    # ------------------------------------------------------------------
    # Model yükleme / eğitim
    # ------------------------------------------------------------------
    async def _load_or_train_all(self, force_retrain: bool = False) -> None:
        """Tüm sembollerin modelini yükle; eksikse paralel eğit (TRAIN_CONCURRENT limiti)."""
        logger.info("[Orchestrator] Model yükleme başlıyor (%d sembol)...", len(self.symbols))

        sem = asyncio.Semaphore(TRAIN_CONCURRENT)

        async def _bounded(sym_full: str) -> None:
            sym_clean = sym_full.replace(".IS", "")
            async with sem:
                await self._load_or_train(sym_clean, sym_full, force_retrain)

        await asyncio.gather(*[_bounded(sym) for sym in self.symbols])
        trained = len(self._models)
        logger.info("[Orchestrator] Hazır: %d/%d model yüklendi.", trained, len(self.symbols))

    async def _load_or_train(
        self, sym_clean: str, sym_full: str, force: bool
    ) -> None:
        prod_path = self._registry.get_production_path(sym_clean)

        if prod_path and not force:
            pipe_path = f"{prod_path}/pipeline.pkl"
            import os
            if os.path.exists(pipe_path):
                try:
                    self._models[sym_clean] = HybridEnsemble.load(prod_path)
                    self._pipelines[sym_clean] = FeaturePipeline.load(pipe_path)
                    logger.info("[Orchestrator] %s modeli ve pipeline yüklendi.", sym_clean)
                    return
                except Exception as exc:
                    logger.warning("[Orchestrator] %s yükleme hatası: %s", sym_clean, exc)
            else:
                logger.warning("[Orchestrator] %s pipeline bulunamadı, yeniden eğitilecek.", sym_clean)


        # Eğit
        logger.info("[Orchestrator] %s yeni eğitim başlıyor...", sym_clean)
        await self._train_symbol(sym_clean, sym_full)


    async def _train_symbol(self, sym_clean: str, sym_full: str) -> None:
        """Walk-forward egitim baslatir (gunluk veri — hizli mod)."""
        from datetime import timedelta
        end   = datetime.now(tz=timezone.utc)
        start = end - timedelta(days=365 * 3)  # 3 yil gunluk veri

        try:
            df_raw = await self._provider.get_ohlcv(sym_full, "1d", start=start, end=end)
            if df_raw is None or len(df_raw) < 120:
                logger.warning("[Orchestrator] %s egitim icin yeterli veri yok.", sym_clean)
                return

            pipe = FeaturePipeline(use_pca=True, label_h=5)
            X, y = await pipe.fit_transform_async(df_raw, symbol=sym_clean)
            self._pipelines[sym_clean] = pipe

            n = len(X)
            if n < 80:
                logger.warning("[Orchestrator] %s ozellik matrisi cok kucuk (%d).", sym_clean, n)
                return

            # Gunluk veri: tek pencere, %80 egitim / %20 dogrulama (Purged)
            gap = 5 # Etiket ufku kadar purge (data leakage engelleme)
            split = int(n * 0.80)
            if split + gap >= n:
                gap = 0
                
            X_train, y_train = X[:split], y[:split]
            X_val,   y_val   = X[split+gap:], y[split+gap:]

            logger.info(
                "[Orchestrator] %s LSTM+XGBoost purged egitim basliyor "
                "(train=%d, purge_gap=%d, val=%d bar)...",
                sym_clean, len(X_train), gap, len(X_val),
            )

            ensemble = HybridEnsemble(
                lookback=20,
                latent_dim=24,          # daha derin latent uzay
                xgb_params={
                    "n_estimators":  300,
                    "max_depth":     6,
                    "learning_rate": 0.04,
                    "subsample":     0.8,
                    "colsample_bytree": 0.8,
                    "min_child_weight": 3,
                    "gamma":         0.1,
                },
            )

            meta = await asyncio.to_thread(
                ensemble.fit, X_train, y_train, X_val, y_val, 60  # 60 epoch
            )

            # Modeli kaydet
            model_path = str(Path(MODELS_DIR) / sym_clean / "v1")
            await asyncio.to_thread(ensemble.save, model_path)
            
            # Pipeline'ı kaydet
            pipe_path = f"{model_path}/pipeline.pkl"
            await asyncio.to_thread(pipe.save, pipe_path)

            self._registry.set_production(sym_clean, model_path, {
                "lstm_val_acc": meta.get("lstm_val_accuracy", 0),
                "xgb_f1":      meta.get("xgb_f1_macro", 0),
                "n_train":     len(X_train),
                "n_val":       len(X_val),
                "trained_at":  datetime.now(tz=timezone.utc).isoformat(),
            })

            self._models[sym_clean] = ensemble
            logger.info(
                "[Orchestrator] %s egitim tamam — LSTM val_acc=%.3f | XGB F1=%.3f",
                sym_clean,
                meta.get("lstm_val_accuracy", 0),
                meta.get("xgb_f1_macro", 0),
            )
        except Exception as exc:
            logger.error("[Orchestrator] %s egitim hatasi: %s", sym_clean, exc)

    # ------------------------------------------------------------------
    # Yardımcılar
    # ------------------------------------------------------------------
    @staticmethod
    def _is_session_active(now: datetime) -> bool:
        """BIST seansı açık mı? (UTC bazlı)"""
        wday = now.weekday()
        if wday >= 5:   # Cumartesi, Pazar
            return False
        t = now.time().replace(tzinfo=None)
        return BIST_OPEN <= t <= BIST_CLOSE

    async def _notify_event(
        self, event: dict, close: float, atr: float, confidence: float
    ) -> None:
        action = event.get("action")
        symbol = event.get("symbol", "?")

        if action == "BUY":
            from app.backtest.risk import RiskParameters
            rp = RiskParameters()
            sl, tp = rp.atr_sl_mult * atr, rp.atr_tp_mult * atr
            await telegram.send_buy_signal(
                symbol=symbol, price=close,
                lot=event.get("lot", 0),
                sl=close - sl, tp=close + tp,
                confidence=confidence,
            )
        elif action in ("STOP_LOSS", "TAKE_PROFIT", "SIGNAL"):
            await telegram.send_exit_signal(
                symbol=symbol, price=close,
                pnl=event.get("pnl", 0.0),
                reason=action,
            )

    # ------------------------------------------------------------------
    # Dışarıya açık API
    # ------------------------------------------------------------------
    def get_portfolio(self) -> dict:
        return self._trader.portfolio_summary()

    def get_recent_trades(self, n: int = 20) -> list[dict]:
        return self._trader.recent_trades(n)

    def get_model_summary(self) -> dict:
        return {
            "registered_symbols": self._registry.list_symbols(),
            "loaded_models":      list(self._models.keys()),
            "registry_summary":   self._registry.summary(),
        }


# Singleton — main.py tarafından başlatılır
orchestrator = MLOrchestrator()
