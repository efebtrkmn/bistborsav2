"""
ML API Router — FastAPI Endpoint'leri.

Tüm ML sinyal, portföy ve model yönetim endpoint'leri.

Endpoint'ler:
    GET  /ml/portfolio          — Paper trading portföy durumu
    GET  /ml/trades             — Son işlemler
    GET  /ml/signal/{symbol}    — Sembol için anlık ML sinyali
    GET  /ml/models             — Yüklü model özeti
    POST /ml/retrain/{symbol}   — Manuel yeniden eğitim tetikle
    GET  /ml/backtest/{symbol}  — Hızlı backtest çalıştır
    GET  /ml/health             — ML sistem sağlık kontrolü
"""
from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query
from pydantic import BaseModel

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ml", tags=["ML Trading"])


# ------------------------------------------------------------------
# Response Şemaları
# ------------------------------------------------------------------
class PortfolioResponse(BaseModel):
    initial_capital:  float
    cash:             float
    portfolio_value:  float
    total_pnl:        float
    total_return_pct: float
    open_positions:   int
    total_trades:     int
    win_rate:         float
    circuit_open:     bool
    daily_pnl:        float
    positions:        list[dict]


class SignalResponse(BaseModel):
    symbol:     str
    signal:     float      # +1 / 0 / -1
    signal_str: str        # AL / NÖTR / SAT
    confidence: float      # 0–100
    probabilities: dict    # {buy: float, neutral: float, sell: float}
    price:      float
    timestamp:  str


class BacktestResponse(BaseModel):
    symbol:           str
    sharpe:           float
    max_drawdown_pct: float
    win_rate_pct:     float
    total_return_pct: float
    total_trades:     int
    profit_factor:    float


# ------------------------------------------------------------------
# Endpoint Implementasyonları
# ------------------------------------------------------------------
@router.get("/portfolio", response_model=PortfolioResponse, summary="Paper Trading Portföyü")
async def get_portfolio():
    """Anlık paper trading portföy durumunu döndürür."""
    from app.orchestrator import orchestrator
    return orchestrator.get_portfolio()


@router.get("/trades", summary="Son İşlemler")
async def get_trades(n: int = Query(20, ge=1, le=200)):
    """Son N kapanmış işlemi listeler."""
    from app.orchestrator import orchestrator
    return {"trades": orchestrator.get_recent_trades(n)}


@router.get("/signal/{symbol}", response_model=SignalResponse, summary="Anlık ML Sinyali")
async def get_signal(symbol: str):
    """
    Belirtilen BIST sembolü için ML sinyali üretir.

    Args:
        symbol: Büyük harf BIST sembolü (örn. THYAO, AKBNK).
                .IS eki opsiyoneldir.
    """
    from app.orchestrator import orchestrator
    from app.data_pipeline.providers.yfinance_provider import YFinanceProvider
    from app.features.pipeline import FeaturePipeline
    from datetime import datetime, timezone, timedelta

    sym_clean = symbol.upper().replace(".IS", "")
    sym_full  = sym_clean + ".IS"

    # Model yüklü mü?
    if sym_clean not in orchestrator._models:
        raise HTTPException(
            status_code=404,
            detail=f"{sym_clean} için eğitilmiş model bulunamadı. "
                   f"Önce /ml/retrain/{sym_clean} çağrın.",
        )

    model  = orchestrator._models[sym_clean]
    pipe   = orchestrator._pipelines.get(sym_clean)

    # Veri çek (günlük bar — 15m verisi yfinance'da 60 gün sınırlı)
    provider = YFinanceProvider(filter_session=False)
    end   = datetime.now(tz=timezone.utc)
    start = end - timedelta(days=180)

    df_raw = await provider.get_ohlcv(sym_full, "1d", start=start, end=end)
    if df_raw is None or len(df_raw) < 30:
        raise HTTPException(status_code=503, detail="Yeterli veri yok.")

    if pipe is None:
        pipe = FeaturePipeline(use_pca=True)
        try:
            X, _ = await pipe.fit_transform_async(df_raw, symbol=sym_clean)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))
    else:
        X, _ = await pipe.transform_async(df_raw)

    if len(X) < 25:
        raise HTTPException(status_code=503, detail="Yeterli özellik verisi yok.")

    signal  = model.predict_signal(X)
    proba   = model.predict_proba_latest(X)
    conf    = float(max(proba) * 100)
    close   = float(df_raw["close"].iloc[-1])

    label_map = {1.0: "AL", 0.0: "NÖTR", -1.0: "SAT"}

    return SignalResponse(
        symbol=sym_clean,
        signal=signal,
        signal_str=label_map.get(signal, "NÖTR"),
        confidence=round(conf, 1),
        probabilities={
            "sell":    round(float(proba[0]) * 100, 1),
            "neutral": round(float(proba[1]) * 100, 1),
            "buy":     round(float(proba[2]) * 100, 1),
        },
        price=round(close, 2),
        timestamp=datetime.now(tz=timezone.utc).isoformat(),
    )


@router.get("/models", summary="Model Özeti")
async def get_models():
    """Yüklü ML model özetini döndürür."""
    from app.orchestrator import orchestrator
    return orchestrator.get_model_summary()


@router.post("/retrain/{symbol}", summary="Manuel Yeniden Eğitim")
async def retrain(symbol: str, background_tasks: BackgroundTasks):
    """
    Belirtilen sembol için walk-forward eğitimi arka planda başlatır.
    Eğitim süres uzun olduğu için (1-5 dk) yanıt hemen döner.
    """
    from app.orchestrator import orchestrator
    import asyncio

    sym_clean = symbol.upper().replace(".IS", "")
    sym_full  = sym_clean + ".IS"

    async def _retrain():
        await orchestrator._train_symbol(sym_clean, sym_full)

    background_tasks.add_task(asyncio.run, _retrain())

    return {
        "status":  "started",
        "symbol":  sym_clean,
        "message": f"{sym_clean} için yeniden eğitim arka planda başlatıldı.",
    }


@router.get("/backtest/{symbol}", response_model=BacktestResponse, summary="Hızlı Backtest")
async def quick_backtest(
    symbol: str,
    days:   int = Query(365, ge=90, le=730, description="Backtest periyodu (gün)"),
):
    """
    Belirtilen sembol için hızlı backtest çalıştırır.

    Not: Bu endpoint model eğitimini yeniden yapmaz;
    var olan modeli kullanır.
    """
    from app.orchestrator import orchestrator
    from app.data_pipeline.providers.yfinance_provider import YFinanceProvider
    from app.features.pipeline import FeaturePipeline
    from app.features.technical import TechnicalFeatures
    from app.ml.lstm_model import create_sequences, labels_to_classes
    from app.backtest.engine import BacktestEngine
    from app.backtest.risk import RiskParameters
    from datetime import datetime, timezone, timedelta
    import numpy as np

    sym_clean = symbol.upper().replace(".IS", "")
    sym_full  = sym_clean + ".IS"

    if sym_clean not in orchestrator._models:
        raise HTTPException(status_code=404, detail=f"{sym_clean} modeli bulunamadı.")

    model = orchestrator._models[sym_clean]
    pipe  = orchestrator._pipelines.get(sym_clean)

    provider = YFinanceProvider(filter_session=False)
    end   = datetime.now(tz=timezone.utc)
    start = end - timedelta(days=days)
    df_raw = await provider.get_ohlcv(sym_full, "1d", start=start, end=end)

    if df_raw is None or len(df_raw) < 60:
        raise HTTPException(status_code=503, detail="Yeterli veri yok.")

    if pipe is None:
        pipe = FeaturePipeline(use_pca=True, label_h=5)
        X, y = await pipe.fit_transform_async(df_raw, symbol=sym_clean)
    else:
        X, y = await pipe.transform_async(df_raw)

    X_seq, y_seq = create_sequences(X, labels_to_classes(y), lookback=20)
    z = model._lstm.encode(X_seq)
    X_joint = np.hstack([z, X_seq[:, -1, :]])
    signals_list = model._xgb.predict_signal(X_joint).tolist()

    df_tech = TechnicalFeatures().compute(df_raw.copy(), symbol=sym_clean)
    atr_vals = df_tech["atr_14"].fillna(df_tech["atr_14"].mean()).tolist()

    n = len(df_raw)
    signals_padded = [0.0] * 20 + signals_list
    signals_padded = signals_padded[:n]
    atr_padded = atr_vals[:n]

    engine = BacktestEngine(initial_capital=10_000.0)
    result = engine.run(df_raw, signals_padded, atr_padded, sym_clean)
    m = result.summary()

    return BacktestResponse(
        symbol=sym_clean,
        sharpe=m.get("sharpe", 0.0),
        max_drawdown_pct=m.get("max_drawdown_pct", 0.0),
        win_rate_pct=m.get("win_rate_pct", 0.0),
        total_return_pct=m.get("return_total_pct", 0.0),
        total_trades=m.get("total_trades", 0),
        profit_factor=m.get("profit_factor", 0.0),
    )


@router.get("/regime", summary="Güncel Piyasa Rejimi (BIST100)")
async def get_market_regime():
    from app.orchestrator import orchestrator
    regime_data = orchestrator.current_regime
    return regime_data

@router.get("/health", summary="ML Sistem Sağlık Kontrolü")
async def ml_health():
    """ML sistemi bileşenlerini kontrol eder."""
    from app.orchestrator import orchestrator

    checks = {
        "orchestrator_running": orchestrator._running,
        "loaded_models":        len(orchestrator._models),
        "open_positions":       orchestrator._trader.portfolio_summary()["open_positions"],
        "circuit_breaker":      orchestrator._trader.risk.circuit_open,
        "telegram_configured":  False,
    }

    try:
        from app.config import settings
        checks["telegram_configured"] = settings.is_telegram_configured
    except Exception:
        pass

    status = "ok" if checks["loaded_models"] >= 0 else "degraded"
    return {"status": status, "checks": checks}
