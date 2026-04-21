"""
BIST ML Standalone Server
─────────────────────────
PostgreSQL olmadan sadece ML katmanını çalıştırır.
Telegram token yoksa bildirimler otomatik devre dışı.

Başlatma:
    python backend/ml_server.py

Endpoints:
    GET  /              → sağlık kontrolü
    GET  /ml/health     → ML sistem durumu
    GET  /ml/portfolio  → portföy özeti
    GET  /ml/trades     → işlem geçmişi
    GET  /ml/models     → yüklü modeller
    GET  /ml/signal/{symbol} → anlık sinyal
    POST /ml/retrain/{symbol} → yeniden eğitim
    POST /ml/backtest/{symbol} → backtest
"""
import asyncio
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Backend klasörünü path'e ekle
sys.path.insert(0, str(Path(__file__).parent))

# TF log gürültüsünü azalt
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

# .env dosyasını manuel yükle (python-dotenv olmasa da çalışır)
def _load_env(env_path: Path) -> None:
    if not env_path.exists():
        return
    with env_path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k and k not in os.environ:  # zaten set varsa geçme
                os.environ[k] = v

_load_env(Path(__file__).parent.parent / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ml_server")

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers.ml_router import router as ml_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Gerekli dizinleri oluştur
    for d in ["data", "models", "logs"]:
        Path(d).mkdir(exist_ok=True)

    logger.info("=" * 55)
    logger.info("  BIST ML Trading Bot — Standalone Modu")
    logger.info("=" * 55)
    logger.info("  Telegram  : DEVRE DISI (token yok)")
    logger.info("  Veritabani: SQLite  (data/paper_trades.sqlite)")
    logger.info("  Modeller  : models/")
    logger.info("  API Docs  : http://localhost:8001/docs")
    logger.info("=" * 55)

    # ML Orkestratörü başlat
    try:
        from app.orchestrator import orchestrator
        await orchestrator.start()
        logger.info("[OK] ML Orkestratör baslatildi (15 dk dongu)")
    except Exception as exc:
        logger.warning("[!!] ML Orkestratör baslatılamadi: %s", exc)

    yield

    # Temizlik
    try:
        from app.orchestrator import orchestrator
        await orchestrator.stop()
    except Exception:
        pass
    logger.info("ML Standalone Server durduruldu.")


app = FastAPI(
    title="BIST ML Trading Bot",
    description="LSTM-XGBoost Hibrit Sinyal Sistemi — Paper Trading",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ml_router)


@app.get("/", tags=["Health"])
async def root():
    return {
        "status": "ok",
        "service": "BIST ML Trading Bot",
        "mode": "standalone (no DB, no Telegram)",
        "docs": "/docs",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "ml_server:app",
        host="0.0.0.0",
        port=8001,
        reload=False,
        log_level="info",
    )
