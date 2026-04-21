import asyncio
import logging
from contextlib import asynccontextmanager

from apscheduler.schedulers.background import BackgroundScheduler
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url

from app.config import settings
from app.database import AsyncSessionLocal, engine
from app.models import Base
from app.routers.admin import router as admin_router
from app.routers.news import router as news_router
from app.routers.ml_router import router as ml_router

logger = logging.getLogger(__name__)


def _run_ingest() -> None:
    async def _ingest() -> None:
        from app.services.ingestion import ingest_all_sources

        async with AsyncSessionLocal() as db:
            count = await ingest_all_sources(db)
            logger.info("Ingested %d new items", count)

    asyncio.run(_ingest())


def _run_cleanup() -> None:
    async def _cleanup() -> None:
        from app.services.cleanup import cleanup_old_news

        async with AsyncSessionLocal() as db:
            count = await cleanup_old_news(db)
            logger.info("Cleaned up %d old items", count)

    asyncio.run(_cleanup())


def _run_historical_eval() -> None:
    async def _eval() -> None:
        from app.services.historical_scoring import evaluate_due_signals

        count = await evaluate_due_signals()
        logger.info("Evaluated %d historical signal rows", count)

    asyncio.run(_eval())


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Create tables using sync engine (async create_all is unreliable in simple setups)
    parsed = make_url(settings.DATABASE_URL)
    sync_url = parsed.set(drivername="postgresql+psycopg2")
    sync_engine = create_engine(sync_url)
    Base.metadata.create_all(sync_engine)
    sync_engine.dispose()

    # Start scheduler
    scheduler = BackgroundScheduler()
    scheduler.add_job(
        _run_ingest,
        "interval",
        minutes=settings.INGEST_INTERVAL_MINUTES,
        id="ingest",
    )
    scheduler.add_job(
        _run_cleanup,
        "interval",
        minutes=settings.CLEANUP_INTERVAL_MINUTES,
        id="cleanup",
    )
    scheduler.add_job(
        _run_historical_eval,
        "interval",
        minutes=30,
        id="historical-eval",
    )
    scheduler.start()

    # ML Orkestratör — arka plan tarama döngüsü
    try:
        from app.orchestrator import orchestrator
        await orchestrator.start()
        logger.info("ML Orkestratör başlatıldı.")
    except Exception as exc:
        logger.warning("ML Orkestratör başlatılamadı (opsiyonel): %s", exc)

    yield

    # ML durdur
    try:
        from app.orchestrator import orchestrator
        await orchestrator.stop()
    except Exception:
        pass

    scheduler.shutdown(wait=False)
    await engine.dispose()


app = FastAPI(title="BIST Borsa Haberleri API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(news_router)
app.include_router(admin_router)
app.include_router(ml_router)


@app.get("/")
async def health_check() -> dict:
    return {"status": "ok"}
