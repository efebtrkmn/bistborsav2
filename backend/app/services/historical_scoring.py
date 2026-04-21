from __future__ import annotations

import logging
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone

from app.config import settings
from app.services.technicals import fetch_technical_snapshot

logger = logging.getLogger(__name__)


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(settings.HISTORY_DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_history_db() -> None:
    with closing(_connect()) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS signal_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                news_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                sentiment_label TEXT NOT NULL,
                created_at TEXT NOT NULL,
                entry_price REAL,
                confidence REAL NOT NULL,
                evaluated INTEGER NOT NULL DEFAULT 0,
                pnl_pct REAL,
                UNIQUE(news_id, symbol)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS symbol_scores (
                symbol TEXT PRIMARY KEY,
                total INTEGER NOT NULL DEFAULT 0,
                success INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        conn.commit()


def record_signal(news_id: str, symbol: str, sentiment_label: str, created_at: datetime, entry_price: float | None, confidence: float) -> None:
    init_history_db()
    with closing(_connect()) as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO signal_events
            (news_id, symbol, sentiment_label, created_at, entry_price, confidence, evaluated, pnl_pct)
            VALUES (?, ?, ?, ?, ?, ?, 0, NULL)
            """,
            (
                news_id,
                symbol.upper(),
                sentiment_label,
                created_at.astimezone(timezone.utc).isoformat(),
                entry_price,
                confidence,
            ),
        )
        conn.commit()


def signal_exists(news_id: str, symbol: str) -> bool:
    init_history_db()
    with closing(_connect()) as conn:
        row = conn.execute(
            "SELECT 1 FROM signal_events WHERE news_id = ? AND symbol = ? LIMIT 1",
            (news_id, symbol.upper()),
        ).fetchone()
    return row is not None


def get_success_rate(symbol: str) -> float | None:
    init_history_db()
    with closing(_connect()) as conn:
        row = conn.execute(
            "SELECT total, success FROM symbol_scores WHERE symbol = ?",
            (symbol.upper(),),
        ).fetchone()
    if not row or row["total"] <= 0:
        return None
    return (row["success"] / row["total"]) * 100.0


async def evaluate_due_signals() -> int:
    init_history_db()
    cutoff = datetime.now(timezone.utc) - timedelta(hours=24)

    with closing(_connect()) as conn:
        rows = conn.execute(
            """
            SELECT id, symbol, sentiment_label, entry_price, created_at
            FROM signal_events
            WHERE evaluated = 0 AND created_at <= ?
            ORDER BY created_at ASC
            LIMIT 500
            """,
            (cutoff.isoformat(),),
        ).fetchall()

        evaluated = 0
        for row in rows:
            entry = row["entry_price"]
            if entry is None or entry <= 0:
                conn.execute(
                    "UPDATE signal_events SET evaluated = 1 WHERE id = ?",
                    (row["id"],),
                )
                continue

            snapshot = await fetch_technical_snapshot(row["symbol"])
            current = snapshot.close
            if current is None or current <= 0:
                continue

            pnl_pct = ((current - entry) / entry) * 100.0
            sentiment = row["sentiment_label"]
            success = 0
            if sentiment == "positive" and pnl_pct > 0:
                success = 1
            elif sentiment == "negative" and pnl_pct < 0:
                success = 1

            conn.execute(
                """
                INSERT INTO symbol_scores(symbol, total, success)
                VALUES (?, 1, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    total = total + 1,
                    success = success + excluded.success
                """,
                (row["symbol"].upper(), success),
            )
            conn.execute(
                "UPDATE signal_events SET evaluated = 1, pnl_pct = ? WHERE id = ?",
                (pnl_pct, row["id"]),
            )
            evaluated += 1

        conn.commit()

    if evaluated:
        logger.info("Evaluated %d historical signals", evaluated)
    return evaluated
