"""
Paper Trading Motoru — 10.000 TL Sanal Sermaye.

Gerçek para kullanmadan, üretilen ML sinyallerini eş zamanlı olarak
izleyen ve portföy durumunu bellekte / SQLite'ta saklayan motor.

Özellikler:
    ✓ Açık pozisyonları takip eder (Long Only — BIST kısıtı).
    ✓ Her yeni bar'da stop-loss / take-profit kontrolü.
    ✓ Günlük P&L ve devre kesici.
    ✓ İşlem geçmişini SQLite'a kaydeder.
    ✓ Portföy özeti API endpoint'i için JSON çıktısı üretir.
"""
from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.backtest.risk import RiskManager, RiskParameters

logger = logging.getLogger(__name__)

DB_PATH = Path("data/paper_trading.sqlite")


@dataclass
class Position:
    """Açık pozisyon."""
    symbol:       str
    entry_price:  float
    lot:          int
    entry_time:   str
    sl_price:     float
    tp_price:     float
    atr:          float
    status:       str = "open"   # open | closed_tp | closed_sl | closed_signal


@dataclass
class ClosedTrade:
    """Kapanmış işlem kaydı."""
    symbol:      str
    entry_price: float
    exit_price:  float
    lot:         int
    entry_time:  str
    exit_time:   str
    pnl:         float
    pnl_comm:    float
    reason:      str
    won:         bool


class PaperTrader:
    """
    Paper Trading motorunun çekirdeği.

    Her sinyal döngüsünde (örn. 15 dk) çağrılır:
        on_bar(symbol, close, atr, signal)

    Portföy durumu:
        portfolio_summary() → dict
    """

    COMMISSION = 0.001   # %0.1

    def __init__(
        self,
        initial_capital: float = 10_000.0,
        risk_params: Optional[RiskParameters] = None,
        db_path: str = str(DB_PATH),
    ) -> None:
        self.initial_capital  = initial_capital
        self.cash             = initial_capital
        self.risk             = RiskManager(risk_params or RiskParameters(initial_capital=initial_capital))
        self._positions: dict[str, Position] = {}
        self._closed: list[ClosedTrade] = []
        self._db_path = db_path
        
        from app.trading.kelly import KellyCriterion
        self.kelly = KellyCriterion()
        
        self._init_db()

    # ------------------------------------------------------------------
    # Ana bar işleme
    # ------------------------------------------------------------------
    def on_bar(
        self,
        symbol:  str,
        close:   float,
        atr:     float,
        signal:  float,    # +1 / 0 / -1
        bar_ts:  Optional[str] = None,
        proba:   float = 0.5, # XGBoost olasılık skoru
    ) -> Optional[dict]:
        """
        Yeni bir fiyat barı ve ML sinyali işler.

        Returns:
            İşlem yapıldıysa trade dict, yoksa None.
        """
        from datetime import date
        self.risk.update_date(datetime.now(tz=timezone.utc).date())

        ts = bar_ts or datetime.now(tz=timezone.utc).isoformat()
        event = None

        # --- Açık pozisyon varsa yönet ---
        if symbol in self._positions:
            event = self._check_exit(symbol, close, signal, ts)
        # --- Giriş sinyali ---
        elif signal == 1.0 and self.risk.can_trade():
            event = self._enter(symbol, close, atr, ts, proba)

        return event

    # ------------------------------------------------------------------
    # Giriş
    # ------------------------------------------------------------------
    def _enter(
        self, symbol: str, close: float, atr: float, ts: str, proba: float = 0.5
    ) -> Optional[dict]:
        portfolio_val = self._portfolio_value(close)
        
        # Üst sınır (cap) olarak ATR tabanlı riskli lotu al
        atr_lot = self.risk.compute_lot(close, atr, portfolio_val)
        if atr_lot <= 0:
            return None

        # XGBoost olasılığına (proba) göre Kelly Kriteri ile dinamik lotu hesapla
        lot = self.kelly.compute_lot(proba, portfolio_val, close, atr_lot)
        
        if lot <= 0:
            logger.info("[PaperTrader] %s sinyal onaylandı ama Kelly lotu 0 (düşük güven). proba=%.2f", symbol, proba)
            return None

        cost = close * lot * (1 + self.COMMISSION)
        if cost > self.cash:
            lot = int(self.cash / (close * (1 + self.COMMISSION)))
            
        if lot <= 0:
            return None

        sl, tp = self.risk.compute_stops(close, atr, +1)
        self.cash -= close * lot * (1 + self.COMMISSION)

        pos = Position(
            symbol=symbol, entry_price=close, lot=lot,
            entry_time=ts, sl_price=sl, tp_price=tp, atr=atr,
        )
        self._positions[symbol] = pos
        logger.info(
            "[PaperTrader] AL %s @ %.2f | Lot=%d | SL=%.2f | TP=%.2f",
            symbol, close, lot, sl, tp,
        )
        return {"action": "BUY", "symbol": symbol, "price": close, "lot": lot}

    # ------------------------------------------------------------------
    # Çıkış
    # ------------------------------------------------------------------
    def _check_exit(
        self, symbol: str, close: float, signal: float, ts: str
    ) -> Optional[dict]:
        pos = self._positions[symbol]
        reason = None

        if close <= pos.sl_price:
            reason = "STOP_LOSS"
        elif close >= pos.tp_price:
            reason = "TAKE_PROFIT"
        elif signal == -1.0:
            reason = "SIGNAL"

        if reason:
            return self._close(symbol, close, reason, ts)
        return None

    def _close(
        self, symbol: str, close: float, reason: str, ts: str
    ) -> dict:
        pos = self._positions.pop(symbol)
        proceeds  = close * pos.lot
        gross_pnl = (close - pos.entry_price) * pos.lot
        comm      = (pos.entry_price + close) * pos.lot * self.COMMISSION
        net_pnl   = gross_pnl - comm
        self.cash += proceeds - comm

        self.risk.record_pnl(net_pnl)

        trade = ClosedTrade(
            symbol=symbol,
            entry_price=pos.entry_price,
            exit_price=close,
            lot=pos.lot,
            entry_time=pos.entry_time,
            exit_time=ts,
            pnl=round(gross_pnl, 2),
            pnl_comm=round(net_pnl, 2),
            reason=reason,
            won=net_pnl > 0,
        )
        self._closed.append(trade)
        self._save_trade(trade)

        logger.info(
            "[PaperTrader] %s %s @ %.2f | PnL=%.2f TL (%s)",
            reason, symbol, close, net_pnl,
            "KAR" if net_pnl > 0 else "ZARAR",
        )
        return {
            "action": reason, "symbol": symbol,
            "price": close, "pnl": round(net_pnl, 2),
        }

    # ------------------------------------------------------------------
    # Durum / Portföy
    # ------------------------------------------------------------------
    def _portfolio_value(self, ref_price: float = 0.0) -> float:
        open_val = sum(p.entry_price * p.lot for p in self._positions.values())
        return self.cash + open_val

    def portfolio_summary(self) -> dict:
        total_pnl = sum(t.pnl_comm for t in self._closed)
        win_trades = [t for t in self._closed if t.won]
        return {
            "initial_capital":  self.initial_capital,
            "cash":             round(self.cash, 2),
            "portfolio_value":  round(self._portfolio_value(), 2),
            "total_pnl":        round(total_pnl, 2),
            "total_return_pct": round(total_pnl / self.initial_capital * 100, 2),
            "open_positions":   len(self._positions),
            "total_trades":     len(self._closed),
            "win_rate":         round(len(win_trades) / max(len(self._closed), 1) * 100, 1),
            "circuit_open":     self.risk.circuit_open,
            "daily_pnl":        round(self.risk.daily_pnl, 2),
            "positions":        [
                {
                    "symbol": sym, "entry": p.entry_price,
                    "lot": p.lot, "sl": p.sl_price, "tp": p.tp_price,
                }
                for sym, p in self._positions.items()
            ],
        }

    def recent_trades(self, n: int = 20) -> list[dict]:
        return [asdict(t) for t in self._closed[-n:]]

    # ------------------------------------------------------------------
    # SQLite kalıcılık
    # ------------------------------------------------------------------
    def _init_db(self) -> None:
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._db_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS trades (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol      TEXT,
                entry_price REAL, exit_price REAL, lot INTEGER,
                entry_time  TEXT, exit_time TEXT,
                pnl         REAL, pnl_comm REAL,
                reason      TEXT, won       INTEGER,
                created_at  TEXT DEFAULT (datetime('now'))
            )
        """)
        conn.commit()
        conn.close()

    def _save_trade(self, t: ClosedTrade) -> None:
        try:
            conn = sqlite3.connect(self._db_path)
            conn.execute("""
                INSERT INTO trades
                    (symbol, entry_price, exit_price, lot,
                     entry_time, exit_time, pnl, pnl_comm, reason, won)
                VALUES (?,?,?,?,?,?,?,?,?,?)
            """, (
                t.symbol, t.entry_price, t.exit_price, t.lot,
                t.entry_time, t.exit_time, t.pnl, t.pnl_comm,
                t.reason, int(t.won),
            ))
            conn.commit()
            conn.close()
        except Exception as exc:
            logger.warning("[PaperTrader] DB kayıt hatası: %s", exc)
