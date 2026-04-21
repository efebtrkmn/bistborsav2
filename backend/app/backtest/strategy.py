"""
Backtrader ML Sinyal Stratejisi.

HybridEnsemble predict_signal() çıktısını alır ve
BIST risk kurallarını uygulayarak emir verir.

Strateji Mantığı:
    +1 (Al)  → Long pozisyon aç (üst limit yoksa)
    -1 (Sat) → Açık long pozisyonu kapat
     0 (Nötr)→ Bekle

BIST kısıtı:
    - Bu backtest short pozisyon içermez (açığa satış paper trading'de
      pratik değil, T+2 takas zorunluluğu).
    - Yalnızca Long–Flat (açık / kapalı) strateji uygulanır.

Özellikler:
    ✓ ATR tabanlı dinamik lot büyüklüğü (RiskManager).
    ✓ Günlük %5 devre kesici.
    ✓ ATR stop-loss ve take-profit yönetimi.
    ✓ Komisyon ve slipaj dahil.
    ✓ Her bar'da işlem kaydı (logs) tutulur.
"""
from __future__ import annotations

import logging
from typing import Optional

import backtrader as bt  # type: ignore
import numpy as np

from .risk import RiskManager, RiskParameters

logger = logging.getLogger(__name__)


class MLSignalStrategy(bt.Strategy):
    """
    Backtrader stratejisi — ML sinyalini işleme çevirir.

    params:
        signals    : list[float] — ML model çıktısı {-1, 0, +1}.
                     OHLCV verisiyle aynı uzunlukta olmalıdır.
        atr_values : list[float] — ATR14 değerleri (pozisyon büyüklüğü için).
        risk_params: RiskParameters — risk parametreleri.
        verbose    : True ise her işlemi logla.
    """

    params = dict(
        signals=[],
        atr_values=[],
        risk_params=None,
        verbose=True,
    )

    def __init__(self) -> None:
        self.risk = RiskManager(self.p.risk_params or RiskParameters())

        # İndikatörler (sadece strateji logu için)
        self.order: Optional[bt.Order] = None
        self._bar_idx = 0
        self._trade_log: list[dict] = []
        self._equity_log: list[float] = []
        self._entry_price: Optional[float] = None
        self._entry_atr:   Optional[float] = None
        self._sl_price:    Optional[float] = None
        self._tp_price:    Optional[float] = None

    def log(self, msg: str) -> None:
        if self.p.verbose:
            dt = self.datas[0].datetime.date(0)
            logger.debug("[Strategy] %s | %s", dt, msg)

    # ------------------------------------------------------------------
    # Bar işleme
    # ------------------------------------------------------------------
    def next(self) -> None:
        idx = self._bar_idx
        self._bar_idx += 1

        # Portföy değeri kaydet
        self._equity_log.append(self.broker.getvalue())

        # Tarih güncelle (devre kesici için)
        bar_date = self.datas[0].datetime.date(0)
        self.risk.update_date(bar_date)

        # Bekleyen emir varsa bugün işlem yapma
        if self.order:
            return

        # Sinyal ve ATR al
        signal = self._get_signal(idx)
        atr    = self._get_atr(idx)

        close  = self.data.close[0]

        # Açık pozisyon varsa stop/tp kontrolü
        if self.position:
            self._manage_open_position(close, atr)
            return

        # Devre kesici
        if not self.risk.can_trade():
            return

        # Giriş sinyali
        if signal == 1.0:  # AL
            self._enter_long(close, atr)
        # signal == -1 → short açmıyoruz (BIST kısıtı)
        # signal ==  0 → bekle

    def _get_signal(self, idx: int) -> float:
        """Sinyaller listesinden güvenli indeksleme."""
        signals = self.p.signals
        if not signals or idx >= len(signals):
            return 0.0
        return float(signals[idx])

    def _get_atr(self, idx: int) -> float:
        """ATR değeri; yoksa kapanışın %1.5'i."""
        atr_vals = self.p.atr_values
        if not atr_vals or idx >= len(atr_vals):
            return self.data.close[0] * 0.015
        v = float(atr_vals[idx])
        return v if v > 0 else self.data.close[0] * 0.015

    # ------------------------------------------------------------------
    # Pozisyon yönetimi
    # ------------------------------------------------------------------
    def _enter_long(self, price: float, atr: float) -> None:
        """Long pozisyon aç."""
        portfolio_val = self.broker.getvalue()
        lot = self.risk.compute_lot(price, atr, portfolio_val)
        if lot <= 0:
            self.log(f"Lot=0, işlem yok. Fiyat={price:.2f}, ATR={atr:.2f}")
            return

        self._sl_price, self._tp_price = self.risk.compute_stops(price, atr, +1)
        self._entry_price = price
        self._entry_atr   = atr

        self.order = self.buy(size=lot)
        self.log(
            f"AL  | Lot={lot} | Fiyat={price:.2f} | "
            f"SL={self._sl_price:.2f} | TP={self._tp_price:.2f}"
        )

    def _manage_open_position(self, price: float, atr: float) -> None:
        """
        Açık pozisyon için stop-loss / take-profit kontrol eder.
        Backtrader stop-order yerine manuel kontrol kullanır
        (daha gerçekçi simülasyon).
        """
        if self._sl_price is None or self._tp_price is None:
            return

        size = self.position.size
        if price <= self._sl_price:
            # Stop-loss tetiklendi
            self.order = self.sell(size=size)
            self.log(f"STOP  | Fiyat={price:.2f} | SL={self._sl_price:.2f}")

        elif price >= self._tp_price:
            # Take-profit tetiklendi
            self.order = self.sell(size=size)
            self.log(f"TP    | Fiyat={price:.2f} | TP={self._tp_price:.2f}")

    # ------------------------------------------------------------------
    # Emir bildirimi
    # ------------------------------------------------------------------
    def notify_order(self, order: bt.Order) -> None:
        if order.status in (order.Submitted, order.Accepted):
            return

        if order.status == order.Completed:
            if order.isbuy():
                self.log(
                    f"EMIR TAMAM (AL) | "
                    f"Fiyat={order.executed.price:.2f} | "
                    f"Maliyet={order.executed.value:.2f} TL | "
                    f"Komisyon={order.executed.comm:.2f} TL"
                )
            else:
                self.log(
                    f"EMIR TAMAM (SAT) | "
                    f"Fiyat={order.executed.price:.2f}"
                )

        elif order.status in (order.Canceled, order.Margin, order.Rejected):
            self.log(f"Emir iptal/hata: {order.status}")

        self.order = None

    def notify_trade(self, trade: bt.Trade) -> None:
        if not trade.isclosed:
            return

        pnl = trade.pnl
        pnlcomm = trade.pnlcomm
        self.risk.record_pnl(pnlcomm)

        self._trade_log.append({
            "open_date":  bt.num2date(trade.dtopen).strftime("%Y-%m-%d %H:%M"),
            "close_date": bt.num2date(trade.dtclose).strftime("%Y-%m-%d %H:%M"),
            "size":       trade.size,
            "entry":      round(trade.price, 2),
            "pnl":        round(pnl, 2),
            "pnl_comm":   round(pnlcomm, 2),
            "won":        pnlcomm > 0,
        })

        self.log(
            f"İŞLEM KAPANDI | PnL={pnl:.2f} TL "
            f"(komisyon dahil: {pnlcomm:.2f} TL)"
        )

        # Pozisyon ve stop sıfırla
        self._entry_price = None
        self._entry_atr   = None
        self._sl_price    = None
        self._tp_price    = None

    # ------------------------------------------------------------------
    # Yardımcılar — Engine tarafından kullanılır
    # ------------------------------------------------------------------
    def get_trades(self) -> list[dict]:
        return self._trade_log

    def get_equity_curve(self) -> list[float]:
        return self._equity_log

    def get_risk_status(self) -> dict:
        return self.risk.status()
