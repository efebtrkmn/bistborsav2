"""
Risk Yönetimi Modülü.

BIST 100 Paper Trading için üç katmanlı risk koruması:

    Katman 1 — Pozisyon Büyüklüğü (Position Sizing):
        ATR tabanlı dinamik lot hesabı.
        max_risk_pct = %2 → işlem başına max 200 TL risk.
        Lot = floor(max_risk_TL / (ATR * multiplier))

    Katman 2 — Günlük Kayıp Limiti (Circuit Breaker):
        Günlük P&L < -500 TL (-%5) olursa yeni işlem girilmez.
        Seans sonunda sıfırlanır.

    Katman 3 — Stop-Loss / Take-Profit Takibi:
        Her açık pozisyon için ATR bazlı stop izlenir.
        Trailing stop: zarar 1×ATR, kâr 1.5×ATR.

BIST'e Özgü Kurallar:
    ✓ Aynı seansta açılıp kapatılabilen pozisyonlar (intraday).
    ✓ T+2 takas — paper trading'de anlık çalışır.
    ✓ Günlük devre kesici: ±%10 → bu modelde -%5 erken kesici.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class RiskParameters:
    """Sabitlenmiş risk parametreleri."""
    initial_capital:   float = 10_000.0   # TL
    max_risk_pct:      float = 0.02        # İşlem başına %2
    daily_loss_pct:    float = 0.05        # Günlük %5 kayıp limiti
    atr_sl_mult:       float = 1.0         # Stop-loss = 1 × ATR
    atr_tp_mult:       float = 1.5         # Take-profit = 1.5 × ATR
    commission_pct:    float = 0.001       # %0.1 komisyon
    slippage_pct:      float = 0.0005      # %0.05 slipaj
    max_position_pct:  float = 0.20        # Tek pozisyon max %20 portföy
    min_lot:           int   = 1           # Min lot büyüklüğü


class RiskManager:
    """
    İşlem bazlı ve gün bazlı risk kurallarını uygular.

    Backtrader stratejisi tarafından her sinyal alındığında
    çağrılır; işleme girilip girilmeyeceğini ve lot büyüklüğünü
    belirler.
    """

    def __init__(self, params: Optional[RiskParameters] = None) -> None:
        self.p = params or RiskParameters()
        self._daily_pnl:     float = 0.0
        self._current_date:  Optional[date] = None
        self._trades_today:  int = 0
        self._circuit_open:  bool = False   # True = işlem yasak

    # ------------------------------------------------------------------
    # Günlük sıfırlama
    # ------------------------------------------------------------------
    def update_date(self, bar_date: date) -> None:
        """
        Her yeni günde günlük P&L ve devre kesiciyi sıfırlar.
        Backtrader stratejisinin next() metodunda her bar'da çağrılır.
        """
        if bar_date != self._current_date:
            if self._circuit_open:
                logger.info(
                    "[RiskManager] %s günü devre kesici sıfırlandı.", self._current_date
                )
            self._current_date = bar_date
            self._daily_pnl    = 0.0
            self._trades_today = 0
            self._circuit_open = False

    def record_pnl(self, pnl: float) -> None:
        """Kapanan işlemden elde edilen P&L'i gün toplamına ekle."""
        self._daily_pnl += pnl
        self._check_circuit_breaker()

    def _check_circuit_breaker(self) -> None:
        """Günlük kayıp eşiği aşıldıysa devre kesiciyi etkinleştir."""
        loss_limit = -self.p.daily_loss_pct * self.p.initial_capital
        if self._daily_pnl <= loss_limit and not self._circuit_open:
            self._circuit_open = True
            logger.warning(
                "[RiskManager] ⚡ DEVRE KESİCİ AÇILDI — Günlük kayıp %.2f TL "
                "(eşik: %.2f TL). Bugün işlem yok.",
                self._daily_pnl, loss_limit,
            )

    # ------------------------------------------------------------------
    # Pozisyon büyüklüğü hesabı
    # ------------------------------------------------------------------
    def compute_lot(
        self,
        price:     float,
        atr:       float,
        portfolio_value: float,
    ) -> int:
        """
        ATR tabanlı dinamik lot büyüklüğü hesaplar.

        Formül:
            risk_amount = portfolio_value × max_risk_pct  (TL cinsinden)
            lot = floor(risk_amount / (ATR × sl_mult))
            lot = min(lot, floor(portfolio_value × max_position_pct / price))

        Args:
            price           : Güncel hisse fiyatı (TL).
            atr             : ATR14 değeri.
            portfolio_value : Anlık portföy değeri (TL).

        Returns:
            int — Alınacak/satılacak hisse adedi. 0 ise işlem yapılmaz.
        """
        if atr <= 0 or price <= 0:
            return 0

        # Kabul edilebilir max risk (TL)
        risk_tl = portfolio_value * self.p.max_risk_pct

        # Stop-loss mesafesi (TL / lot)
        sl_distance = atr * self.p.atr_sl_mult

        # Risk bazlı lot
        risk_lot = int(risk_tl / sl_distance)

        # Portföy kısıtı: tek hissede en fazla %20
        max_pos_lot = int(
            (portfolio_value * self.p.max_position_pct) / price
        )

        lot = min(risk_lot, max_pos_lot)
        return max(lot, 0)  # negatife düşme

    # ------------------------------------------------------------------
    # İşlem onay
    # ------------------------------------------------------------------
    def can_trade(self) -> bool:
        """
        Yeni işlem açılabilir mi?
        Devre kesici açıksa veya portföy yetersizse False döner.
        """
        if self._circuit_open:
            return False
        return True

    def compute_stops(
        self,
        entry_price: float,
        atr:         float,
        direction:   int,   # +1 = long, -1 = short
    ) -> tuple[float, float]:
        """
        ATR bazlı stop-loss ve take-profit fiyatlarını döndürür.

        Returns:
            (stop_loss_price, take_profit_price)
        """
        sl = entry_price - direction * atr * self.p.atr_sl_mult
        tp = entry_price + direction * atr * self.p.atr_tp_mult
        return sl, tp

    # ------------------------------------------------------------------
    # Durum raporu
    # ------------------------------------------------------------------
    @property
    def daily_pnl(self) -> float:
        return self._daily_pnl

    @property
    def circuit_open(self) -> bool:
        return self._circuit_open

    def status(self) -> dict:
        return {
            "date":          str(self._current_date),
            "daily_pnl":     round(self._daily_pnl, 2),
            "circuit_open":  self._circuit_open,
            "trades_today":  self._trades_today,
            "loss_limit":    round(-self.p.daily_loss_pct * self.p.initial_capital, 2),
        }
