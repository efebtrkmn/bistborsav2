"""
Performans Metrik Hesaplayıcı.

Walk-Forward backtest sonuçlarından profesyonel risk-düzenlenmiş
performans metriklerini hesaplar.

Metrikler:
    Getiri    : Toplam getiri (%), Yıllık getiri (CAGR), Ortalama işlem getirisi
    Risk      : Max Drawdown (%), Volatilite (yıllık), VaR %95 / CVaR %95
    Verimlilik: Sharpe Oranı, Sortino Oranı, Calmar Oranı
    İşlem     : Win Rate (%), Kazanma/Kaybetme payı, Profit Factor
    BIST Spesifik: Benchmark (BIST 100) karşı alfa

Standartlar:
    Sharpe > 1.0  → Kabul edilebilir
    Sharpe > 2.0  → İyi
    MDD   < 15%   → Hedef kısıt (paper trading şartı)
    Win Rate > 50% → Hedef
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR = 252
BARS_PER_DAY_15M = 26          # 10:00-18:00 arası 15 dk bar
RISK_FREE_RATE = 0.45          # Türkiye mevzuatta gösterge faiz (~%45)
RISK_FREE_DAILY = (1 + RISK_FREE_RATE) ** (1 / TRADING_DAYS_PER_YEAR) - 1


class PerformanceMetrics:
    """
    Equity curve ve işlem listesinden performans metrikleri üretir.

    Kullanım:
        pm = PerformanceMetrics(
            equity_curve=strategy.get_equity_curve(),
            trades=strategy.get_trades(),
            initial_capital=10_000,
        )
        report = pm.compute()
    """

    def __init__(
        self,
        equity_curve:    list[float],
        trades:          list[dict],
        initial_capital: float = 10_000.0,
        bars_per_day:    int   = BARS_PER_DAY_15M,
    ) -> None:
        self.equity   = np.array(equity_curve, dtype=float)
        self.trades   = trades
        self.capital  = initial_capital
        self.bars_per_day = bars_per_day

    # ------------------------------------------------------------------
    # Ana hesaplama
    # ------------------------------------------------------------------
    def compute(self) -> dict:
        """
        Tüm performans metriklerini tek sözlükte döndürür.

        Returns:
            {
                "return_total_pct": float,
                "cagr_pct":         float,
                "max_drawdown_pct": float,
                "sharpe":           float,
                "sortino":          float,
                "calmar":           float,
                "win_rate_pct":     float,
                "profit_factor":    float,
                "total_trades":     int,
                "avg_pnl":          float,
                "var_95":           float,  # TL cinsinden günlük
                "cvar_95":          float,
                "volatility_annual_pct": float,
            }
        """
        if len(self.equity) < 2:
            logger.warning("[Metrics] Yetersiz equity verisi.")
            return self._empty_metrics()

        returns = self._compute_returns()

        metrics = {}
        metrics.update(self._return_metrics(returns))
        metrics.update(self._risk_metrics(returns))
        metrics.update(self._ratio_metrics(returns))
        metrics.update(self._trade_metrics())
        metrics["equity_final"] = round(float(self.equity[-1]), 2)
        metrics["equity_peak"]  = round(float(np.max(self.equity)), 2)

        return metrics

    # ------------------------------------------------------------------
    # Yardımcı metodlar
    # ------------------------------------------------------------------
    def _compute_returns(self) -> np.ndarray:
        """Bar bazlı log-getiri serisi."""
        return np.diff(np.log(self.equity))

    def _return_metrics(self, returns: np.ndarray) -> dict:
        total_ret_pct = (self.equity[-1] / self.capital - 1) * 100
        n_bars = len(self.equity)
        n_years = n_bars / (self.bars_per_day * TRADING_DAYS_PER_YEAR)
        cagr = ((self.equity[-1] / self.capital) ** (1 / max(n_years, 0.01)) - 1) * 100

        return {
            "return_total_pct": round(total_ret_pct, 2),
            "cagr_pct":         round(cagr, 2),
            "n_bars":           n_bars,
            "n_years":          round(n_years, 3),
        }

    def _risk_metrics(self, returns: np.ndarray) -> dict:
        # Max Drawdown
        roll_max = np.maximum.accumulate(self.equity)
        drawdowns = (self.equity - roll_max) / roll_max * 100
        mdd = float(np.min(drawdowns))

        # Yıllık volatilite
        ann_factor = np.sqrt(self.bars_per_day * TRADING_DAYS_PER_YEAR)
        vol_annual = float(np.std(returns) * ann_factor * 100)

        # VaR ve CVaR (günlük, TL cinsinden)
        daily_pnl = np.array([t["pnl_comm"] for t in self.trades]) if self.trades else np.array([0.0])
        var_95  = float(np.percentile(daily_pnl, 5)) if len(daily_pnl) > 0 else 0.0
        cvar_95 = float(daily_pnl[daily_pnl <= var_95].mean()) if (daily_pnl <= var_95).any() else 0.0

        return {
            "max_drawdown_pct":      round(mdd, 2),
            "volatility_annual_pct": round(vol_annual, 2),
            "var_95_tl":             round(var_95, 2),
            "cvar_95_tl":            round(cvar_95, 2),
        }

    def _ratio_metrics(self, returns: np.ndarray) -> dict:
        ann_factor = np.sqrt(self.bars_per_day * TRADING_DAYS_PER_YEAR)
        mean_ret = float(np.mean(returns))
        std_ret  = float(np.std(returns))

        # Sharpe — Türkiye risk-free oranı kullanılır
        rf_bar = RISK_FREE_DAILY / self.bars_per_day
        excess = returns - rf_bar
        sharpe = float((np.mean(excess) / (np.std(excess) + 1e-10)) * ann_factor)

        # Sortino — yalnızca negatif sapma
        downside = returns[returns < rf_bar]
        downside_std = float(np.std(downside)) if len(downside) > 0 else 1e-10
        sortino = float((mean_ret - rf_bar) / downside_std * ann_factor)

        # Calmar = Yıllık getiri / |Max Drawdown|
        ann_return = (mean_ret * self.bars_per_day * TRADING_DAYS_PER_YEAR) * 100
        mdd_pct = abs(float(np.min((self.equity - np.maximum.accumulate(self.equity)) / np.maximum.accumulate(self.equity) * 100)))
        calmar = ann_return / (mdd_pct + 1e-10)

        return {
            "sharpe":  round(sharpe, 3),
            "sortino": round(sortino, 3),
            "calmar":  round(calmar, 3),
        }

    def _trade_metrics(self) -> dict:
        if not self.trades:
            return {
                "total_trades": 0, "win_rate_pct": 0.0,
                "profit_factor": 0.0, "avg_pnl": 0.0,
                "avg_win_pnl": 0.0, "avg_loss_pnl": 0.0,
            }

        pnls  = [t["pnl_comm"] for t in self.trades]
        wins  = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]

        win_rate = len(wins) / len(pnls) * 100
        avg_win  = float(np.mean(wins))   if wins   else 0.0
        avg_loss = float(np.mean(losses)) if losses else 0.0

        gross_profit = sum(wins)
        gross_loss   = abs(sum(losses))
        profit_factor = gross_profit / (gross_loss + 1e-10)

        return {
            "total_trades":  len(self.trades),
            "win_trades":    len(wins),
            "loss_trades":   len(losses),
            "win_rate_pct":  round(win_rate, 2),
            "profit_factor": round(profit_factor, 3),
            "avg_pnl":       round(float(np.mean(pnls)), 2),
            "avg_win_pnl":   round(avg_win, 2),
            "avg_loss_pnl":  round(avg_loss, 2),
        }

    # ------------------------------------------------------------------
    # Raporlama
    # ------------------------------------------------------------------
    def report_str(self) -> str:
        """İnsan tarafından okunabilir performans raporu."""
        m = self.compute()
        lines = [
            "=" * 55,
            "  BIST 100 PAPER TRADING — PERFORMANS RAPORU",
            "=" * 55,
            f"  Başlangıç Sermayesi : {self.capital:>12,.2f} TL",
            f"  Bitiş Değeri        : {m['equity_final']:>12,.2f} TL",
            f"  Toplam Getiri       : {m['return_total_pct']:>11.2f} %",
            f"  Yıllık Getiri CAGR  : {m['cagr_pct']:>11.2f} %",
            "-" * 55,
            f"  Max Drawdown        : {m['max_drawdown_pct']:>11.2f} %",
            f"  Yıllık Volatilite   : {m['volatility_annual_pct']:>11.2f} %",
            f"  VaR %95 (TL)        : {m['var_95_tl']:>12,.2f} TL",
            "-" * 55,
            f"  Sharpe Oranı        : {m['sharpe']:>11.3f}",
            f"  Sortino Oranı       : {m['sortino']:>11.3f}",
            f"  Calmar Oranı        : {m['calmar']:>11.3f}",
            "-" * 55,
            f"  Toplam İşlem        : {m['total_trades']:>12}",
            f"  Kazanan İşlem       : {m.get('win_trades',0):>12}",
            f"  Win Rate            : {m['win_rate_pct']:>11.2f} %",
            f"  Profit Factor       : {m['profit_factor']:>11.3f}",
            f"  Ortalama PnL        : {m['avg_pnl']:>12,.2f} TL",
            "=" * 55,
        ]
        return "\n".join(lines)

    def _empty_metrics(self) -> dict:
        return {k: 0.0 for k in [
            "return_total_pct", "cagr_pct", "max_drawdown_pct",
            "sharpe", "sortino", "calmar", "win_rate_pct",
            "profit_factor", "total_trades", "avg_pnl",
            "var_95_tl", "cvar_95_tl", "volatility_annual_pct",
        ]}
