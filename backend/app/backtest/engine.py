"""
Backtest Motor (Cerebro Orkestratörü).

Backtrader Cerebro örneğini kurar, OHLCV verisini yükler,
ML sinyallerini stratejiye besler ve simülasyonu çalıştırır.

Kullanım:
    engine = BacktestEngine(initial_capital=10_000)
    result = engine.run(
        df_ohlcv    = ohlcv_df,       # DatetimeIndex, open/high/low/close/volume
        signals     = ml_signals,     # list[float] — {-1, 0, +1}
        atr_values  = atr_list,       # list[float] — ATR14 değerleri
        symbol      = "THYAO",
    )
    print(result["metrics"].report_str())
    result["trades_df"].to_csv("trades.csv")
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    import backtrader as bt  # type: ignore
    _BT_AVAILABLE = True
except ImportError:
    _BT_AVAILABLE = False
    logger.warning("[BacktestEngine] backtrader bulunamadı. pip install backtrader")

from .strategy import MLSignalStrategy
from .risk import RiskParameters
from .metrics import PerformanceMetrics


@dataclass
class BacktestResult:
    """Backtest çıktısı."""
    symbol:         str
    initial_capital: float
    final_value:    float
    trades:         list[dict]
    equity_curve:   list[float]
    metrics:        PerformanceMetrics

    def summary(self) -> dict:
        return self.metrics.compute()

    @property
    def trades_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.trades) if self.trades else pd.DataFrame()


class BacktestEngine:
    """
    Backtrader Cerebro tabanlı simülasyon motoru.

    Kullanım:
        engine = BacktestEngine()
        result = engine.run(df_ohlcv, signals, atr_values, "THYAO")
    """

    def __init__(
        self,
        initial_capital: float = 10_000.0,
        risk_params:     Optional[RiskParameters] = None,
        commission_pct:  float = 0.001,    # %0.1
        slippage_pct:    float = 0.0005,   # %0.05
    ) -> None:
        if not _BT_AVAILABLE:
            raise ImportError("backtrader gerekli: pip install backtrader")

        self.initial_capital = initial_capital
        self.risk_params = risk_params or RiskParameters(initial_capital=initial_capital)
        self.commission_pct = commission_pct
        self.slippage_pct   = slippage_pct

    # ------------------------------------------------------------------
    # Ana çalıştırıcı
    # ------------------------------------------------------------------
    def run(
        self,
        df_ohlcv:   pd.DataFrame,
        signals:    list[float],
        atr_values: list[float],
        symbol:     str = "STOCK",
        verbose:    bool = False,
    ) -> BacktestResult:
        """
        Simülasyonu çalıştırır.

        Args:
            df_ohlcv   : DatetimeIndex + open/high/low/close/volume sütunları.
            signals    : ML model çıktısı, OHLCV ile hizalı {-1.0, 0.0, +1.0}.
            atr_values : ATR14 dizisi, signals ile aynı uzunlukta.
            symbol     : Log ve rapor için sembol adı.
            verbose    : Strateji detay logu.

        Returns:
            BacktestResult
        """
        df = self._prepare_data(df_ohlcv)

        cerebro = bt.Cerebro()
        cerebro.broker.setcash(self.initial_capital)
        cerebro.broker.setcommission(commission=self.commission_pct)

        # Slipaj (BIST için %0.05 gerçekçi)
        cerebro.broker.set_slippage_perc(
            perc=self.slippage_pct,
            slip_open=True,
            slip_limit=True,
            slip_match=True,
        )

        # Veri besle
        data_feed = bt.feeds.PandasData(
            dataname=df,
            timeframe=bt.TimeFrame.Minutes,
            compression=15,
        )
        cerebro.adddata(data_feed, name=symbol)

        # Strateji ekle
        cerebro.addstrategy(
            MLSignalStrategy,
            signals=list(signals),
            atr_values=list(atr_values),
            risk_params=self.risk_params,
            verbose=verbose,
        )

        # Analiz gözlemcileri
        cerebro.addanalyzer(bt.analyzers.DrawDown,   _name="drawdown")
        cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe",
                            riskfreerate=0.45, annualize=True, timeframe=bt.TimeFrame.Days)
        cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")
        cerebro.addanalyzer(bt.analyzers.Returns,    _name="returns")

        logger.info(
            "[BacktestEngine] %s — Simülasyon başlıyor: %d bar, %.2f TL sermaye.",
            symbol, len(df), self.initial_capital,
        )

        results = cerebro.run()
        strat   = results[0]

        final_value = cerebro.broker.getvalue()

        trade_list   = strat.get_trades()
        equity_curve = strat.get_equity_curve()

        perf = PerformanceMetrics(
            equity_curve=equity_curve,
            trades=trade_list,
            initial_capital=self.initial_capital,
        )

        logger.info(
            "[BacktestEngine] %s — Simülasyon tamamlandı: "
            "%.2f TL → %.2f TL | %d işlem",
            symbol, self.initial_capital, final_value, len(trade_list),
        )

        return BacktestResult(
            symbol=symbol,
            initial_capital=self.initial_capital,
            final_value=final_value,
            trades=trade_list,
            equity_curve=equity_curve,
            metrics=perf,
        )

    # ------------------------------------------------------------------
    # Toplu sembol backtest
    # ------------------------------------------------------------------
    def run_batch(
        self,
        symbol_data: dict[str, tuple],  # {sym: (df, signals, atrs)}
        verbose: bool = False,
    ) -> dict[str, BacktestResult]:
        """
        Birden fazla sembol için backtest.

        Args:
            symbol_data: {"THYAO": (df, signals, atrs), "AKBNK": (...), ...}

        Returns:
            {"THYAO": BacktestResult, ...}
        """
        results = {}
        for sym, (df, sigs, atrs) in symbol_data.items():
            try:
                results[sym] = self.run(df, sigs, atrs, sym, verbose)
            except Exception as exc:
                logger.error("[BacktestEngine] %s hatası: %s", sym, exc)
        return results

    # ------------------------------------------------------------------
    # Veri hazırlama
    # ------------------------------------------------------------------
    @staticmethod
    def _prepare_data(df: pd.DataFrame) -> pd.DataFrame:
        """
        OHLCV DataFrame'i Backtrader PandasData formatına uyarlar.

        - Sütun adlarını küçük harfe çevirir.
        - DatetimeIndex'i timezone-naive yapar (Backtrader bilmez).
        - Mevcut olmayan 'openinterest' sütununu sıfır ekler.
        """
        out = df.copy()
        out.columns = [c.lower() for c in out.columns]

        required = {"open", "high", "low", "close", "volume"}
        missing = required - set(out.columns)
        if missing:
            raise ValueError(f"Eksik OHLCV sütunları: {missing}")

        # Backtrader timezone-naive index ister
        if hasattr(out.index, "tz") and out.index.tz is not None:
            out.index = out.index.tz_localize(None)

        if "openinterest" not in out.columns:
            out["openinterest"] = 0

        return out[["open", "high", "low", "close", "volume", "openinterest"]]
