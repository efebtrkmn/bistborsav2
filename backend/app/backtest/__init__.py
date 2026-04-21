"""
backtest — Kantitative Backtesting Motoru.

Backtrader üzerine kurulu, BIST 100 özgü risk kurallarını
uygulayan gerçekçi simülasyon ortamı.

Temel parametreler:
    Sermaye   : 10.000 TL (paper trading)
    Komisyon  : %0.1 (BIST standart)
    Slipaj    : %0.05 (likidite etkisi)
    Max risk  : İşlem başına %2 (200 TL)
    Günlük kayıp limiti: %5 (500 TL)
    Devre kesici: Günlük kayıp eşiği aşılırsa seans sonuna kadar dur

Kullanım:
    from app.backtest.engine import BacktestEngine
    engine = BacktestEngine(initial_capital=10_000)
    results = engine.run(df_ohlcv, ml_signals, symbol="THYAO")
    print(results.summary())
"""
from .engine import BacktestEngine
from .metrics import PerformanceMetrics
from .bias_checker import BiasChecker

__all__ = ["BacktestEngine", "PerformanceMetrics", "BiasChecker"]

