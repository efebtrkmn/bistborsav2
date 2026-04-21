import asyncio
import logging
from datetime import datetime, timezone, timedelta
import sys
import os
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "app")))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("month_test")

class MockDateTime:
    current_mock_time = None
    
    @classmethod
    def now(cls, tz=None):
        if tz == timezone.utc and cls.current_mock_time:
            return cls.current_mock_time
        return datetime.now(tz)
        
    @classmethod
    def set_mock_time(cls, t):
        cls.current_mock_time = t

async def run_month_backtest():
    from app.orchestrator import MLOrchestrator
    
    orc = MLOrchestrator()
    orc._is_session_active = lambda x: True 
    
    # 21 Mart 2026 - 21 Nisan 2026 aras 31 gnlk simlasyon
    start_date = datetime(2026, 3, 21, 15, 0, 0, tzinfo=timezone.utc)
    
    import app.orchestrator
    import app.data_pipeline.providers.yfinance_provider
    import app.features.fundamental
    import app.features.macro
    
    original_datetime_orc = app.orchestrator.datetime
    original_datetime_yf = app.data_pipeline.providers.yfinance_provider.datetime
    original_datetime_fun = app.features.fundamental.datetime
    original_datetime_mac = app.features.macro.datetime
    
    app.orchestrator.datetime = MockDateTime
    app.data_pipeline.providers.yfinance_provider.datetime = MockDateTime
    app.features.fundamental.datetime = MockDateTime
    app.features.macro.datetime = MockDateTime
    
    # Model n eitimini uyarla (Balangca yakn bir zamanda tek bir eitim)
    logger.info("Modeller balang iin eitiliyor (veya ykleniyor)...")
    MockDateTime.set_mock_time(start_date)
    await orc._load_or_train_all(force_retrain=False)
    
    for i in range(31):
        sim_time = start_date + timedelta(days=i)
        
        # Hafta sonlarn atla (Cumartesi=5, Pazar=6)
        if sim_time.weekday() >= 5:
            continue
            
        MockDateTime.set_mock_time(sim_time)
        
        logger.info(f"=== SIMULASYON GUNU: {sim_time.strftime('%Y-%m-%d')} ===")
        # Her dng iin tarama (eer Pazar alna falan denk gelirse _scan_cycle kendi retrain seebilir)
        await orc._scan_cycle()
        
        logger.info(f"Portfoy zeti ({sim_time.strftime('%Y-%m-%d')}): {orc.get_portfolio()}\n")
        
    # Geri Ykle
    app.orchestrator.datetime = original_datetime_orc
    app.data_pipeline.providers.yfinance_provider.datetime = original_datetime_yf
    app.features.fundamental.datetime = original_datetime_fun
    app.features.macro.datetime = original_datetime_mac
    
    logger.info("Aylik Test Tamamlandi!")

if __name__ == "__main__":
    asyncio.run(run_month_backtest())
