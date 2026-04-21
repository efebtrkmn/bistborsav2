import asyncio
import logging
from datetime import datetime, timezone, timedelta
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "app")))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("historical_test")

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

async def run_backtest():
    from app.orchestrator import MLOrchestrator
    
    orc = MLOrchestrator()
    orc._is_session_active = lambda x: True 
    
    # Starting date: April 13, 2026, 15:00 UTC (18:00 TRT - local finish time)
    start_date = datetime(2026, 4, 13, 15, 0, 0, tzinfo=timezone.utc)
    
    # Force train models first based on state prior to the week if needed
    import app.orchestrator
    original_datetime = app.orchestrator.datetime
    app.orchestrator.datetime = MockDateTime
    
    # 5 days: 13, 14, 15, 16, 17
    for i in range(5):
        sim_time = start_date + timedelta(days=i)
        MockDateTime.set_mock_time(sim_time)
        
        logger.info(f"=== SIMULASYON GUNU: {sim_time.strftime('%Y-%m-%d')} ===")
        # Run Orchestrator logic
        await orc._load_or_train_all(force_retrain=False)
        await orc._scan_cycle()
        
        logger.info(f"Portfoy Özeti ({sim_time.strftime('%Y-%m-%d')}): {orc.get_portfolio()}\n")
        
    app.orchestrator.datetime = original_datetime
    logger.info("Test Tamamlandı!")

if __name__ == "__main__":
    asyncio.run(run_backtest())
