import asyncio
import logging
from datetime import datetime, timezone
import sys
import os

# Yolları ekle
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "app")))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("test_run")

async def test_today():
    logger.info("Test başlatılıyor: 21 Nisan Günü için Manuel ML Tarama Döngüsü")
    from app.orchestrator import MLOrchestrator
    
    orc = MLOrchestrator()
    
    # Oturum açılış-kapanış limitini mock ile "True" döndürerek pas geçiyoruz.
    # Böylece saat 18:00'ı geçmiş olsa bile zorunlu olarak verileri çekip işletecek.
    orc._is_session_active = lambda x: True 
    
    # Tüm asenkron load/train görevlerini ve ardından scan cyle'ını çalıştır
    await orc._load_or_train_all(force_retrain=False)
    
    logger.info("Tarama döngüsü başlatılıyor (GMM, Makro ve Tahminler)...")
    await orc._scan_cycle()
    
    logger.info("Mevcut Piyasa Rejimi (Test Sonucu):")
    print(orc.current_regime)
    
    summary = orc.get_portfolio()
    logger.info(f"Portföy Özeti: {summary}")
    logger.info("Test başarıyla tamamlandı.")

if __name__ == "__main__":
    asyncio.run(test_today())
