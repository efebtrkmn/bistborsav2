import os
import logging
import asyncio
import httpx
from datetime import datetime, timezone, timedelta
from typing import Optional

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


class MacroFeatures:
    """
    Makroekonomik Gösterge Merkezi.
    Aşağıdaki özellikleri hesaplayıp pipeline'a dahil eder:
    - USD/TRY günlük getiri (usdtry_pct)
    - BIST 100 endeks günlük getiri (bist100_pct)
    - TCMB politika faizi (tcmb_rate)
    """

    def __init__(self):
        self.tcmb_api_key = os.getenv("TCMB_API_KEY", "")
        # Bellekte tutulacak ortak önbellek (her hisse tekrar tekrar yfinance sormasın diye)
        self._cache_df: Optional[pd.DataFrame] = None
        self._cache_time: Optional[datetime] = None

    async def _fetch_tcmb_rate(self) -> float:
        """
        EVDS API üzerinden güncel TCMB faiz oranını çeker.
        Hata olursa veya API key yoksa fallback (ör. 0.45) döner.
        """
        fallback_rate = 0.45 # %45

        if not self.tcmb_api_key:
            logger.debug("[Macro] TCMB API Key yok, fallback değer %s kullanılacak.", fallback_rate)
            return fallback_rate

        try:
            # Sadece geçen aydan bugüne veri iste (en günceli bulmak için)
            from datetime import timedelta
            end_date = datetime.now()
            start_date = end_date - timedelta(days=60)
            
            s_str = start_date.strftime("%d-%m-%Y")
            e_str = end_date.strftime("%d-%m-%Y")

            url = f"https://evds2.tcmb.gov.tr/service/evds/series=TP.MK.F1.TR&startDate={s_str}&endDate={e_str}&type=json"
            headers = {"key": self.tcmb_api_key}

            async with httpx.AsyncClient() as client:
                resp = await client.get(url, headers=headers, timeout=10.0)
                resp.raise_for_status()
                data = resp.json()
                
            items = data.get("items", [])
            for item in reversed(items):
                val = item.get("TP_MK_F1_TR")
                if val is not None and val != "null":
                    return float(val) / 100.0 # Yüzdeyi ondalığa çevir (örn. 50 -> 0.50)
            
            return fallback_rate
        except Exception as exc:
            logger.warning("[Macro] TCMB EVDS veri hatası: %s, fallback kullanılacak.", exc)
            return fallback_rate

    async def _fetch_yfinance_macros(self, start: datetime, end: datetime) -> pd.DataFrame:
        """
        XU100.IS ve USDTRY=X verilerini çeker, birleştirir.
        """
        symbols = ["XU100.IS", "USDTRY=X"]
        df = pd.DataFrame()
        
        try:
            # yfinance sync çalıştığı için asenkron sarıcıyla çağır
            data = await asyncio.to_thread(
                yf.download, 
                symbols, 
                start=start.strftime("%Y-%m-%d"), 
                end=end.strftime("%Y-%m-%d"),
                progress=False,
                auto_adjust=False
            )
            
            # Kapanış fiyatlarını al
            if "Close" in data:
                close_data = data["Close"]
            else:
                close_data = data
                
            df = close_data.copy()
            df.columns = ["bist100_close", "usdtry_close"] if len(df.columns) == 2 else df.columns
            
            # Fwd fill (tatiller için)
            df.ffill(inplace=True)
            
            # Yüzde değişimleri
            df["bist100_pct"] = df["bist100_close"].pct_change()
            df["usdtry_pct"] = df["usdtry_close"].pct_change()
            
            df.fillna(0, inplace=True)
            
        except Exception as exc:
            logger.error("[Macro] YFinance makro veri çekim hatası: %s", exc)
            
        return df

    async def _populate_cache(self):
        """Son 2 yıllık veriyle önbelleği ısıtır."""
        end = datetime.now(tz=timezone.utc)
        start = end - timedelta(days=365*2)
        
        yf_df = await self._fetch_yfinance_macros(start, end)
        tcmb = await self._fetch_tcmb_rate()
        
        yf_df["tcmb_rate"] = tcmb
        yf_df.index = pd.to_datetime(yf_df.index).tz_localize('UTC').normalize()
        
        self._cache_df = yf_df
        self._cache_time = datetime.now(tz=timezone.utc)
        logger.info("[Macro] Macro önbelleği dolduruldu. BIST/USD/TCMB özellikleri hazır.")

    async def enrich_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Target DataFrame'in içine aynı tarihli makroekonomik sütunları join eder.
        DataLeakage'i önlemek için bir shift(1) işlemi uygulamaya gerek yoktur 
        çünkü günlük OHLCV ile aynı bar zaman dilimindeki kapanışlar senkrondur.
        """
        # Cache güncelliğini kontrol et (12 saatten eskiyse yenile)
        if self._cache_df is None or self._cache_time is None:
            await self._populate_cache()
        else:
            diff = datetime.now(tz=timezone.utc) - self._cache_time
            if diff.total_seconds() > 43200: # 12 saat
                await self._populate_cache()
                
        # Güvenlik önlemi
        if self._cache_df is None or self._cache_df.empty:
            df["bist100_pct"] = 0.0
            df["usdtry_pct"] = 0.0
            df["tcmb_rate"] = 0.45
            return df

        res = df.copy()
        
        # Orijinal indexi geçici sütuna al (tarihleri tz ve saat iptal edilmiş formata getir)
        orig_index = res.index
        norm_index = pd.to_datetime(res.index).tz_convert('UTC').normalize()
        
        cache_df = self._cache_df.copy()
        cache_df.index = pd.to_datetime(cache_df.index).tz_convert('UTC').normalize()
        
        # pd.merge kullanarak indeksler üzerinden left join yap
        res['norm_date'] = norm_index
        cache_df['norm_date'] = cache_df.index
        
        # Sadece ihtiyacımız olan sütunlar
        macro_subset = cache_df[['norm_date', 'bist100_pct', 'usdtry_pct', 'tcmb_rate']].drop_duplicates('norm_date')
        
        merged = pd.merge(res, macro_subset, on='norm_date', how='left')
        
        # İndeksi geri yükle
        merged.index = orig_index
        merged.drop(columns=['norm_date'], inplace=True)
        
        # Boşlukları doldur
        merged["bist100_pct"].fillna(0.0, inplace=True)
        merged["usdtry_pct"].fillna(0.0, inplace=True)
        merged["tcmb_rate"].fillna(method='ffill', inplace=True)
        merged["tcmb_rate"].fillna(0.45, inplace=True) # Fallback

        return merged
"""
Singleton instance
"""
macro_engine = MacroFeatures()
