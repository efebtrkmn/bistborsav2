import os
import logging
from app.config import settings

logger = logging.getLogger(__name__)

class KellyCriterion:
    """
    Kısmi Kelly Kriteri Hesaplayıcı.
    
    f* = (b * p - q) / b
    
    Burada:
        f* = Kasa yüzdesi (0.0 ile 1.0 arası)
        b = Ortalama Kâr / Ortalama Zarar oranı (Risk/Reward)
        p = Kazanma olasılığı (XGBoost güven skoru)
        q = Kaybetme olasılığı (1 - p)
    """
    
    def __init__(self, fraction: float = 0.25):
        """
        Args:
            fraction: Kısmi Kelly faktörü (Aşırı kaldıraçtan kaçınmak için genelde 0.25 - 0.50 alınır).
        """
        # Ortam değişkeninden okumayı dene, yoksa varsayılanı kullan
        env_fraction_str = os.getenv("KELLY_FRACTION", str(fraction))
        try:
            self.fraction = float(env_fraction_str)
        except ValueError:
            self.fraction = fraction
            
        logger.info(f"[Kelly] Kelly Fraksiyonu ayarlandı: {self.fraction}")

    def compute_fraction(self, p_win: float, avg_reward: float = 1.5, avg_loss: float = 1.0) -> float:
        """
        Tavsiye edilen kasa oranını hesaplar.
        
        Varsayılan b=1.5 (hedef take-profit / stop-loss oranıdır).
        Eğer modelin p_win olasılığı düşükse (%40 altı), Kelly negatif döner, yani "0 alım".
        """
        if p_win <= 0.0:
            return 0.0
            
        b = avg_reward / avg_loss
        q = 1.0 - p_win
        
        f_star = (b * p_win - q) / b
        
        # Kelly negatif olamaz (negatif değer beklenen kaybın kesinleştiğini gösterir)
        f_star = max(0.0, f_star)
        
        # Kısmi kelly uygula
        kelly_pct = f_star * self.fraction
        
        # Maksimum cap (Kasanın %50'sinden fazlasına asla izin verme)
        kelly_pct = min(0.50, kelly_pct)
        
        return kelly_pct

    def compute_lot(self, p_win: float, portfolio_val: float, price: float, atr_lot: int) -> int:
        """
        Kelly yüzdesini uygulayarak alınacak net lot miktarını hesaplar.
        Her zaman ATR ile hesaplanan güvenli lot miktarının altında (veya eşit) kalır.
        """
        kelly_pct = self.compute_fraction(p_win)
        
        if kelly_pct <= 0:
            return 0
            
        # Tavsiye edilen sermaye
        allocated_capital = portfolio_val * kelly_pct
        
        # Olasılığa dayalı tavsiye edilen lot
        kelly_lot = int(allocated_capital / price)
        
        # Risk (ATR) lotu ile sınırlandır : En fazla atr_lot kadar alınabilir
        final_lot = min(kelly_lot, atr_lot)
        
        return final_lot
