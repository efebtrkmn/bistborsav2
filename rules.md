# BIST Algoritmik Trading Bot — Proje Kuralları

---

## 0. Sabitlenmiş Sistem Parametreleri

> Bu değerler onaylanmıştır; değiştirilmesi yeni bir plan gerektirir.

| Parametre | Değer |
|-----------|-------|
| **Hedef Evren** | BIST 100 (100 hisse) |
| **Bar Aralığı** | 15 dakikalık (seans: 10:00–18:00 UTC+3) |
| **Paper Trading Sermayesi** | 10.000 TL |
| **İşlem başına max risk** | Sermayenin %2'si = **200 TL** |
| **Günlük max kayıp** | Sermayenin %5'i = **500 TL** → gün kapanır |
| **Veri Kaynağı (Canlı & Tarihsel)** | **yfinance** (15 dakika gecikmeli canlı BIST verisi) |
| **Polling aralığı** | Her 15 dakikada bir (15 dk bar yenilenir) |

---

## 1. Plan Önce Gelir

- Her 3+ adımlı veya mimari karar gerektiren görev için PLAN MODU zorunludur.
- İşler yolunda gitmezse DUR ve planı güncelle — devam etme.
- Doğrulama adımları için de plan kullan, sadece geliştirirken değil.
- Belirsizliği azaltmak için detaylı spec'ler önceden yazılır.

---

## 2. Veri Kuralları (Data Integrity Rules)

- **Hiçbir zaman ileriye bakma önyargısı (Look-Ahead Bias) oluşturma.**
  - Bir modelin, o karar anında sahip olamayacağı veriyi (gelecekteki kapanış fiyatı vb.) kullanması yasaktır.
  - Backtrader gibi satır-satır event-driven motorlar bu hatayı engeller; kullan.
- **Scraped veri üretim ortamında kullanılmaz.**
  - `uzmanpara.milliyet.com.tr` gibi kazınan fiyatlar yalnızca geliştirme aşamasında kabul edilir.
  - Üretime geçmeden önce Midas API veya kurumsal bir veri kaynağıyla değiştirilmesi zorunludur.
- **Eksik veri forward-fill ile doldurulur, interpolasyon ile değil.**
  - Doğrusal interpolasyon gelecek fiyatı geçmişe sızdırır → yasak.
- **Delist edilen hisseler veri setine dahil edilir.**
  - Hayatta kalma önyargısını (Survivorship Bias) önlemek için zorunludur.
- **Ham OHLCV verisi asla doğrudan modele girmez.**
  - Önce temizleme (cleaner.py), sonra özellik mühendisliği, sonra ölçekleme yapılır.

---

## 3. Özellik Mühendisliği Kuralları (Feature Engineering Rules)

- **Ölçekleme zorunludur:** `StandardScaler` veya Min-Max, her eğitim öncesi uygulanır.
  - Scaler, yalnızca eğitim seti üzerinde fit edilir; test setine sadece `transform` uygulanır.
- **Boyut Azaltma:** 100'den fazla özellik varsa PCA (varyansın %95'ini koru) veya Random Forest feature importance uygulanır.
- **Triple-Barrier hedef etiketlemesi** kullanılır; sabit zaman dilimi regresyonu kullanılmaz.
  - ATR tabanlı dinamik üst/alt bariyer hesaplanır.
  - Etiket: `+1` (kâr alma), `-1` (zarar kes), `0` (zaman aşımı)
- **Duygu skoru bir feature'dır:** Mevcut `news_impacts` tablosundaki duygu verileri özellik matrisine eklenir.

---

## 4. Model Geliştirme Kuralları (ML Rules)

- **Sadece LSTM veya sadece XGBoost yasaktır; hibrit kullan.**
  - LSTM: zamansal ardışık bağımlılıklar için
  - XGBoost: tablo tipi dışsal özellikler için
  - Ensemble: LSTM latent çıktısı + teknik özellikler → XGBoost
- **Hiperparametre ayarı elle değil, Optuna (Bayes Optimizasyonu) ile yapılır.**
- **Train/Val/Test ayrımı kronolojik yapılır; shuffle kullanmak yasaktır.**
- **Walk-Forward Validation zorunludur.** Tek bir train-test split geçerli değildir.
- **Model kayıt defteri (registry) tutulur:**
  - Her model versiyonu: eğitim tarihi, veri aralığı, out-of-sample metrikleri ile birlikte kaydedilir.
  - Bir önceki versiyonun üzerinde geride kalan (regression) model production'a alınamaz.

---

## 5. Backtesting Kuralları (Quantitative Testing Rules)

- **Backtest geçmeden canlıya geçilmez.**
- **Gerçekçi maliyet modeli zorunludur:**
  - Komisyon: %0.0018 (BIST güncel oranı)
  - Kayma (Slippage): spread'in en az %20'si
  - Market impact: büyük pozisyonlar için ek kayma ekle
- **Başarı kriterleri (tüm koşullar sağlanmadan model reddedilir):**
  - Sharpe Oranı ≥ 1.0
  - Maksimum Drawdown ≤ %20
  - Kâr Faktörü ≥ 1.75
  - CAR/MDD ≥ 2.0
- **In-sample ≠ Out-of-sample doğrulama:** Eğer Sharpe farkı > 0.5 ise aşırı öğrenme (overfitting) var demektir; model reddedilir.

---

## 6. Risk Yönetimi Kuralları (Risk Management Rules)

- **Sabit lot büyüklüğü yasaktır.** Pozisyon boyutu, Kelly Kriteri veya volatilite-ağırlıklı yöntemle dinamik hesaplanır.
- **ATR tabanlı dinamik stop-loss zorunludur:**
  - Long: `stop = entry - (ATR_14 × 2.0)`
  - Short: `stop = entry + (ATR_14 × 2.0)`
  - Sabit nokta stop-loss yasaktır (stop-hunting riski).
- **Pozisyon boyutu formülü (10.000 TL sermaye için):**
  ```
  risk_per_trade = 200 TL  (sermayenin %2'si)
  lot = floor(risk_per_trade / (ATR_14 × 2.0))
  max_single_position = 3.000 TL  (sermayenin %30'u)
  ```
- **Circuit Breaker (Devre Kesici) kodlanmış olmalıdır:**
  - API bağlantısı ≥ 5 saniye kesilirse → tüm emirler iptal, pozisyon kapat
  - Hatalı fiyat tiki (0, None, negatif) → tik atlanır, log tutulur
  - Günlük maksimum kayıp 500 TL (sermayenin %5'i) aşılırsa → gün kapatılır
  - yfinance'dan gelen veri 3 peş peşe bar için eksikse → o sembolü geç, log tut
- **Piyasa rejimi filtresi:** Yüksek volatilite dönemlerinde (ATR ortalamasının 2 katı üzeri) lot büyüklüğü otomatik yarıya indirilir.

---

## 7. Execution Katmanı Kuralları (Live Trading Rules)

- **Paper trading minimum 8 hafta sürmeli** — daha kısa süre geçerli sayılmaz.
- **Paper trading sermayesi 10.000 TL hayali.**
  - Pozisyon açılış/kapanışı yfinance üzerinden gelen fiyatlarla (15 dakika gecikmeli) simüle edilir.
  - Komisyon: her tur için %0.0018 (gerçek BIST oranı) kesilir.
- **Paper trading'de gerçek slippage ölçülür:** Simüle edilen slippage ile gerçek slippage arasındaki fark %150'yi geçerse model yeniden kalibre edilir.
- **Canlıya geçiş kademeli yapılır:** İlk ay toplam portföyün maksimum %10'u riske edilir.
- **OMS (Order Management System) ML modelinden bağımsız çalışır.** Risk kuralları modelin ürettiği sinyali geçersiz kılabilir.
- **Seans dışında emir yasaktır:** 09:55 öncesi ve 18:05 sonrası hiçbir emir açılmaz. Açık pozisyonlar seans kapanmadan 5 dakika önce (17:55) flattened edilir.

---

## 8. Kod Kalitesi ve Mimari Kuralları (Architecture Rules)

- **Asenkron mimari zorunludur:** Veri akışı, model çıkarımı ve emir iletimi `asyncio` event loop üzerinde çalışır; bloke eden (blocking) I/O yasaktır.
- **Provider pattern uygulanır:** Her veri kaynağı (Midas, yfinance, scraper) `BasePriceProvider` veya `AsyncOHLCVProvider` arayüzünü implement eder. Sağlayıcı değiştiğinde iş mantığı değişmez.
- **Modüler yapı zorunludur:** `data_pipeline`, `features`, `ml`, `backtesting`, `execution`, `monitoring` ayrı modüller olarak tutulur. Çapraz bağımlılık minimumda tutulur.
- **Her yeni modül için unit test yazılır.** Test coverage < %70 olan modül production'a alınamaz.
- **Tüm API anahtarları `config.py` üzerinden okunur; kaynak koda sabit yazılmaz.**
- **Docker konteynerize zorunludur.** Her servis kendi container'ında çalışır.

---

## 9. Gözlemlenebilirlik Kuralları (Monitoring Rules)

- **Telegram uyarıları zorunludur:**
  - Her açılan/kapanan emir için bildirim
  - Günlük PnL özeti (gece 23:00)
  - Drawdown eşiği (%10) aşıldığında ACIL uyarı
  - Model tahmin doğruluğu haftalık rapor
- **Tüm kararlar loglanır:** Hangi özellik vektörü → hangi sinyal üretildi → hangi emir iletildi zinciri tam loglanmalıdır.
- **Model inference süresi takip edilir:** Ortalama gecikme > 500ms ise optimizasyon tetiklenir.

---

## 10. Görev Yönetimi (Task Management)

- **Başlamadan önce:** `tasks/todo.md` dosyasını kontrol edin veya yoksa oluşturun.
- **Plan → Doğrula → Uygula → Test Et** döngüsünü asla atlamayın.
- **Her hata düzeltmesinden sonra:** `tasks/lessons.md` dosyasını hatanın kök nedeni ve öğrenilen ders ile güncelleyin.
- **Görev tamamlanmış sayılmaz** — çalıştığı kanıtlanmadıkça (test çıktısı, log, ekran görüntüsü).

---

## 11. Temel Prensipler (Core Principles)

- **Basitlik önce gelir.** Her değişikliği olabildiğince küçük ve odaklı tut.
- **Geçici çözüm yoktur.** Kök nedeni bul; yama değil gerçek düzeltme yap.
- **Minimum etki.** Değişiklikler yalnızca gerekli olan kodu etkiler; yan etki yaratma.
- **"Staff Engineer onaylar mı?" testi.** Her önemli değişikliği bu soruyla sorgula.
- **Mükemmel, iyinin düşmanıdır.** Backtest eşiklerini karşılayan sistemi canlıya al; mükemmelliği bekleyerek fırsat kaçırma.

---

*Bu kurallar, projenin ML tabanlı algoritmik ticaret sistemine dönüşüm sürecinde tüm geliştirme kararlarının referans noktasıdır. Çelişki durumunda: veri bütünlüğü > model karmaşıklığı > getiri hedefi > geliştirme hızı.*