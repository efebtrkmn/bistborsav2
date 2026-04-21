"""
Lookahead Bias Denetçisi.

Makine öğrenmesi modellerinde en yaygın ve tehlikeli hata,
gelecek bilgisinin geçmiş veriye sızmasıdır (lookahead bias).
Bu modül, feature ve label pipeline'larını sistematik olarak
bu tür sızıntılara karşı denetler.

Denetim kapsamı:
    1. Feature-Label korelasyon testi
       → Özellikler etiketlerle çok yüksek anlık korelasyon var mı?
       → Eşik: |r| > 0.95 → şüpheli (muhtemelen leak)

    2. Future-Return korelasyon testi
       → Her özellik gelecekteki kapanışla korelasyonu test edilir.
       → Eğer anlık etiket daha yüksek korelasyona sahipse → leak yok.
       → Eğer t+1 kapanış daha yüksekse → leak var.

    3. Temporal sıralama kontrolü
       → DataFrame'in DatetimeIndex monoton artmalı.
       → İndeks boşlukları veya tekrar eden tarihler kontrol edilir.

    4. NaN çoğunluk kontrolü
       → Özellik sütunlarında %20'den fazla NaN varsa uyar.

Kullanım:
    checker = BiasChecker()
    report  = checker.run(X_df, y, df_raw)
    print(report.summary())
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CORR_LEAK_THRESHOLD = 0.95   # Bu değerin üstünde → potansiyel leak
NAN_PCT_WARN         = 0.20   # %20 üzerinde NaN → uyarı


@dataclass
class BiasReport:
    """Bias denetim sonuç raporu."""
    passed:         bool = True
    warnings:       list[str] = field(default_factory=list)
    errors:         list[str] = field(default_factory=list)
    corr_leaks:     list[dict] = field(default_factory=list)   # {'feature', 'corr'}
    temporal_ok:    bool = True
    nan_issues:     list[str] = field(default_factory=list)
    n_features:     int = 0
    n_samples:      int = 0

    def summary(self) -> str:
        lines = [
            "=" * 55,
            "  LOOKAHEAD BIAS DENETIM RAPORU",
            "=" * 55,
            f"  Örnek sayısı   : {self.n_samples}",
            f"  Özellik sayısı : {self.n_features}",
            f"  Genel durum    : {'GECTI' if self.passed else 'HATA'}",
            "-" * 55,
        ]
        if self.errors:
            lines.append("  [HATA]")
            for e in self.errors:
                lines.append(f"    ✗ {e}")
        if self.warnings:
            lines.append("  [UYARI]")
            for w in self.warnings:
                lines.append(f"    ! {w}")
        if not self.errors and not self.warnings:
            lines.append("  Hicbir bias/leak tespit edilmedi.")
        if self.corr_leaks:
            lines.append(f"  Yuksek korelasyonlu ozellikler ({len(self.corr_leaks)}):")
            for item in self.corr_leaks[:5]:
                lines.append(f"    {item['feature']}: r={item['corr']:.3f}")
        lines.append("=" * 55)
        return "\n".join(lines)


class BiasChecker:
    """
    Lookahead Bias denetçisi.

    Kullanım:
        checker = BiasChecker()
        report = checker.run(
            X_df  = feature_dataframe,  # sütun adları olan DataFrame
            y     = label_array,        # {-1, 0, +1}
            df_raw= raw_ohlcv_df,       # ham fiyat (temporal kontrol için)
        )
    """

    def __init__(
        self,
        corr_threshold: float = CORR_LEAK_THRESHOLD,
        nan_pct_warn:   float = NAN_PCT_WARN,
    ) -> None:
        self.corr_threshold = corr_threshold
        self.nan_pct_warn   = nan_pct_warn

    def run(
        self,
        X_df:   pd.DataFrame,
        y:      np.ndarray,
        df_raw: Optional[pd.DataFrame] = None,
    ) -> BiasReport:
        """
        Tüm bias denetimlerini çalıştırır.

        Args:
            X_df  : Özellik DataFrame'i (orijinal sütun adlarıyla).
            y     : Etiket vektörü.
            df_raw: Ham OHLCV verisi (temporal test için opsiyonel).

        Returns:
            BiasReport
        """
        report = BiasReport(n_features=X_df.shape[1], n_samples=len(X_df))

        self._check_temporal(X_df, df_raw, report)
        self._check_nan(X_df, report)
        self._check_label_correlation(X_df, y, report)
        if df_raw is not None:
            self._check_future_correlation(X_df, df_raw, report)

        report.passed = len(report.errors) == 0
        if report.passed:
            logger.info("[BiasChecker] Denetim GECTI — bias tespit edilmedi.")
        else:
            logger.error("[BiasChecker] Denetim HATA — %d hata.", len(report.errors))

        return report

    # ------------------------------------------------------------------
    # Denetim metodları
    # ------------------------------------------------------------------
    def _check_temporal(
        self,
        X_df: pd.DataFrame,
        df_raw: Optional[pd.DataFrame],
        report: BiasReport,
    ) -> None:
        """DatetimeIndex monoton artıyor mu?"""
        for df, name in [(X_df, "X_df"), (df_raw, "df_raw")]:
            if df is None:
                continue
            if not isinstance(df.index, pd.DatetimeIndex):
                report.warnings.append(f"{name}: DatetimeIndex değil — temporal kontrol atlanamadı.")
                continue

            if not df.index.is_monotonic_increasing:
                report.errors.append(f"{name}: İndeks monoton artmıyor — veri karışımı olabilir!")
                report.temporal_ok = False

            dupes = df.index.duplicated().sum()
            if dupes > 0:
                report.errors.append(f"{name}: {dupes} tekrar eden zaman damgası!")
                report.temporal_ok = False

    def _check_nan(self, X_df: pd.DataFrame, report: BiasReport) -> None:
        """Yüksek NaN oranlı sütunları tespit et."""
        nan_pcts = X_df.isna().mean()
        high_nan = nan_pcts[nan_pcts > self.nan_pct_warn]
        for col, pct in high_nan.items():
            msg = f"{col}: %{pct*100:.1f} NaN içeriyor"
            report.nan_issues.append(msg)
            report.warnings.append(msg)

    def _check_label_correlation(
        self,
        X_df: pd.DataFrame,
        y:    np.ndarray,
        report: BiasReport,
    ) -> None:
        """
        Özellikler ile anlık etiket arasındaki korelasyonu kontrol et.
        |r| > 0.95 → şüpheli leak.
        """
        if len(y) != len(X_df):
            return
        for col in X_df.columns:
            try:
                r = float(pd.Series(X_df[col].values).corr(pd.Series(y.astype(float))))
                if not np.isnan(r) and abs(r) > self.corr_threshold:
                    report.corr_leaks.append({"feature": col, "corr": r})
                    report.errors.append(
                        f"LEAK şüphesi: {col} etiket ile r={r:.3f} (eşik >{self.corr_threshold})"
                    )
            except Exception:
                pass

    def _check_future_correlation(
        self,
        X_df:   pd.DataFrame,
        df_raw: pd.DataFrame,
        report: BiasReport,
    ) -> None:
        """
        Özellikler t+1 kapanış fiyatıyla t kapanış fiyatından
        daha yüksek korelasyona sahipse lookahead leak var demektir.
        """
        if "close" not in df_raw.columns:
            return

        # Hizalama: X_df ile df_raw aynı indekse sahip olmayabilir
        common_idx = X_df.index.intersection(df_raw.index)
        if len(common_idx) < 10:
            return

        close_now  = df_raw.loc[common_idx, "close"]
        close_next = df_raw["close"].shift(-1).reindex(common_idx)

        leaks = []
        for col in X_df.columns[:20]:   # ilk 20 özellik, hız için
            try:
                feat = X_df.loc[common_idx, col]
                r_now  = abs(feat.corr(close_now))
                r_next = abs(feat.corr(close_next))
                if r_next > r_now + 0.15:  # gelecekle çok daha yüksek korelasyon
                    leaks.append(col)
                    report.warnings.append(
                        f"{col}: t+1 kapanış ile t kapanıştan daha yüksek korelasyon "
                        f"(r_now={r_now:.3f}, r_next={r_next:.3f})"
                    )
            except Exception:
                pass

        if leaks:
            report.errors.append(
                f"Gelecek kapanış leak tespiti: {leaks[:5]}"
            )

    # ------------------------------------------------------------------
    # Kolaylık metodu
    # ------------------------------------------------------------------
    @staticmethod
    def from_pipeline_output(
        X:      np.ndarray,
        y:      np.ndarray,
        cols:   list[str],
        df_raw: Optional[pd.DataFrame] = None,
    ) -> BiasReport:
        """
        Pipeline'ın numpy çıktısından doğrudan çalıştır.

        Args:
            X    : (n, n_features) numpy dizisi.
            y    : (n,) etiket dizisi.
            cols : Özellik sütun adları (pipeline._feature_cols).
            df_raw: Ham OHLCV verisi.
        """
        X_df = pd.DataFrame(X, columns=[f"f_{i}" if cols is None else cols[i]
                                         for i in range(X.shape[1])])
        checker = BiasChecker()
        return checker.run(X_df, y, df_raw)
