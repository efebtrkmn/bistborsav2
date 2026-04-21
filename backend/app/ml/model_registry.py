"""
Model Kayıt Defteri — Versiyon Yönetimi.

Eğitilmiş her model versiyonu için:
    - Yol (disk konumu)
    - Eğitim tarihi ve metrikleri
    - Hangi sembol için eğitildiği
    - "Production" işareti (canlı çıkarımda kullanılacak)

Depolama: JSON tabanlı basit dosya sistemi.
models/
    registry.json          ← tüm kayıtlar
    THYAO/
        wf_window_01/      ← walk-forward pencere 1
        wf_window_02/      ← walk-forward pencere 2
        production/        ← en iyi modelin symlink/kopyası
"""
from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

REGISTRY_FILE = "registry.json"


class ModelRegistry:
    """
    Model versiyon kayıt defteri.

    Kullanım:
        registry = ModelRegistry("models/")
        registry.set_production("THYAO", "models/THYAO/wf_window_03", metrics)
        path = registry.get_production_path("THYAO")
        all_versions = registry.list_versions("THYAO")
    """

    def __init__(self, base_dir: str = "models") -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._registry_path = self.base_dir / REGISTRY_FILE
        self._data: dict = self._load()

    # ------------------------------------------------------------------
    # Production yönetimi
    # ------------------------------------------------------------------
    def set_production(
        self,
        symbol: str,
        model_path: str,
        metrics: dict,
    ) -> None:
        """
        Belirtilen modeli sembolün "production" versiyonu olarak işaretle.
        Modeli `models/{symbol}/production/` konumuna kopyalar.

        Args:
            symbol     : BIST sembol kodu.
            model_path : Kaynak model dizini.
            metrics    : OOS metrikleri (json'a serileşebilir).
        """
        sym_key = symbol.upper()
        prod_dir = self.base_dir / sym_key / "production"

        # Eski production'ı sil
        if prod_dir.exists():
            shutil.rmtree(prod_dir)

        # Kaynak kopyala
        shutil.copytree(model_path, prod_dir)

        if sym_key not in self._data:
            self._data[sym_key] = {"versions": []}

        entry = {
            "version":    "production",
            "source_path": model_path,
            "prod_path":   str(prod_dir),
            "metrics":     metrics,
            "promoted_at": datetime.now(tz=timezone.utc).isoformat(),
        }

        # versions listesinde "production" girdisini güncelle
        versions = self._data[sym_key]["versions"]
        versions = [v for v in versions if v.get("version") != "production"]
        versions.append(entry)
        self._data[sym_key]["versions"] = versions
        self._data[sym_key]["production"] = entry

        self._save()
        logger.info(
            "[ModelRegistry] %s → Production: %s (OOS F1=%.4f)",
            sym_key, prod_dir, metrics.get("best_oos_f1", 0.0),
        )

    def get_production_path(self, symbol: str) -> Optional[str]:
        """
        Sembolün production model dizinini döndürür.
        Model yoksa None döner.
        """
        sym_key = symbol.upper()
        entry = self._data.get(sym_key, {}).get("production")
        if not entry:
            return None
        path = entry.get("prod_path")
        return path if Path(path).exists() else None

    def has_production(self, symbol: str) -> bool:
        """Sembol için production modeli mevcut mu?"""
        return self.get_production_path(symbol) is not None

    # ------------------------------------------------------------------
    # Sorgulama
    # ------------------------------------------------------------------
    def list_symbols(self) -> list[str]:
        """Kayıtlı tüm sembolleri döndürür."""
        return list(self._data.keys())

    def list_versions(self, symbol: str) -> list[dict]:
        """Sembolün tüm model versiyonlarını döndürür."""
        return self._data.get(symbol.upper(), {}).get("versions", [])

    def get_metrics(self, symbol: str) -> Optional[dict]:
        """Production modelin metriklerini döndürür."""
        entry = self._data.get(symbol.upper(), {}).get("production")
        return entry.get("metrics") if entry else None

    def summary(self) -> dict:
        """Tüm kayıt defterinin özeti."""
        result = {}
        for sym, data in self._data.items():
            prod = data.get("production", {})
            result[sym] = {
                "has_production":    bool(prod),
                "n_versions":        len(data.get("versions", [])),
                "promoted_at":       prod.get("promoted_at"),
                "best_oos_f1":       prod.get("metrics", {}).get("best_oos_f1"),
            }
        return result

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------
    def _load(self) -> dict:
        if self._registry_path.exists():
            try:
                return json.loads(self._registry_path.read_text())
            except Exception as exc:
                logger.warning("[ModelRegistry] JSON parse hatası: %s", exc)
        return {}

    def _save(self) -> None:
        self._registry_path.write_text(json.dumps(self._data, indent=2, ensure_ascii=False))


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------
if __name__ == "__main__":
    reg = ModelRegistry("models")
    print("Kayıtlı semboller:", reg.list_symbols())
    print("Özet:")
    import pprint
    pprint.pprint(reg.summary())
