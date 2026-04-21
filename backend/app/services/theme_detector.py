"""Theme detection service.

Detects financial themes in news text using keyword matching against the
``backend/app/data/theme_symbols.json`` configuration file.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_DATA_PATH = Path(__file__).parent.parent / "data" / "theme_symbols.json"


def _load_theme_config() -> dict:
    with open(_DATA_PATH, encoding="utf-8") as fh:
        return json.load(fh)


_THEME_CONFIG: dict = _load_theme_config()


def get_theme_config() -> dict:
    """Return the loaded theme → symbol configuration."""
    return _THEME_CONFIG


def detect_themes(text: str) -> list[tuple[str, list[str]]]:
    """Return a list of ``(theme_name, symbols)`` tuples for each theme
    whose keywords appear in *text*.

    Each theme is returned at most once (first keyword match wins).
    """
    text_lower = text.lower()
    results: list[tuple[str, list[str]]] = []

    for theme, config in _THEME_CONFIG.items():
        for keyword in config.get("keywords", []):
            if keyword.lower() in text_lower:
                results.append((theme, list(config.get("symbols", []))))
                break  # Stop checking keywords once a theme matches

    return results
