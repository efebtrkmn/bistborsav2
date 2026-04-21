import re


POSITIVE_WEIGHTS = {
    "art": 1.0,
    "yuksel": 1.0,
    "kazanc": 1.1,
    "kar": 1.1,
    "buyume": 1.0,
    "rekor": 1.2,
    "basari": 1.0,
    "guclu": 0.8,
    "pozitif": 0.9,
    "olumlu": 0.9,
    "iyiles": 1.0,
    "toparlan": 0.9,
    "temettu": 1.0,
    "avantaj": 0.7,
    "firsat": 0.6,
    "istikrar": 0.7,
    "verim": 0.7,
    "ihracat": 0.8,
    "genisle": 0.8,
    "gelis": 0.7,
    "zirve": 1.0,
    "destek": 0.6,
    "rally": 0.8,
    "primli": 0.9,
    "potansiyel": 0.5,
}

NEGATIVE_WEIGHTS = {
    "dusus": 1.0,
    "kayip": 1.0,
    "zarar": 1.1,
    "kriz": 1.2,
    "gerile": 1.0,
    "azal": 0.9,
    "endise": 0.9,
    "risk": 0.8,
    "tehlike": 1.0,
    "zayif": 0.8,
    "negatif": 0.9,
    "olumsuz": 1.0,
    "cokus": 1.2,
    "yavas": 0.9,
    "daral": 1.0,
    "baski": 0.8,
    "belirsiz": 1.0,
    "panik": 1.1,
    "iflas": 1.3,
    "borc": 0.8,
    "enflasyon": 0.7,
    "faiz": 0.5,
    "kotu": 1.0,
    "alarm": 1.0,
    "uyari": 0.8,
    "asagi": 0.9,
    "sorun": 0.8,
    "problem": 0.8,
    "kaygi": 0.9,
    "iptal": 1.5,
    "yasak": 1.2,
    "ceza": 1.1,
    "sorusturma": 1.2,
}

_WORD_RE = re.compile(r"[a-zA-ZcCgGiIoOsSuU\u00e7\u011f\u0131\u00f6\u015f\u00fc\u00c7\u011e\u0130\u00d6\u015e\u00dc]+")


def _normalize(text: str) -> str:
    mapping = str.maketrans(
        {
            "ç": "c",
            "ğ": "g",
            "ı": "i",
            "ö": "o",
            "ş": "s",
            "ü": "u",
            "Ç": "c",
            "Ğ": "g",
            "İ": "i",
            "I": "i",
            "Ö": "o",
            "Ş": "s",
            "Ü": "u",
        }
    )
    return text.translate(mapping).lower()


def _tokenize(text: str) -> list[str]:
    normalized = _normalize(text)
    return [t for t in _WORD_RE.findall(normalized) if len(t) > 1]


def _weighted_count(tokens: list[str], lexicon: dict[str, float]) -> float:
    score = 0.0
    for token in tokens:
        for stem, weight in lexicon.items():
            if token.startswith(stem):
                score += weight
                break
    return score


def analyze_sentiment(text: str) -> tuple[str, float]:
    tokens = _tokenize(text)
    total_words = len(tokens)

    if total_words == 0:
        return ("neutral", 0.0)

    positive_score = _weighted_count(tokens, POSITIVE_WEIGHTS)
    negative_score = _weighted_count(tokens, NEGATIVE_WEIGHTS)

    token_set = set(tokens)
    # Domain rule: "kurulus/faaliyet izni iptali" generally carries negative signal.
    if "iptal" in token_set and ({"izin", "kurulus", "faaliyet"} & token_set):
        negative_score += 1.8

    if positive_score == 0 and negative_score == 0:
        return ("neutral", 0.0)

    raw_diff = positive_score - negative_score
    score = raw_diff / max(total_words, 1)
    score = max(-1.0, min(1.0, score))

    # Small differences are treated as neutral to reduce false positives.
    if abs(raw_diff) < 0.35:
        return ("neutral", 0.0)
    if raw_diff > 0:
        return ("positive", score)
    return ("negative", score)
