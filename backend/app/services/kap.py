from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timezone
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_KAP_COMPANY_MAP_TTL_SECONDS = 60 * 60
_KAP_DISCLOSURE_FETCH_LIMIT = 100

_company_map_cache: dict[str, str] = {}
_reverse_company_map_cache: dict[str, str] = {}
_company_map_ts: float = 0.0


def _normalize_stock_code(code: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", code.upper())


def _safe_parse_date(value: str | None) -> datetime:
    if not value:
        return datetime.now(timezone.utc)
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%d.%m.%Y %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(value[:19], fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return datetime.now(timezone.utc)


def _extract_company_map_from_html(html: str) -> tuple[dict[str, str], dict[str, str]]:
    stock_to_company: dict[str, str] = {}
    company_to_stock: dict[str, str] = {}

    patterns = [
        re.compile(r'\\"stockCode\\":\\"(?P<stock>[A-Z0-9]{2,6})\\"[^{}]{0,300}?\\"companyCode\\":\\"(?P<company>\d+)\\"'),
        re.compile(r'"stockCode":"(?P<stock>[A-Z0-9]{2,6})"[^{}]{0,300}?"companyCode":"(?P<company>\d+)"'),
    ]

    for pattern in patterns:
        for match in pattern.finditer(html):
            stock = _normalize_stock_code(match.group("stock"))
            company = match.group("company").strip()
            if not stock or not company:
                continue
            stock_to_company[stock] = company
            company_to_stock[company] = stock

    return stock_to_company, company_to_stock


async def fetch_kap_company_maps() -> tuple[dict[str, str], dict[str, str]]:
    global _company_map_cache, _reverse_company_map_cache, _company_map_ts

    if _company_map_cache and (time.monotonic() - _company_map_ts) < _KAP_COMPANY_MAP_TTL_SECONDS:
        return _company_map_cache, _reverse_company_map_cache

    url = "https://www.kap.org.tr/tr/bildirim-sorgu"
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; BistBorsaBot/1.0)",
        "Accept-Language": "tr-TR,tr;q=0.9,en;q=0.8",
    }

    try:
        async with httpx.AsyncClient(timeout=25.0, follow_redirects=True, headers=headers) as client:
            resp = await client.get(url)
            resp.raise_for_status()
        stock_to_company, company_to_stock = _extract_company_map_from_html(resp.text)
        if stock_to_company:
            _company_map_cache = stock_to_company
            _reverse_company_map_cache = company_to_stock
            _company_map_ts = time.monotonic()
            logger.info("Loaded KAP company map: %d symbols", len(_company_map_cache))
    except Exception:
        logger.warning("Failed to refresh KAP company map", exc_info=True)

    return _company_map_cache, _reverse_company_map_cache


async def map_company_codes_to_symbols(company_codes: list[str]) -> list[str]:
    _, company_to_stock = await fetch_kap_company_maps()
    symbols: list[str] = []
    for code in company_codes:
        stock = company_to_stock.get(str(code).strip())
        if stock:
            symbols.append(stock)
    return list(dict.fromkeys(symbols))


async def extract_symbols_from_text(text: str) -> list[str]:
    stock_to_company, _ = await fetch_kap_company_maps()
    if not stock_to_company:
        return []

    candidates: list[str] = []
    # Explicit ticker notations, e.g. (AKBNK), BIST:AKBNK, $AKBNK
    for pattern in [
        r"\(([A-Z]{2,6})\)",
        r"\b(?:BIST|HISSE|PAY)\s*[:\-]?\s*([A-Z]{2,6})\b",
        r"\$([A-Z]{2,6})\b",
    ]:
        candidates.extend(re.findall(pattern, text))

    # Preserve case-sensitivity to avoid converting regular Turkish words to tickers.
    candidates.extend(re.findall(r"\b[A-Z]{2,6}\b", text))
    result = [c for c in candidates if c in stock_to_company]
    return list(dict.fromkeys(result))


def _iter_disclosures(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        for key in ("data", "items", "results", "content", "disclosures", "memberDisclosureQueryResult"):
            value = payload.get(key)
            if isinstance(value, list):
                return [x for x in value if isinstance(x, dict)]
            if isinstance(value, dict):
                nested = _iter_disclosures(value)
                if nested:
                    return nested
    return []


def _parse_kap_disclosure_item(item: dict[str, Any]) -> dict[str, Any] | None:
    title = (
        item.get("title")
        or item.get("subject")
        or item.get("disclosureSubject")
        or item.get("headline")
        or "KAP Duyurusu"
    )
    link = (
        item.get("url")
        or item.get("disclosureUrl")
        or item.get("detailUrl")
        or item.get("basic")
        or ""
    )
    stock_code = _normalize_stock_code(str(item.get("stockCode") or item.get("ticker") or ""))
    company_code = str(item.get("companyCode") or item.get("memberCode") or "").strip()
    summary = item.get("summary") or item.get("content") or item.get("disclosureType") or ""

    if not link:
        disclosure_index = item.get("disclosureIndex") or item.get("id") or item.get("oid")
        if disclosure_index:
            link = f"https://www.kap.org.tr/tr/Bildirim/{disclosure_index}"

    if not link:
        return None

    published_raw = (
        item.get("publishDate")
        or item.get("disclosureDate")
        or item.get("date")
        or item.get("createDate")
    )

    return {
        "title": str(title),
        "url": str(link),
        "summary": str(summary),
        "published_at": _safe_parse_date(str(published_raw) if published_raw is not None else None),
        "kap_stock_codes": [stock_code] if stock_code else [],
        "kap_company_codes": [company_code] if company_code else [],
        "raw": item,
    }


async def fetch_kap_disclosures() -> list[dict[str, Any]]:
    endpoints = [
        "https://www.kap.org.tr/tr/api/memberDisclosureQuery",
        "https://www.kap.org.tr/en/api/memberDisclosureQuery",
    ]
    payloads = [
        {"page": 1, "lang": "tr"},
        {
            "fromDate": None,
            "toDate": None,
            "disclosureClass": None,
            "index": None,
            "market": None,
            "sector": None,
            "mkkMemberOid": None,
            "memberType": None,
            "searchKey": None,
            "page": 1,
            "lang": "tr",
        },
    ]
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; BistBorsaBot/1.0)",
        "Accept": "application/json, text/plain, */*",
        "Content-Type": "application/json",
        "Accept-Language": "tr-TR,tr;q=0.9,en;q=0.8",
        "Referer": "https://www.kap.org.tr/tr/bildirim-sorgu",
    }

    for endpoint in endpoints:
        for payload in payloads:
            try:
                async with httpx.AsyncClient(timeout=30.0, follow_redirects=True, headers=headers) as client:
                    response = await client.post(endpoint, content=json.dumps(payload))
                if response.status_code >= 400:
                    continue
                data = response.json()
                rows = _iter_disclosures(data)
                if not rows:
                    continue

                parsed: list[dict[str, Any]] = []
                for row in rows[:_KAP_DISCLOSURE_FETCH_LIMIT]:
                    parsed_row = _parse_kap_disclosure_item(row)
                    if parsed_row is not None:
                        parsed.append(parsed_row)

                if parsed:
                    logger.info("Fetched %d KAP disclosures from %s", len(parsed), endpoint)
                    return parsed
            except Exception:
                logger.debug("KAP disclosure fetch attempt failed for %s", endpoint, exc_info=True)
                continue

    logger.warning("KAP disclosure source configured but no data fetched from API endpoints")
    return []
