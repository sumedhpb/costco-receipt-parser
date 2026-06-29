"""
Web search fallback for items that couldn't be categorized.

Queries a self-hosted SearXNG instance (JSON API) to find product information,
then asks the reasoning model to decode the name and categorize it based on the
search context. SearXNG aggregates many engines server-side, so when one engine
blocks our IP the others still answer — far more resilient than scraping a single
consumer engine directly.

Results are cached by Costco item number (a stable global ID) so a given product
is searched at most once, ever. This enrichment is best-effort: it only refines an
item's name/category and never touches prices/subtotal.
"""

import json
import logging
import os
import re

import httpx

from app.categorizer import categorize_with_context
from app.config import settings
from app.models import ReceiptItem

log = logging.getLogger("receipt_parser")

# Upper bound on web searches per receipt. Protects against a pathological Stage 2
# response that flags every item (latency).
MAX_SEARCHES_PER_RECEIPT = 8

# Cap on words kept from the combined search snippet, to bound prompt token cost.
MAX_CONTEXT_WORDS = 100

# Per-request timeout for the SearXNG call (it queries several engines, so allow
# a few seconds).
_SEARXNG_TIMEOUT = 10.0

# Persistent cache of resolved lookups, keyed by item number (or normalized name).
_CACHE_PATH = "cache/search_cache.json"

# Generic Costco.com / aggregator navigation TITLES that name no product. These
# are matched against the result TITLE only — bodies legitimately mention
# "same-day delivery" etc. on real product pages, so filtering on the body would
# throw away good results. A product page's title is the product name; a
# boilerplate page's title is one of these.
_JUNK_TITLE_RE = re.compile(
    r"order by item number|compare products|how can i locate|business center|"
    r"costco travel|costco favorites|favorites for|top costco|best costco|"
    r"warehouse location|find a warehouse|customer service|create account|"
    r"cookie settings|^costco$|^costco\.com$",
    re.IGNORECASE,
)

# A strong product signal (price / star rating / echoed item number) keeps a
# result even if its title looked generic — but it is NOT required, so plain
# product titles without these still pass.
_PRODUCT_SIGNAL_RE = re.compile(r"\$\d|\brating\b|\bitem\s*#?\s*\d{4,}|\(#\d{4,}\)", re.IGNORECASE)

# Patterns that look like codes/IDs rather than product names — never search for these.
_CODE_PATTERN = re.compile(
    r"^[/\\]?\d+$"           # pure numbers, optionally prefixed with / or \ (e.g. /2727590)
    r"|^\d[\d\s\-]{6,}$"     # long numeric strings (membership/barcode numbers)
    r"|^[A-Z0-9]{1,3}$",     # very short all-caps codes (e.g. "TX", "ID")
)


def _is_searchable(name: str) -> bool:
    """
    Return False if the name looks like a barcode, membership number, item code,
    or other identifier that must not be sent to an external search engine.
    """
    stripped = name.strip()
    if not stripped or len(stripped) < 4:
        return False
    if _CODE_PATTERN.match(stripped):
        return False
    # Reject if more than 60 % of characters are digits (likely a code)
    digit_ratio = sum(c.isdigit() for c in stripped) / len(stripped)
    if digit_ratio > 0.6:
        return False
    return True


def _build_context(results: list[dict]) -> str:
    """
    Turn raw search results into product context, dropping generic Costco.com
    boilerplate. Result TITLES come first (they spell out the full branded
    product name); bodies follow for disambiguating detail.

    Returns "" if nothing product-like survives the junk filter.
    """
    parts: list[str] = []
    for r in results:
        title = (r.get("title") or "").strip()
        body = (r.get("body") or "").strip()
        combined = f"{title} {body}"
        # Drop navigation/boilerplate (judged by title) unless the snippet carries
        # a strong product signal (price/rating/item#) that proves it's a product.
        is_boilerplate = (not title) or _JUNK_TITLE_RE.search(title)
        if is_boilerplate and not _PRODUCT_SIGNAL_RE.search(combined):
            continue
        if title:
            parts.append(title)
        if body:
            parts.append(body)

    # Empty => this backend returned only boilerplate; caller tries the next one.
    return " ".join(" | ".join(parts).split()[:MAX_CONTEXT_WORDS])


async def _searxng_search(query: str) -> list[dict]:
    """
    Query the SearXNG JSON API and return results normalized to the
    {"title", "body"} shape `_build_context` expects. Returns [] on any error.
    """
    try:
        async with httpx.AsyncClient(timeout=_SEARXNG_TIMEOUT) as client:
            resp = await client.get(
                f"{settings.searxng_url.rstrip('/')}/search",
                params={
                    "q": query,
                    "format": "json",
                    "categories": "general",
                    "language": "en",
                },
            )
            resp.raise_for_status()
            data = resp.json()
    except Exception as e:
        log.warning("SearXNG search failed for '%s': %s", query, e)
        return []

    return [
        {"title": r.get("title") or "", "body": r.get("content") or ""}
        for r in data.get("results", [])
    ]


async def web_search_item(
    item_name: str,
    item_code: str | None = None,
    decoded_name: str | None = None,
) -> str:
    """
    Web-search an item and return a short context snippet for re-categorization.

    Tries several query variants in priority order, stopping at the first that
    yields real product context:
      1. code-anchored — precise; disambiguates "ROLL-UPS FLX" → the right SKU,
         and is checked first so a possibly-wrong Stage 2 decode can't override a
         solid item-number match.
      2. decoded-name — the Stage 2 decode (e.g. "GAPOXFORDTOP" → "Gap Oxford
         Top") is properly word-segmented and far more searchable than the
         smashed-together OCR token, which engines return nothing for.
      3. raw-name — last-resort fallback.

    SearXNG aggregates many engines per request, so there is no per-engine loop;
    a query whose results are all generic Costco.com boilerplate falls through to
    the next variant. Returns "" if no variant yields product context.
    """
    decoded = (decoded_name or "").strip()
    raw = item_name.strip()

    queries: list[str] = []
    if item_code:
        queries.append(f"costco {item_code} {raw}")
    if decoded and decoded.lower() != raw.lower():
        queries.append(f"{decoded} costco")
    queries.append(f"{raw} costco")
    # De-duplicate while preserving order.
    queries = list(dict.fromkeys(queries))

    for query in queries:
        results = await _searxng_search(query)
        if not results:
            continue
        context = _build_context(results)
        if context:
            log.info(
                "Web search context for '%s' [q=%r] (%d result(s)): %s",
                item_name, query, len(results), context,
            )
            return context

    log.info("No product context found for '%s' via SearXNG", item_name)
    return ""


# ── Resolved-lookup cache ────────────────────────────────────────────────────
# Costco item numbers are stable global IDs, so a resolved {item, category} is
# valid forever — cache it to avoid re-searching the same product on every run.

def _cache_key(item: ReceiptItem) -> str:
    """Prefer the stable item number; fall back to a normalized raw name."""
    if item.item_code:
        return item.item_code
    return "name:" + re.sub(r"\s+", " ", item.raw_name.strip().lower())


def _load_cache() -> dict:
    try:
        with open(_CACHE_PATH) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def _save_cache(cache: dict) -> None:
    try:
        os.makedirs(os.path.dirname(_CACHE_PATH), exist_ok=True)
        with open(_CACHE_PATH, "w") as f:
            json.dump(cache, f, indent=2)
    except OSError as e:
        log.warning("Could not persist search cache: %s", e)


async def resolve_unknown_items(items: list[ReceiptItem]) -> list[ReceiptItem]:
    """
    For any item Stage 2 flagged as uncertain (``needs_lookup``), attempt a web
    search and use the result to correct BOTH the decoded product name and the
    category. Prices, quantities, and order are never touched — Stage 1 remains
    authoritative.

    Resolved lookups are cached by item number, so repeats hit the cache and skip
    both the search and the LLM call. Live searches are bounded to
    ``MAX_SEARCHES_PER_RECEIPT`` to limit latency; items beyond the cap are left
    as-is. The whole pass is best-effort — any failure keeps the Stage 2 values.
    """
    if not settings.web_search_enabled:
        log.info("Web search disabled (WEB_SEARCH_ENABLED=false) — skipping enrichment")
        return items

    cache = _load_cache()
    searches_done = 0
    for item in items:
        # Only resolve items the reasoning model itself flagged as uncertain.
        if not item.needs_lookup:
            continue

        # Never send discount lines or code-like names to an external engine.
        if item.price < 0 or not _is_searchable(item.raw_name):
            log.info(
                "Skipping web search for '%s' — discount line or code/ID, not a product name",
                item.raw_name,
            )
            continue

        # Cache hit — apply without searching or calling the LLM.
        key = _cache_key(item)
        cached = cache.get(key)
        if cached:
            log.info(
                "Cache hit for '%s' (key=%s) → '%s' (%s)",
                item.raw_name, key, cached["item"], cached["category"],
            )
            item.item = cached["item"]
            item.category = cached["category"]
            continue

        if searches_done >= MAX_SEARCHES_PER_RECEIPT:
            log.warning(
                "Search cap (%d) reached — leaving '%s' unresolved",
                MAX_SEARCHES_PER_RECEIPT, item.raw_name,
            )
            continue

        log.info(
            "Flagged item: '%s' (code=%s) — searching the web...",
            item.raw_name, item.item_code or "n/a",
        )
        searches_done += 1
        # Pass the Stage 2 decoded name too — it is word-segmented and searchable
        # when the raw OCR token (e.g. "GAPOXFORDTOP") returns nothing.
        context = await web_search_item(item.raw_name, item.item_code, item.item)
        if not context:
            log.warning(
                "No search results for '%s', keeping Stage 2 values",
                item.raw_name,
            )
            continue

        # A single bad lookup (malformed JSON, network error) must not abort the
        # whole receipt — fall back to the Stage 2 values for just this item.
        try:
            result = await categorize_with_context(item.raw_name, context)
        except Exception as e:
            log.warning(
                "Re-categorization failed for '%s' (%s) — keeping Stage 2 values",
                item.raw_name, e,
            )
            continue

        log.info(
            "Resolved '%s' → '%s' (%s)",
            item.raw_name, result["item"], result["category"],
        )
        item.item = result["item"]
        item.category = result["category"]
        cache[key] = {"item": result["item"], "category": result["category"]}
        _save_cache(cache)

    return items
