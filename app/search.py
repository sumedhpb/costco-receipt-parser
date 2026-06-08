"""
Web search fallback for items that couldn't be categorized.

Uses the `ddgs` multi-engine search aggregator to find product information,
then asks the reasoning model to decode the name and categorize it based on
the search context.
"""

import logging
import re

from ddgs import DDGS

from app.categorizer import categorize_with_context
from app.models import ReceiptItem

log = logging.getLogger("receipt_parser")

# Upper bound on web searches per receipt. Protects against a pathological Stage 2
# response that flags every item (latency + DuckDuckGo rate-limiting).
MAX_SEARCHES_PER_RECEIPT = 8

# Cap on words kept from the combined search snippet, to bound prompt token cost.
MAX_CONTEXT_WORDS = 100

# ddgs is a MULTI-engine aggregator, not a DuckDuckGo client. Its default
# backend="auto" rotates across many engines — including weak ones like
# Wikipedia's opensearch API and Grokipedia's typeahead that return almost
# nothing for product queries (this is why browser DuckDuckGo shows results our
# pipeline never saw). Pin to strong web-search engines that return rich snippet
# bodies. If a name here is unsupported by the installed ddgs version, tweak this
# list — the search just falls back to empty context for that item.
# Valid backends in the installed ddgs version: brave, duckduckgo, google,
# grokipedia, mojeek, startpage, wikipedia, yahoo, yandex. We pick the strong
# general web engines and skip the weak ones (wikipedia/grokipedia) that return
# almost nothing for product queries.
_SEARCH_BACKEND = "brave, duckduckgo, google"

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


def web_search_item(item_name: str) -> str:
    """
    Web-search an item name (suffixed with "costco", since Costco uses cryptic
    house codenames) and return a short context snippet. Returns an empty string
    if the search fails or yields no usable text.
    """
    query = f"{item_name} costco"
    try:
        log.info("Web search query: '%s' (backends: %s)", query, _SEARCH_BACKEND)
        with DDGS() as ddgs:
            results = list(
                ddgs.text(query, max_results=5, backend=_SEARCH_BACKEND)
            )
        if not results:
            log.warning("Web search returned 0 results for '%s'", query)
            return ""

        snippets = [r.get("body", "") for r in results if r.get("body")]
        # Cap to ~100 words to keep the follow-up prompt small.
        context = " ".join(" | ".join(snippets).split()[:MAX_CONTEXT_WORDS])
        # Log exactly what the model will receive, so weak/empty snippets that
        # lead to hallucinated names are observable.
        log.info(
            "Web search context for '%s' (%d result(s)): %s",
            item_name, len(results), context or "<no snippet text>",
        )
        return context
    except Exception as e:
        log.warning("Web search failed for '%s': %s", query, e)
    return ""


async def resolve_unknown_items(items: list[ReceiptItem]) -> list[ReceiptItem]:
    """
    For any item Stage 2 flagged as uncertain (``needs_lookup``), attempt a web
    search and use the result to correct BOTH the decoded product name and the
    category. Prices, quantities, and order are never touched — Stage 1 remains
    authoritative.

    Searches are bounded to ``MAX_SEARCHES_PER_RECEIPT`` to limit latency and
    avoid DuckDuckGo rate-limiting; items beyond the cap are left as-is.
    """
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

        if searches_done >= MAX_SEARCHES_PER_RECEIPT:
            log.warning(
                "Search cap (%d) reached — leaving '%s' unresolved",
                MAX_SEARCHES_PER_RECEIPT, item.raw_name,
            )
            continue

        log.info("Flagged item: '%s' — searching the web...", item.raw_name)
        searches_done += 1
        context = web_search_item(item.raw_name)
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
    return items
