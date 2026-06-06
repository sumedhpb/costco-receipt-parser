"""
Web search fallback for items that couldn't be categorized.

Uses DuckDuckGo to find product information, then asks the reasoning
model to categorize based on the search context.
"""

import logging

from duckduckgo_search import DDGS

from app.categorizer import categorize_with_context
from app.models import ReceiptItem

log = logging.getLogger("receipt_parser")


def web_search_item(item_name: str) -> str:
    """
    Search DuckDuckGo for an item name and return a short context snippet.
    Returns an empty string if search fails.
    """
    try:
        log.info("  🔎 Searching DuckDuckGo for: '%s'", item_name)
        with DDGS() as ddgs:
            results = list(ddgs.text(f"{item_name} product what is it", max_results=3))
        if results:
            snippets = [r.get("body", "") for r in results if r.get("body")]
            return " | ".join(snippets[:3])
    except Exception as e:
        log.warning("  ⚠️  DuckDuckGo search failed for '%s': %s", item_name, e)
    return ""


async def resolve_unknown_items(items: list[ReceiptItem]) -> list[ReceiptItem]:
    """
    For any item categorized as 'others' with a suspicious name (very short or
    all caps), attempt web search + re-categorization as a safety net.

    For items explicitly left as 'unknown' by the reasoning model (which we
    remap to 'others' during parsing), this provides a second chance.
    """
    resolved: list[ReceiptItem] = []
    for item in items:
        # Only try to resolve items that the reasoning model couldn't categorize
        if item.category == "others" and item.item == item.raw_name:
            # The reasoning model didn't decode this item — it's suspicious
            log.info("❓ Unresolved item: '%s' — searching the web...", item.item)
            context = web_search_item(item.item)
            if context:
                category = await categorize_with_context(item.item, context)
                log.info("  ✅ Resolved '%s' → %s", item.item, category)
                item.category = category
            else:
                log.warning(
                    "  ⚠️  No search results for '%s', keeping as 'others'",
                    item.item,
                )
        resolved.append(item)
    return resolved
