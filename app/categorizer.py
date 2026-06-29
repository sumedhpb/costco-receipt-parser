"""
Stage 3: Reasoning & Categorization using a text-only LLM.

Takes the parsed items (names + prices) and uses a text LLM (e.g. llama3.3)
to decode abbreviations and assign categories. This is a TEXT-ONLY call —
no images are sent, making it fast and reliable.
"""

import json
import logging
import re
from collections import defaultdict

from openai import AsyncOpenAI

from app.config import settings
from app.models import RawItem, ReceiptItem, VALID_CATEGORIES
from app.utils import strip_markdown_fences

log = logging.getLogger("receipt_parser")

# Matches decoded names where the model dumped structured fields as text instead
# of producing a real product name, e.g. "Quantity: 1, Price: 5.49, Category: Groceries".
_FIELD_DUMP_PATTERN = re.compile(r"(?i)\b(?:quantity|price|category)\s*:")

# Matches a leaked meta-commentary prefix the model sometimes prepends to a
# decoded name, e.g. "item idea: Kirkland Signature Coconut Oil" or "guess: Red Onions".
# A short lowercase phrase followed by a colon, where what follows looks like
# the start of an actual product name (capital letter or digit).
_META_PREFIX_PATTERN = re.compile(r"^[a-z][a-z ]{1,24}:\s*(?=[A-Z0-9])")


def _get_reasoning_client() -> AsyncOpenAI:
    """Returns an AsyncOpenAI client pointed at the reasoning model."""
    return AsyncOpenAI(
        base_url=settings.reasoning_base_url,
        api_key="not-needed",
    )


def _coerce_category(value) -> str:
    """
    Normalize a model-produced category into a valid bare token. Tolerates
    malformed values like "category: groceries" by scanning for a valid token,
    defaulting to "others".
    """
    cat = str(value).lower().strip()
    if cat in VALID_CATEGORIES:
        return cat
    return next((v for v in VALID_CATEGORIES if v in cat), "others")


CATEGORIZE_PROMPT = """You are a receipt item classifier. Below is a list of items extracted via OCR from a grocery/warehouse store receipt (Costco, Walmart, etc.).

For EACH item you must:
1. DECODE the abbreviation into a full, human-readable product name.
   Examples: "KS BATH TIS" → "Kirkland Signature Bath Tissue", "ORG BANANA" → "Organic Bananas", "INST SAVINGS" → "Instant Savings (Discount)"
2. Assign EXACTLY ONE category using common-sense consumer retail classification:

   A) "groceries"
   Items primarily purchased for human consumption, including:
   - Fresh produce (fruits, vegetables, herbs)
   - Dairy and eggs
   - Bread, bakery items
   - Frozen foods
   - Snacks, candy, desserts
   - Beverages (water, soda, juice, coffee, tea, alcohol)
   - Packaged foods, canned goods, condiments, spices
   - Cooking oils and fats sold for cooking/baking — olive oil, coconut oil, vegetable oil,
     canola oil, avocado oil, butter, ghee, shortening, etc. (these are condiments/cooking
     ingredients found in the cooking-oil aisle — do NOT confuse the word "oil" with
     personal-care/cosmetic oils; judge by whether the product is meant to cook WITH or
     put ON your body)
   - Deli and prepared foods
   Rule: If the primary purpose is to be eaten or drunk by humans, classify as "groceries".
   EXCEPTION — vitamins, supplements, and other health/wellness pills, tablets, softgels,
   powders, or capsules (e.g. multivitamins, magnesium/glycinate, fish-oil softgels,
   probiotics, melatonin, protein/fiber supplements, electrolyte powders) are NOT groceries
   even though they are swallowed — they are purchased for health maintenance, not nutrition
   or taste. Classify these as "household" (see the "Health and wellness consumables" rule
   below), NOT "groceries". This exception applies ONLY to actual pills/capsules/powders
   marketed as supplements — it does NOT apply to cooking oils, butter, or other food
   ingredients, which remain "groceries" regardless of any health claims on the label.

   B) "household"
   Non-food consumables used in the home or for personal care, including:
   - Cleaning supplies
   - Laundry products
   - Paper products (toilet paper, paper towels, tissues)
   - Personal care and hygiene items (soap, shampoo, toothpaste, deodorant, razors)
   - Health and wellness consumables (vitamins, supplements, first aid supplies)
   - Kitchen consumables (trash bags, aluminum foil, plastic wrap, dish soap)
   - Batteries, light bulbs, air filters
   - Pet supplies that are not food
   - General-purpose household tools and supplies (scissors, tape, glue, rulers, measuring tape, sewing kits, flashlights)
   Rule: If the item is regularly consumed, replaced, or used up as part of maintaining a household or personal hygiene — OR is a small general-purpose tool typically kept in a home — classify as "household".

   C) "others"
   Everything else, including:
   - Clothing, footwear, jewelry
   - Electronics and accessories
   - Furniture and home décor
   - Appliances
   - Sporting goods
   - Toys and games
   - Automotive products
   - Heavy-duty hardware and power tools (drills, saws, wrenches)
   - Specialized office equipment (printers, monitors)
   - Membership fees, subscriptions, services, gift cards
   Rule: If the item is neither food/drink for human consumption nor a household/personal-care consumable or general home tool, classify as "others".
   Tie-breaker: scissors, tape, glue, and similar small tools found in any home are "household", NOT "others".

   Tie-breakers:
   - Classify based on the item's primary intended use, not where it is sold.
   - When uncertain, prefer the category that best matches how an average shopper would think about the item.
   - Return only one of: "groceries", "household", "others".

IMPORTANT RULES:
- Most items in a grocery store receipt are food. When a truncated name is ambiguous between food and non-food, strongly prefer "groceries".
- Receipt printers truncate names aggressively: "plate" usually means "platter" (food), "tin" usually means "cookie tin" (food), "bar" usually means "granola bar" (food).
- ORDER: Output ALL items in the EXACT SAME ORDER as the input list. Do NOT reorder, group, or reorganize items for any reason. The positional order is critical for discount attribution.
- DISCOUNTS: A discount/coupon usually appears immediately after the item it applies to. If an item looks like a discount (e.g. its name is just a promotional number like "Item 2727590" following a related product, or it says "savings"), you MUST ensure its price is a NEGATIVE number.
- DISCOUNT CATEGORIES: Discount/coupon line items MUST keep the exact same category as the item they apply to (the item immediately before it) so they group together correctly.
- Do NOT change the price for normal items — copy it exactly from the input.
- NEEDS_LOOKUP: For EACH item, set a boolean "needs_lookup" field. Set it to true ONLY when you do NOT recognize the brand or product, or when you are genuinely unsure which category it belongs to (e.g. an unfamiliar brand name like "Scotch & Soda" or a truncated/cryptic name like "Peppertux" that you cannot confidently decode). Set it to false for ordinary, obviously-recognizable items (bananas, milk, paper towels, etc.). Be conservative — only flag items a quick web search would actually help.

INPUT ITEMS:
{items_json}

Return ONLY a raw JSON object with this structure. No markdown, no explanation.

CRITICAL FORMAT RULES for every item:
- "category" value must be EXACTLY one bare word — groceries, household, or others. No prefix, no colon, no extra text.
  CORRECT: "category": "groceries"
  WRONG:   "category": "category: groceries"
- "raw_name" must be copied EXACTLY from the input item's "item" field — verbatim, character for character.
  CORRECT: "raw_name": "ORG SPINACH"
  WRONG:   "raw_name": "item own name"
- "item" must be a real, human-readable decoded product name — never a description of the data itself.
  CORRECT: "item": "Russet Potatoes"
  WRONG:   "item": "Price: 5.49, Category: Groceries"
- "price" must always be present as a number. NEVER omit it.
- "needs_lookup" must be a boolean (true/false) — true only for unrecognized/uncertain items.

{{
  "items": [
    {{"raw_name": "KS BATH TIS", "item": "Kirkland Signature Bath Tissue", "price": 24.99, "category": "household", "needs_lookup": false}},
    {{"raw_name": "ORG BANANA", "item": "Organic Bananas", "price": 1.49, "category": "groceries", "needs_lookup": false}},
    {{"raw_name": "SCOTCH & SODA", "item": "Scotch & Soda", "price": 39.99, "category": "others", "needs_lookup": true}}
  ]
}}"""


async def categorize_items(raw_items: list[RawItem]) -> list[ReceiptItem]:
    """
    Send raw OCR items to the reasoning model for abbreviation decoding
    and category assignment. This is a text-only call — no images.
    """
    if not raw_items:
        return []

    # Serialize raw items to JSON for the prompt
    items_json = json.dumps(
        [item.model_dump() for item in raw_items],
        indent=2,
    )
    prompt = CATEGORIZE_PROMPT.format(items_json=items_json)

    log.info(
        "[Reasoning] Sending %d item(s) to %s for categorization...",
        len(raw_items), settings.reasoning_model_name,
    )

    # Each item's JSON entry (raw_name + decoded item + price +
    # category, with formatting) needs meaningfully more budget than a flat
    # constant accounts for once the receipt grows past ~10 items. A static
    # 4096 silently truncated 14-item responses mid-array.
    max_tokens = min(16384, max(8192, len(raw_items) * 450))

    client = _get_reasoning_client()
    try:
        response = await client.chat.completions.create(
            model=settings.reasoning_model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.1,
            response_format={"type": "json_object"},
        )
    finally:
        # Close the client within this event loop; otherwise its underlying
        # httpx.AsyncClient finalizes after the loop is gone (e.g. under
        # asyncio.run in tests), raising "Event loop is closed".
        await client.close()

    finish_reason = response.choices[0].finish_reason
    log.info("[Reasoning] Response finished (reason=%s, max_tokens=%d)", finish_reason, max_tokens)
    if finish_reason == "length":
        raise ValueError(
            f"Reasoning model response was truncated (hit max_tokens={max_tokens}) "
            f"while categorizing {len(raw_items)} item(s)"
        )

    raw_content = response.choices[0].message.content or ""
    log.info("[Reasoning] Raw response:\n%s", raw_content)

    if not raw_content.strip():
        raise ValueError("Reasoning model returned an empty response")

    raw = strip_markdown_fences(raw_content)
    parsed = json.loads(raw)

    if not isinstance(parsed, dict):
        raise ValueError(f"Expected a JSON object from reasoning, got: {type(parsed)}")

    # Extract the items list
    items_data = parsed.get("items")
    if items_data is None:
        for key, val in parsed.items():
            if isinstance(val, list):
                log.warning("[Reasoning] No 'items' key, using list from '%s'", key)
                items_data = val
                break
    if items_data is None:
        raise ValueError(f"No items in reasoning response. Keys: {list(parsed.keys())}")

    # Build a lookup of Stage 1 prices keyed by raw item text.
    # Stage 1 (OCR) is the authoritative source — Stage 2 must not alter prices.
    stage1_lookup: dict[str, RawItem] = {item.item: item for item in raw_items}

    # Parse into typed models with validation
    enriched: list[ReceiptItem] = []
    for i, item_data in enumerate(items_data):
        try:
            # Ensure category is valid. Models sometimes output "category: groceries"
            # instead of just "groceries" — scan the string for a valid token first.
            raw_cat = item_data.get("category", "others")
            cat = _coerce_category(raw_cat)
            if cat != str(raw_cat).lower().strip() and cat != "others":
                log.warning(
                    "[Reasoning] Malformed category for item %d — extracted '%s' from '%s'",
                    i, cat, raw_cat,
                )
            item_data["category"] = cat

            # Ensure raw_name exists (fall back to item name)
            if "raw_name" not in item_data:
                item_data["raw_name"] = item_data.get("item", f"Item {i + 1}")

            # Recover from a hallucinated raw_name that doesn't match any Stage 1
            # item (e.g. the model outputs literal text like "item own name").
            # Stage 2 is contractually required to preserve Stage 1's order and
            # count, so positional alignment is a safe fallback.
            if item_data["raw_name"] not in stage1_lookup and i < len(raw_items):
                log.warning(
                    "[Reasoning] Unrecognized raw_name '%s' for item %d — using positional Stage1 match '%s'",
                    item_data["raw_name"], i, raw_items[i].item,
                )
                item_data["raw_name"] = raw_items[i].item

            # Recover from a hallucinated decoded name that dumps structured fields
            # as text instead of a real product name (e.g. "Quantity: 1, Price: 5.49, Category: Groceries").
            decoded_name = str(item_data.get("item", "")).strip()
            if _FIELD_DUMP_PATTERN.search(decoded_name):
                log.warning(
                    "[Reasoning] Item %d decoded name looks malformed ('%s') — falling back to raw text '%s'",
                    i, decoded_name, item_data["raw_name"],
                )
                item_data["item"] = item_data["raw_name"]
            else:
                # Strip a leaked meta-commentary prefix, e.g. "item idea: Kirkland Signature Coconut Oil".
                stripped_name = _META_PREFIX_PATTERN.sub("", decoded_name)
                if stripped_name != decoded_name and stripped_name:
                    log.warning(
                        "[Reasoning] Stripped meta-commentary prefix from item %d decoded name: '%s' → '%s'",
                        i, decoded_name, stripped_name,
                    )
                    item_data["item"] = stripped_name

            # Normalize the uncertainty flag — tolerate missing/string values.
            item_data["needs_lookup"] = bool(item_data.get("needs_lookup", False))

            receipt_item = ReceiptItem(**item_data)

            # Restore Stage 1 price — reasoning models can hallucinate
            # numbers (including the sign), so Stage 1 wins unconditionally.
            # Legitimate sign corrections (e.g. Costco trailing-minus prices that
            # OCR reads as positive) are handled downstream by
            # enforce_discount_prices, which flips sign based on the decoded
            # item name rather than trusting a raw number from Stage 2.
            original = stage1_lookup.get(receipt_item.raw_name)
            if original is not None:
                if receipt_item.price != original.price:
                    log.warning(
                        "[Reasoning] Price drift for '%s': Stage2=$%.2f → restored Stage1=$%.2f",
                        receipt_item.raw_name, receipt_item.price, original.price,
                    )
                    receipt_item.price = original.price
                # Carry the Costco item number through for the web-search fallback.
                receipt_item.item_code = original.item_code

            enriched.append(receipt_item)
        except Exception as e:
            log.warning("[Reasoning] Failed to parse item %d: %s — %s", i, item_data, e)
            raw_name = str(item_data.get("raw_name", item_data.get("item", "")))
            original = stage1_lookup.get(raw_name)
            # Recover category from Stage 2's response — don't lose it just because
            # another field (e.g. a malformed price) failed validation.
            # Also handles malformed values like "category: groceries".
            recovered_cat = _coerce_category(item_data.get("category", "others"))
            enriched.append(ReceiptItem(
                item=str(item_data.get("item", f"Unknown Item {i + 1}")),
                raw_name=raw_name,
                price=original.price if original else float(item_data.get("price", 0)),
                item_code=original.item_code if original else None,
                category=recovered_cat,
            ))

    # Restore Stage 1 ordering as a safety net — if Stage 2 reordered items the
    # positional discount-folding logic in post-processing would apply discounts to
    # the wrong parent items.  We consume Stage 1 positions in order so that duplicate
    # raw names (same item bought twice) are handled correctly.
    stage1_positions: dict[str, list[int]] = defaultdict(list)
    for idx, raw in enumerate(raw_items):
        stage1_positions[raw.item].append(idx)

    stage1_cursors: dict[str, int] = defaultdict(int)
    ranked: list[tuple[int, ReceiptItem]] = []
    for item in enriched:
        positions = stage1_positions.get(item.raw_name, [])
        cursor = stage1_cursors[item.raw_name]
        rank = positions[cursor] if cursor < len(positions) else len(raw_items) + len(ranked)
        stage1_cursors[item.raw_name] += 1
        ranked.append((rank, item))

    enriched = [item for _, item in sorted(ranked, key=lambda x: x[0])]

    # Safety net: Stage 2 must return one enriched item per Stage 1 item. A
    # mismatch means items were dropped or merged (e.g. truncated response
    # that didn't trip the finish_reason check) — raise so the pipeline retries
    # rather than silently shipping an incomplete summary.
    if len(enriched) != len(raw_items):
        raise ValueError(
            f"Reasoning model returned {len(enriched)} item(s) but {len(raw_items)} "
            f"were sent — items were likely dropped or merged"
        )

    log.info("[Reasoning] Categorized %d item(s)", len(enriched))
    return enriched


async def categorize_with_context(item_name: str, search_context: str) -> dict:
    """
    Given an item name and web search context, asks the reasoning model to both
    DECODE a full product name and categorize it. Used as a web-search fallback
    for items Stage 2 flagged as uncertain (needs_lookup).

    Returns a dict {"item": <decoded name>, "category": <one of groceries/
    household/others>}. On any failure the caller's original values should be kept.
    """
    client = _get_reasoning_client()
    prompt = f"""A Costco receipt item could not be confidently identified. Here is its cryptic, abbreviated name exactly as printed on the receipt:
"{item_name}"

Here is context from a web search for this specific Costco item (search result TITLES and descriptions):
"{search_context}"

Using the context:
1. Identify the SPECIFIC product — full brand + product name — that this receipt abbreviation refers to, drawn from the search context.
   - Prefer a complete product name that actually APPEARS in the context (the result titles are usually the exact product name).
   - The receipt abbreviation is heavily truncated; decode it literally (e.g. "FLX" = "Flax", "PNUT BUTR" = "Peanut Butter"). Do NOT default to a famous similarly-named product if the context points to a different brand — e.g. "ROLL-UPS FLX" with context about flax wraps is "Damascus Bakery Flax Roll-Ups", NOT "Fruit Roll-Ups".
   - Only if the context genuinely does not clarify the product, keep the original receipt name above.
2. Categorize it into exactly one of these categories:
   - groceries (food items, beverages, snacks, produce, dairy, meat, etc.)
   - household (household supplies, cleaning products, paper goods, personal care, etc.)
   - others (clothing, electronics, tools, sporting goods, anything else)

Return ONLY a single JSON object like this, no other text:
{{"item": "Peppertux Turkish Pistachio Cream", "category": "groceries"}}"""

    try:
        response = await client.chat.completions.create(
            model=settings.reasoning_model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=128,
            temperature=0.1,
            response_format={"type": "json_object"},
        )
    finally:
        await client.close()  # close within the loop — see categorize_items
    raw = strip_markdown_fences(response.choices[0].message.content or "")
    parsed = json.loads(raw)

    cat = _coerce_category(parsed.get("category", "others"))

    decoded = str(parsed.get("item", "")).strip() or item_name
    log.info("Categorized with context: '%s' → '%s' (%s)", item_name, decoded, cat)
    return {"item": decoded, "category": cat}
