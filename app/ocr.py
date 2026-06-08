"""
Stage 1: OCR Extraction using a Vision-Language Model.

Uses Qwen2.5-VL (or similar) via Ollama's native /api/chat endpoint
to extract raw line items and prices from receipt images.

This stage does NO interpretation — it reads the receipt exactly as printed.
"""

import json
import logging
import time

import httpx

from app.config import settings
from app.models import OCRResult, RawItem, ReceiptTotals
from app.utils import derive_ollama_host, strip_markdown_fences

log = logging.getLogger("receipt_parser")

OCR_PROMPT = """You are an OCR assistant. Extract every line item from this receipt photo.

IMPORTANT: The photos were taken sequentially from top to bottom of the same receipt.
Consecutive photos may OVERLAP — the bottom of one photo may show the same items as the top of the next.
You MUST output each line item EXACTLY ONCE. If you see the same item in multiple photos, include it only once.

CRITICAL — ORDER: Output items in the EXACT ORDER they appear on the receipt, reading top to bottom.
Do NOT reorder, sort, or group items in any way. Discount lines (e.g. "/2727590") must appear
in the position they physically appear on the receipt — they are often printed immediately after
the item they discount, so they must stay in that position in your output.

CRITICAL — DO NOT MISS DISCOUNT LINES: Receipts frequently print an "Instant Savings" or
item-specific discount as its own SEPARATE line directly below or after the item it applies to.
These lines are easy to overlook because they often use smaller print, a bare item/promo number that start with a
slash(e.g. "/2727590"), or text like "INSTANT SAVINGS", "TPD", or "TPD/xxxxxx". Scan EVERY line on the
receipt — including ones that look like secondary text or codes — and include EACH ONE as its own
item with a NEGATIVE price. If you skip a discount line, the receipt total will not match, so
double-check the area immediately below every item for a smaller discount line before moving on.

DEFAULT TO POSITIVE — be conservative about negatives: A price is NEGATIVE only when you can
see an actual minus sign or trailing dash printed immediately next to THAT SPECIFIC price
(e.g. "5.00-", "-5.00"), or the line is unmistakably a discount/coupon/instant-savings line per
the rules above. Every normal purchase — produce, meat, dairy, packaged goods, clothing,
electronics, etc. — has a POSITIVE price. Do NOT mark a price negative just because an item's
name sounds unusual or you're primed to look for discounts — only do it when you can actually
see the minus sign.

SOME RECEIPTS PRINT EACH ITEM AS A REPEATING GROUP OF SEPARATE LINES rather than one line per
item, e.g.:
  E              <- department/category code: a SINGLE letter, IGNORE — never use as "item"
  1594072        <- item number: a bare digit string, IGNORE — never use as "item" or "price"
  A2YOGURT       <- ★ THE PRODUCT NAME — this is what "item" must be set to ★
  19.18 N        <- ★ THE PRICE (+ trailing tax code) — this is what "price" comes from ★
When you see this 4-line repeating pattern, treat each group as ONE item. The "item" field
MUST be the line that spells out an actual product name — typically several letters/digits
forming a recognizable product string (e.g. "A2YOGURT", "VINE TOMATO", "HEAVY WHIP"). It must
NEVER be the lone single-letter department code (e.g. "E") and NEVER the standalone item-number
digit string (e.g. "1594072") — completely skip those two lines; they are not the item's name
and must not appear in your "item" output. Likewise "price" comes only from the price line, not
from the item-number line.

For each item, output:
- "item": the EXACT text as printed on the receipt. Do NOT interpret, decode, or expand abbreviations. Copy verbatim.
- "quantity": number of items purchased (default to 1 if not explicitly shown)
- "price": the numeric price (no currency symbol). Prices are frequently followed by a single
  uppercase letter printed right after the number with a space (e.g. "19.18 N", "6.39 N") — this
  is a TAX-STATUS CODE (whether the item is taxable), NOT part of the number and NOT a sign
  indicator; extract only the numeric portion and ignore the trailing letter entirely. Use a
  NEGATIVE number for discounts or coupons (see DEFAULT TO POSITIVE rule above for when that
  applies). WARNING: Costco receipts often denote discounts with a trailing minus sign (e.g., "5.00-") or list them just as an item number under the main item. You MUST output these as negative numbers (e.g. -5.00).

Also extract the receipt-level totals printed on the receipt (usually near the bottom):
- "items_sold": the total number of items shown on the receipt (e.g. "ITEMS SOLD: 15")
- "subtotal": the subtotal amount before tax
If these are not visible in any photo, use null.

EXCLUDE completely — do NOT add these to the items list under any circumstances:
- Membership, loyalty, or account numbers (e.g. "Member# 123456789")
- Transaction IDs, order numbers, or confirmation codes
- Store numbers, terminal IDs, or cashier names/IDs
- Dates and times
- Tax lines, totals, payment method lines, or change-due lines
- Addresses, phone numbers, or any store contact information
- Barcodes, QR code text, or any string that is purely a numeric ID with no price

Return ONLY a raw JSON object. No markdown, no explanation.
Example:
{
  "items": [
    {"item": "KS BATH TIS", "quantity": 1, "price": 24.99},
    {"item": "ORG BANANA", "quantity": 1, "price": 1.49},
    {"item": "INST SAVINGS", "quantity": 1, "price": -3.00}
  ],
  "receipt_totals": {
    "items_sold": 15,
    "subtotal": 167.47
  }
}"""


async def ocr_extract(images_base64: list[str]) -> OCRResult:
    """
    Send receipt image(s) to the OCR model and extract raw line items.

    Uses Ollama's native /api/chat endpoint (not OpenAI-compat) to support
    model-specific parameters like `think: false` for Qwen3 models.
    """
    ollama_host = derive_ollama_host(settings.ocr_base_url)

    log.info(
        "[OCR] Sending %d image(s) to %s @ %s",
        len(images_base64), settings.ocr_model_name, ollama_host,
    )

    payload = {
        "model": settings.ocr_model_name,
        "messages": [
            {
                "role": "user",
                "content": OCR_PROMPT,
                "images": images_base64,
            }
        ],
        "stream": False,
        "think": False,
        "format": "json",
        "options": {
            "num_ctx": 32768,
            "num_predict": 8192,
            "temperature": 0.1,
        },
    }

    start = time.time()
    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0)) as client:
        resp = await client.post(f"{ollama_host}/api/chat", json=payload)
        resp.raise_for_status()

    elapsed = time.time() - start
    result = resp.json()

    # Extract content from the Ollama native response
    msg = result.get("message", {})
    raw_content = msg.get("content", "")
    thinking = msg.get("thinking")

    log.info("[OCR] Responded in %.1fs", elapsed)
    if thinking:
        log.info("[OCR] Thinking content: %d chars (stripped)", len(str(thinking)))
    log.info("[OCR] Raw response:\n%s", raw_content)

    if not raw_content.strip():
        raise ValueError("OCR model returned an empty response")

    raw = strip_markdown_fences(raw_content)
    parsed = json.loads(raw)

    if not isinstance(parsed, dict):
        raise ValueError(f"Expected a JSON object from OCR, got: {type(parsed)}")

    # Extract items — handle models that might use a different key name
    raw_items_data = parsed.get("items")
    if raw_items_data is None:
        for key, val in parsed.items():
            if isinstance(val, list):
                log.warning("[OCR] No 'items' key, using list from '%s'", key)
                raw_items_data = val
                break
    if raw_items_data is None:
        raise ValueError(f"No items found in OCR response. Keys: {list(parsed.keys())}")

    # Parse into typed models
    items = [RawItem(**item) for item in raw_items_data]

    # Parse receipt totals
    totals_data = parsed.get("receipt_totals", {})
    totals = ReceiptTotals(**totals_data) if totals_data else ReceiptTotals()

    # Sanity check: if ALL prices are 0, the OCR clearly failed
    if items and all(item.price == 0 for item in items):
        raise ValueError(
            f"All {len(items)} item(s) have $0.00 price — OCR failed to read the receipt"
        )

    log.info("[OCR] Extracted %d raw item(s)", len(items))
    return OCRResult(items=items, receipt_totals=totals)
