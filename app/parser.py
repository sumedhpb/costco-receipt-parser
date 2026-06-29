"""
Stage 2: Deterministic structured parsing of the verbatim transcription.

The vision model (Stage 1) only transcribes characters. ALL interpretation —
price extraction, sign determination, tax-code stripping, line classification,
discount detection, totals extraction — happens HERE, in plain deterministic
code, because the Costco receipt format is regular enough that rules are far
more reliable than a small model's judgment.

Critically: a price is negative ONLY when a literal minus sign is printed next
to it, or the line is unmistakably a discount line (slash-number / TPD /
"instant savings"). The model is never asked to "decide" a sign — which is what
caused the negative-price hallucinations on normal items.
"""

import logging
import re

from app.models import OCRResult, RawItem, ReceiptTotals
from app.postprocessing import fuzzy_deduplicate

log = logging.getLogger("receipt_parser")


# ── Line-level regexes ───────────────────────────────────────────────────────

# A price token at the END of a line: optional leading minus, the number, an
# optional trailing minus (Costco prints discounts as "5.00-"), and an optional
# single-letter tax-status code ("19.18 N"). The tax letter is NOT a sign.
_PRICE_RE = re.compile(
    r"(?P<lead>-)?\s*\$?(?P<num>\d{1,5}(?:\.\d{2}))\s*(?P<trail>-)?\s*(?P<tax>[A-Z])?\s*$"
)

# A line that is ONLY a price (the price line of a 4-line item group).
_PRICE_ONLY_RE = re.compile(r"^\s*-?\$?\d{1,5}\.\d{2}\s*-?\s*[A-Z]?\s*$")

# Single department-code letter, e.g. "E" — never an item.
_DEPT_CODE_RE = re.compile(r"^\s*[A-Z]\s*$")

# A bare item-number digit string (no decimal, no slash) — never an item/price.
_ITEM_NUMBER_RE = re.compile(r"^\s*\d{3,}\s*$")

# Discount markers. A line is a discount if it starts with a slash-number, is a
# TPD line, or carries explicit discount wording. Word boundaries avoid matching
# "coffee" (off) or "instant oatmeal" (instant). Kept in sync with
# postprocessing._DISCOUNT_PATTERN.
_DISCOUNT_RE = re.compile(
    r"(?:^|\s)/\d{3,}"                              # slash-number, e.g. "/2727590"
    r"|\bTPD\b"                                     # Costco "TPD" / "TPD/xxxxxx"
    r"|\b(?:discounts?|coupons?|rebates?|instant\s+savings|savings)\b"
    r"|%\s*off|\boff\b",
    re.IGNORECASE,
)

# Receipt-level totals. items_sold may be written "ITEMS SOLD: 10",
# "ITEMS SOLD 10", or "TOTAL NUMBER OF ITEMS SOLD = 10".
_ITEMS_SOLD_RE = re.compile(r"items?\s*sold\s*[:=]?\s*(\d+)", re.IGNORECASE)
_SUBTOTAL_RE = re.compile(r"\bsub[\s-]*total\b", re.IGNORECASE)

# Leading receipt noise on single-line items: a department-code letter and/or a
# bare item-number, e.g. "E 96716 ORG SPINACH" → "ORG SPINACH",
# "1644223 NB MAG GLYC" → "NB MAG GLYC", "0000381895 /1644223" → "/1644223".
_LEADING_NOISE_RE = re.compile(r"^(?:[A-Z]\s+)?(?:\d{3,}\s+)+")

# The Costco item number embedded in that leading noise. The FIRST 3+ digit run
# (after an optional dept-code letter) is the product number — a precise,
# unique web-search key. e.g. "E 96716 ORG SPINACH" → "96716".
_LEADING_CODE_RE = re.compile(r"^(?:[A-Z]\s+)?(\d{3,})\s+")

# Metadata lines to exclude entirely (never items). Totals are handled
# separately above before this filter runs.
_EXCLUDE_RE = re.compile(
    r"\bmember(ship)?\b|\bmember\s*#|"
    r"\btax\b|\btotal\b|\bamount\b|\bchange\b|\bbalance\b|\btender\b|\bcash\b|"
    r"\bcredit\b|\bdebit\b|\bvisa\b|\bmastercard\b|\bamex\b|\bauth\b|\bapprov|"
    r"\bterminal\b|\bcashier\b|\bregister\b|\btran(saction)?\b|\border\b|"
    r"\bphone\b|\bwhse\b|\bwarehouse\b|\bstore\b|\bxxx+\b|"
    r"\d{1,2}/\d{1,2}/\d{2,4}|\d{1,2}:\d{2}",   # dates / times
    re.IGNORECASE,
)


def _clean_name(name: str) -> str:
    """Strip a leading dept-code letter and/or item-number from a line name."""
    cleaned = _LEADING_NOISE_RE.sub("", name).strip()
    return cleaned or name


def _split_code_and_name(name: str) -> tuple[str | None, str]:
    """Pull the Costco item number off a single-line name, return (code, name)."""
    m = _LEADING_CODE_RE.match(name)
    code = m.group(1) if m else None
    return code, _clean_name(name)


def _extract_price(text: str) -> tuple[float | None, str]:
    """
    Try to pull a trailing price off a line.

    Returns (signed_price, name_without_price). The sign is negative ONLY when a
    literal leading or trailing minus is present — never inferred.
    """
    m = _PRICE_RE.search(text)
    if not m:
        return None, text.strip()
    value = float(m.group("num"))
    if m.group("lead") == "-" or m.group("trail") == "-":
        value = -value
    name = text[: m.start()].strip()
    return value, name


def _is_discount(name: str, raw_line: str) -> bool:
    """A line is a discount if its name/line carries a discount marker."""
    return bool(_DISCOUNT_RE.search(name) or _DISCOUNT_RE.search(raw_line))


def parse_transcription(lines: list[str]) -> OCRResult:
    """
    Convert verbatim transcription lines into structured RawItems + totals.

    Handles both Costco layouts:
      • single line:  "KS BATH TIS 24.99 N"
      • 4-line group: dept-code / item-number / NAME / PRICE
    and discount lines ("/2727590 3.00-", "INSTANT SAVINGS 5.00-").
    """
    totals = ReceiptTotals()
    items: list[RawItem] = []
    pending_name: str | None = None  # a NAME line awaiting its PRICE line
    pending_code: str | None = None  # item-number seen earlier in a 4-line group
    pending_is_discount = False      # the pending item is a discount awaiting its amount
    in_tail = False  # True once SUBTOTAL is seen — everything after is totals/payment
    awaiting_subtotal = False  # SUBTOTAL label seen; its amount is on the next line

    def reset_pending() -> None:
        nonlocal pending_name, pending_code, pending_is_discount
        pending_name = pending_code = None
        pending_is_discount = False

    for raw in lines:
        line = raw.strip()
        if not line:
            continue

        # ── items_sold can appear anywhere, including the tail ───────────────
        sold = _ITEMS_SOLD_RE.search(line)
        if sold:
            totals.items_sold = int(sold.group(1))
            reset_pending()
            continue

        # ── SUBTOTAL marks the boundary: no line items follow it ─────────────
        if _SUBTOTAL_RE.search(line):
            price, _ = _extract_price(line)
            if price is not None:
                totals.subtotal = abs(price)
            else:
                # Receipt printed the label and amount on separate lines
                # ("SUBTOTAL" / "147.26") — grab the amount from the next line.
                awaiting_subtotal = True
            reset_pending()
            in_tail = True
            continue

        # Past the subtotal everything is tax / total / payment / savings
        # summaries — never a line item. Ignore it all (besides items_sold above).
        if in_tail:
            if awaiting_subtotal:
                price, _ = _extract_price(line)
                if price is not None:
                    totals.subtotal = abs(price)
                awaiting_subtotal = False  # only the immediately-following line
            continue

        # ── Discount line (always negative) ──────────────────────────────────
        if _is_discount(line, line):
            price, name = _extract_price(line)
            cleaned = _clean_name(name) or line
            if price is not None:
                items.append(RawItem(item=cleaned, price=-abs(price)))
                reset_pending()
            else:
                # Amount is on the following line ("/2727590" / "5.00-").
                pending_name = cleaned
                pending_code = None
                pending_is_discount = True
            continue

        # ── Excluded metadata ────────────────────────────────────────────────
        if _EXCLUDE_RE.search(line):
            reset_pending()
            continue

        # ── Price-only line (closes a pending item or discount) ──────────────
        if _PRICE_ONLY_RE.match(line):
            price, _ = _extract_price(line)
            if price is not None and pending_name:
                if pending_is_discount:
                    items.append(RawItem(item=pending_name, price=-abs(price)))
                else:
                    items.append(RawItem(item=pending_name, price=price, item_code=pending_code))
            reset_pending()
            continue

        # ── Dept code (skip) ─────────────────────────────────────────────────
        if _DEPT_CODE_RE.match(line):
            continue

        # ── Item-number line of a 4-line group — remember it for the price ───
        if _ITEM_NUMBER_RE.match(line):
            pending_code = line.strip()
            continue

        # ── Name + price on one line ─────────────────────────────────────────
        price, name = _extract_price(line)
        if price is not None and name:
            code, clean = _split_code_and_name(name)
            items.append(RawItem(item=clean, price=price, item_code=code))
            reset_pending()
            continue

        # ── Name-only line — start of a 4-line group, or a wrapped name ──────
        if name:
            # The name may embed its own item number ("2727590 CASCADE PLUS").
            # If so capture it; otherwise keep the code from a preceding
            # item-number line. Never clobber a real code with None.
            code, clean = _split_code_and_name(name)
            if pending_name and not pending_is_discount:
                # A second name line with no price in between means the item name
                # wrapped across lines ("2727590 CASCADE" / "PLUS") — append it
                # rather than discarding the first part (which would leave a lone
                # "PLUS" that downstream reasoning mistakes for a discount).
                pending_name = f"{pending_name} {clean}".strip()
            else:
                pending_name = clean
                pending_is_discount = False
            if code:
                pending_code = code

    log.info("[Parse] Extracted %d raw item(s) from %d line(s)", len(items), len(lines))

    # Stitch overlapping photos: drop items duplicated across sequential shots.
    items = fuzzy_deduplicate(items)

    return OCRResult(items=items, receipt_totals=totals)
