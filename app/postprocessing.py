"""
Post-processing logic applied after both OCR and reasoning stages.

Handles discount price enforcement, fuzzy deduplication,
and validation against receipt-printed totals.
"""

import logging
import re

from rapidfuzz import fuzz

from app.models import ReceiptItem, ReceiptTotals

log = logging.getLogger("receipt_parser")


# ── Discount Enforcement ─────────────────────────────────────────────────────

# Discount markers, matched on WORD boundaries. Substring matching is unsafe:
# bare "off" matches "coffee"/"toffee" and bare "instant" matches "instant
# coffee"/"instant oatmeal", which would wrongly flip a real grocery to a
# negative price. "instant" therefore only counts as part of "instant savings".
_DISCOUNT_PATTERN = re.compile(
    r"\b(?:discounts?|coupons?|savings?|rebates?|instant\s+savings)\b"
    r"|%\s*off|\boff\b",
    re.IGNORECASE,
)


def enforce_discount_prices(items: list[ReceiptItem]) -> list[ReceiptItem]:
    """
    Ensure items that look like discounts have negative prices.
    Some models output discount items with positive prices — this flips them.
    """
    for item in items:
        if item.price > 0 and _DISCOUNT_PATTERN.search(item.item):
            log.info(
                "Flipped positive price to negative for discount: '%s' ($%.2f → $-%.2f)",
                item.item, item.price, item.price,
            )
            item.price = -item.price
    return items


def fold_discounts_into_parents(items: list[ReceiptItem]) -> list[ReceiptItem]:
    """
    Fold negative-priced discount items into the preceding item's price.
    This guarantees that discounts are subtracted from the correct item based
    strictly on the order they appeared on the receipt, regardless of category.
    """
    folded: list[ReceiptItem] = []
    for item in items:
        if item.price < 0 and folded:
            log.info(
                "Folding discount '%s' ($%.2f) into parent item '%s'",
                item.item, item.price, folded[-1].item,
            )
            folded[-1].price += item.price
        else:
            folded.append(item)
    return folded


# ── Fuzzy Deduplication ──────────────────────────────────────────────────────

def fuzzy_deduplicate(
    items: list[ReceiptItem],
    name_threshold: int = 85,
) -> list[ReceiptItem]:
    """
    Safety-net deduplication pass. Two items are considered duplicates if:
      - Their names are ≥ name_threshold% similar (fuzzy), AND
      - Their prices are identical.
    The first occurrence is kept; subsequent duplicates are dropped.
    """
    unique: list[ReceiptItem] = []
    for item in items:
        name = item.item.strip().lower()
        is_dup = False
        for seen in unique:
            seen_name = seen.item.strip().lower()
            if item.price == seen.price and fuzz.ratio(name, seen_name) >= name_threshold:
                log.info("Dropped duplicate: '%s' @ $%.2f", item.item, item.price)
                is_dup = True
                break
        if not is_dup:
            unique.append(item)

    removed = len(items) - len(unique)
    if removed:
        log.info("Removed %d duplicate(s). %d unique item(s) remain.", removed, len(unique))
    else:
        log.info("No duplicates found.")

    return unique


# ── Receipt Totals Validation ────────────────────────────────────────────────

def validate_against_receipt_totals(
    items: list[ReceiptItem],
    totals: ReceiptTotals,
    discount_count: int = 0,
) -> list[str]:
    """
    Cross-check parsed items against the totals printed on the receipt.
    Returns a list of warning strings for any mismatches.

    `discount_count` must be measured BEFORE fold_discounts_into_parents runs —
    folding merges discount line items into their parents and removes them from
    the list, so counting negative-priced items here would always read ~0.
    """
    warnings: list[str] = []

    if totals.items_sold is not None:
        # Don't count discount lines — receipts typically exclude them from the count
        actual_count = sum(item.quantity for item in items if item.price >= 0)

        if actual_count != totals.items_sold:
            msg = (
                f"Item count mismatch: receipt says {totals.items_sold} items, "
                f"but we parsed {actual_count} (excluding {discount_count} discount(s))"
            )
            warnings.append(msg)
            log.warning("%s", msg)
        else:
            log.info(
                "Item count matches: %d (+ %d discount lines)",
                actual_count, discount_count,
            )

    if totals.subtotal is not None:
        actual_subtotal = sum(item.price * item.quantity for item in items)
        diff = abs(actual_subtotal - totals.subtotal)

        if diff > 0.02:
            msg = (
                f"Subtotal mismatch: receipt says ${totals.subtotal:.2f}, "
                f"but parsed items sum to ${actual_subtotal:.2f} (off by ${diff:.2f})"
            )
            warnings.append(msg)
            log.warning("%s", msg)
        else:
            log.info("Subtotal matches: $%.2f", actual_subtotal)

    return warnings


# ── Summary Computation ──────────────────────────────────────────────────────

def compute_summary(items: list[ReceiptItem]) -> dict[str, float]:
    """Compute per-category totals."""
    summary: dict[str, float] = {"groceries": 0.0, "household": 0.0, "others": 0.0}
    for item in items:
        cat = item.category if item.category in summary else "others"
        summary[cat] += item.price
    return summary
