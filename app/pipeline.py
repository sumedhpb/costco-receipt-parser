"""
Pipeline orchestrator — ties all stages together.

Flow:
  1. Encode images to base64
  2. Stage 1: OCR extraction (Qwen2.5-VL)
  3. Stage 2: Reasoning & categorization (Gemma4)
  4. Post-processing (discounts, dedup, validation)
  5. Web search fallback for unresolved items
  6. Slack notification
"""

import json
import logging
import os

from app.categorizer import categorize_items
from app.config import settings
from app.models import ReceiptItem
from app.ocr import ocr_extract
from app.postprocessing import (
    compute_summary,
    enforce_discount_prices,
    fold_discounts_into_parents,
    fuzzy_deduplicate,
    validate_against_receipt_totals,
)
from app.search import resolve_unknown_items
from app.slack import send_to_slack
from app.utils import encode_image_to_base64

log = logging.getLogger("receipt_parser")


async def process_receipts(file_paths: list[str], log_path: str = None) -> None:
    """
    Wrapper for process_receipts to manage the file logger.
    """
    file_handler = None
    if log_path:
        file_handler = logging.FileHandler(log_path)
        file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        log.addHandler(file_handler)

    try:
        await _process_receipts(file_paths)
    finally:
        if file_handler:
            log.removeHandler(file_handler)
            file_handler.close()

async def _process_receipts(file_paths: list[str]) -> None:
    """
    End-to-end receipt processing pipeline.

    Orchestrates OCR → Reasoning → Post-processing → Slack notification.
    """
    log.info("Starting receipt processing (%d image(s))", len(file_paths))

    errors: list[str] = []
    warnings: list[str] = []
    enriched_items: list[ReceiptItem] = []

    # ── Encode images ─────────────────────────────────────────────────────
    log.info("Encoding %d image(s) to base64...", len(file_paths))
    images_b64 = [encode_image_to_base64(p) for p in file_paths]
    log.info("Encoding complete")

    # ── Stage 1: OCR Extraction ───────────────────────────────────────────
    ocr_result = None
    for attempt in range(settings.max_retries):
        try:
            if attempt > 0:
                log.warning("[OCR] Retry attempt %d/%d...", attempt + 1, settings.max_retries)
            ocr_result = await ocr_extract(images_b64)
            break
        except (ValueError, json.JSONDecodeError) as ve:
            log.error("[OCR] Parsing failed (attempt %d): %s", attempt + 1, ve)
            if attempt == settings.max_retries - 1:
                errors.append(f"OCR failed after {settings.max_retries} attempts: {ve}")
        except Exception as e:
            log.error("[OCR] Unexpected error (attempt %d): %s", attempt + 1, e)
            if attempt == settings.max_retries - 1:
                errors.append(f"OCR failed after {settings.max_retries} attempts: {e}")

    if not ocr_result or not ocr_result.items:
        log.warning("No items extracted from receipt. Sending failure notification.")
        if not errors:
            errors.append("OCR model failed to extract any items after multiple attempts.")
        await send_to_slack(
            {"groceries": 0.0, "household": 0.0, "others": 0.0}, [], errors, warnings,
        )
        _cleanup_files(file_paths)
        return

    # ── Stage 2: Reasoning & Categorization ───────────────────────────────
    for attempt in range(settings.max_retries):
        try:
            if attempt > 0:
                log.warning(
                    "[Reasoning] Retry attempt %d/%d...",
                    attempt + 1, settings.max_retries,
                )
            enriched_items = await categorize_items(ocr_result.items)
            break
        except (ValueError, json.JSONDecodeError) as ve:
            log.error("[Reasoning] Parsing failed (attempt %d): %s", attempt + 1, ve)
            if attempt == settings.max_retries - 1:
                errors.append(f"Reasoning failed after {settings.max_retries} attempts: {ve}")
        except Exception as e:
            log.error("[Reasoning] Unexpected error (attempt %d): %s", attempt + 1, e)
            if attempt == settings.max_retries - 1:
                errors.append(f"Reasoning failed after {settings.max_retries} attempts: {e}")

    if not enriched_items:
        log.warning("Reasoning stage failed. Sending failure notification.")
        if not errors:
            errors.append("Reasoning model failed to categorize items after multiple attempts.")
        await send_to_slack(
            {"groceries": 0.0, "household": 0.0, "others": 0.0}, [], errors, warnings,
        )
        _cleanup_files(file_paths)
        return

    # ── Post-Processing ───────────────────────────────────────────────────
    log.info("Running post-processing...")

    # Enforce negative prices for discount items
    enriched_items = enforce_discount_prices(enriched_items)

    # Count discount lines before folding consumes them — fold_discounts_into_parents
    # merges them into their parent items and removes them from the list, so counting
    # negative-priced items after folding would always read ~0.
    discount_count = sum(1 for item in enriched_items if item.price < 0)

    # Fold discounts directly into their preceding parent items
    enriched_items = fold_discounts_into_parents(enriched_items)

    # Fuzzy deduplication
    log.info("Running fuzzy deduplication...")
    enriched_items = fuzzy_deduplicate(enriched_items)

    # Validate against receipt-printed totals
    if ocr_result.receipt_totals:
        log.info("Validating against receipt totals...")
        warnings = validate_against_receipt_totals(
            enriched_items, ocr_result.receipt_totals, discount_count=discount_count,
        )
    else:
        log.info("No receipt totals found, skipping validation.")

    # Web search fallback for items Stage 2 flagged as uncertain
    unknown_count = sum(1 for i in enriched_items if i.needs_lookup)
    if unknown_count:
        log.info("%d flagged item(s) — resolving via web search...", unknown_count)
        enriched_items = await resolve_unknown_items(enriched_items)

    # ── Compute Summary & Notify ──────────────────────────────────────────
    summary = compute_summary(enriched_items)
    log.info(
        "Summary: Groceries=$%.2f | Household=$%.2f | Others=$%.2f | Total=$%.2f",
        summary["groceries"], summary["household"], summary["others"],
        sum(summary.values()),
    )

    log.info("Sending results to Slack...")
    await send_to_slack(summary, enriched_items, errors, warnings)

    # ── Cleanup ───────────────────────────────────────────────────────────
    _cleanup_files(file_paths)
    log.info("Done")


def _cleanup_files(file_paths: list[str]) -> None:
    """Remove temporary image files if not configured to store them."""
    if not settings.store_images:
        for file_path in file_paths:
            try:
                os.remove(file_path)
            except OSError:
                pass
