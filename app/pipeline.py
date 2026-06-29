"""
Pipeline orchestrator — ties all stages together.

Flow:
  1. Stage 1: Source-aware transcription —
       • digital PDF → read its text layer directly (app.utils.pdf_to_lines, no OCR)
       • image / scanned PDF → preprocess (quality gate) then vision OCR (app.ocr)
  2. Stage 2: Deterministic parse → RawItems + totals (app.parser)
  3. Reconcile parsed prices against the printed subtotal
  4. Stage 3: Reasoning & categorization (text LLM, e.g. llama3.3)
  5. Post-processing (discounts, dedup, validation)
  6. Web search fallback for unresolved items

`run_pipeline` performs steps 1-6 and returns a PipelineResult.
`_process_receipts` runs it and then sends the result to Slack.
"""

import json
import logging
import os
import tempfile

from app.categorizer import categorize_items
from app.config import settings
from app.models import PipelineResult
from app.ocr import ocr_extract
from app.parser import parse_transcription
from app.postprocessing import (
    compute_summary,
    enforce_discount_prices,
    fold_discounts_into_parents,
    fuzzy_deduplicate,
    reconcile_prices,
    validate_against_receipt_totals,
)
from app.preprocessing import preprocess_images
from app.search import resolve_unknown_items
from app.slack import send_to_slack
from app.utils import encode_image_to_base64, pdf_to_images, pdf_to_lines

log = logging.getLogger("receipt_parser")


async def _run_with_retries(stage: str, factory, errors: list[str]):
    """
    Run an async stage with retries. Returns the stage's result, or None if every
    attempt failed — in which case a "<stage> failed after N attempts" message is
    appended to ``errors``.
    """
    for attempt in range(settings.max_retries):
        try:
            if attempt > 0:
                log.warning("[%s] Retry attempt %d/%d...", stage, attempt + 1, settings.max_retries)
            return await factory()
        except (ValueError, json.JSONDecodeError) as e:
            log.error("[%s] Parsing failed (attempt %d): %s", stage, attempt + 1, e)
            if attempt == settings.max_retries - 1:
                errors.append(f"{stage} failed after {settings.max_retries} attempts: {e}")
        except Exception as e:
            log.error("[%s] Unexpected error (attempt %d): %s", stage, attempt + 1, e)
            if attempt == settings.max_retries - 1:
                errors.append(f"{stage} failed after {settings.max_retries} attempts: {e}")
    return None


async def process_receipts(file_paths: list[str], log_path: str = None) -> None:
    """
    Wrapper around `_process_receipts` that attaches a per-run file logger.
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
    End-to-end receipt processing + Slack notification.

    Runs the full pipeline and pushes the result to Slack.
    """
    result = await run_pipeline(file_paths)
    await send_to_slack(result.summary, result.items, result.errors, result.warnings)


async def run_pipeline(file_paths: list[str]) -> PipelineResult:
    """
    End-to-end receipt processing pipeline (no notification side effects).

    Orchestrates OCR → Reasoning → Post-processing and returns a PipelineResult.
    Failure paths return a PipelineResult with a zeroed summary, empty items, and
    populated errors/warnings rather than raising.
    """
    log.info("Starting receipt processing (%d file(s))", len(file_paths))

    zero_summary = {"groceries": 0.0, "household": 0.0, "others": 0.0}

    errors: list[str] = []
    warnings: list[str] = []

    # ── Stage 1: Source-aware transcription ───────────────────────────────
    # Digital PDFs carry an exact text layer — read it directly (no OCR).
    # Images and scanned PDFs (empty text layer) go through the vision OCR model.
    text_lines: list[str] = []          # lines read directly from PDF text layers
    ocr_image_paths: list[str] = []     # images + rendered scanned-PDF pages → OCR
    rendered_paths: list[str] = []      # temp PNGs we created (clean these up)
    render_dir: str | None = None       # created lazily, only for scanned PDFs

    for path in file_paths:
        if path.lower().endswith(".pdf"):
            pdf_lines = pdf_to_lines(path)
            if pdf_lines:
                text_lines.extend(pdf_lines)
                continue
            # Scanned PDF — no text layer; render to PNG(s) for OCR.
            log.info("[PDF] '%s' has no text layer — rendering for OCR", path)
            if render_dir is None:
                render_dir = tempfile.mkdtemp(prefix="receipt_pdf_")
            pages = pdf_to_images(path, render_dir)
            rendered_paths.extend(pages)
            ocr_image_paths.extend(pages)
        else:
            ocr_image_paths.append(path)

    processed_paths: list[str] = []
    ocr_lines: list[str] = []
    if ocr_image_paths:
        # ── Stage 0: Preprocess images (normalize quality + quality gate) ──
        log.info("Preprocessing %d image(s)...", len(ocr_image_paths))
        processed_paths, prep_warnings = preprocess_images(ocr_image_paths)
        warnings.extend(prep_warnings)

        log.info("Encoding %d image(s) to base64...", len(processed_paths))
        images_b64 = [encode_image_to_base64(p) for p in processed_paths]
        log.info("Encoding complete")

        ocr = await _run_with_retries("OCR", lambda: ocr_extract(images_b64), errors)
        if ocr is not None:
            ocr_lines = ocr.lines

    # Temp files to remove on every exit: preprocessed copies + rendered PDF pages.
    temp_paths = processed_paths + rendered_paths
    combined_lines = text_lines + ocr_lines

    if not combined_lines:
        log.warning("No text transcribed from receipt.")
        if not errors:
            errors.append("Could not extract any text from the receipt.")
        _cleanup_files(file_paths, temp_paths)
        return PipelineResult(summary=zero_summary, errors=errors, warnings=warnings)

    # ── Stage 2: Deterministic parse + subtotal reconciliation ────────────
    ocr_result = parse_transcription(combined_lines)
    if not ocr_result.items:
        log.warning("Parser extracted no items from the transcription.")
        errors.append("No line items could be parsed from the receipt transcription.")
        _cleanup_files(file_paths, temp_paths)
        return PipelineResult(
            receipt_totals=ocr_result.receipt_totals,
            summary=zero_summary,
            errors=errors,
            warnings=warnings,
        )

    ocr_result.items, recon_warnings = reconcile_prices(
        ocr_result.items, ocr_result.receipt_totals,
    )
    warnings.extend(recon_warnings)

    # ── Stage 3: Reasoning & Categorization ───────────────────────────────
    enriched_items = await _run_with_retries(
        "Reasoning", lambda: categorize_items(ocr_result.items), errors,
    )

    if not enriched_items:
        log.warning("Reasoning stage failed.")
        if not errors:
            errors.append("Reasoning model failed to categorize items after multiple attempts.")
        _cleanup_files(file_paths, temp_paths)
        return PipelineResult(
            receipt_totals=ocr_result.receipt_totals,
            summary=zero_summary,
            errors=errors,
            warnings=warnings,
        )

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

    # Validate against receipt-printed totals (append — preserve Stage 0/2 warnings)
    if ocr_result.receipt_totals:
        log.info("Validating against receipt totals...")
        warnings.extend(validate_against_receipt_totals(
            enriched_items, ocr_result.receipt_totals, discount_count=discount_count,
        ))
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

    # ── Cleanup ───────────────────────────────────────────────────────────
    _cleanup_files(file_paths, temp_paths)
    log.info("Done")

    return PipelineResult(
        items=enriched_items,
        receipt_totals=ocr_result.receipt_totals,
        summary=summary,
        errors=errors,
        warnings=warnings,
    )


def _cleanup_files(file_paths: list[str], processed_paths: list[str] | None = None) -> None:
    """
    Remove temporary files.

    Preprocessed images and PDF page renders live in the system temp dir and are
    always disposable. The original uploads are only removed when STORE_IMAGES is
    false.
    """
    temp_dirs: set[str] = set()
    for path in processed_paths or []:
        if path not in file_paths:  # a real temp copy, not a passthrough original
            temp_dirs.add(os.path.dirname(path))
            try:
                os.remove(path)
            except OSError:
                pass

    # Remove any now-empty temp dirs we created for PDF page renders. Removing a
    # shared dir like the system temp root fails harmlessly (not empty).
    for d in temp_dirs:
        try:
            os.rmdir(d)
        except OSError:
            pass

    if not settings.store_images:
        for file_path in file_paths:
            try:
                os.remove(file_path)
            except OSError:
                pass
