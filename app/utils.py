"""Shared utility functions used across multiple modules."""

import base64
import logging
import os
import re
import uuid

import fitz  # pymupdf

log = logging.getLogger("receipt_parser")


def encode_image_to_base64(file_path: str) -> str:
    """Read an image file and return its base64-encoded string."""
    with open(file_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def pdf_to_images(pdf_path: str, output_dir: str, dpi: int = 300) -> list[str]:
    """
    Render each page of a PDF as a PNG and return the list of saved paths.

    Receipts pack small print (e.g. per-item discount lines) far denser than
    typical documents — 150 DPI was blurring that text past the OCR model's
    ability to read it (it could read the same text fine from a higher-res
    screenshot). 300 DPI roughly doubles linear resolution (~2480×3508px for
    an A4 page) so that small print stays legible.
    """
    doc = fitz.open(pdf_path)
    mat = fitz.Matrix(dpi / 72, dpi / 72)  # 72 dpi is PDF's internal unit
    base_name = uuid.uuid4()
    image_paths: list[str] = []

    for page_num, page in enumerate(doc):
        pix = page.get_pixmap(matrix=mat)
        out_path = os.path.join(output_dir, f"{base_name}_page{page_num}.png")
        pix.save(out_path)
        image_paths.append(out_path)
        log.info("[PDF] Rendered page %d → %s", page_num + 1, out_path)

    doc.close()
    log.info("[PDF] Converted %d page(s) from %s", len(image_paths), pdf_path)
    return image_paths


def pdf_to_lines(pdf_path: str) -> list[str]:
    """
    Extract a digital PDF's embedded text layer as verbatim lines, in
    column-aware reading order.

    A digital PDF already contains exact, positioned text, so reading it
    directly beats rendering to an image and OCR-ing it back. Costco receipts
    use a two-column layout (item list on the left, totals on the right); naive
    extraction reads across columns and merges e.g. an item row with the
    SUBTOTAL row onto one line. To avoid that we emit the entire left column
    top-to-bottom before the right column.

    Returns the lines, or an empty list when the PDF has no usable text layer
    (i.e. a scanned PDF) so the caller can fall back to OCR. Output shape matches
    app.ocr.ocr_extract so it flows straight into app.parser.parse_transcription.
    """
    doc = fitz.open(pdf_path)
    lines: list[str] = []

    for page in doc:
        # blocks: (x0, y0, x1, y1, text, block_no, block_type); block_type 0 = text.
        blocks = [b for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]
        if not blocks:
            continue

        # Detect a two-column split via the largest horizontal gap between
        # consecutive block left-edges (x0), on the right side of the page.
        page_width = page.rect.width
        split_x = _detect_column_split(blocks, page_width)

        if split_x is not None:
            left = [b for b in blocks if b[0] < split_x]
            right = [b for b in blocks if b[0] >= split_x]
            ordered = sorted(left, key=lambda b: b[1]) + sorted(right, key=lambda b: b[1])
        else:
            ordered = sorted(blocks, key=lambda b: b[1])

        for block in ordered:
            for line in block[4].splitlines():
                stripped = line.strip()
                if stripped:
                    lines.append(stripped)

    doc.close()

    if not lines:
        log.info("[PDF] No text layer in %s — caller should fall back to OCR", pdf_path)
        return []

    log.info("[PDF] Extracted %d text-layer line(s) from %s", len(lines), pdf_path)
    return lines


def _detect_column_split(blocks: list, page_width: float) -> float | None:
    """
    Return an x coordinate separating a left/right two-column layout, or None
    for a single-column page.

    Costco's totals column sits on the right half of the page. We look for a
    clear vertical band with no block left-edges in it, on the right side of the
    page, and split there.
    """
    x0s = sorted(b[0] for b in blocks)
    if len(x0s) < 2:
        return None

    # Find the largest gap between consecutive block left-edges.
    best_gap = 0.0
    best_mid = None
    for prev, cur in zip(x0s, x0s[1:]):
        gap = cur - prev
        if gap > best_gap:
            best_gap = gap
            best_mid = (prev + cur) / 2

    # Require a meaningful gap (>15% of page width) that lands on the right half
    # of the page — otherwise treat the page as a single column.
    if best_mid is not None and best_gap > 0.15 * page_width and best_mid > 0.45 * page_width:
        return best_mid
    return None


def strip_markdown_fences(text: str) -> str:
    """
    Remove markdown code fences, Qwen3 <think> blocks,
    and other wrapper noise from LLM responses.
    """
    text = text.strip()
    # Strip Qwen3 thinking blocks: <think>...</think>
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    return text.strip()


def derive_ollama_host(base_url: str) -> str:
    """
    Convert an OpenAI-compat base URL to the Ollama native API host.
    e.g. "http://192.168.1.100:11434/v1" → "http://192.168.1.100:11434"
    """
    host = base_url.rstrip("/")
    if host.endswith("/v1"):
        host = host[:-3]
    return host
