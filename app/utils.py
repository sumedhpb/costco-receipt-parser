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
