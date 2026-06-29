"""
Stage 1: Faithful transcription using a Vision-Language Model.

Uses Qwen2.5-VL (or similar) via Ollama's native /api/chat endpoint to
transcribe the receipt VERBATIM — line by line, exactly as printed.

This stage does NO interpretation: no abbreviation expansion, no categorization,
no price/sign reasoning, no discount detection. Its single job is character
fidelity. All meaning is derived afterwards by the deterministic parser
(app/parser.py). Loading the small vision model with reasoning instructions is
what caused it to hallucinate discounts and invent negative signs.
"""

import json
import logging
import time

import httpx

from app.config import settings
from app.models import TranscriptionResult
from app.utils import derive_ollama_host, strip_markdown_fences

log = logging.getLogger("receipt_parser")

OCR_PROMPT = """You are a transcription tool. Transcribe this receipt photo into text, line by line, exactly as printed.

RULES:
- Read top to bottom. Output every line in the order it appears on the receipt.
- Copy each line VERBATIM, character for character — keep all digits, letters, spaces, punctuation, slashes ("/"), and any trailing minus sign ("-") or trailing letter exactly as shown. If a price is printed as "5.00-", copy it as "5.00-"; if it is "19.18 N", copy it as "19.18 N".
- Do NOT interpret, expand abbreviations, translate, categorize, add up, calculate, merge, split, reorder, drop, or invent anything. You are only copying the characters you see.
- Do NOT decide whether something is a discount or whether a price is negative — just copy exactly what is printed, including or omitting a minus sign exactly as it appears.
- The photos may have been taken sequentially and may OVERLAP. Transcribe each photo fully and faithfully; duplicate lines are handled later.

Return ONLY a raw JSON object mapping to a "lines" array of strings. No markdown, no explanation.
Example:
{
  "lines": [
    "E",
    "1594072",
    "KS BATH TIS",
    "24.99 N",
    "ORG BANANA 1.49",
    "/2727590 3.00-",
    "SUBTOTAL 167.47",
    "ITEMS SOLD: 15"
  ]
}"""

async def ocr_extract(images_base64: list[str]) -> TranscriptionResult:
    """
    Send receipt image(s) to the vision model and get back a verbatim,
    line-by-line transcription. No interpretation happens here — see
    app/parser.py for the structured parse.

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
            "temperature": 0.0,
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

    # Extract the transcription lines — tolerate a differently-named key.
    lines_data = parsed.get("lines")
    if lines_data is None:
        for key, val in parsed.items():
            if isinstance(val, list):
                log.warning("[OCR] No 'lines' key, using list from '%s'", key)
                lines_data = val
                break
    if lines_data is None:
        raise ValueError(f"No transcription lines in OCR response. Keys: {list(parsed.keys())}")

    # Coerce every entry to a stripped string; drop blanks.
    lines = [str(line).strip() for line in lines_data if str(line).strip()]

    if not lines:
        raise ValueError("OCR produced no usable transcription lines")

    log.info("[OCR] Transcribed %d line(s)", len(lines))
    return TranscriptionResult(lines=lines)
