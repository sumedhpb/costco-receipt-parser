"""Shared utility functions used across multiple modules."""

import base64
import logging
import re

log = logging.getLogger("receipt_parser")


def encode_image_to_base64(file_path: str) -> str:
    """Read an image file and return its base64-encoded string."""
    with open(file_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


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
