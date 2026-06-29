"""Shared test fixtures and helpers for the end-to-end subtotal tests."""

import json
import sys
from pathlib import Path

# Ensure the repo root is importable (so `import app...` works regardless of the
# directory pytest is invoked from).
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TESTS_DIR = Path(__file__).resolve().parent
PDFS_DIR = TESTS_DIR / "pdfs"
IMAGES_DIR = TESTS_DIR / "images"
TEST_JSON = TESTS_DIR / "test.json"


def load_expected() -> dict[str, float]:
    """Load the {filename: expected_subtotal} mapping from tests/test.json."""
    if not TEST_JSON.exists():
        return {}
    with open(TEST_JSON) as f:
        data = json.load(f)
    return {str(k): float(v) for k, v in data.items()}


def resolve_receipt(filename: str) -> Path:
    """
    Resolve a filename from test.json to its path, checking tests/pdfs then
    tests/images. Raises FileNotFoundError if it lives in neither.
    """
    for folder in (PDFS_DIR, IMAGES_DIR):
        candidate = folder / filename
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"'{filename}' not found in {PDFS_DIR} or {IMAGES_DIR}"
    )
