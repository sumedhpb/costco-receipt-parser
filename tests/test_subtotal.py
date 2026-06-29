"""
End-to-end subtotal validation.

For each receipt listed in tests/test.json, run the full pipeline (real OCR +
reasoning model calls) and assert that the subtotal computed from the parsed line
items matches the expected value within $0.02.

Run inside the Docker container on a host with access to the LLM servers:

    docker compose run --rm app pytest        # or: pytest tests/ -v

Set TEST_SLACK_NOTIFY=true to also fire the real Slack notification per receipt
(full production path); requires SLACK_WEBHOOK_URL. Off by default.
"""

import asyncio
import logging
import os

import pytest

from app.models import PipelineResult
from app.pipeline import run_pipeline
from app.slack import send_to_slack
from tests.conftest import load_expected, resolve_receipt

log = logging.getLogger("receipt_tests")

# Tolerance matches the pipeline's reconciliation/validation tolerance.
TOLERANCE = 0.02

# Opt-in: also send the real Slack notification (full end-to-end run).
_NOTIFY = os.getenv("TEST_SLACK_NOTIFY", "").lower() in ("1", "true", "yes")

_EXPECTED = load_expected()


async def _run(path: str) -> PipelineResult:
    """Run the pipeline and, when opted in, also send the Slack notification —
    both on the same event loop so the Slack HTTP client closes cleanly."""
    result = await run_pipeline([path])
    if _NOTIFY:
        # Mirror production: notify regardless of pass/fail so the message shows
        # even a mismatching receipt.
        await send_to_slack(result.summary, result.items, result.errors, result.warnings)
    return result


@pytest.mark.skipif(not _EXPECTED, reason="tests/test.json is empty or missing")
@pytest.mark.parametrize(
    "filename,expected",
    list(_EXPECTED.items()),
    ids=list(_EXPECTED.keys()),
)
def test_subtotal(filename: str, expected: float) -> None:
    path = resolve_receipt(filename)

    # The pipeline handles PDFs and images itself: a digital PDF is read from its
    # text layer, an image (or scanned PDF) goes through the vision OCR model.
    result = asyncio.run(_run(str(path)))

    actual = sum(item.price for item in result.items)
    diff = abs(actual - expected)
    passed = diff <= TOLERANCE
    status = "PASS" if passed else "FAIL"

    log.info(
        "[%s] %s — expected=$%.2f actual=$%.2f diff=$%.2f",
        status, filename, expected, actual, diff,
    )
    if not passed and result.errors:
        log.error("[FAIL] %s — pipeline errors: %s", filename, result.errors)

    assert passed, (
        f"{filename}: expected ${expected:.2f}, got ${actual:.2f} "
        f"(diff ${diff:.2f}); errors={result.errors}"
    )
