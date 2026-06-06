"""
Slack notification builder and sender.

Formats the pipeline results into a rich Slack Block Kit message
and sends it via the configured webhook URL.
"""

import logging

import httpx

from app.config import settings
from app.models import ReceiptItem

log = logging.getLogger("receipt_parser")

CATEGORY_LABELS = {
    "groceries": "🛒 Groceries",
    "household": "🧹 Household (Non-Grocery)",
    "others": "📦 Others",
}


async def send_to_slack(
    summary: dict[str, float],
    items: list[ReceiptItem],
    errors: list[str],
    warnings: list[str] | None = None,
) -> None:
    """Build and send a Slack Block Kit message with the receipt summary."""
    if not settings.slack_webhook_url:
        log.warning("SLACK_WEBHOOK_URL is not set — skipping Slack notification.")
        return

    warnings = warnings or []
    grand_total = sum(summary.values())

    # Only count non-discount items for the "Items" counter
    total_items = sum(item.quantity for item in items if item.price >= 0)

    # Group items by category
    categorized: dict[str, list[ReceiptItem]] = {
        "groceries": [],
        "household": [],
        "others": [],
    }
    for item in items:
        cat = item.category if item.category in categorized else "others"
        categorized[cat].append(item)

    # ── Build Block Kit blocks ────────────────────────────────────────────
    blocks: list[dict] = [
        {
            "type": "header",
            "text": {"type": "plain_text", "text": "🧾 Receipt Processing Summary"},
        },
    ]

    for cat_key in ["groceries", "household", "others"]:
        cat_items = categorized[cat_key]
        cat_total = summary[cat_key]
        label = CATEGORY_LABELS[cat_key]

        lines = [f"*{label}: ${cat_total:.2f}*"]
        # Items are already folded in postprocessing.py, so just use them directly
        for i, item in enumerate(cat_items, 1):
            name = item.item
            qty = item.quantity
            price = item.price
            qty_str = f"{qty}x " if qty > 1 else ""
            lines.append(f"{i}) {qty_str}{name}: ${price:.2f}")

        if not cat_items:
            lines.append("_No items_")

        blocks.append({
            "type": "section",
            "text": {"type": "mrkdwn", "text": "\n".join(lines)},
        })

    # Grand total
    blocks.append({"type": "divider"})
    blocks.append({
        "type": "section",
        "text": {
            "type": "mrkdwn",
            "text": f"*💰 Grand Total: ${grand_total:.2f}*  |  *Items: {total_items}*",
        },
    })

    if warnings:
        blocks.append({
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": "🔍 *Validation warnings:*\n" + "\n".join(f"• {w}" for w in warnings),
            },
        })

    if errors:
        blocks.append({
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": "⚠️ *Errors encountered:*\n" + "\n".join(f"• {e}" for e in errors),
            },
        })

    # ── Send ──────────────────────────────────────────────────────────────
    async with httpx.AsyncClient() as client:
        try:
            resp = await client.post(settings.slack_webhook_url, json={"blocks": blocks})
            resp.raise_for_status()
            log.info("📨 Slack message sent successfully")
        except httpx.HTTPStatusError as e:
            log.error("❌ Failed to send to Slack: HTTP %d", e.response.status_code)
        except Exception as e:
            log.error("❌ Failed to send to Slack: %s", type(e).__name__)



