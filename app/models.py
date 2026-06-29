"""Pydantic data models for the receipt parsing pipeline."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ── Stage 1 output (OCR transcription) ───────────────────────────────────────

class TranscriptionResult(BaseModel):
    """
    Raw output from Stage 1 (the vision model).

    The VLM's only job is to transcribe the receipt verbatim, line by line, with
    NO interpretation. All meaning (prices, signs, discounts, totals) is derived
    downstream by the deterministic parser (app/parser.py).
    """
    lines: list[str] = Field(
        default_factory=list,
        description="Receipt lines, top to bottom, copied exactly as printed",
    )


# ── Stage 2 input (parsed OCR) ───────────────────────────────────────────────

class RawItem(BaseModel):
    """A single line item as read directly from the receipt (no interpretation)."""
    item: str = Field(..., description="Exact text as printed on the receipt")
    price: float = Field(..., description="Numeric price (negative for discounts)")
    item_code: str | None = Field(
        default=None,
        description="Costco item number printed next to the item. Uniquely "
        "identifies the product and is the most reliable web-search key.",
    )


class ReceiptTotals(BaseModel):
    """Receipt-level totals printed at the bottom of the receipt."""
    items_sold: int | None = Field(default=None, description="Total item count on receipt")
    subtotal: float | None = Field(default=None, description="Subtotal before tax")


class OCRResult(BaseModel):
    """Complete output from Stage 1 (OCR extraction)."""
    items: list[RawItem] = Field(default_factory=list)
    receipt_totals: ReceiptTotals = Field(default_factory=ReceiptTotals)


# ── Stage 2 output (Reasoning) ───────────────────────────────────────────────

VALID_CATEGORIES = {"groceries", "household", "others"}
CategoryType = Literal["groceries", "household", "others"]


class ReceiptItem(BaseModel):
    """A fully enriched receipt item after reasoning & categorization."""
    item: str = Field(..., description="Decoded full product name")
    raw_name: str = Field(..., description="Original receipt abbreviation")
    price: float = Field(..., description="Price (negative for discounts)")
    item_code: str | None = Field(
        default=None,
        description="Costco item number carried from Stage 1, used as the "
        "primary web-search key for uncertain items.",
    )
    category: CategoryType = Field(default="others")
    needs_lookup: bool = Field(
        default=False,
        description="Stage 2 was unsure about this item — flag for web-search enrichment. "
        "Transient pipeline field; not surfaced to Slack.",
    )


# ── Pipeline output ──────────────────────────────────────────────────────────

class PipelineResult(BaseModel):
    """Final output of the entire processing pipeline."""
    items: list[ReceiptItem] = Field(default_factory=list)
    receipt_totals: ReceiptTotals = Field(default_factory=ReceiptTotals)
    summary: dict[str, float] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
