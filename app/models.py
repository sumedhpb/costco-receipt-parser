"""Pydantic data models for the receipt parsing pipeline."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ── Stage 1 output (OCR) ─────────────────────────────────────────────────────

class RawItem(BaseModel):
    """A single line item as read directly from the receipt (no interpretation)."""
    item: str = Field(..., description="Exact text as printed on the receipt")
    quantity: int = Field(default=1, description="Number of items purchased")
    price: float = Field(..., description="Numeric price (negative for discounts)")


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
    quantity: int = Field(default=1)
    price: float = Field(..., description="Price (negative for discounts)")
    category: CategoryType = Field(default="others")


# ── Pipeline output ──────────────────────────────────────────────────────────

class PipelineResult(BaseModel):
    """Final output of the entire processing pipeline."""
    items: list[ReceiptItem] = Field(default_factory=list)
    receipt_totals: ReceiptTotals = Field(default_factory=ReceiptTotals)
    summary: dict[str, float] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
