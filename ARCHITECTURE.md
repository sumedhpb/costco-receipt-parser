# Architecture Overview

The Receipt Parser is built using a modular architecture to achieve high accuracy in parsing and categorizing grocery receipts. The logic is cleanly decoupled into focused, single-responsibility modules within the `app/` package.

## Design principle: perceive, then interpret

Each decision is made by the layer best equipped to make it. The vision model's
**only** job is to transcribe characters faithfully; every interpretation —
prices, signs, discounts, tax codes, totals — is done by **deterministic code**
and validated against the **printed subtotal** as ground truth. Loading the
small vision model with reasoning instructions (e.g. "decide which lines are
discounts and mark them negative") is what previously caused it to hallucinate
discounts and invent negative signs, especially on raw photos.

## Pipeline stages

### Stage 0: Image preprocessing (`app/preprocessing.py`)
- Normalizes raw camera/screenshot uploads (grayscale, deskew, denoise, upscale-if-small, CLAHE contrast) so the vision model reads from consistent, legible input — closing the quality gap with the clean 300 DPI PDF render path.
- A blur/resolution **quality gate** attaches a warning when a photo is too poor to transcribe reliably, so bad input is flagged rather than silently guessed. Quality-driven, so already-clean images (e.g. PDF renders) pass through effectively untouched.

### Stage 1: Source-aware transcription (`app/ocr.py`, `app/utils.pdf_to_lines`)
The pipeline routes each input to the cheapest faithful transcription source:
- **Digital PDF** (`app/utils.pdf_to_lines`): a digital PDF already contains exact, positioned text, so its text layer is read directly — **no OCR model, no image render**. A column-aware pass keeps the two-column Costco layout (items on the left, totals on the right) from interleaving.
- **Image or scanned PDF** (`app/ocr.py`): there is no text to extract, so the **Vision-Language Model** (e.g., `qwen2.5-vl:7b`) transcribes the receipt line by line via Ollama's native `/api/chat`. A scanned PDF (empty text layer) is first rendered to 300 DPI PNGs (`app/utils.pdf_to_images`).

Either way the output is the same shape — verbatim lines — with **no interpretation**: no abbreviation expansion, no categorization, no sign/discount reasoning. All meaning is derived downstream by the deterministic parser.

### Stage 2: Deterministic parsing (`app/parser.py`)
- Plain Python (no model). Turns verbatim lines into structured `RawItem`s + `ReceiptTotals` using Costco-format rules: price extraction, tax-code stripping, both receipt layouts (single-line and the 4-line dept/number/name/price group), metadata exclusion, and **discount detection**. A price is negative **only** when a literal minus is printed or the line is unmistakably a discount (slash-number / `TPD` / "instant savings").

### Stage 3: Subtotal reconciliation (`app/postprocessing.reconcile_prices`)
- Uses the printed subtotal to detect and repair a single sign error. A wrongly-negated item makes the parsed sum fall short by exactly 2×|price|; if flipping one sign reconciles the total, it is corrected. A correct receipt is never altered.

### Stage 4: Reasoning & Categorization (`app/categorizer.py`)
- **Model**: Text LLM (e.g., `llama3.3:70b` / `gemma4:31b`) via the OpenAI-compatible `/v1/chat/completions` endpoint.
- **Role**: The "Brain". Decodes abbreviations (`KS BATH TIS` -> `Kirkland Signature Bath Tissue`) and assigns categories (`groceries`, `household`, `others`) from clean, already-parsed input.

## Pipeline Flow (`app/pipeline.py`)

1. **Upload**: Images/PDFs are uploaded via the FastAPI endpoints (`app/main.py`) and queued as-is — PDF handling happens inside the pipeline (digital PDFs skip OCR; scanned PDFs are rendered).
2. **Transcribe (source-aware)**: digital PDFs are read from their text layer (`app/utils.pdf_to_lines`, no OCR); images and scanned PDFs are normalized + quality-gated (`app/preprocessing.py`) and transcribed by the Vision Model (`app/ocr.py`).
3. **Parse + Reconcile**: `app/parser.py` structures the lines; `reconcile_prices` checks them against the printed subtotal.
4. **Categorize**: `app/categorizer.py` decodes and categorizes the parsed items.
5. **Post-Processing**: `app/postprocessing.py` folds discounts into parents, fuzzy-deduplicates overlapping photos (`rapidfuzz`), and validates against printed totals.
6. **Fallback Resolution**: Items flagged uncertain trigger a web search (`app/search.py` via a self-hosted **SearXNG** JSON API, which aggregates many engines server-side); the context is combined with a fast LLM call to name and categorize the item. Resolved lookups are cached by Costco item number so a product is searched at most once. Best-effort only — it never affects prices/subtotal and can be disabled with `WEB_SEARCH_ENABLED=false`.

`run_pipeline` performs steps 1-6 and returns a `PipelineResult`; `_process_receipts` then formats it into Slack Block Kit blocks and sends it via `app/slack.py`. The `tests/` suite drives `run_pipeline` directly (no Slack) to validate computed subtotals end-to-end against `tests/test.json`.

## Data Models (`app/models.py`)

The application enforces strong typing using **Pydantic** models instead of passing raw JSON dictionaries.
- `RawItem`: Pure OCR output.
- `ReceiptItem`: Fully enriched output.
- `ReceiptTotals`: Receipt summary numbers.
- `OCRResult` / `PipelineResult`: Stage boundary outputs.

## Technology Stack
- **Backend Framework**: FastAPI + Uvicorn
- **LLM Clients**: `httpx` (native Ollama) + `openai` (OpenAI-compatible)
- **Data Validation**: Pydantic
- **Deduplication**: `rapidfuzz`
- **Search**: self-hosted **SearXNG** (metasearch JSON API), queried via `httpx`
- **Deployment**: Docker & Docker Compose
