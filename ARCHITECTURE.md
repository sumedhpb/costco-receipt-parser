# Architecture Overview

The Receipt Parser is built using a modular, dual-model architecture to achieve the highest accuracy in parsing and categorizing grocery receipts. The logic is cleanly decoupled into focused, single-responsibility modules within the `app/` package.

## Dual-Model Pipeline

To achieve optimal results, we use a two-stage pipeline where each model plays to its specific strengths:

### Stage 1: OCR Extraction (`app/ocr.py`)
- **Model**: Vision-Language Model (e.g., `qwen2.5-vl:7b`)
- **Role**: The "Eyes".
- **Process**: Reads the image directly and extracts the raw items, prices, quantities, and receipt totals exactly as printed. It does no interpretation or categorization, which makes text extraction extremely reliable.
- **API Strategy**: Uses Ollama's native `/api/chat` API endpoint to fully utilize vision capabilities and model-specific options.

### Stage 2: Reasoning & Categorization (`app/categorizer.py`)
- **Model**: Large Language Model (e.g., `gemma4:31b`)
- **Role**: The "Brain".
- **Process**: Takes the text-only output from Stage 1. It decodes heavily abbreviated store names (e.g. `KS BATH TIS` -> `Kirkland Signature Bath Tissue`) and intelligently maps them into categories (`groceries`, `household`, `others`).
- **API Strategy**: Text-only calls via the standard OpenAI-compatible `/v1/chat/completions` endpoint for maximum speed and simplicity.

## Pipeline Flow (`app/pipeline.py`)

1. **Upload**: Images are uploaded via the FastAPI endpoints (`app/main.py`).
2. **OCR Stage**: `app/ocr.py` interacts with the Vision Model.
3. **Reasoning Stage**: `app/categorizer.py` interacts with the Text Model.
4. **Post-Processing**: `app/postprocessing.py` executes deterministic code to:
    - Fold discounts (negative prices for coupons).
    - Fuzzy deduplicate items (using `rapidfuzz`) if the same item is seen across multiple overlapping photos.
    - Cross-check extracted totals against the printed totals from the receipt.
5. **Fallback Resolution**: Unresolved items (flagged by the reasoning model as uncertain) trigger a web search (`app/search.py` using the `ddgs` library across Google, DuckDuckGo, and Brave) to fetch real-world product context. The context snippet is combined with a fast LLM reasoning call to definitively name and categorize the item.
6. **Notification**: `app/slack.py` neatly formats the data into Slack Block Kit blocks and sends it to the configured webhook.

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
- **Search**: `duckduckgo_search` (Multi-engine aggregator for Google/Brave/DuckDuckGo)
- **Deployment**: Docker & Docker Compose
