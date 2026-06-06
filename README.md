# Receipt Parser & Categorizer

Accepts Costco receipt images, processes them using a **self-hosted AI pipeline (self-hosted Vision model for OCR + self hosted Reasoning model for categorization)**, and sends an expense summary to a Slack webhook categorized into:
- Groceries
- Household (Non-Grocery)
- Others

For detailed technical design, see the [Architecture Overview](ARCHITECTURE.md).

## Prerequisites
- [Docker](https://www.docker.com/) and Docker Compose installed on your machine.
- Local LLM server running (e.g., [Ollama](https://ollama.com/) serving `qwen2.5-vl:7b` and `gemma4:31b`).
- A Slack Webhook URL.

## Setup

1. **Environment Variables**:
   Copy the example environment file and configure it:
   ```bash
   cp .env.example .env
   ```
   Open `.env` and configure your settings:

2. **Run the Application**:
   Start the backend using Docker Compose. It will build the container and start the API server on port 8000.
   ```bash
   docker compose up -d --build
   ```

## Configuration Settings (`.env`)

- **Stage 1: OCR**
  - `OCR_BASE_URL`: URL to your Vision-Language Model API (e.g., `http://192.168.1.100:11434/v1`).
  - `OCR_MODEL_NAME`: The vision model for extracting text (e.g., `qwen2.5-vl:7b`).
- **Stage 2: Reasoning**
  - `REASONING_BASE_URL`: URL to your reasoning model API (e.g., `http://192.168.1.100:11434/v1`).
  - `REASONING_MODEL_NAME`: The text model for categorization (e.g., `gemma4:31b`).
- **Slack**
  - `SLACK_WEBHOOK_URL`: Your Slack webhook URL to receive summaries.
- **Storage & System**
  - `STORE_IMAGES`: Set to `true` to keep uploaded receipt images in the `uploads/` directory, or `false` to discard them.
  - `STORAGE_DIR`: Directory where images are stored (mapped to `./uploads` on the host).
  - `MAX_RETRIES`: Number of times to retry querying the models if the JSON response format is malformed (default 2).

## Usage
Upload one or more images of a single Costco receipt at http://your-ip:8000

# Example of response on slack
```
Receipt Processing Summary
 Groceries: $45.14
1) Protein Wrap: $9.49
2) Red Onions: $4.79
3) Certified Fresh Organic Blueberries: $10.49
4) Organic Spinach: $4.39
5) Biena Edamame: $15.98

Household (Non-Grocery): $0.00
No items

Others: $9.99
1) Cool Tee (32D): $9.99

Grand Total: $55.13  |  Items: 6

Validation warnings:
• Item count mismatch: receipt says 7 items, but we parsed 6 (excluding 0 discount(s))
```

## Example of a log
```
receipt_parser  | 2026-06-06 00:00:13 [INFO] 📜 [OCR] Raw response:
receipt_parser  | {
receipt_parser  |   "items": [
receipt_parser  |     {"item": "1364264 32D COOL TEE", "quantity": 1, "price": 12.99},
receipt_parser  |     {"item": "376304 /COOL TEE", "quantity": 1, "price": 3.00},
receipt_parser  |     {"item": "E 1849049 PROTEIN WRAP", "quantity": 1, "price": 9.49},
receipt_parser  |     {"item": "E 9218 RED ONIONS", "quantity": 1, "price": 4.79},
receipt_parser  |     {"item": "E 1519778 CF ORG BLBRY", "quantity": 1, "price": 13.99},
receipt_parser  |     {"item": "378405 /1519778", "quantity": 1, "price": 3.50},
receipt_parser  |     {"item": "E 96716 ORG SPINACH", "quantity": 1, "price": 4.39},
receipt_parser  |     {"item": "E 1898148 BIENA EDMAME", "quantity": 1, "price": 15.98}
receipt_parser  |   ],
receipt_parser  |   "receipt_totals": {
receipt_parser  |     "items_sold": 7,
receipt_parser  |     "subtotal": 55.13
receipt_parser  |   }
receipt_parser  | }
receipt_parser  | 2026-06-06 00:00:13 [INFO] 📋 [OCR] Extracted 8 raw item(s)
receipt_parser  | 2026-06-06 00:00:13 [INFO] ✅ [OCR] Extracted 8 raw item(s)
receipt_parser  | 2026-06-06 00:00:13 [INFO] 🧠 [Reasoning] Sending 8 item(s) to gemma4:31b for categorization...
receipt_parser  | 2026-06-06 00:01:55 [INFO] HTTP Request: POST http://<redacted>:11434/v1/chat/completions "HTTP/1.1 200 OK"
receipt_parser  | 2026-06-06 00:01:55 [INFO] 📜 [Reasoning] Raw response:
receipt_parser  | {"items": [
receipt_parser  |     {"raw_name": "1364264 32D COOL TEE", "item": "Cool Tee (32D)", "quantity": 1, "price": 12.99, "category": "others"},
receipt_parser  |     {"raw_name": "376304 /COOL TEE", "item": "Cool Tee Discount", "quantity": 1, "price": 3.0, "category": "others"},
receipt_parser  |     {"raw_name": "E 1849049 PROTEIN WRAP", "item": "Protein Wrap", "quantity": 1, "price": 9.49, "category": "groceries"},
receipt_parser  |     {"raw_name": "E 9218 RED ONIONS", "item": "Red Onions", "quantity": 1, "price": 4.79, "category": "groceries"},
receipt_parser  |     {"raw_name": "E 1519778 CF ORG BLBRY", "item": "Certified Fresh Organic Blueberries", "quantity": 1, "price": 13.99, "category": "groceries"},
receipt_parser  |     {"raw_name": "378405 /1519778", "item": "Certified Fresh Organic Blueberries Discount", "quantity": 1, "price": 3.5, "category": "groceries"},
receipt_parser  |     {"raw_name": "E 96716 ORG SPINACH", "item": "Organic Spinach", "quantity": 1, "price": 4.39, "category": "groceries"},
receipt_parser  |     {"raw_name": "E 1898148 BIENA EDMAME", "item": "Biena Edamame", "quantity": 1, "price": 15.98, "category": "groceries"}
receipt_parser  | ]}
receipt_parser  | 2026-06-06 00:01:55 [INFO] 🧠 [Reasoning] Categorized 8 item(s)
receipt_parser  | 2026-06-06 00:01:55 [INFO] 🔧 Running post-processing...
receipt_parser  | 2026-06-06 00:01:55 [INFO] 📉 Flipped positive price to negative for discount: 'Cool Tee Discount' ($3.00 → $-3.00)
receipt_parser  | 2026-06-06 00:01:55 [INFO] 📉 Flipped positive price to negative for discount: 'Certified Fresh Organic Blueberries Discount' ($3.50 → $-3.50)
receipt_parser  | 2026-06-06 00:01:55 [INFO] 📉 Folding discount 'Cool Tee Discount' ($-3.00) into parent item 'Cool Tee (32D)'
receipt_parser  | 2026-06-06 00:01:55 [INFO] 📉 Folding discount 'Certified Fresh Organic Blueberries Discount' ($-3.50) into parent item 'Certified Fresh Organic Blueberries'
receipt_parser  | 2026-06-06 00:01:55 [INFO] 🔁 Running fuzzy deduplication...
receipt_parser  | 2026-06-06 00:01:55 [INFO] 🔁 No duplicates found.
receipt_parser  | 2026-06-06 00:01:55 [INFO] 🔍 Validating against receipt totals...
receipt_parser  | 2026-06-06 00:01:55 [WARNING] ⚠️  Item count mismatch: receipt says 7 items, but we parsed 6 (excluding 0 discount(s))
receipt_parser  | 2026-06-06 00:01:55 [INFO] ✅ Subtotal matches: $55.13
receipt_parser  | 2026-06-06 00:01:55 [INFO] 📊 Summary: Groceries=$45.14 | Household=$0.00 | Others=$9.99 | Total=$55.13
receipt_parser  | 2026-06-06 00:01:55 [INFO] 📨 Sending results to Slack...
```