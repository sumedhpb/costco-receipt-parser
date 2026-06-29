from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables / .env file.
    Supports a dual-model architecture:
      - OCR model  (Stage 1): fast vision model for text extraction
      - Reasoning model (Stage 2): strong text model for categorization
    """

    # ── Stage 1: OCR Model ───────────────────────────────────────────────────
    # Vision-capable model used purely for reading receipt text.
    ocr_base_url: str           # e.g. http://192.168.1.100:11434/v1
    ocr_model_name: str         # e.g. qwen2.5-vl:7b

    # ── Stage 2: Reasoning Model ─────────────────────────────────────────────
    # Text model used for abbreviation decoding & category assignment.
    reasoning_base_url: str     # e.g. http://192.168.1.100:11434/v1
    reasoning_model_name: str   # e.g. gemma4:31b

    # ── Slack ─────────────────────────────────────────────────────────────────
    slack_webhook_url: str

    # ── Web Search Fallback ─────────────────────────────────────────────────────
    # Self-hosted SearXNG instance used to enrich items the reasoning model flagged
    # as uncertain. Best-effort only — never affects prices/subtotal.
    searxng_url: str = "http://searxng:8080"
    web_search_enabled: bool = True

    # ── Image Storage ─────────────────────────────────────────────────────────
    store_images: bool = True
    storage_dir: str = "uploads"

    # ── Retry Logic ───────────────────────────────────────────────────────────
    max_retries: int = 2

    # extra="ignore": .env is shared with docker-compose and may hold vars meant
    # for other services (e.g. SEARXNG_SECRET) that aren't app settings.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
