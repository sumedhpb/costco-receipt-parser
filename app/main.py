"""
FastAPI application — routes only.

All business logic lives in the pipeline and stage modules.
This file is intentionally slim: app creation, static files, and three routes.
"""

import datetime
import logging
import os
import shutil
import uuid

from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.pipeline import process_receipts
from app.utils import pdf_to_images

# ── Logging Setup ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("receipt_parser")

# httpx logs every HTTP request (including full URLs) at INFO level.
# Suppress to WARNING so the Slack webhook URL never appears in logs.
logging.getLogger("httpx").setLevel(logging.WARNING)

# ── FastAPI App ──────────────────────────────────────────────────────────────
app = FastAPI(title="Receipt Parser")
app.mount("/static", StaticFiles(directory="static"), name="static")

if settings.store_images:
    os.makedirs(settings.storage_dir, exist_ok=True)


# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/")
def index():
    """Serve the web UI."""
    return FileResponse("static/index.html")


@app.get("/health")
def health_check():
    """Health check endpoint for monitoring."""
    return {
        "status": "ok",
        "ocr_model": settings.ocr_model_name,
        "reasoning_model": settings.reasoning_model_name,
    }


@app.post("/upload")
async def upload_receipts(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
):
    """
    Accept receipt image uploads, save them, and queue background processing.
    """
    log.info("Received %d file(s): %s", len(files), [f.filename for f in files])

    output_dir = settings.storage_dir if settings.store_images else "/tmp"
    saved_paths: list[str] = []

    for file in files:
        ext = os.path.splitext(file.filename or "receipt.jpg")[1].lower() or ".jpg"
        unique_name = f"{uuid.uuid4()}{ext}"
        dest = os.path.join(output_dir, unique_name)

        with open(dest, "wb") as buf:
            shutil.copyfileobj(file.file, buf)

        if ext == ".pdf":
            # Convert each page to a PNG and queue those instead of the PDF.
            # The rendered PNGs go into the same output_dir so store_images
            # and pipeline cleanup both work correctly.
            image_paths = pdf_to_images(dest, output_dir)
            saved_paths.extend(image_paths)
            os.remove(dest)  # the PDF itself is no longer needed
            log.info("Expanded PDF '%s' into %d image(s)", file.filename, len(image_paths))
        else:
            saved_paths.append(dest)

    log.info("Saved %d file(s). Queuing background processing...", len(saved_paths))

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{timestamp}_{uuid.uuid4().hex[:6]}"
    log_path = os.path.join(output_dir, f"receipt_run_{run_id}.log")

    background_tasks.add_task(process_receipts, saved_paths, log_path)

    return {
        "message": f"Received {len(files)} file(s). Processing in background.",
        "files": saved_paths,
        "log_file": log_path,
    }
