"""
Stage 0: Image preprocessing & quality gate.

Raw camera/screenshot uploads arrive at variable resolution and quality, while
the PDF path already renders a clean ~300 DPI image (app/utils.pdf_to_images).
This module closes that gap: it normalizes every input image (grayscale,
deskew, denoise, upscale-if-small, contrast) so the vision model reads from
consistent, legible input — which is the single biggest lever against
hallucinated text on poor photos.

Operations are quality-driven, so an already-clean image (e.g. a PDF render) is
effectively passed through untouched: no upscaling, negligible deskew.

A blur/resolution gate attaches a warning when an image is likely too poor to
transcribe reliably, so a bad photo is flagged rather than silently guessed.
"""

import logging
import os
import tempfile
import uuid

import cv2
import numpy as np

log = logging.getLogger("receipt_parser")

# Target minimum height (px). A 300 DPI A4 render is ~3500px tall; receipts are
# narrow, so 2000px keeps small discount print legible after upscaling.
TARGET_MIN_HEIGHT = 2000

# Variance-of-Laplacian below this => image is likely too blurry to trust.
BLUR_THRESHOLD = 100.0

# Below this height even after the fact, the photo is too small to be reliable.
MIN_USABLE_HEIGHT = 700


def _deskew(gray: np.ndarray) -> np.ndarray:
    """Correct small rotational skew using the text's minimum-area bounding box."""
    inv = cv2.bitwise_not(gray)
    thr = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(thr > 0))
    if coords.size == 0:
        return gray
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = 90 + angle
    # Only correct genuine small skews; large angles are usually misdetections.
    if abs(angle) < 0.5 or abs(angle) > 15:
        return gray
    h, w = gray.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        gray, matrix, (w, h),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
    )


def preprocess_image(path: str) -> tuple[str, list[str]]:
    """
    Normalize a single receipt image for OCR.

    Returns (output_path, warnings). On any failure the original path is
    returned unchanged so the pipeline still attempts OCR.
    """
    warnings: list[str] = []
    img = cv2.imread(path)
    if img is None:
        log.warning("[Preprocess] Could not read '%s' — using original", path)
        return path, warnings

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, _ = gray.shape

    # Sharpness measured on the ORIGINAL pixels (before resizing, which inflates it).
    blur = cv2.Laplacian(gray, cv2.CV_64F).var()

    gray = _deskew(gray)
    gray = cv2.fastNlMeansDenoising(gray, h=10)

    # Upscale only if the image is smaller than the legibility target. A clean
    # PDF render is already taller than this and is left at native resolution.
    if h < TARGET_MIN_HEIGHT:
        scale = TARGET_MIN_HEIGHT / h
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # Local contrast — pulls faint thermal-paper print out of the background.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # ── Quality gate ─────────────────────────────────────────────────────────
    if blur < BLUR_THRESHOLD:
        msg = (
            f"Low-quality image '{os.path.basename(path)}' (sharpness {blur:.0f} < "
            f"{BLUR_THRESHOLD:.0f}) — OCR may be unreliable; consider a sharper photo or PDF"
        )
        warnings.append(msg)
        log.warning("[Preprocess] %s", msg)
    if h < MIN_USABLE_HEIGHT:
        msg = (
            f"Low-resolution image '{os.path.basename(path)}' ({h}px tall) — "
            f"small discount print may be unreadable"
        )
        warnings.append(msg)
        log.warning("[Preprocess] %s", msg)

    out_path = os.path.join(tempfile.gettempdir(), f"prep_{uuid.uuid4().hex}.png")
    cv2.imwrite(out_path, gray)
    log.info("[Preprocess] '%s' → '%s' (sharpness=%.0f)", os.path.basename(path), out_path, blur)
    return out_path, warnings


def preprocess_images(paths: list[str]) -> tuple[list[str], list[str]]:
    """
    Preprocess a batch of images. Returns (processed_paths, warnings). Paths that
    fail to process fall back to the original so OCR still runs.
    """
    processed: list[str] = []
    warnings: list[str] = []
    for path in paths:
        try:
            out_path, warns = preprocess_image(path)
        except Exception as e:  # noqa: BLE001 — never let preprocessing kill the run
            log.warning("[Preprocess] Failed for '%s': %s — using original", path, e)
            out_path, warns = path, []
        processed.append(out_path)
        warnings.extend(warns)
    return processed, warnings
