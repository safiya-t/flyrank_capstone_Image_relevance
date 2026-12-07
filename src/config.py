import math
import os
from decimal import Decimal, InvalidOperation
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DEFAULT_IMAGE_STORAGE_DIR = Path(__file__).resolve().parent.parent / "images"
IMAGE_STORAGE_DIR = Path(
    os.getenv("IMAGE_STORAGE_DIR", str(DEFAULT_IMAGE_STORAGE_DIR))
).resolve()
DEFAULT_METADATA_DIR = Path(__file__).resolve().parent.parent / "metadata"
METADATA_DIR = Path(
    os.getenv("METADATA_DIR", str(DEFAULT_METADATA_DIR))
).resolve()


def _read_mode(name: str, default: str, allowed: set[str]) -> str:
    value = os.getenv(name, default).strip().lower()
    if value not in allowed:
        options = ", ".join(sorted(allowed))
        raise RuntimeError(f"{name} must be one of: {options}")
    return value


def _read_low_confidence_threshold() -> float:
    value = os.getenv("LOW_CONFIDENCE_THRESHOLD", "0.5")
    try:
        threshold = float(value)
    except ValueError as error:
        raise RuntimeError(
            "LOW_CONFIDENCE_THRESHOLD must be a number between 0 and 1"
        ) from error

    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise RuntimeError("LOW_CONFIDENCE_THRESHOLD must be a number between 0 and 1")
    return threshold


def _read_token_price(name: str) -> Decimal | None:
    value = os.getenv(name)
    if value is None or not value.strip():
        return None

    try:
        price = Decimal(value)
    except InvalidOperation as error:
        raise RuntimeError(f"{name} must be a non-negative decimal") from error

    if not price.is_finite() or price < 0:
        raise RuntimeError(f"{name} must be a non-negative decimal")
    return price


def _read_similarity_threshold() -> float:
    value = os.getenv("SIMILARITY_THRESHOLD", "0.75")
    try:
        threshold = float(value)
    except ValueError as error:
        raise RuntimeError(
            "SIMILARITY_THRESHOLD must be a number between 0 and 1"
        ) from error

    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise RuntimeError("SIMILARITY_THRESHOLD must be a number between 0 and 1")
    return threshold


LOW_CONFIDENCE_THRESHOLD = _read_low_confidence_threshold()
SIMILARITY_THRESHOLD = _read_similarity_threshold()
VISION_MODE = _read_mode("VISION_MODE", "offline", {"offline", "gemini"})
EMBEDDING_MODE = _read_mode("EMBEDDING_MODE", "local", {"local", "gemini"})
GEMINI_INPUT_PRICE_PER_MILLION_TOKENS_USD = _read_token_price(
    "GEMINI_INPUT_PRICE_PER_MILLION_TOKENS_USD"
)
GEMINI_OUTPUT_PRICE_PER_MILLION_TOKENS_USD = _read_token_price(
    "GEMINI_OUTPUT_PRICE_PER_MILLION_TOKENS_USD"
)

if (GEMINI_INPUT_PRICE_PER_MILLION_TOKENS_USD is None) != (
    GEMINI_OUTPUT_PRICE_PER_MILLION_TOKENS_USD is None
):
    raise RuntimeError(
        "Configure both Gemini input and output token prices, or leave both unset"
    )
