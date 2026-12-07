import logging
import math
import mimetypes
import os
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Literal, TypeGuard

import httpx
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from sqlalchemy import func, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.config import (
    GEMINI_INPUT_PRICE_PER_MILLION_TOKENS_USD,
    GEMINI_OUTPUT_PRICE_PER_MILLION_TOKENS_USD,
    EMBEDDING_MODE,
    IMAGE_STORAGE_DIR,
    VISION_MODE,
)
from src.database import SessionLocal, get_db
from src.guard import evaluate_match_guard
from src.models import BackgroundJob, Image, Post, Suggestion
from src.offline_metadata import (
    OfflineMetadata,
    OfflineMetadataError,
    has_offline_metadata_file,
    prepare_offline_metadata,
)
from src.schemas import (
    HealthResponse,
    ImageCreate,
    ImageAnalysisResult,
    ImageResponse,
    JobStartRequest,
    JobResponse,
    MatchResponse,
    MatchSuggestion,
    PostCreate,
    PostResponse,
    RootResponse,
    SimilarImageResponse,
    SuggestionReview,
    SuggestionResponse,
)

router = APIRouter()
logger = logging.getLogger(__name__)
GEMINI_MODEL = "gemini-2.5-flash"
EMBEDDING_MODEL = "gemini-embedding-001"
LOCAL_EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
EMBEDDING_DIMENSION = 768
MAX_GEMINI_ATTEMPTS = 3
GEMINI_RETRY_BASE_DELAY_SECONDS = 1.0
IMAGE_ANALYSIS_INSTRUCTION = (
    "Analyze the image for an image matching and search catalog. Return only one "
    "JSON object matching the provided schema, with no Markdown fences, headings, "
    "or explanatory prose. Keep every value concise and factual. Describe only "
    "clearly visible content: subject is the primary visible subject; category "
    "is a broad category; caption is a short description of the scene; attributes "
    "are a short list of useful visible traits such as color, shape, material, "
    "composition, or setting; confidence is a number from 0 to 1 reflecting how "
    "clearly the image supports the analysis. Do not guess a person's or animal's "
    "identity, exact location, private or sensitive information, or any fact that "
    "cannot be determined from visible pixels. Use a general description or omit "
    "an uncertain attribute instead."
)
GEMINI_IMAGE_RESPONSE_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "subject": types.Schema(type=types.Type.STRING),
        "category": types.Schema(type=types.Type.STRING),
        "attributes": types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "name": types.Schema(type=types.Type.STRING),
                    "value": types.Schema(type=types.Type.STRING),
                },
                required=["name", "value"],
            ),
        ),
        "caption": types.Schema(type=types.Type.STRING),
        "confidence": types.Schema(type=types.Type.NUMBER),
    },
    required=["subject", "category", "attributes", "caption", "confidence"],
)


def build_match_response(
    matches: list[SimilarImageResponse],
) -> MatchResponse:
    ranked_suggestions = [
        MatchSuggestion(
            image_id=match.image_id,
            filename=match.filename,
            path=match.local_path,
            similarity_score=match.similarity,
            accepted=match.accepted,
            reason=match.rejection_reason if not match.accepted else None,
        )
        for match in sorted(
            matches, key=lambda match: (-match.similarity, match.image_id)
        )
    ]
    accepted_count = sum(suggestion.accepted for suggestion in ranked_suggestions)
    rejected_reasons = [
        suggestion.reason
        for suggestion in ranked_suggestions
        if not suggestion.accepted and suggestion.reason
    ]
    if rejected_reasons and accepted_count:
        reason = f"Rejected {len(rejected_reasons)} candidate(s): " + "; ".join(
            rejected_reasons
        )
    elif not accepted_count:
        reason = "No candidate met the matching requirements."
    else:
        reason = None

    return MatchResponse(
        status="matched" if accepted_count else "no_match",
        suggestions=ranked_suggestions,
        reason=reason,
    )


@router.get("/", response_model=RootResponse)
def read_root() -> RootResponse:
    return RootResponse(message="FlyRank API is running")


@router.get("/health", response_model=HealthResponse)
def health_check(database: Session = Depends(get_db)) -> HealthResponse:
    try:
        database.execute(text("SELECT 1"))
        return HealthResponse(status="ok")
    except SQLAlchemyError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable",
        ) from error


class ImageRecordUnavailable(Exception):
    pass


class ImageProcessingError(Exception):
    pass


class GeminiConfigurationError(Exception):
    pass


@dataclass(frozen=True)
class ImageAnalysis:
    result: ImageAnalysisResult
    prompt_tokens: int | None
    candidate_tokens: int | None
    thoughts_tokens: int | None
    tool_use_prompt_tokens: int | None
    total_tokens: int | None
    estimated_cost_usd: Decimal | None
    model: str | None = None
    metadata_source: str | None = "gemini_api"


def create_gemini_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or not api_key.strip():
        raise GeminiConfigurationError("GEMINI_API_KEY is not configured")
    return genai.Client(api_key=api_key.strip())


def _safe_error_message(error: Exception) -> str:
    message = getattr(error, "message", None)
    if not isinstance(message, str) or not message:
        message = str(error) or "No error message provided"

    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        message = message.replace(api_key, "[REDACTED]")
    message = re.sub(
        r"(?i)(x-goog-api-key|authorization)(\s*[:=]\s*)[^\s,;]+",
        r"\1\2[REDACTED]",
        message,
    )
    message = re.sub(r"\bAIza[0-9A-Za-z_-]{20,}\b", "[REDACTED]", message)
    return message


def _error_status_code(error: Exception) -> int | None:
    if isinstance(error, genai_errors.APIError):
        return error.code
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code
    return None


def _is_retryable_gemini_error(error: Exception) -> bool:
    if isinstance(error, genai_errors.APIError):
        return error.code in {408, 429} or 500 <= error.code <= 599
    if isinstance(error, httpx.HTTPStatusError):
        code = error.response.status_code
        return code in {408, 429} or 500 <= code <= 599
    return isinstance(
        error,
        (
            httpx.TimeoutException,
            httpx.TransportError,
            TimeoutError,
            ConnectionError,
        ),
    )


def _log_gemini_failure(
    error: Exception,
    *,
    job_id: int,
    image_id: int,
    attempt: int,
    stage: str,
    will_retry: bool,
) -> None:
    error_type = f"{type(error).__module__}.{type(error).__qualname__}"
    logger.warning(
        "Image processing %s failed for job %s image %s "
        "(attempt %s/%s, retryable=%s, status_code=%s, type=%s): %s",
        stage,
        job_id,
        image_id,
        attempt,
        MAX_GEMINI_ATTEMPTS,
        will_retry,
        _error_status_code(error),
        error_type,
        _safe_error_message(error),
    )


def _retry_delay_seconds(attempt: int) -> float:
    return GEMINI_RETRY_BASE_DELAY_SECONDS * (2 ** (attempt - 1))


def read_image_data(image: Image) -> tuple[bytes, str]:
    if not image.local_path:
        raise ImageProcessingError("Image record has no local_path")

    storage_root = IMAGE_STORAGE_DIR.resolve()
    path = Path(image.local_path)
    if not path.is_absolute():
        if path.parts and path.parts[0] == storage_root.name:
            path = storage_root.parent / path
        else:
            path = storage_root / path

    try:
        path = path.resolve(strict=True)
    except OSError as error:
        raise ImageProcessingError("Image file does not exist or is inaccessible") from error

    if not path.is_relative_to(storage_root):
        raise ImageProcessingError("Image path must be inside the image storage directory")
    if not path.is_file():
        raise ImageProcessingError("Image path does not refer to a file")

    mime_type, _ = mimetypes.guess_type(path.name)
    if mime_type not in {"image/jpeg", "image/png", "image/webp", "image/heic", "image/heif"}:
        raise ImageProcessingError("Image file type is not supported")

    try:
        return path.read_bytes(), mime_type
    except OSError as error:
        raise ImageProcessingError("Image file could not be read") from error


def _valid_token_count(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def build_analysis_embedding_text(result: ImageAnalysisResult) -> str:
    sorted_attributes = sorted(
        result.attributes, key=lambda attribute: (attribute.name.casefold(), attribute.name)
    )
    lines = [
        f"Subject: {result.subject}",
        f"Category: {result.category}",
        f"Caption: {result.caption}",
        "Visual attributes:",
        *[
            f"- {attribute.name}: {attribute.value}"
            for attribute in sorted_attributes
        ],
    ]
    return "\n".join(lines)


@lru_cache(maxsize=1)
def load_local_embedding_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(LOCAL_EMBEDDING_MODEL)


def _generate_local_embedding(embedding_text: str) -> list[float]:
    values = load_local_embedding_model().encode(
        embedding_text,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    if getattr(values, "ndim", None) != 1 or len(values) != EMBEDDING_DIMENSION:
        raise ImageProcessingError(
            f"Local embedding model must return {EMBEDDING_DIMENSION} dimensions"
        )
    embedding = [float(component) for component in values]
    if not _is_valid_embedding(embedding):
        raise ImageProcessingError("Local embedding model returned an invalid vector")
    return embedding


def _is_valid_embedding(value: object) -> TypeGuard[list[int | float]]:
    return (
        isinstance(value, list)
        and len(value) == EMBEDDING_DIMENSION
        and all(
            isinstance(component, (int, float))
            and not isinstance(component, bool)
            and math.isfinite(component)
            for component in value
        )
        and any(component != 0 for component in value)
    )


def cosine_similarity(
    query_embedding: object, candidate_embedding: object
) -> float:
    if not _is_valid_embedding(query_embedding) or not _is_valid_embedding(
        candidate_embedding
    ):
        raise ImageProcessingError("Cannot compare invalid or incompatible embeddings")

    query_norm = math.sqrt(sum(component * component for component in query_embedding))
    candidate_norm = math.sqrt(
        sum(component * component for component in candidate_embedding)
    )
    if query_norm == 0 or candidate_norm == 0:
        raise ImageProcessingError("Cannot compare zero-length embeddings")
    dot_product = sum(
        query_component * candidate_component
        for query_component, candidate_component in zip(
            query_embedding, candidate_embedding, strict=True
        )
    )
    return dot_product / (query_norm * candidate_norm)


def _validated_stored_analysis(image: Image) -> ImageAnalysisResult:
    attributes = image.attributes
    if not isinstance(attributes, dict):
        raise ImageProcessingError("Stored image attributes are invalid")
    return ImageAnalysisResult.model_validate(
        {
            "subject": image.subject,
            "category": image.category,
            "attributes": [
                {"name": name, "value": value}
                for name, value in attributes.items()
            ],
            "caption": image.caption,
            "confidence": image.confidence,
        }
    )


def embed_processed_image(image: Image, client: genai.Client | None) -> bool:
    if image.status not in {"completed", "processed"}:
        return False

    expected_model = (
        LOCAL_EMBEDDING_MODEL if EMBEDDING_MODE == "local" else EMBEDDING_MODEL
    )
    if (
        _is_valid_embedding(image.embedding)
        and image.embedding_model == expected_model
    ):
        image.embedding_status = "embedded"
        image.embedding_failure_reason = None
        return False

    validated_analysis = _validated_stored_analysis(image)
    embedding_text = build_analysis_embedding_text(validated_analysis)
    if EMBEDDING_MODE == "local":
        image.embedding = _generate_local_embedding(embedding_text)
        image.embedding_model = LOCAL_EMBEDDING_MODEL
    else:
        if client is None:
            raise GeminiConfigurationError(
                "Gemini client is required for Gemini embeddings"
            )
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=embedding_text,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=EMBEDDING_DIMENSION,
            ),
        )
        if response.embeddings is None or len(response.embeddings) != 1:
            raise ImageProcessingError("Gemini did not return one analysis embedding")

        values = response.embeddings[0].values
        if not _is_valid_embedding(values):
            raise ImageProcessingError("Gemini returned an invalid analysis embedding")
        image.embedding = [float(component) for component in values]
        image.embedding_model = EMBEDDING_MODEL
    image.embedding_status = "embedded"
    image.embedding_failure_reason = None
    return True


def analyze_image(image: Image, client: genai.Client) -> ImageAnalysis:
    image_bytes, mime_type = read_image_data(image)
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[
            IMAGE_ANALYSIS_INSTRUCTION,
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=GEMINI_IMAGE_RESPONSE_SCHEMA,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True
            ),
        ),
    )
    if response.parsed is None:
        raise ImageProcessingError("Gemini did not return a structured analysis")
    parsed_data = (
        response.parsed.model_dump()
        if isinstance(response.parsed, ImageAnalysisResult)
        else response.parsed
    )
    result = ImageAnalysisResult.model_validate(parsed_data)
    usage = response.usage_metadata
    prompt_tokens = (
        _valid_token_count(usage.prompt_token_count) if usage is not None else None
    )
    candidate_tokens = (
        _valid_token_count(usage.candidates_token_count) if usage is not None else None
    )
    thoughts_tokens = (
        _valid_token_count(usage.thoughts_token_count) if usage is not None else None
    )
    tool_use_prompt_tokens = (
        _valid_token_count(usage.tool_use_prompt_token_count)
        if usage is not None
        else None
    )
    total_tokens = (
        _valid_token_count(usage.total_token_count) if usage is not None else None
    )
    estimated_cost_usd = None
    if (
        prompt_tokens is not None
        and candidate_tokens is not None
        and thoughts_tokens is not None
        and GEMINI_INPUT_PRICE_PER_MILLION_TOKENS_USD is not None
        and GEMINI_OUTPUT_PRICE_PER_MILLION_TOKENS_USD is not None
    ):
        input_tokens = prompt_tokens + (tool_use_prompt_tokens or 0)
        output_tokens = candidate_tokens + thoughts_tokens
        estimated_cost_usd = (
            input_tokens * GEMINI_INPUT_PRICE_PER_MILLION_TOKENS_USD
            + output_tokens * GEMINI_OUTPUT_PRICE_PER_MILLION_TOKENS_USD
        ) / 1_000_000
    return ImageAnalysis(
        result=result,
        prompt_tokens=prompt_tokens,
        candidate_tokens=candidate_tokens,
        thoughts_tokens=thoughts_tokens,
        tool_use_prompt_tokens=tool_use_prompt_tokens,
        total_tokens=total_tokens,
        estimated_cost_usd=estimated_cost_usd,
        model=GEMINI_MODEL,
    )


def process_image_job(job_id: int, image_ids: list[int]) -> None:
    try:
        _process_image_job(job_id, image_ids)
    except Exception as error:
        error_type = f"{type(error).__module__}.{type(error).__qualname__}"
        logger.error(
            "Image-processing job %s failed unexpectedly "
            "(status_code=%s, type=%s): %s",
            job_id,
            _error_status_code(error),
            error_type,
            _safe_error_message(error),
        )
        try:
            with SessionLocal() as database:
                job = database.get(BackgroundJob, job_id)
                if job is not None and job.status in {"queued", "running"}:
                    for image_id in image_ids:
                        image = database.get(Image, image_id)
                        if image is not None and image.status in {
                            "pending",
                            "processing",
                        }:
                            image.status = "failed"
                            image.processing_completed_at = datetime.now(UTC)
                            image.failure_reason = _format_failure_reason(error)
                    job.failed_items = max(0, job.total_items - job.processed_items)
                    job.status = "failed"
                    job.completed_at = datetime.now(UTC)
                    database.commit()
        except SQLAlchemyError as cleanup_error:
            logger.error(
                "Could not mark image-processing job %s as failed "
                "(status_code=%s, type=%s): %s",
                job_id,
                _error_status_code(cleanup_error),
                f"{type(cleanup_error).__module__}.{type(cleanup_error).__qualname__}",
                _safe_error_message(cleanup_error),
            )


def _format_failure_reason(error: Exception) -> str:
    status_code = _error_status_code(error)
    status = f" [{status_code}]" if status_code is not None else ""
    return f"{type(error).__name__}{status}: {_safe_error_message(error)}"


def _process_image_job(job_id: int, image_ids: list[int]) -> None:
    with SessionLocal() as database:
        job = database.scalar(
            select(BackgroundJob)
            .where(BackgroundJob.id == job_id)
            .with_for_update()
        )
        if job is None:
            logger.error("Image-processing job %s no longer exists", job_id)
            return
        if job.status != "queued":
            logger.warning(
                "Image-processing job %s was not started because its status is %s",
                job_id,
                job.status,
            )
            return

        offline_metadata: dict[int, OfflineMetadata | OfflineMetadataError] = {}

        if VISION_MODE == "offline":
            image_records = [
                image
                for image_id in image_ids
                if (image := database.get(Image, image_id)) is not None
            ]

            logger.info(
                "Images selected for offline processing: %s",
                [
                    {
                        "id": image.id,
                        "filename": image.filename,
                        "local_path": image.local_path,
                    }
                    for image in image_records
                ],
            )

            offline_metadata, unexpected_files = prepare_offline_metadata(
                image_records
            )

            for path in unexpected_files:
                logger.error(
                    "Offline metadata file %s does not match any registered image",
                    path,
                )

        job.status = "running"
        database.commit()

        client: genai.Client | None = None
        if VISION_MODE == "gemini" or EMBEDDING_MODE == "gemini":
            try:
                client = create_gemini_client()
            except Exception as error:
                completed_at = datetime.now(UTC)
                failure_reason = _format_failure_reason(error)
                for image_id in image_ids:
                    image = database.get(Image, image_id)
                    if image is not None and image.status == "pending":
                        image.status = "failed"
                        image.processing_model = (
                            GEMINI_MODEL if VISION_MODE == "gemini" else None
                        )
                        image.processing_completed_at = completed_at
                        image.failure_reason = failure_reason
                job.status = "failed"
                job.failed_items = job.total_items
                job.completed_at = completed_at
                database.commit()
                logger.error(
                    "Job %s could not create the Gemini client "
                    "(status_code=%s, type=%s): %s",
                    job_id,
                    _error_status_code(error),
                    f"{type(error).__module__}.{type(error).__qualname__}",
                    _safe_error_message(error),
                )
                return

        for image_id in image_ids:
            image = database.scalar(
                select(Image)
                .where(Image.id == image_id, Image.status == "pending")
                .with_for_update(skip_locked=True)
            )
            if image is None:
                logger.warning(
                    "Job %s skipped image record %s because it is missing, "
                    "already claimed, or no longer pending",
                    job_id,
                    image_id,
                )
                job.failed_items += 1
                database.commit()
                continue

            image.status = "processing"
            image.processing_model = GEMINI_MODEL if VISION_MODE == "gemini" else None
            image.processing_completed_at = None
            image.failure_reason = None
            image.embedding_failure_reason = None
            image.embedding = None
            image.embedding_model = None
            image.embedding_status = "not_started"
            database.commit()

            succeeded = False
            stage = "analysis"
            last_error: Exception | None = None
            for attempt in range(1, MAX_GEMINI_ATTEMPTS + 1):
                image = database.get(Image, image_id)
                if image is None or image.status != "processing":
                    last_error = ImageRecordUnavailable(
                        f"Image record {image_id} is missing or no longer processing"
                    )
                    break

                stage = "analysis"
                image.processing_attempt_count += 1
                image.processing_model = (
                    GEMINI_MODEL if VISION_MODE == "gemini" else None
                )
                database.commit()
                try:
                    if VISION_MODE == "offline":
                        offline_record = offline_metadata.get(image_id)
                        if isinstance(offline_record, OfflineMetadataError):
                            raise offline_record
                        if offline_record is None:
                            raise ImageRecordUnavailable(
                                f"No offline metadata was prepared for image {image_id}"
                            )
                        analysis: ImageAnalysis | OfflineMetadata = offline_record
                    else:
                        if client is None:
                            raise GeminiConfigurationError(
                                "Gemini client is required for Gemini vision mode"
                            )
                        analysis = analyze_image(image, client)
                    result = analysis.result
                    image.processing_model = analysis.model
                    image.metadata_source = analysis.metadata_source
                    image.subject = result.subject
                    image.category = result.category
                    image.attributes = {
                        attribute.name: attribute.value
                        for attribute in result.attributes
                    }
                    image.caption = result.caption
                    image.confidence = result.confidence
                    image.prompt_tokens = getattr(analysis, "prompt_tokens", None)
                    image.candidate_tokens = getattr(analysis, "candidate_tokens", None)
                    image.thoughts_tokens = getattr(analysis, "thoughts_tokens", None)
                    image.tool_use_prompt_tokens = getattr(
                        analysis, "tool_use_prompt_tokens", None
                    )
                    image.total_tokens = getattr(analysis, "total_tokens", None)
                    image.estimated_cost_usd = getattr(
                        analysis, "estimated_cost_usd", None
                    )
                    image.status = "completed"
                    stage = "embedding"
                    embed_processed_image(image, client)
                    if image.embedding_status != "embedded":
                        raise ImageProcessingError(
                            "Selected embedding backend did not produce a valid "
                            "image embedding"
                        )
                    image.processing_completed_at = datetime.now(UTC)
                    image.failure_reason = None
                    job.processed_items += 1
                    database.commit()
                    succeeded = True
                    break
                except SQLAlchemyError:
                    database.rollback()
                    raise
                except Exception as error:
                    database.rollback()
                    last_error = error
                    will_retry = (
                        _is_retryable_gemini_error(error)
                        and attempt < MAX_GEMINI_ATTEMPTS
                    )
                    _log_gemini_failure(
                        error,
                        job_id=job_id,
                        image_id=image_id,
                        attempt=attempt,
                        stage=stage,
                        will_retry=will_retry,
                    )
                    if not will_retry:
                        break
                    time.sleep(_retry_delay_seconds(attempt))

            if not succeeded:
                image = database.get(Image, image_id)
                if image is not None and image.status == "processing":
                    image.status = "failed"
                    image.processing_completed_at = datetime.now(UTC)
                    if last_error is not None:
                        image.failure_reason = _format_failure_reason(last_error)
                    if stage == "embedding":
                        image.embedding_status = "failed"
                        if last_error is not None:
                            image.embedding_failure_reason = _format_failure_reason(
                                last_error
                            )
                job.failed_items += 1
                database.commit()

        job.status = "completed"
        job.completed_at = datetime.now(UTC)
        database.commit()


def save_record(database: Session, record: Image | Post) -> None:
    try:
        database.add(record)
        database.commit()
        database.refresh(record)
    except SQLAlchemyError as error:
        database.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation failed",
        ) from error


@router.post(
    "/images", response_model=ImageResponse, status_code=status.HTTP_201_CREATED
)
def create_image(image: ImageCreate, database: Session = Depends(get_db)) -> Image:
    record = Image(**image.model_dump())
    save_record(database, record)
    return record


@router.get("/images", response_model=list[ImageResponse])
def list_images(
    status_filter: Literal[
        "pending", "processing", "completed", "processed", "flagged", "failed"
    ] | None = Query(default=None, alias="status"),
    category: str | None = Query(default=None, min_length=1, max_length=255),
    search: str | None = Query(default=None, min_length=1, max_length=255),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    database: Session = Depends(get_db),
) -> list[Image]:
    statement = select(Image).order_by(Image.id)
    if status_filter is not None:
        statement = statement.where(Image.status == status_filter)
    if category is not None:
        statement = statement.where(func.lower(Image.category) == category.casefold())
    if search is not None:
        escaped_search = (
            search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        )
        pattern = f"%{escaped_search}%"
        statement = statement.where(
            Image.filename.ilike(pattern, escape="\\")
            | Image.local_path.ilike(pattern, escape="\\")
        )
    statement = statement.limit(limit).offset(offset)

    try:
        return list(database.scalars(statement).all())
    except SQLAlchemyError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation failed",
        ) from error


@router.get("/images/{image_id}", response_model=ImageResponse)
def get_image(image_id: int, database: Session = Depends(get_db)) -> Image:
    try:
        image = database.get(Image, image_id)
    except SQLAlchemyError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation failed",
        ) from error

    if image is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Image metadata not found",
        )
    return image


@router.get(
    "/images/{image_id}/similar",
    response_model=MatchResponse,
)
def find_similar_images(
    image_id: int,
    limit: int = Query(default=10, ge=1, le=50),
    database: Session = Depends(get_db),
) -> MatchResponse:
    try:
        source = database.get(Image, image_id)
        if source is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Image metadata not found",
            )
        if (
            source.status not in {"completed", "processed"}
            or source.embedding_status != "embedded"
            or source.embedding_model is None
            or not _is_valid_embedding(source.embedding)
        ):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Image does not have a valid embedding",
            )

        rows = database.execute(
            text(
                """
                SELECT
                    candidate.id AS image_id,
                    candidate.filename,
                    candidate.local_path,
                    candidate.category,
                    candidate.status,
                    candidate.subject,
                    candidate.caption,
                    candidate.confidence,
                    candidate.attributes,
                    SUM(
                        source.embedding[dimensions.position]
                        * candidate.embedding[dimensions.position]
                    ) / NULLIF(
                        SQRT(
                            SUM(POWER(source.embedding[dimensions.position], 2))
                            * SUM(POWER(candidate.embedding[dimensions.position], 2))
                        ),
                        0
                    ) AS similarity
                FROM images AS source
                JOIN images AS candidate
                    ON candidate.id != source.id
                CROSS JOIN LATERAL generate_series(1, 768)
                    AS dimensions(position)
                WHERE source.id = :image_id
                    AND source.status IN ('completed', 'processed')
                    AND source.embedding_status = 'embedded'
                    AND source.embedding_model IS NOT NULL
                    AND source.embedding IS NOT NULL
                    AND array_ndims(source.embedding) = 1
                    AND cardinality(source.embedding) = 768
                    AND candidate.status IN ('completed', 'processed')
                    AND candidate.embedding_status = 'embedded'
                    AND candidate.embedding_model = source.embedding_model
                    AND candidate.embedding IS NOT NULL
                    AND array_ndims(candidate.embedding) = 1
                    AND cardinality(candidate.embedding) = 768
                    AND NOT EXISTS (
                        SELECT 1
                        FROM unnest(candidate.embedding) AS components(value)
                        WHERE components.value::text IN ('NaN', 'Infinity', '-Infinity')
                    )
                GROUP BY
                    candidate.id,
                    candidate.filename,
                    candidate.local_path,
                    candidate.category,
                    candidate.status,
                    candidate.subject,
                    candidate.caption,
                    candidate.confidence,
                    candidate.attributes
                HAVING NULLIF(
                    SQRT(
                        SUM(POWER(source.embedding[dimensions.position], 2))
                        * SUM(POWER(candidate.embedding[dimensions.position], 2))
                    ),
                    0
                ) IS NOT NULL
                ORDER BY similarity DESC, candidate.id
                LIMIT :limit
                """
            ),
            {"image_id": image_id, "limit": limit},
        ).mappings()

        results = []
        for row in rows:
            sim = float(row["similarity"])
            guard = evaluate_match_guard(
                target=source,
                candidate_category=row["category"],
                candidate_subject=row["subject"],
                candidate_caption=row["caption"],
                candidate_attributes=row["attributes"],
                candidate_confidence=row["confidence"],
                candidate_status=row["status"],
                similarity=sim,
            )
            results.append(
                SimilarImageResponse(
                    image_id=row["image_id"],
                    filename=row["filename"],
                    local_path=row["local_path"],
                    category=row["category"],
                    status=row["status"],
                    similarity=sim,
                    subject=row["subject"],
                    caption=row["caption"],
                    accepted=guard.accepted,
                    rejection_reason=guard.rejection_reason,
                    explanation=guard.explanation,
                )
            )
        return build_match_response(results)
    except HTTPException:
        raise
    except SQLAlchemyError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not search for similar images",
        ) from error


@router.post(
    "/jobs/image-processing",
    response_model=JobResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def start_image_processing_job(
    background_tasks: BackgroundTasks,
    request: JobStartRequest | None = None,
    database: Session = Depends(get_db),
) -> BackgroundJob:
    try:
        database.execute(select(func.pg_advisory_xact_lock(0x46524B)))
        active_job_id = database.scalar(
            select(BackgroundJob.id)
            .where(BackgroundJob.status.in_(("queued", "running")))
            .limit(1)
        )
        if active_job_id is not None:
            database.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An image-processing job is already queued or running",
            )

        default_filenames = {
            "cat_1.jpg",
            "cat_2.jpg",
            "Dog_1.jpg",
            "dog_2.jpg",
            "fox_1.jpg",
            "fox_2.jpg",
            "wolf_1.jpg",
            "wolf_2.jpg",
        }
        if request is not None and request.image_ids is not None:
            requested_ids = request.image_ids
            selected_images = [
                image
                for image_id in requested_ids
                if (image := database.get(Image, image_id)) is not None
            ]
            missing_ids = set(requested_ids) - {image.id for image in selected_images}
            if missing_ids:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Unknown image IDs: {sorted(missing_ids)}",
                )
            invalid_images = [
                image.id
                for image in selected_images
                if VISION_MODE == "offline" and not has_offline_metadata_file(image)
            ]
            if invalid_images:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Selected images have no usable offline metadata: {invalid_images}",
                )
            image_ids = [image.id for image in selected_images]
        else:
            pending_images = list(
                database.scalars(
                    select(Image).where(Image.status == "pending").order_by(Image.id)
                ).all()
            )
            image_ids = [
                image.id
                for image in pending_images
                if image.filename in default_filenames
                and (VISION_MODE != "offline" or has_offline_metadata_file(image))
            ]
        job = BackgroundJob(
            job_type="image_processing",
            status="queued",
            total_items=len(image_ids),
        )
        database.add(job)
        database.commit()
        database.refresh(job)
    except SQLAlchemyError as error:
        database.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not create image-processing job",
        ) from error

    background_tasks.add_task(process_image_job, job.id, image_ids)
    return job


@router.get("/jobs/{job_id}", response_model=JobResponse)
def get_job(job_id: int, database: Session = Depends(get_db)) -> BackgroundJob:
    try:
        job = database.get(BackgroundJob, job_id)
    except SQLAlchemyError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not retrieve job status",
        ) from error

    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found",
        )
    return job


@router.post("/posts", response_model=PostResponse, status_code=status.HTTP_201_CREATED)
def create_post(post: PostCreate, database: Session = Depends(get_db)) -> Post:
    record = Post(title=post.title, content=post.content)
    embedding = _generate_post_embedding_or_raise(record)
    record.embedding = embedding
    record.embedding_model = (
        LOCAL_EMBEDDING_MODEL if EMBEDDING_MODE == "local" else EMBEDDING_MODEL
    )
    save_record(database, record)
    return record


@router.get("/posts", response_model=list[PostResponse])
def list_posts(database: Session = Depends(get_db)) -> list[Post]:
    try:
        return list(database.scalars(select(Post).order_by(Post.id)).all())
    except SQLAlchemyError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation failed",
        ) from error


@router.get("/posts/{post_id}", response_model=PostResponse)
def get_post(post_id: int, database: Session = Depends(get_db)) -> Post:
    try:
        post = database.get(Post, post_id)
    except SQLAlchemyError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation failed",
        ) from error

    if post is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Post not found",
        )
    return post


@router.delete("/posts/{post_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_post(post_id: int, database: Session = Depends(get_db)) -> None:
    try:
        post = database.get(Post, post_id)
        if post is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Post not found",
            )
        database.delete(post)
        database.commit()
    except SQLAlchemyError as error:
        database.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation failed",
        ) from error


def generate_post_embedding(post: Post) -> list[float]:
    post_text = f"{post.title}\n{post.content}"
    if EMBEDDING_MODE == "local":
        return _generate_local_embedding(post_text)

    client = create_gemini_client()
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=post_text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=EMBEDDING_DIMENSION,
        ),
    )
    if response.embeddings is None or len(response.embeddings) != 1:
        raise ImageProcessingError("Gemini did not return one post embedding")
    values = response.embeddings[0].values
    if not _is_valid_embedding(values):
        raise ImageProcessingError("Gemini returned an invalid post embedding")
    return [float(component) for component in values]


def _generate_post_embedding_or_raise(post: Post) -> list[float]:
    try:
        embedding = generate_post_embedding(post)
    except Exception as error:
        logger.error(
            "Could not generate an embedding for post "
            "(status_code=%s, type=%s): %s",
            _error_status_code(error),
            f"{type(error).__module__}.{type(error).__qualname__}",
            _safe_error_message(error),
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not generate a post embedding",
        ) from error

    if not _is_valid_embedding(embedding):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Embedding model returned an invalid post embedding",
        )
    return [float(component) for component in embedding]


def _get_or_create_post_embedding(post: Post, database: Session) -> list[float]:
    expected_model = (
        LOCAL_EMBEDDING_MODEL if EMBEDDING_MODE == "local" else EMBEDDING_MODEL
    )
    if post.embedding is not None:
        if post.embedding_model != expected_model:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Post embedding uses an incompatible embedding model",
            )
        if not _is_valid_embedding(post.embedding):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Post embedding is invalid or does not have 768 dimensions",
            )
        return [float(component) for component in post.embedding]

    embedding = _generate_post_embedding_or_raise(post)
    post.embedding = embedding
    post.embedding_model = expected_model
    try:
        database.commit()
    except SQLAlchemyError as error:
        database.rollback()
        logger.error(
            "Could not persist an embedding for post %s: %s",
            post.id,
            _safe_error_message(error),
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not persist the post embedding",
        ) from error
    return embedding


@router.get(
    "/posts/{post_id}/images",
    response_model=MatchResponse,
)
def match_post_images(
    post_id: int,
    limit: int = Query(default=5, ge=1, le=50),
    database: Session = Depends(get_db),
) -> MatchResponse:
    try:
        post = database.get(Post, post_id)
        if post is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Post not found",
            )

        post_embedding: list[float]
        try:
            post_embedding = _get_or_create_post_embedding(post, database)
        except HTTPException:
            raise

        candidates = list(
            database.scalars(
                select(Image)
                .where(
                    Image.status.in_(("completed", "processed")),
                    Image.embedding_status == "embedded",
                    Image.embedding_model
                    == (
                        LOCAL_EMBEDDING_MODEL
                        if EMBEDDING_MODE == "local"
                        else EMBEDDING_MODEL
                    ),
                    Image.embedding.is_not(None),
                )
                .order_by(Image.id)
            ).all()
        )

        expected_model = (
            LOCAL_EMBEDDING_MODEL if EMBEDDING_MODE == "local" else EMBEDDING_MODEL
        )
        scored: list[tuple[float, Image]] = []
        for cand in candidates:
            candidate_embedding = cand.embedding
            if (
                cand.status not in {"completed", "processed"}
                or cand.embedding_status != "embedded"
                or cand.embedding_model != expected_model
                or not _is_valid_embedding(candidate_embedding)
            ):
                continue
            try:
                similarity = cosine_similarity(post_embedding, candidate_embedding)
            except ImageProcessingError as error:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=f"Image {cand.id} has an invalid embedding",
                ) from error
            scored.append((similarity, cand))

        scored.sort(key=lambda item: (-item[0], item[1].id))
        scored = scored[:limit]

        results = []
        suggestions_persisted = False
        for sim, cand in scored:
            guard = evaluate_match_guard(
                target=post,
                candidate=cand,
                similarity=sim,
            )
            if hasattr(database, "scalar") and hasattr(database, "add"):
                try:
                    suggestion = database.scalar(
                        select(Suggestion).where(
                            Suggestion.post_id == post.id,
                            Suggestion.image_id == cand.id,
                        )
                    )
                    if suggestion is None:
                        suggestion = Suggestion(
                            post_id=post.id,
                            image_id=cand.id,
                        )
                        database.add(suggestion)
                    suggestion.similarity_score = sim
                    suggestion.accepted = guard.accepted
                    suggestion.reason = guard.rejection_reason
                    suggestions_persisted = True
                except SQLAlchemyError as error:
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail="Could not persist suggestion",
                    ) from error
            results.append(
                SimilarImageResponse(
                    image_id=cand.id,
                    filename=cand.filename,
                    local_path=cand.local_path,
                    category=cand.category,
                    status=cand.status,
                    similarity=sim,
                    subject=cand.subject,
                    caption=cand.caption,
                    accepted=guard.accepted,
                    rejection_reason=guard.rejection_reason,
                    explanation=guard.explanation,
                )
            )
        if suggestions_persisted:
            try:
                database.commit()
            except SQLAlchemyError as error:
                database.rollback()
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Could not persist suggestions",
                ) from error
        return build_match_response(results)
    except HTTPException:
        raise
    except SQLAlchemyError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation failed",
        ) from error


@router.patch(
    "/posts/{post_id}/images/{image_id}/review",
    response_model=SuggestionResponse,
)
def review_suggestion(
    post_id: int,
    image_id: int,
    review: SuggestionReview,
    database: Session = Depends(get_db),
) -> Suggestion:
    suggestion = database.scalar(
        select(Suggestion).where(
            Suggestion.post_id == post_id,
            Suggestion.image_id == image_id,
        )
    )
    if suggestion is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Suggestion not found",
        )
    suggestion.decision = review.decision
    try:
        database.commit()
        database.refresh(suggestion)
    except SQLAlchemyError as error:
        database.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not persist suggestion review",
        ) from error
    return suggestion


@router.get(
    "/posts/{post_id}/images/force",
    response_model=MatchResponse,
)
def force_match_post_image(
    post_id: int,
    image_id: int = Query(...),
    database: Session = Depends(get_db),
) -> MatchResponse:
    try:
        post = database.get(Post, post_id)
        if post is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Post not found",
            )
        image = database.get(Image, image_id)
        if image is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Image not found",
            )

        expected_model = (
            LOCAL_EMBEDDING_MODEL if EMBEDDING_MODE == "local" else EMBEDDING_MODEL
        )
        if (
            image.status not in {"completed", "processed"}
            or image.embedding_status != "embedded"
            or image.embedding_model != expected_model
        ):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Image does not have a compatible embedding",
            )
        try:
            post_embedding = _get_or_create_post_embedding(post, database)
            similarity = cosine_similarity(post_embedding, image.embedding)
        except HTTPException:
            raise
        except Exception as error:
            logger.error(
                "Could not score post %s against image %s "
                "(status_code=%s, type=%s): %s",
                post_id,
                image_id,
                _error_status_code(error),
                f"{type(error).__module__}.{type(error).__qualname__}",
                _safe_error_message(error),
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Could not calculate a valid similarity score",
            ) from error

        guard = evaluate_match_guard(
            target=post,
            candidate=image,
            similarity=similarity,
        )
        return build_match_response(
            [
                SimilarImageResponse(
                    image_id=image.id,
                    filename=image.filename,
                    local_path=image.local_path,
                    category=image.category,
                    status=image.status,
                    similarity=similarity,
                    subject=image.subject,
                    caption=image.caption,
                    accepted=guard.accepted,
                    rejection_reason=guard.rejection_reason,
                    explanation=guard.explanation,
                )
            ]
        )
    except HTTPException:
        raise
    except SQLAlchemyError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database operation failed",
        ) from error
