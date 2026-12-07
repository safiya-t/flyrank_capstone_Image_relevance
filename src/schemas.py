from datetime import datetime
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RootResponse(BaseModel):
    message: str


class HealthResponse(BaseModel):
    status: str


class ImageCreate(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    source_url: str = Field(min_length=1, max_length=2048)
    local_path: str | None = Field(default=None, max_length=2048)
    status: Literal[
        "pending", "completed", "processed", "flagged", "failed"
    ] = "pending"
    subject: str | None = Field(default=None, max_length=255)
    category: str | None = Field(default=None, max_length=255)
    attributes: dict[str, object] = Field(default_factory=dict)
    caption: str | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)

    @field_validator("filename", "source_url")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value

    @field_validator("source_url")
    @classmethod
    def require_http_url(cls, value: str) -> str:
        parsed_url = urlsplit(value)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.hostname:
            raise ValueError("source_url must be an HTTP or HTTPS URL")
        return value


class ImageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    source_url: str | None
    local_path: str | None
    status: str
    subject: str | None
    category: str | None
    attributes: dict[str, object]
    embedding_model: str | None
    embedding_status: Literal["not_started", "embedded", "failed"]
    embedding_failure_reason: str | None
    caption: str | None
    confidence: float | None
    low_confidence: bool
    processing_attempt_count: int
    processing_completed_at: datetime | None
    processing_model: str | None
    metadata_source: str | None
    failure_reason: str | None
    prompt_tokens: int | None
    candidate_tokens: int | None
    thoughts_tokens: int | None
    tool_use_prompt_tokens: int | None
    total_tokens: int | None
    estimated_cost_usd: float | None
    created_at: datetime
    updated_at: datetime


class SimilarImageResponse(BaseModel):
    image_id: int
    filename: str
    local_path: str | None
    category: str | None
    status: str
    similarity: float = Field(ge=-1, le=1)
    subject: str | None
    caption: str | None
    accepted: bool
    rejection_reason: str | None = None
    explanation: str | None = None


class MatchSuggestion(BaseModel):
    image_id: int
    filename: str
    path: str | None
    similarity_score: float = Field(ge=-1, le=1)
    accepted: bool
    reason: str | None = None


class MatchResponse(BaseModel):
    status: Literal["matched", "no_match"]
    suggestions: list[MatchSuggestion]
    reason: str | None = None


class ImageAnalysisResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    subject: str = Field(min_length=1, max_length=255)
    category: str = Field(min_length=1, max_length=255)
    attributes: list["ImageAttribute"]
    caption: str = Field(min_length=1)
    confidence: float | None = Field(default=None, ge=0, le=1)

    @field_validator("confidence", mode="before")
    @classmethod
    def require_numeric_confidence(cls, value: object) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("confidence must be a number")
        if not 0 <= value <= 1:
            raise ValueError("confidence must be between 0 and 1")
        return float(value)

    @field_validator("subject", "category", "caption")
    @classmethod
    def reject_blank_analysis_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value

    @field_validator("attributes")
    @classmethod
    def reject_duplicate_attribute_names(
        cls, value: list["ImageAttribute"]
    ) -> list["ImageAttribute"]:
        names = [attribute.name.casefold() for attribute in value]
        if len(names) != len(set(names)):
            raise ValueError("attribute names must be unique")
        return value


class ImageAttribute(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: str = Field(min_length=1, max_length=100)
    value: str = Field(min_length=1, max_length=255)

    @field_validator("name", "value")
    @classmethod
    def reject_blank_attribute_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value


class JobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    job_type: str
    status: Literal["queued", "running", "completed", "failed"]
    total_items: int
    processed_items: int
    failed_items: int
    created_at: datetime
    completed_at: datetime | None


class PostCreate(BaseModel):
    title: str = Field(default="Untitled", min_length=1, max_length=255)
    content: str = Field(min_length=1)

    @field_validator("title", "content")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value


class PostResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    content: str
    created_at: datetime


class JobStartRequest(BaseModel):
    image_ids: list[int] | None = None

    @field_validator("image_ids")
    @classmethod
    def validate_image_ids(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("image_ids must not be an empty list")
        if len(value) != len(set(value)):
            raise ValueError("image_ids must not contain duplicates")
        if any(image_id < 1 for image_id in value):
            raise ValueError("image_ids must contain positive IDs")
        return value


class SuggestionReview(BaseModel):
    decision: Literal["approved", "rejected"]


class SuggestionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    post_id: int
    image_id: int
    similarity_score: float
    accepted: bool
    reason: str | None
    decision: str | None
