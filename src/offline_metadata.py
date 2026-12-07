import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.config import METADATA_DIR
from src.schemas import ImageAnalysisResult


class OfflineMetadataError(Exception):
    pass


class MetadataFileNotFound(OfflineMetadataError):
    pass


class InvalidMetadataJSON(OfflineMetadataError):
    pass


class MetadataSchemaError(OfflineMetadataError):
    pass


class MetadataFilenameMismatch(OfflineMetadataError):
    pass


@dataclass(frozen=True)
class OfflineMetadata:
    result: ImageAnalysisResult
    model: str | None
    metadata_source: str | None


def _metadata_path(image: object, metadata_dir: Path) -> Path:
    local_path = getattr(image, "local_path", None)
    filename = getattr(image, "filename", None)
    relative_path = Path(local_path or filename or "")
    if (
        not relative_path.name
        or relative_path.is_absolute()
        or ".." in relative_path.parts
    ):
        raise MetadataSchemaError("Image record has an invalid local path")

    expected_path = (metadata_dir / relative_path.with_suffix(".json")).resolve()
    if not expected_path.is_relative_to(metadata_dir.resolve()):
        raise MetadataSchemaError("Metadata path must be inside the metadata directory")
    return expected_path


def _string_list(value: Any, name: str) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise MetadataSchemaError(f"{name} must be a list of non-empty strings")
    return [item.strip() for item in value]


def _normalize_metadata(data: object, expected_filename: str) -> OfflineMetadata:
    if not isinstance(data, dict):
        raise MetadataSchemaError("Metadata JSON must contain one object")

    allowed_keys = {
        "image_filename",
        "filename",
        "subject",
        "category",
        "attributes",
        "caption",
        "description",
        "confidence",
        "objects",
        "tags",
        "metadata_source",
        "model",
    }
    unexpected_keys = set(data) - allowed_keys
    if unexpected_keys:
        raise MetadataSchemaError(
            f"Unsupported metadata fields: {', '.join(sorted(unexpected_keys))}"
        )

    if (
        "image_filename" in data
        and "filename" in data
        and data["image_filename"] != data["filename"]
    ):
        raise MetadataFilenameMismatch("image_filename and filename do not match")
    filename = data.get("image_filename", data.get("filename"))
    if not isinstance(filename, str) or filename != expected_filename:
        raise MetadataFilenameMismatch(
            f"Metadata filename must exactly match {expected_filename!r}"
        )

    category = data.get("category")
    caption = data.get("caption", data.get("description"))
    subject = data.get("subject")

    objects = data.get("objects")
    if subject is None and objects is not None:
        object_names = _string_list(objects, "objects")
        if object_names:
            subject = object_names[0]

    attributes = data.get("attributes")
    tags = data.get("tags")
    if attributes is None:
        attributes = []
        if tags is not None:
            attributes.extend(
                {"name": f"tag_{index}", "value": tag}
                for index, tag in enumerate(_string_list(tags, "tags"), start=1)
            )
        if objects is not None:
            attributes.extend(
                {"name": f"object_{index}", "value": item}
                for index, item in enumerate(_string_list(objects, "objects"), start=1)
            )
    elif isinstance(attributes, dict):
        attributes = [
            {"name": name, "value": value} for name, value in attributes.items()
        ]
    elif isinstance(attributes, list) and all(
        isinstance(attribute, str) for attribute in attributes
    ):
        attributes = [
            {"name": f"attribute_{index}", "value": attribute}
            for index, attribute in enumerate(attributes, start=1)
        ]

    try:
        result = ImageAnalysisResult.model_validate(
            {
                "subject": subject,
                "category": category,
                "attributes": attributes,
                "caption": caption,
                "confidence": data.get("confidence"),
            }
        )
    except (ValidationError, TypeError) as error:
        raise MetadataSchemaError(f"Invalid metadata structure: {error}") from error

    model = data.get("model")
    metadata_source = data.get("metadata_source")
    if model is not None and (
        not isinstance(model, str) or not model.strip() or len(model.strip()) > 100
    ):
        raise MetadataSchemaError(
            "model must be a non-empty string up to 100 characters"
        )
    if metadata_source is not None and (
        not isinstance(metadata_source, str)
        or not metadata_source.strip()
        or len(metadata_source.strip()) > 100
    ):
        raise MetadataSchemaError(
            "metadata_source must be a non-empty string up to 100 characters"
        )

    return OfflineMetadata(
        result=result,
        model=model.strip() if model else None,
        metadata_source=metadata_source.strip() if metadata_source else None,
    )


def load_offline_metadata(
    image: object, metadata_dir: Path | None = None
) -> OfflineMetadata:
    root = (metadata_dir or METADATA_DIR).resolve()
    path = _metadata_path(image, root)
    try:
        raw_json = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise InvalidMetadataJSON(
            f"Metadata file {path.name} is not valid UTF-8"
        ) from error
    except FileNotFoundError as error:
        raise MetadataFileNotFound(f"Metadata file not found: {path.name}") from error
    except OSError as error:
        raise OfflineMetadataError(f"Could not read metadata file {path.name}") from error

    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as error:
        raise InvalidMetadataJSON(
            f"Invalid JSON in metadata file {path.name}: {error.msg}"
        ) from error

    return _normalize_metadata(data, getattr(image, "filename", path.stem))


def has_offline_metadata_file(
    image: object, metadata_dir: Path | None = None
) -> bool:
    root = (metadata_dir or METADATA_DIR).resolve()
    try:
        return _metadata_path(image, root).is_file()
    except OfflineMetadataError:
        return False


def prepare_offline_metadata(
    images: list[object], metadata_dir: Path | None = None
) -> tuple[dict[int, OfflineMetadata | OfflineMetadataError], list[str]]:
    root = (metadata_dir or METADATA_DIR).resolve()
    expected_paths: dict[str, list[object]] = {}
    for image in images:
        image_id = getattr(image, "id", None)
        path = _metadata_path(image, root)
        expected_paths.setdefault(str(path).casefold(), []).append(image)

    prepared: dict[int, OfflineMetadata | OfflineMetadataError] = {}
    for image in images:
        image_id = getattr(image, "id", None)
        if not isinstance(image_id, int):
            raise MetadataSchemaError("Image record has an invalid database ID")

        path_key = str(_metadata_path(image, root)).casefold()
        if len(expected_paths[path_key]) > 1:
            prepared[image_id] = MetadataSchemaError(
                "Multiple image records map to the same metadata file"
            )
            continue
        try:
            prepared[image_id] = load_offline_metadata(image, root)
        except OfflineMetadataError as error:
            prepared[image_id] = error

    actual_json_files = (
        [
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() == ".json"
        ]
        if root.is_dir()
        else []
    )
    expected_keys = set(expected_paths)
    actual_by_key: dict[str, list[Path]] = {}
    for path in actual_json_files:
        actual_by_key.setdefault(str(path.resolve()).casefold(), []).append(path)

    for image in images:
        image_id = getattr(image, "id", None)
        path_key = str(_metadata_path(image, root)).casefold()
        if len(actual_by_key.get(path_key, [])) > 1:
            prepared[image_id] = MetadataSchemaError(
                "Multiple metadata files map to the same image"
            )

    unexpected_files = [
        str(path.relative_to(root))
        for path in actual_json_files
        if str(path.resolve()).casefold() not in expected_keys
    ]
    return prepared, unexpected_files
