from collections.abc import Sequence
from pathlib import Path

from sqlalchemy import func, select

from src.config import IMAGE_STORAGE_DIR
from src.database import SessionLocal
from src.models import Image

IMAGE_ROOT = IMAGE_STORAGE_DIR
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
EXPECTED_IMAGE_COUNT = 41
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _has_valid_image_signature(path: Path) -> bool:
    try:
        with path.open("rb") as image_file:
            header = image_file.read(8)
    except OSError:
        return False

    if path.suffix.lower() in {".jpg", ".jpeg"}:
        return header.startswith(b"\xff\xd8\xff")
    return path.suffix.lower() == ".png" and header == _PNG_SIGNATURE


def discover_image_files() -> list[Path]:
    if not IMAGE_ROOT.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {IMAGE_ROOT}")

    image_files = sorted(
        (
            path
            for path in IMAGE_ROOT.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: path.as_posix().casefold(),
    )
    if not image_files:
        raise RuntimeError(f"No supported images found in {IMAGE_ROOT}")
    if len(image_files) != EXPECTED_IMAGE_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_IMAGE_COUNT} images in {IMAGE_ROOT}, "
            f"found {len(image_files)}"
        )
    if any(not _has_valid_image_signature(path) for path in image_files):
        raise RuntimeError(f"An image file in {IMAGE_ROOT} is invalid or unreadable")

    relative_paths = [
        path.relative_to(IMAGE_ROOT).as_posix().casefold() for path in image_files
    ]
    if len(relative_paths) != len(set(relative_paths)):
        raise RuntimeError(f"Duplicate image paths found in {IMAGE_ROOT}")
    return image_files


def ensure_registered_images(
    image_files: Sequence[Path] | None = None,
) -> tuple[int, int, int]:
    discovered_files = (
        list(image_files) if image_files is not None else discover_image_files()
    )
    if not discovered_files:
        raise RuntimeError(f"No supported images found in {IMAGE_ROOT}")
    if len(discovered_files) != EXPECTED_IMAGE_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_IMAGE_COUNT} images in {IMAGE_ROOT}, "
            f"found {len(discovered_files)}"
        )
    if any(
        not path.is_file()
        or path.suffix.lower() not in IMAGE_EXTENSIONS
        or not _has_valid_image_signature(path)
        for path in discovered_files
    ):
        raise RuntimeError(f"An image file in {IMAGE_ROOT} is missing or invalid")

    relative_paths = [
        path.relative_to(IMAGE_ROOT).as_posix().casefold()
        for path in discovered_files
    ]
    if len(relative_paths) != len(set(relative_paths)):
        raise RuntimeError(f"Duplicate image paths found in {IMAGE_ROOT}")

    database = SessionLocal()
    try:
        database.execute(select(func.pg_advisory_xact_lock(0x46524B)))
        stored_paths = list(database.scalars(select(Image.local_path)).all())
        if any(
            not isinstance(local_path, str) or not local_path.strip()
            for local_path in stored_paths
        ):
            raise RuntimeError(
                "Existing image records contain an empty local path; registration "
                "was stopped without modifying the database"
            )
        normalized_paths = [
            local_path.replace("\\", "/").casefold() for local_path in stored_paths
        ]
        if len(normalized_paths) != len(set(normalized_paths)):
            raise RuntimeError(
                "Existing image records contain duplicate local paths; registration "
                "was stopped without modifying the database"
            )
        current_paths = {path.casefold() for path in relative_paths}
        unexpected_paths = set(normalized_paths) - current_paths
        if unexpected_paths:
            raise RuntimeError(
                "Existing image records do not match the current 41-image corpus; "
                "registration was stopped without modifying the database"
            )
        existing_paths = set(normalized_paths)
        missing_images = []
        for path in discovered_files:
            local_path = path.relative_to(IMAGE_ROOT).as_posix()
            if local_path.casefold() in existing_paths:
                continue
            missing_images.append(
                Image(
                    filename=path.name,
                    local_path=local_path,
                    category=path.parent.name,
                    status="pending",
                    source_url=None,
                )
            )
        if missing_images:
            database.add_all(missing_images)
        database.commit()
    except Exception:
        database.rollback()
        raise
    finally:
        database.close()

    scanned = len(discovered_files)
    registered = len(missing_images)
    skipped = scanned - registered
    return scanned, registered, skipped


def main() -> None:
    scanned, registered, skipped = ensure_registered_images()
    print(f"scanned: {scanned}")
    print(f"registered: {registered}")
    print(f"skipped: {skipped}")


if __name__ == "__main__":
    main()
