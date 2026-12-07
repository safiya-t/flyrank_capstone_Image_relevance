import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.api import router
from src.config import EMBEDDING_MODE, IMAGE_STORAGE_DIR, METADATA_DIR, VISION_MODE
from src.database import create_tables
from src.register_images import discover_image_files, ensure_registered_images

RESULTS_PAGE = Path(__file__).resolve().parent / "static" / "results.html"
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    logger.info(
        "Image processing modes: vision=%s, embeddings=%s, metadata_dir=%s",
        VISION_MODE,
        EMBEDDING_MODE,
        METADATA_DIR,
    )
    image_files = discover_image_files()
    create_tables()
    ensure_registered_images(image_files)
    yield


app = FastAPI(title="FlyRank API", lifespan=lifespan)
app.include_router(router)


@app.get("/results", include_in_schema=False)
def results_page() -> FileResponse:
    return FileResponse(RESULTS_PAGE)


app.mount(
    "/image-files",
    StaticFiles(directory=IMAGE_STORAGE_DIR),
    name="image-files",
)
