
import os
import sys
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

_BACKEND_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _BACKEND_DIR.parent

if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from database import init_db
from routes import router

ROOT = _ROOT_DIR

UPLOAD_DIR = ROOT / "uploads"
HISTORY_DIR = ROOT / "history"
OUTPUT_DIR = ROOT / "outputs"

for directory in (UPLOAD_DIR, HISTORY_DIR, OUTPUT_DIR):
    directory.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Historical Document Analyzer API",
    description=(
        "FastAPI backend for manuscript enhancement, "
        "TrOCR inference, and OCR history."
    ),
    version="1.0.0",
)

# Local frontend URLs
allowed_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

# Production frontend URL
frontend_url = os.getenv("FRONTEND_URL", "").strip()

if frontend_url:
    allowed_origins.append(frontend_url.rstrip("/"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Only allow image files from the public history directory
class HistoryStaticFiles(StaticFiles):
    async def get_response(self, path, scope):
        allowed_extensions = {
            ".png", ".jpg", ".jpeg",
            ".webp", ".bmp", ".tif", ".tiff"
        }

        if Path(path).suffix.lower() not in allowed_extensions:
            return JSONResponse(
                status_code=403,
                content={"detail": "Access denied"},
            )

        return await super().get_response(path, scope)


app.mount(
    "/files/uploads",
    StaticFiles(directory=str(UPLOAD_DIR)),
    name="uploads",
)

app.mount(
    "/files/history",
    HistoryStaticFiles(directory=str(HISTORY_DIR)),
    name="history",
)

app.mount(
    "/files/outputs",
    StaticFiles(directory=str(OUTPUT_DIR)),
    name="outputs",
)


@app.on_event("startup")
def startup() -> None:
    init_db()


app.include_router(router)


@app.get("/")
def health() -> dict[str, str]:
    return {
        "status": "ready",
        "service": "Historical Document Analyzer API",
    }
