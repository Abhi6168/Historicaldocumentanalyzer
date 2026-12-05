
import json
import logging
import shutil
import uuid
import threading
from datetime import datetime, timezone
from pathlib import Path

import cv2

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from starlette.concurrency import run_in_threadpool

from database import delete_document, insert_document, list_documents
from ocr.enhancement import enhance_image
from ocr.line_detection import detect_and_segment_lines
from ocr.model import ocr_model


logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent

UPLOAD_DIR = ROOT / "uploads"
HISTORY_DIR = ROOT / "history"
OUTPUT_DIR = ROOT / "outputs"

ALLOWED_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".tiff", ".tif"
}

MAX_UPLOAD_SIZE = 10 * 1024 * 1024

router = APIRouter()

# Prevent simultaneous OCR requests from exhausting memory.
ocr_lock = threading.Lock()


@router.post("/upload")
async def upload(file: UploadFile = File(...)) -> dict:
    return await run_in_threadpool(_process_upload, file)


@router.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    return await run_in_threadpool(_process_upload, file)


@router.get("/history")
def history() -> list[dict]:
    return list_documents()


@router.delete("/history/{document_id}")
def remove_history(document_id: str) -> dict[str, str]:

    if not delete_document(document_id):
        raise HTTPException(
            status_code=404,
            detail="Document not found"
        )

    return {
        "status": "deleted",
        "id": document_id
    }


@router.get("/download/{document_id}.{extension}")
def download(document_id: str, extension: str):

    document = next(
        (
            item for item in list_documents()
            if item["id"] == document_id
        ),
        None
    )

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found"
        )

    extension = extension.lower()

    if extension not in {"txt", "json", "pdf"}:
        raise HTTPException(
            status_code=400,
            detail="Unsupported export format"
        )

    output_path = OUTPUT_DIR / f"{document_id}.{extension}"

    if extension == "txt":
        output_path.write_text(
            document["text"],
            encoding="utf-8"
        )

    elif extension == "json":
        output_path.write_text(
            json.dumps(document, indent=2),
            encoding="utf-8"
        )

    else:
        _write_pdf(output_path, document)

    return FileResponse(
        output_path,
        filename=output_path.name
    )


def _process_upload(file: UploadFile) -> dict:

    extension = Path(file.filename or "").suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Supported formats: PNG, JPG, JPEG, TIFF"
        )

    if file.size is not None and file.size > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Maximum upload size is 10 MB"
        )

    document_id = str(uuid.uuid4())
    safe_name = f"{document_id}{extension}"

    original_path = UPLOAD_DIR / safe_name

    enhanced_path = (
        HISTORY_DIR / f"{document_id}-enhanced.png"
    )

    annotated_path = (
        HISTORY_DIR / f"{document_id}-segmented.png"
    )

    try:

        # Step 1: Save uploaded image
        with original_path.open("wb") as buffer:

            total_bytes = 0

            while chunk := file.file.read(1024 * 1024):

                total_bytes += len(chunk)

                if total_bytes > MAX_UPLOAD_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="Maximum upload size is 10 MB"
                    )

                buffer.write(chunk)

        # Validate the uploaded image.
        original_image = cv2.imread(str(original_path))

        if original_image is None:
            raise HTTPException(
                status_code=400,
                detail="Invalid or corrupted image"
            )

        del original_image

        with ocr_lock:

            # Step 2: Image enhancement
            steps = enhance_image(
                original_path,
                enhanced_path
            )

            # Step 3: Line segmentation
            detected_lines, _ = detect_and_segment_lines(
                image_path=enhanced_path
            )

            # Preserve existing annotation appearance.
            annotated_image = cv2.imread(
                str(enhanced_path)
            )

            if annotated_image is None:
                raise RuntimeError(
                    "Enhanced image could not be loaded"
                )

            for line in detected_lines:

                x, y, w, h = line["bbox"]

                cv2.rectangle(
                    annotated_image,
                    (x, y),
                    (x + w, y + h),
                    (55, 175, 212),
                    2
                )

                cv2.putText(
                    annotated_image,
                    f"Line {line['line_id']}",
                    (x, max(15, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (55, 175, 212),
                    1
                )

            if not cv2.imwrite(
                str(annotated_path),
                annotated_image
            ):
                raise RuntimeError(
                    "Could not save segmented image"
                )

            # Step 4: TrOCR inference
            prediction = ocr_model.predict(
                enhanced_path,
                detected_lines=detected_lines
            )

        steps["line_segmentation"] = (
            f"HPP: {len(detected_lines)} lines detected"
        )

        now = datetime.now(timezone.utc).isoformat()

        document = {
            "id": document_id,
            "filename": file.filename or safe_name,
            "original_url": f"/files/uploads/{safe_name}",
            "enhanced_url": (
                f"/files/history/{document_id}-enhanced.png"
            ),
            "annotated_url": (
                f"/files/history/{document_id}-segmented.png"
            ),
            "text": prediction["text"],
            "full_text": prediction["full_text"],
            "num_lines": prediction["num_lines"],
            "lines": prediction["lines"],
            "confidence": prediction["confidence"],
            "processing_time": prediction["processing_time"],
            "characters": len(str(prediction["text"])),
            "created_at": now,
            "model": prediction["model"],
            "words": prediction["words"],
            "pipeline": steps,
        }

        # Store only successful predictions.
        insert_document(document)

        return document

    except HTTPException:

        _cleanup_files(
            original_path,
            enhanced_path,
            annotated_path
        )

        raise

    except Exception as exc:

        logger.exception(
            "Document processing failed: %s",
            document_id
        )

        _cleanup_files(
            original_path,
            enhanced_path,
            annotated_path
        )

        raise HTTPException(
            status_code=503,
            detail=(
                "Document processing failed. "
                "Please try again."
            )
        ) from exc

    finally:
        file.file.close()


def _cleanup_files(*paths):

    for path in paths:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.warning(
                "Could not remove file: %s",
                path
            )


def _write_pdf(output_path: Path, document: dict):

    pdf = canvas.Canvas(
        str(output_path),
        pagesize=letter
    )

    width, height = letter

    pdf.setFont("Helvetica-Bold", 16)

    pdf.drawString(
        50,
        height - 50,
        "Historical Document Analyzer"
    )

    pdf.setFont("Helvetica", 10)

    y = height - 80

    text = pdf.beginText(50, y)
    text.setFont("Helvetica", 10)
    text.setLeading(15)

    from reportlab.lib.utils import simpleSplit

    for paragraph in document["text"].splitlines():

        wrapped_lines = simpleSplit(
            paragraph,
            "Helvetica",
            10,
            width - 100
        ) or [""]

        for line in wrapped_lines:

            if text.getY() < 50:

                pdf.drawText(text)
                pdf.showPage()

                text = pdf.beginText(
                    50,
                    height - 50
                )

                text.setFont("Helvetica", 10)
                text.setLeading(15)

            text.textLine(line)

    pdf.drawText(text)
    pdf.save()
