"""Browser-uploaded frame prediction endpoint."""

from __future__ import annotations

import logging

from fastapi import APIRouter, File, HTTPException, Request, UploadFile, status

from backend.app.api.schemas.predictions import (
    BoundingBox,
    FacePrediction,
    PredictionResponse,
)
from backend.app.services.frame_processor import (
    FrameTooLargeError,
    InferenceBusyError,
    InvalidFrameError,
)
from backend.app.services.model_service import PredictionError


logger = logging.getLogger(__name__)
router = APIRouter()
PAYLOAD_TOO_LARGE_STATUS = 413


@router.post("/predictions", response_model=PredictionResponse)
def predict_frame(
    request: Request,
    frame: UploadFile = File(...),
) -> PredictionResponse:
    settings = request.app.state.settings
    processor = getattr(request.app.state, "frame_processor", None)
    if processor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The emotion detection service is not ready.",
        )

    try:
        if frame.content_type != "image/jpeg":
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Upload a JPEG frame using the image/jpeg content type.",
            )

        jpeg_bytes = frame.file.read(settings.max_frame_size_bytes + 1)
        if len(jpeg_bytes) > settings.max_frame_size_bytes:
            raise HTTPException(
                status_code=PAYLOAD_TOO_LARGE_STATUS,
                detail="The uploaded frame exceeds the configured size limit.",
            )
        result = processor.process_jpeg(jpeg_bytes)
    except FrameTooLargeError as exc:
        raise HTTPException(
            status_code=PAYLOAD_TOO_LARGE_STATUS,
            detail=str(exc),
        ) from exc
    except InvalidFrameError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except InferenceBusyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The emotion detection service is busy. Retry shortly.",
            headers={"Retry-After": "1"},
        ) from exc
    except PredictionError as exc:
        logger.exception("CNN inference failed while processing an uploaded frame")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Emotion prediction failed.",
        ) from exc
    finally:
        frame.file.close()

    return PredictionResponse(
        face_count=len(result.faces),
        processing_ms=round(result.processing_ms, 3),
        faces=[
            FacePrediction(
                bbox=BoundingBox(
                    x=face.x,
                    y=face.y,
                    width=face.width,
                    height=face.height,
                ),
                label=face.label,
                confidence=face.confidence,
            )
            for face in result.faces
        ],
    )
