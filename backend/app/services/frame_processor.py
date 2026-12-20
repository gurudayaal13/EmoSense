"""In-memory JPEG decoding, face detection, and real CNN inference."""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from io import BytesIO
from threading import Lock

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from backend.app.services.face_detector import HaarFaceDetector
from backend.app.services.model_service import EmotionModelService, PredictionError


class InvalidFrameError(ValueError):
    """Raised when an uploaded JPEG cannot be decoded safely."""


class FrameTooLargeError(ValueError):
    """Raised when the encoded frame or decoded image exceeds configured limits."""


class InferenceBusyError(RuntimeError):
    """Raised rather than queueing another inference request."""


@dataclass(frozen=True)
class FaceResult:
    x: int
    y: int
    width: int
    height: int
    label: str
    confidence: float


@dataclass(frozen=True)
class FrameResult:
    faces: list[FaceResult]
    processing_ms: float


class FrameProcessor:
    """Process uploaded frames in memory without opening or saving camera data."""

    def __init__(
        self,
        model_service: EmotionModelService,
        face_detector: HaarFaceDetector,
        max_frame_size_bytes: int,
        max_image_pixels: int,
    ) -> None:
        self._model_service = model_service
        self._face_detector = face_detector
        self._max_frame_size_bytes = max_frame_size_bytes
        self._max_image_pixels = max_image_pixels
        self._inference_lock = Lock()

    def process_jpeg(self, jpeg_bytes: bytes) -> FrameResult:
        if not jpeg_bytes:
            raise InvalidFrameError("The uploaded frame is empty.")
        if len(jpeg_bytes) > self._max_frame_size_bytes:
            raise FrameTooLargeError("The uploaded frame exceeds the configured size limit.")
        if not jpeg_bytes.startswith(b"\xff\xd8"):
            raise InvalidFrameError("The uploaded frame is not a JPEG image.")
        if not self._inference_lock.acquire(blocking=False):
            raise InferenceBusyError("Another frame is currently being processed.")

        started_at = time.perf_counter()
        try:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", Image.DecompressionBombWarning)
                    with Image.open(BytesIO(jpeg_bytes)) as image:
                        if image.format != "JPEG":
                            raise InvalidFrameError("The uploaded frame is not a JPEG image.")
                        image_width, image_height = image.size
            except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
                raise FrameTooLargeError(
                    "The decoded image exceeds the configured pixel limit."
                ) from exc
            except (OSError, UnidentifiedImageError, ValueError) as exc:
                raise InvalidFrameError("The uploaded JPEG could not be decoded.") from exc

            if image_width * image_height > self._max_image_pixels:
                raise FrameTooLargeError("The decoded image exceeds the configured pixel limit.")

            encoded = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if frame is None or frame.size == 0:
                raise InvalidFrameError("The uploaded JPEG could not be decoded.")

            height, width = frame.shape[:2]
            if (width, height) != (image_width, image_height):
                raise InvalidFrameError("The uploaded JPEG could not be decoded consistently.")

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self._face_detector.detect(gray)
            results: list[FaceResult] = []
            for x, y, face_width, face_height in faces:
                face_gray = gray[y : y + face_height, x : x + face_width]
                label, confidence = self._model_service.predict(face_gray)
                results.append(
                    FaceResult(
                        x=x,
                        y=y,
                        width=face_width,
                        height=face_height,
                        label=label,
                        confidence=confidence,
                    )
                )

            processing_ms = (time.perf_counter() - started_at) * 1000
            return FrameResult(faces=results, processing_ms=processing_ms)
        except cv2.error as exc:
            raise InvalidFrameError("The uploaded JPEG could not be processed.") from exc
        except PredictionError:
            raise
        finally:
            self._inference_lock.release()
