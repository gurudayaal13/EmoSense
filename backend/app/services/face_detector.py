"""OpenCV Haar Cascade face detection."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


CASCADE_FILENAME = "haarcascade_frontalface_default.xml"


class CascadeLoadError(RuntimeError):
    """Raised when the configured Haar Cascade cannot be loaded."""


class HaarFaceDetector:
    """Detect faces with configurable OpenCV Haar Cascade thresholds."""

    def __init__(
        self,
        cascade_path: Path | None = None,
        *,
        min_neighbors: int = 4,
        min_size: tuple[int, int] = (25, 25),
        clahe_enabled: bool = False,
    ) -> None:
        if min_neighbors < 0:
            raise ValueError("min_neighbors cannot be negative")
        if len(min_size) != 2 or any(size <= 0 for size in min_size):
            raise ValueError("min_size must contain two positive dimensions")

        path = cascade_path or Path(cv2.data.haarcascades) / CASCADE_FILENAME
        if not path.is_file():
            raise CascadeLoadError(f"Haar Cascade not found: {path}")

        classifier = cv2.CascadeClassifier(str(path))
        if classifier.empty():
            raise CascadeLoadError(f"Haar Cascade could not be loaded: {path}")
        self._classifier = classifier
        self._min_neighbors = min_neighbors
        self._min_size = min_size
        self._clahe = (
            cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            if clahe_enabled
            else None
        )

    def detect(self, gray_frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        detection_frame = self._clahe.apply(gray_frame) if self._clahe is not None else gray_frame
        faces = self._classifier.detectMultiScale(
            detection_frame,
            scaleFactor=1.1,
            minNeighbors=self._min_neighbors,
            minSize=self._min_size,
        )
        if faces is None or len(faces) == 0:
            return []
        return [tuple(int(coordinate) for coordinate in face) for face in faces]


def load_face_detector(
    cascade_path: Path | None = None,
    min_neighbors: int = 4,
    min_size: tuple[int, int] = (25, 25),
    clahe_enabled: bool = False,
) -> HaarFaceDetector:
    return HaarFaceDetector(
        cascade_path,
        min_neighbors=min_neighbors,
        min_size=min_size,
        clahe_enabled=clahe_enabled,
    )
