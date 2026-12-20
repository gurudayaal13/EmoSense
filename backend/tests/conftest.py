"""Shared in-memory fixtures for backend tests."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app


@pytest.fixture(scope="session")
def api_client():
    with TestClient(create_app()) as client:
        yield client


@pytest.fixture(scope="session")
def synthetic_face_jpeg() -> bytes:
    image = np.full((480, 640, 3), 24, dtype=np.uint8)
    cv2.ellipse(image, (320, 240), (112, 145), 0, 0, 360, (190, 190, 190), -1)
    cv2.ellipse(image, (278, 205), (15, 9), 0, 0, 360, (25, 25, 25), -1)
    cv2.ellipse(image, (362, 205), (15, 9), 0, 0, 360, (25, 25, 25), -1)
    cv2.line(image, (320, 215), (307, 267), (70, 70, 70), 8)
    cv2.ellipse(image, (320, 292), (42, 18), 0, 0, 180, (35, 35, 35), 7)
    success, encoded = cv2.imencode(
        ".jpg",
        image,
        [cv2.IMWRITE_JPEG_QUALITY, 90],
    )
    if not success:
        raise RuntimeError("Could not encode the in-memory face fixture.")
    return encoded.tobytes()


@pytest.fixture(scope="session")
def blank_jpeg() -> bytes:
    image = np.full((480, 640, 3), 128, dtype=np.uint8)
    success, encoded = cv2.imencode(".jpg", image)
    if not success:
        raise RuntimeError("Could not encode the in-memory blank fixture.")
    return encoded.tobytes()


@pytest.fixture(scope="session")
def oversized_pixel_jpeg() -> bytes:
    image = np.full((4100, 4100, 3), 128, dtype=np.uint8)
    success, encoded = cv2.imencode(
        ".jpg",
        image,
        [cv2.IMWRITE_JPEG_QUALITY, 50],
    )
    if not success:
        raise RuntimeError("Could not encode the oversized in-memory fixture.")
    return encoded.tobytes()
