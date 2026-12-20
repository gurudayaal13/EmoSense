"""Tests for configurable Haar parameters and old/new detector comparison."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import MagicMock

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.app.core.settings import get_settings
from backend.app.main import create_app
from backend.app.services.face_detector import load_face_detector
from backend.app.services.frame_processor import FrameProcessor
from backend.app.services.model_service import EmotionModelService
from emotion_model import prepare_face


def _decode_gray(jpeg_bytes: bytes) -> np.ndarray:
    encoded = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError("Test fixture JPEG could not be decoded.")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _encode_decode_gray(frame: np.ndarray) -> np.ndarray:
    success, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not success:
        raise RuntimeError("Test fixture JPEG could not be encoded.")
    return _decode_gray(encoded.tobytes())


def test_haar_defaults_and_environment_overrides(monkeypatch) -> None:
    monkeypatch.delenv("EMOSENSE_HAAR_MIN_NEIGHBORS", raising=False)
    monkeypatch.delenv("EMOSENSE_HAAR_MIN_SIZE", raising=False)
    monkeypatch.delenv("EMOSENSE_HAAR_CLAHE_ENABLED", raising=False)

    defaults = get_settings()

    assert defaults.haar_min_neighbors == 4
    assert defaults.haar_min_size == (25, 25)
    assert defaults.haar_clahe_enabled is False

    monkeypatch.setenv("EMOSENSE_HAAR_MIN_NEIGHBORS", "6")
    monkeypatch.setenv("EMOSENSE_HAAR_MIN_SIZE", "40")
    monkeypatch.setenv("EMOSENSE_HAAR_CLAHE_ENABLED", "true")
    configured = get_settings()

    assert configured.haar_min_neighbors == 6
    assert configured.haar_min_size == (40, 40)
    assert configured.haar_clahe_enabled is True


def test_application_passes_haar_settings_to_detector_loader() -> None:
    settings = replace(
        get_settings(),
        haar_min_neighbors=4,
        haar_min_size=(25, 25),
    )
    received: dict[str, object] = {}

    def detector_loader(cascade_path, min_neighbors, min_size, clahe_enabled):
        received["cascade_path"] = cascade_path
        received["min_neighbors"] = min_neighbors
        received["min_size"] = min_size
        received["clahe_enabled"] = clahe_enabled
        return load_face_detector(
            cascade_path,
            min_neighbors=min_neighbors,
            min_size=min_size,
            clahe_enabled=clahe_enabled,
        )

    app = create_app(
        settings=settings,
        model_loader=lambda _path: MagicMock(spec=EmotionModelService),
        detector_loader=detector_loader,
    )
    with TestClient(app) as client:
        response = client.get("/api/v1/health/ready")

    assert response.status_code == 200
    assert received["min_neighbors"] == 4
    assert received["min_size"] == (25, 25)
    assert received["clahe_enabled"] is False


def test_old_and_proposed_detector_settings_on_same_images(
    synthetic_face_jpeg: bytes,
    blank_jpeg: bytes,
) -> None:
    old_detector = load_face_detector(min_neighbors=5, min_size=(30, 30))
    proposed_detector = load_face_detector(min_neighbors=4, min_size=(25, 25))
    face_image = _decode_gray(synthetic_face_jpeg)
    blank_image = _decode_gray(blank_jpeg)

    old_face_boxes = old_detector.detect(face_image)
    proposed_face_boxes = proposed_detector.detect(face_image)
    old_blank_boxes = old_detector.detect(blank_image)
    proposed_blank_boxes = proposed_detector.detect(blank_image)

    assert len(old_face_boxes) == 1
    assert len(proposed_face_boxes) == 1
    assert old_blank_boxes == []
    assert proposed_blank_boxes == []


def test_clahe_does_not_modify_detector_input(
    synthetic_face_jpeg: bytes,
) -> None:
    gray_frame = _decode_gray(synthetic_face_jpeg)
    original = gray_frame.copy()
    detector = load_face_detector(clahe_enabled=True)

    detector.detect(gray_frame)

    assert np.array_equal(gray_frame, original)


def test_clahe_keeps_cnn_crop_from_original_grayscale(
    api_client: TestClient,
    synthetic_face_jpeg: bytes,
    monkeypatch,
) -> None:
    class RecordingModelService:
        def __init__(self, delegate) -> None:
            self._delegate = delegate
            self.inputs: list[np.ndarray] = []

        def predict(self, face_gray: np.ndarray) -> tuple[str, float]:
            self.inputs.append(face_gray.copy())
            return self._delegate.predict(face_gray)

    current_processor = api_client.app.state.frame_processor
    model_service = RecordingModelService(current_processor._model_service)
    original_prepare_face = prepare_face
    prepared_inputs: list[tuple[np.ndarray, np.ndarray]] = []

    def recording_prepare_face(face_gray: np.ndarray) -> np.ndarray:
        prepared = original_prepare_face(face_gray)
        prepared_inputs.append((face_gray.copy(), prepared.copy()))
        return prepared

    monkeypatch.setattr("emotion_model.prepare_face", recording_prepare_face)
    settings = get_settings()
    processor = FrameProcessor(
        model_service=model_service,
        face_detector=load_face_detector(
            min_neighbors=settings.haar_min_neighbors,
            min_size=settings.haar_min_size,
            clahe_enabled=True,
        ),
        max_frame_size_bytes=settings.max_frame_size_bytes,
        max_image_pixels=settings.max_image_pixels,
    )

    result = processor.process_jpeg(synthetic_face_jpeg)
    encoded = np.frombuffer(synthetic_face_jpeg, dtype=np.uint8)
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    assert frame is not None
    original_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    assert result.faces
    assert len(model_service.inputs) == len(result.faces)
    assert len(prepared_inputs) == len(result.faces)
    for face, model_input in zip(result.faces, model_service.inputs):
        expected_crop = original_gray[
            face.y : face.y + face.height,
            face.x : face.x + face.width,
        ]
        assert np.array_equal(model_input, expected_crop)
    for (preprocessed_crop, preprocessed_tensor), model_input in zip(
        prepared_inputs,
        model_service.inputs,
    ):
        assert np.array_equal(preprocessed_crop, model_input)
        assert np.array_equal(preprocessed_tensor, original_prepare_face(model_input))


def test_clahe_comparison_across_synthetic_lighting_conditions(
    synthetic_face_jpeg: bytes,
    blank_jpeg: bytes,
) -> None:
    normal_frame = cv2.imdecode(
        np.frombuffer(synthetic_face_jpeg, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    blank_frame = cv2.imdecode(
        np.frombuffer(blank_jpeg, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    assert normal_frame is not None
    assert blank_frame is not None

    low_contrast = cv2.convertScaleAbs(normal_frame, alpha=0.35, beta=90)
    horizontal_light = np.linspace(
        0.35,
        1.0,
        normal_frame.shape[1],
        dtype=np.float32,
    )[None, :, None]
    uneven_lighting = np.clip(
        normal_frame.astype(np.float32) * horizontal_light
        + (1.0 - horizontal_light) * 110.0,
        0,
        255,
    ).astype(np.uint8)
    images = {
        "normal": _decode_gray(synthetic_face_jpeg),
        "low contrast": _encode_decode_gray(low_contrast),
        "uneven lighting": _encode_decode_gray(uneven_lighting),
        "blank": _decode_gray(blank_jpeg),
    }

    clahe_disabled = load_face_detector(
        min_neighbors=4,
        min_size=(25, 25),
        clahe_enabled=False,
    )
    clahe_enabled = load_face_detector(
        min_neighbors=4,
        min_size=(25, 25),
        clahe_enabled=True,
    )

    for image_name, gray_frame in images.items():
        disabled_boxes = clahe_disabled.detect(gray_frame)
        enabled_boxes = clahe_enabled.detect(gray_frame)
        if image_name == "blank":
            assert disabled_boxes == []
            assert enabled_boxes == []
        else:
            assert len(disabled_boxes) == 1
            assert len(enabled_boxes) == 1
