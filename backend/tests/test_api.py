"""Health and uploaded-frame API tests."""

from fastapi.testclient import TestClient

from backend.app.core.settings import get_settings
from backend.app.main import create_app
from backend.app.services.model_service import ModelLoadError
from emotion_model import EMOTION_LABELS


def test_health_is_live_without_checking_readiness(api_client: TestClient) -> None:
    response = api_client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_readiness_reports_loaded_model(api_client: TestClient) -> None:
    response = api_client.get("/api/v1/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


def test_cors_allows_exact_local_frontend_origin() -> None:
    app = create_app()
    with TestClient(app) as client:
        allowed = client.options(
            "/api/v1/predictions",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        rejected = client.options(
            "/api/v1/predictions",
            headers={
                "Origin": "http://localhost:3001",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )

    assert allowed.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert "access-control-allow-origin" not in rejected.headers


def test_readiness_returns_service_unavailable_when_model_fails_to_load() -> None:
    def fail_model_load(_model_path):
        raise ModelLoadError("test model load failure")

    app = create_app(model_loader=fail_model_load)
    with TestClient(app) as client:
        response = client.get("/api/v1/health/ready")

    assert response.status_code == 503
    assert "test model load failure" not in response.text


def test_prediction_runs_detector_and_existing_model(
    api_client: TestClient,
    synthetic_face_jpeg: bytes,
) -> None:
    response = api_client.post(
        "/api/v1/predictions",
        files={"frame": ("synthetic-face.jpg", synthetic_face_jpeg, "image/jpeg")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["face_count"] >= 1
    assert body["processing_ms"] >= 0
    assert len(body["faces"]) == body["face_count"]
    for face in body["faces"]:
        assert face["label"] in EMOTION_LABELS
        assert 0 <= face["confidence"] <= 1
        assert face["bbox"]["width"] > 0
        assert face["bbox"]["height"] > 0


def test_prediction_returns_no_faces_for_blank_frame(
    api_client: TestClient,
    blank_jpeg: bytes,
) -> None:
    response = api_client.post(
        "/api/v1/predictions",
        files={"frame": ("blank.jpg", blank_jpeg, "image/jpeg")},
    )

    assert response.status_code == 200
    assert response.json()["faces"] == []
    assert response.json()["face_count"] == 0


def test_prediction_rejects_malformed_jpeg(api_client: TestClient) -> None:
    response = api_client.post(
        "/api/v1/predictions",
        files={"frame": ("invalid.jpg", b"\xff\xd8not-a-jpeg", "image/jpeg")},
    )

    assert response.status_code == 400


def test_prediction_rejects_non_jpeg_content_type(
    api_client: TestClient,
    synthetic_face_jpeg: bytes,
) -> None:
    response = api_client.post(
        "/api/v1/predictions",
        files={"frame": ("frame.png", synthetic_face_jpeg, "image/png")},
    )

    assert response.status_code == 415


def test_prediction_enforces_encoded_frame_size(api_client: TestClient) -> None:
    max_size = get_settings().max_frame_size_bytes
    oversized_jpeg = b"\xff\xd8" + (b"\x00" * max_size)
    response = api_client.post(
        "/api/v1/predictions",
        files={"frame": ("oversized.jpg", oversized_jpeg, "image/jpeg")},
    )

    assert response.status_code == 413


def test_prediction_rejects_jpeg_over_pixel_limit(
    api_client: TestClient,
    oversized_pixel_jpeg: bytes,
) -> None:
    assert len(oversized_pixel_jpeg) <= get_settings().max_frame_size_bytes

    response = api_client.post(
        "/api/v1/predictions",
        files={"frame": ("too-many-pixels.jpg", oversized_pixel_jpeg, "image/jpeg")},
    )

    assert response.status_code == 413
