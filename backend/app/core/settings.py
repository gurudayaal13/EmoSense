"""Environment-backed backend settings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _positive_integer(name: str, default: int) -> int:
    value = os.getenv(name, str(default))
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return parsed


def _boolean(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value")


@dataclass(frozen=True)
class Settings:
    model_path: Path
    cascade_path: Path | None
    max_frame_size_bytes: int
    max_image_pixels: int
    allowed_origins: tuple[str, ...]
    haar_min_neighbors: int
    haar_min_size: tuple[int, int]
    haar_clahe_enabled: bool


def get_settings() -> Settings:
    """Read settings without requiring a dotenv dependency."""

    haar_min_size = _positive_integer("EMOSENSE_HAAR_MIN_SIZE", 25)
    configured_model_path = os.getenv("EMOSENSE_MODEL_PATH", "").strip()
    model_path = (
        Path(configured_model_path).expanduser()
        if configured_model_path
        else PROJECT_ROOT / "models" / "emotion_model.h5"
    )
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path

    configured_cascade_path = os.getenv("EMOSENSE_HAAR_CASCADE_PATH", "").strip()
    cascade_path = Path(configured_cascade_path).expanduser() if configured_cascade_path else None
    if cascade_path is not None and not cascade_path.is_absolute():
        cascade_path = PROJECT_ROOT / cascade_path

    origins = tuple(
        origin.strip()
        for origin in os.getenv(
            "EMOSENSE_ALLOWED_ORIGINS",
            "http://localhost:3000",
        ).split(",")
        if origin.strip()
    )

    return Settings(
        model_path=model_path.resolve(),
        cascade_path=cascade_path.resolve() if cascade_path is not None else None,
        max_frame_size_bytes=_positive_integer(
            "EMOSENSE_MAX_FRAME_SIZE_BYTES",
            1_048_576,
        ),
        max_image_pixels=_positive_integer("EMOSENSE_MAX_IMAGE_PIXELS", 16_777_216),
        allowed_origins=origins,
        haar_min_neighbors=_positive_integer("EMOSENSE_HAAR_MIN_NEIGHBORS", 4),
        haar_min_size=(haar_min_size, haar_min_size),
        haar_clahe_enabled=_boolean("EMOSENSE_HAAR_CLAHE_ENABLED", False),
    )
