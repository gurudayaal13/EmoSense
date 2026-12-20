"""FastAPI application factory and startup resource lifecycle."""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routes.health import router as health_router
from backend.app.api.routes.predictions import router as predictions_router
from backend.app.core.settings import Settings, get_settings
from backend.app.services.face_detector import (
    CascadeLoadError,
    HaarFaceDetector,
    load_face_detector,
)
from backend.app.services.frame_processor import FrameProcessor
from backend.app.services.model_service import (
    EmotionModelService,
    ModelLoadError,
    load_model_service,
)


logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    model_loader: Callable[[Path], EmotionModelService] | None = None,
    detector_loader: (
        Callable[[Path | None, int, tuple[int, int], bool], HaarFaceDetector] | None
    ) = None,
) -> FastAPI:
    app_settings = settings or get_settings()
    active_model_loader = model_loader or load_model_service
    active_detector_loader = detector_loader or load_face_detector

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = app_settings
        app.state.frame_processor = None
        try:
            model_service = active_model_loader(app_settings.model_path)
            face_detector = active_detector_loader(
                app_settings.cascade_path,
                app_settings.haar_min_neighbors,
                app_settings.haar_min_size,
                app_settings.haar_clahe_enabled,
            )
            app.state.frame_processor = FrameProcessor(
                model_service=model_service,
                face_detector=face_detector,
                max_frame_size_bytes=app_settings.max_frame_size_bytes,
                max_image_pixels=app_settings.max_image_pixels,
            )
        except (ModelLoadError, CascadeLoadError, OSError, cv2.error):
            logger.exception("EmoSense AI resources could not be initialized")
        yield
        app.state.frame_processor = None

    app = FastAPI(
        title="EmoSense API",
        version="1.0.0",
        debug=False,
        lifespan=lifespan,
    )
    app.state.settings = app_settings
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(app_settings.allowed_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    app.include_router(health_router, prefix="/api/v1", tags=["health"])
    app.include_router(predictions_router, prefix="/api/v1", tags=["predictions"])
    return app


app = create_app()
