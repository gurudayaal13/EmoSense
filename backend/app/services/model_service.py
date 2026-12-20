"""Adapter over the existing EmoSense model helpers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from emotion_model import ModelLoadError, load_emotion_model, predict_expression


class PredictionError(RuntimeError):
    """Raised when the existing CNN cannot classify a face crop."""


class EmotionModelService:
    """Keep one trained model instance and delegate preprocessing/prediction."""

    def __init__(self, model: tf.keras.Model) -> None:
        self._model = model

    @classmethod
    def load(cls, model_path: Path) -> EmotionModelService:
        return cls(load_emotion_model(model_path))

    def predict(self, face_gray: np.ndarray) -> tuple[str, float]:
        try:
            return predict_expression(self._model, face_gray)
        except (ValueError, cv2.error, tf.errors.OpError) as exc:
            raise PredictionError("The CNN could not classify the detected face.") from exc


def load_model_service(model_path: Path) -> EmotionModelService:
    """Load the existing weights once and wrap the model for API use."""

    return EmotionModelService.load(model_path)


__all__ = ["EmotionModelService", "ModelLoadError", "PredictionError", "load_model_service"]
