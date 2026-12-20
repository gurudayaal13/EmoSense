"""Model construction and inference helpers for EmoSense."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, Input, MaxPooling2D


EMOTION_LABELS = (
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral",
)
INPUT_SIZE = (48, 48)
MODEL_INPUT_SHAPE = (*INPUT_SIZE, 1)


class ModelLoadError(RuntimeError):
    """Raised when the saved emotion model cannot be loaded safely."""


def build_emotion_model() -> tf.keras.Model:
    """Build the CNN architecture expected by the Keras 2.2.4 weights.

    The layer names intentionally match the names stored in the HDF5 file so
    that the weights can be loaded using ``by_name=True``.
    """

    return Sequential(
        [
            Input(shape=MODEL_INPUT_SHAPE, name="input"),
            Conv2D(32, (3, 3), activation="relu", name="conv2d_1"),
            Conv2D(64, (3, 3), activation="relu", name="conv2d_2"),
            MaxPooling2D((2, 2), name="max_pooling2d_1"),
            Dropout(0.25, name="dropout_1"),
            Conv2D(128, (3, 3), activation="relu", name="conv2d_3"),
            MaxPooling2D((2, 2), name="max_pooling2d_2"),
            Conv2D(128, (3, 3), activation="relu", name="conv2d_4"),
            MaxPooling2D((2, 2), name="max_pooling2d_3"),
            Dropout(0.25, name="dropout_2"),
            Flatten(name="flatten_1"),
            Dense(1024, activation="relu", name="dense_1"),
            Dropout(0.5, name="dropout_3"),
            Dense(len(EMOTION_LABELS), activation="softmax", name="dense_2"),
        ],
        name="emotion_cnn",
    )


def load_emotion_model(model_path: str | Path | None = None) -> tf.keras.Model:
    """Build and load the existing EmoSense weights without replacing them."""

    path = Path(model_path) if model_path is not None else Path(__file__).parent / "models" / "emotion_model.h5"
    if not path.is_file():
        raise ModelLoadError(f"Emotion model was not found: {path}")

    model = build_emotion_model()
    try:
        model.load_weights(path, by_name=True)
    except (OSError, ValueError, tf.errors.OpError) as exc:
        raise ModelLoadError(f"Could not load emotion model weights from {path}: {exc}") from exc

    if model.input_shape[1:] != MODEL_INPUT_SHAPE or model.output_shape[-1] != len(EMOTION_LABELS):
        raise ModelLoadError(
            "Loaded model shape does not match the expected interface: "
            f"input={model.input_shape}, output={model.output_shape}"
        )
    return model


def prepare_face(face_gray: np.ndarray) -> np.ndarray:
    """Normalize one grayscale face crop for the CNN."""

    if face_gray is None or face_gray.size == 0:
        raise ValueError("Face crop is empty")
    if face_gray.ndim != 2:
        raise ValueError(f"Expected a grayscale face crop, got shape {face_gray.shape}")

    resized = cv2.resize(face_gray, INPUT_SIZE, interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    return normalized[np.newaxis, ..., np.newaxis]


def predict_expression(model: tf.keras.Model, face_gray: np.ndarray) -> tuple[str, float]:
    """Return the estimated expression label and confidence for one face."""

    probabilities = model.predict(prepare_face(face_gray), verbose=0)[0]
    class_index = int(np.argmax(probabilities))
    return EMOTION_LABELS[class_index], float(probabilities[class_index])
