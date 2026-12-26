"""Export the trained EmoSense Keras model to TensorFlow Lite and check parity.

Run from the repository root in the project's supported Python environment:
    python tools/convert_model_tflite.py

This script does not overwrite the original H5 weights. The exported model
uses a fixed batch size of 1 to match LiteRT.js tensor interop.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# When invoked as ``python tools/convert_model_tflite.py``, Python places the
# tools directory (not the repository root) on sys.path.
sys.path.insert(0, str(ROOT))

import numpy as np
import tensorflow as tf

from emotion_model import load_emotion_model, INPUT_SIZE, EMOTION_LABELS


DEFAULT_SOURCE = ROOT / "models" / "emotion_model.h5"
DEFAULT_OUTPUT = ROOT / "offline-app" / "assets" / "emotion_model.tflite"
FIXED_INPUT_SHAPE = (1, INPUT_SIZE[0], INPUT_SIZE[1], 1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--max-abs-error",
        type=float,
        default=1e-4,
        help="Maximum allowed absolute difference between Keras and TFLite probabilities.",
    )
    args = parser.parse_args()

    if not args.source.is_file():
        parser.error(f"Model weights not found: {args.source}")

    print(f"TensorFlow version: {tf.__version__}")
    print(f"Loading original weights: {args.source}")
    model = load_emotion_model(args.source)

    # The app processes one face at a time. Export a fixed batch dimension
    # because LiteRT.js TFJS interop expects an exact ranked tensor type.
    rng = np.random.default_rng(2026)
    sample = rng.random(FIXED_INPUT_SHAPE, dtype=np.float32)
    keras_output = np.asarray(model(sample, training=False), dtype=np.float32)

    print("Converting model to TensorFlow Lite (float32, fixed batch size 1)...")

    @tf.function(input_signature=[tf.TensorSpec(FIXED_INPUT_SHAPE, tf.float32)])
    def serving_fn(images):
        return model(images, training=False)

    concrete_function = serving_fn.get_concrete_function()
    converter = tf.lite.TFLiteConverter.from_concrete_functions(
        [concrete_function], model
    )
    converter.optimizations = []
    tflite_bytes = converter.convert()

    interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    if tuple(input_details[0]["shape"]) != FIXED_INPUT_SHAPE:
        raise RuntimeError(f"Unexpected TFLite input shape: {input_details[0]['shape']}")
    if tuple(input_details[0]["shape_signature"]) != FIXED_INPUT_SHAPE:
        raise RuntimeError(
            "TFLite input still has a dynamic batch dimension: "
            f"{input_details[0]['shape_signature']}"
        )
    if tuple(output_details[0]["shape"]) != (1, len(EMOTION_LABELS)):
        raise RuntimeError(f"Unexpected TFLite output shape: {output_details[0]['shape']}")

    interpreter.set_tensor(input_details[0]["index"], sample)
    interpreter.invoke()
    tflite_output = interpreter.get_tensor(output_details[0]["index"])
    max_error = float(np.max(np.abs(keras_output - tflite_output)))

    print(f"Maximum absolute output difference: {max_error:.8g}")
    print(f"Keras probabilities:  {keras_output[0].tolist()}")
    print(f"TFLite probabilities: {tflite_output[0].tolist()}")

    if not np.all(np.isfinite(tflite_output)):
        raise RuntimeError("TFLite produced non-finite probabilities.")
    if max_error > args.max_abs_error:
        raise RuntimeError(
            f"Parity check failed: {max_error:.8g} > {args.max_abs_error:.8g}. "
            "Do not use this export in the app until the discrepancy is investigated."
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(tflite_bytes)
    print(f"Export verified and saved: {args.output}")
    print(f"Model output order: {', '.join(EMOTION_LABELS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
