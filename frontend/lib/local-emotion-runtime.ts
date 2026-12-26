/**
 * Browser-local EmoSense inference using LiteRT.js and TensorFlow.js interop.
 * Input: grayscale 48x48 Float32 values normalized to [0, 1].
 * Model and WASM files are served locally; this module makes no network requests.
 */
import * as tf from "@tensorflow/tfjs";
import { loadLiteRt, loadAndCompile } from "@litertjs/core";
import { runWithTfjsTensors } from "@litertjs/tfjs-interop";

export const LOCAL_EMOTION_LABELS = [
  "Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise",
] as const;

export type LocalEmotionLabel = (typeof LOCAL_EMOTION_LABELS)[number];
export type LocalEmotionResult = {
  label: LocalEmotionLabel;
  confidence: number;
  probabilities: Record<LocalEmotionLabel, number>;
  processingMs: number;
};

const INPUT_VALUES = 48 * 48;
const MODEL_URL = "/models/emotion_model.tflite";
const WASM_URL = "/litert/wasm/";

type LiteRtModel = Awaited<ReturnType<typeof loadAndCompile>>;
let modelPromise: Promise<LiteRtModel> | null = null;

async function loadModel(): Promise<LiteRtModel> {
  if (!modelPromise) {
    modelPromise = (async () => {
      await loadLiteRt(WASM_URL);
      // Use the WASM CPU accelerator explicitly. This avoids an automatic
      // hardware delegate failing while compiling this legacy Keras model.
      return loadAndCompile(MODEL_URL, { accelerator: "wasm" });
    })().catch((error: unknown) => {
      modelPromise = null;
      throw new Error(
        error instanceof Error
          ? `Could not load the offline EmoSense model: ${error.message}`
          : "Could not load the offline EmoSense model.",
      );
    });
  }
  return modelPromise;
}

/** Loads the local model once. */
export async function initializeLocalEmotionModel(): Promise<void> {
  await loadModel();
}

/** Runs inference on an already-cropped and preprocessed face. */
export async function predictLocalFace(
  normalizedGrayscale: Float32Array,
): Promise<LocalEmotionResult> {
  if (normalizedGrayscale.length !== INPUT_VALUES) {
    throw new Error(`Expected 2304 grayscale values (48x48), received ${normalizedGrayscale.length}.`);
  }

  const model = await loadModel();
  const input = tf.tensor4d(normalizedGrayscale, [1, 48, 48, 1], "float32");
  const startedAt = performance.now();
  let outputs: tf.Tensor[] = [];
  try {
    outputs = await runWithTfjsTensors(model, [input]);
    const values = await outputs[0].data();
    const processingMs = performance.now() - startedAt;
    if (values.length !== LOCAL_EMOTION_LABELS.length) {
      throw new Error("The offline model returned an unexpected output shape.");
    }

    const probabilities = Object.fromEntries(
      LOCAL_EMOTION_LABELS.map((label, index) => [label, Number(values[index])]),
    ) as Record<LocalEmotionLabel, number>;

    if (Object.values(probabilities).some((value) => !Number.isFinite(value))) {
      throw new Error("The offline model returned an invalid prediction.");
    }

    const label = LOCAL_EMOTION_LABELS.reduce((best, current) =>
      probabilities[current] > probabilities[best] ? current : best,
    );
    return { label, confidence: probabilities[label], probabilities, processingMs };
  } finally {
    input.dispose();
    tf.dispose(outputs);
  }
}
