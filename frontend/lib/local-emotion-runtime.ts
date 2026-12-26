/**
 * Browser-local EmoSense inference using Google's LiteRT.js runtime.
 *
 * Input contract: one grayscale 48x48 face, float32 values normalized to [0, 1].
 * This intentionally contains no network calls. Model and WASM assets are served
 * from the app's own public directory so inference can work without internet.
 */
export const LOCAL_EMOTION_LABELS = [
  "Angry",
  "Disgust",
  "Fear",
  "Happy",
  "Neutral",
  "Sad",
  "Surprise",
] as const;

export type LocalEmotionLabel = (typeof LOCAL_EMOTION_LABELS)[number];

export type LocalEmotionResult = {
  label: LocalEmotionLabel;
  confidence: number;
  probabilities: Record<LocalEmotionLabel, number>;
  processingMs: number;
};

type LiteRtTensor = {
  data(): Promise<Float32Array | Int32Array>;
};

type LiteRtModel = {
  run(inputs: unknown[]): Promise<LiteRtTensor[]>;
};

type LiteRtModule = {
  loadLiteRt(path: string): Promise<unknown>;
  loadAndCompile(path: string): Promise<LiteRtModel>;
  Tensor: new (data: Float32Array, shape: number[]) => unknown;
};

const INPUT_VALUES = 48 * 48;
const MODEL_URL = "/models/emotion_model.tflite";
const WASM_URL = "/litert/wasm/";

let modelPromise: Promise<{ model: LiteRtModel; Tensor: LiteRtModule["Tensor"] }> | null = null;

async function loadModel() {
  if (!modelPromise) {
    modelPromise = (async () => {
      const runtime = (await import("@litertjs/core")) as unknown as LiteRtModule;
      await runtime.loadLiteRt(WASM_URL);
      const model = await runtime.loadAndCompile(MODEL_URL);
      return { model, Tensor: runtime.Tensor };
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

/** Loads and warms the local model. Safe to call more than once. */
export async function initializeLocalEmotionModel(): Promise<void> {
  await loadModel();
}

/** Predicts from a preprocessed grayscale face. No image or frame is uploaded. */
export async function predictLocalFace(
  normalizedGrayscale: Float32Array,
): Promise<LocalEmotionResult> {
  if (normalizedGrayscale.length !== INPUT_VALUES) {
    throw new Error(
      `Expected ${INPUT_VALUES} grayscale values (48x48), received ${normalizedGrayscale.length}.`,
    );
  }

  const { model, Tensor } = await loadModel();
  const input = new Tensor(normalizedGrayscale, [1, 48, 48, 1]);
  const startedAt = performance.now();
  const outputs = await model.run([input]);
  const values = await outputs[0]?.data();
  const processingMs = performance.now() - startedAt;

  if (!values || values.length !== LOCAL_EMOTION_LABELS.length) {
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

  return {
    label,
    confidence: probabilities[label],
    probabilities,
    processingMs,
  };
}
