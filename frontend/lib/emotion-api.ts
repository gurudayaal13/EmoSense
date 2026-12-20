export const EMOTION_LABELS = [
  "Angry",
  "Disgust",
  "Fear",
  "Happy",
  "Sad",
  "Surprise",
  "Neutral",
] as const;

export type EmotionLabel = (typeof EMOTION_LABELS)[number];

export type FacePrediction = {
  bbox: {
    x: number;
    y: number;
    width: number;
    height: number;
  };
  label: EmotionLabel;
  confidence: number;
};

export type PredictionResponse = {
  face_count: number;
  processing_ms: number;
  faces: FacePrediction[];
};

function getApiBaseUrl() {
  const configuredUrl = process.env.NEXT_PUBLIC_EMOSENSE_API_URL?.trim();
  if (!configuredUrl) {
    throw new Error(
      "The API URL is not configured. Set NEXT_PUBLIC_EMOSENSE_API_URL and restart the frontend.",
    );
  }

  return configuredUrl.replace(/\/+$/, "");
}

export function assertApiConfigured() {
  getApiBaseUrl();
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isFacePrediction(value: unknown): value is FacePrediction {
  if (!isRecord(value) || !isRecord(value.bbox)) {
    return false;
  }

  const { bbox } = value;
  return (
    Number.isInteger(bbox.x) &&
    Number.isInteger(bbox.y) &&
    Number.isInteger(bbox.width) &&
    Number(bbox.width) > 0 &&
    Number.isInteger(bbox.height) &&
    Number(bbox.height) > 0 &&
    typeof value.label === "string" &&
    EMOTION_LABELS.some((label) => label === value.label) &&
    typeof value.confidence === "number" &&
    Number.isFinite(value.confidence) &&
    value.confidence >= 0 &&
    value.confidence <= 1
  );
}

function isPredictionResponse(value: unknown): value is PredictionResponse {
  return (
    isRecord(value) &&
    Number.isInteger(value.face_count) &&
    Number(value.face_count) >= 0 &&
    typeof value.processing_ms === "number" &&
    Number.isFinite(value.processing_ms) &&
    value.processing_ms >= 0 &&
    Array.isArray(value.faces) &&
    value.faces.every(isFacePrediction) &&
    value.face_count === value.faces.length
  );
}

export async function predictFrame(
  frame: Blob,
  signal: AbortSignal,
): Promise<PredictionResponse> {
  const formData = new FormData();
  formData.append("frame", frame, "frame.jpg");

  const response = await fetch(`${getApiBaseUrl()}/predictions`, {
    method: "POST",
    body: formData,
    signal,
  });
  const payload: unknown = await response.json().catch(() => null);

  if (!response.ok) {
    const detail =
      isRecord(payload) && typeof payload.detail === "string"
        ? payload.detail
        : `The prediction service returned HTTP ${response.status}.`;
    throw new Error(detail);
  }

  if (!isPredictionResponse(payload)) {
    throw new Error("The prediction service returned an unexpected response.");
  }

  return payload;
}
