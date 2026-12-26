import { cpSync, copyFileSync, existsSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

const root = process.cwd();
const modelSource = resolve(root, "../offline-app/assets/emotion_model.tflite");
const wasmSource = resolve(root, "node_modules/@litertjs/core/wasm");
const visionWasmSource = resolve(root, "node_modules/@mediapipe/tasks-vision/wasm");
const modelDestination = resolve(root, "public/models/emotion_model.tflite");
const faceModelDestination = resolve(root, "public/models/blaze_face_short_range.tflite");
const wasmDestination = resolve(root, "public/litert/wasm");
const visionWasmDestination = resolve(root, "public/mediapipe/wasm");
const faceModelUrl =
  "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite";

if (!existsSync(modelSource)) {
  console.error("Offline emotion model not found:", modelSource);
  console.error("Run python tools/convert_model_tflite.py from the repository root first.");
  process.exit(1);
}
if (!existsSync(wasmSource) || !existsSync(visionWasmSource)) {
  console.error("Required WASM assets not found. Run npm install in frontend first.");
  process.exit(1);
}

mkdirSync(resolve(root, "public/models"), { recursive: true });
mkdirSync(resolve(root, "public/litert"), { recursive: true });
mkdirSync(resolve(root, "public/mediapipe"), { recursive: true });

copyFileSync(modelSource, modelDestination);

if (!existsSync(faceModelDestination)) {
  console.log("Downloading the MediaPipe face-detection model for offline use...");
  const response = await fetch(faceModelUrl);
  if (!response.ok) {
    throw new Error(`Could not download face model: HTTP ${response.status}`);
  }
  writeFileSync(faceModelDestination, Buffer.from(await response.arrayBuffer()));
}

rmSync(wasmDestination, { recursive: true, force: true });
cpSync(wasmSource, wasmDestination, { recursive: true });
rmSync(visionWasmDestination, { recursive: true, force: true });
cpSync(visionWasmSource, visionWasmDestination, { recursive: true });

console.log("Copied EmoSense model, MediaPipe face model, and both WASM runtimes into frontend/public.");
