import { cpSync, copyFileSync, existsSync, mkdirSync, rmSync } from "node:fs";
import { resolve } from "node:path";

const root = process.cwd();
const modelSource = resolve(root, "../offline-app/assets/emotion_model.tflite");
const wasmSource = resolve(root, "node_modules/@litertjs/core/wasm");
const modelDestination = resolve(root, "public/models/emotion_model.tflite");
const wasmDestination = resolve(root, "public/litert/wasm");

if (!existsSync(modelSource)) {
  console.error("Offline model not found:", modelSource);
  console.error("Run python tools/convert_model_tflite.py from the repository root first.");
  process.exit(1);
}
if (!existsSync(wasmSource)) {
  console.error("LiteRT.js WASM assets not found. Run npm install in frontend first.");
  process.exit(1);
}

mkdirSync(resolve(root, "public/models"), { recursive: true });
mkdirSync(resolve(root, "public/litert"), { recursive: true });
copyFileSync(modelSource, modelDestination);
rmSync(wasmDestination, { recursive: true, force: true });
cpSync(wasmSource, wasmDestination, { recursive: true });

console.log("Copied local EmoSense model and LiteRT WASM assets into frontend/public.");
