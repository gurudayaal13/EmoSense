"use client";

import { useEffect, useRef, useState } from "react";
import { FaceDetector, FilesetResolver } from "@mediapipe/tasks-vision";
import {
  initializeLocalEmotionModel,
  predictLocalFace,
  type LocalEmotionResult,
} from "@/lib/local-emotion-runtime";

type FaceResult = {
  id: number;
  x: number;
  y: number;
  width: number;
  height: number;
  result: LocalEmotionResult;
};

const FACE_MODEL_URL = "/models/blaze_face_short_range.tflite";
const VISION_WASM_URL = "/mediapipe/wasm/";
const MIN_INFERENCE_INTERVAL_MS = 350;

export default function OfflineCameraPage() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const detectorRef = useRef<FaceDetector | null>(null);
  const animationRef = useRef<number | null>(null);
  const busyRef = useRef(false);
  const lastInferenceRef = useRef(0);
  const mountedRef = useRef(true);
  const [running, setRunning] = useState(false);
  const [starting, setStarting] = useState(false);
  const [status, setStatus] = useState("Camera is off.");
  const [error, setError] = useState<string | null>(null);
  const [faces, setFaces] = useState<FaceResult[]>([]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (animationRef.current !== null) cancelAnimationFrame(animationRef.current);
      streamRef.current?.getTracks().forEach((track) => track.stop());
      detectorRef.current?.close();
    };
  }, []);

  async function startCamera() {
    if (starting || running) return;
    setStarting(true);
    setError(null);
    setFaces([]);
    setStatus("Loading offline models…");

    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Camera access is unavailable. Use localhost or a secure HTTPS connection.");
      }

      await initializeLocalEmotionModel();
      const vision = await FilesetResolver.forVisionTasks(VISION_WASM_URL);
      const detector = await FaceDetector.createFromOptions(vision, {
        baseOptions: { modelAssetPath: FACE_MODEL_URL, delegate: "CPU" },
        runningMode: "VIDEO",
        minDetectionConfidence: 0.5,
      });
      detectorRef.current = detector;

      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      });
      streamRef.current = stream;

      const video = videoRef.current;
      if (!video) throw new Error("Camera preview element is unavailable.");
      video.srcObject = stream;
      await video.play();

      if (!mountedRef.current) return;
      setRunning(true);
      setStatus("Running locally. Camera frames are not uploaded.");
      lastInferenceRef.current = 0;

      const tick = async (timestamp: number) => {
        if (!mountedRef.current || !streamRef.current) return;
        const currentVideo = videoRef.current;
        const currentDetector = detectorRef.current;
        if (
          currentVideo &&
          currentDetector &&
          currentVideo.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA &&
          !busyRef.current &&
          timestamp - lastInferenceRef.current >= MIN_INFERENCE_INTERVAL_MS
        ) {
          busyRef.current = true;
          lastInferenceRef.current = timestamp;
          try {
            const detections = currentDetector.detectForVideo(currentVideo, timestamp).detections;
            const canvas = document.createElement("canvas");
            canvas.width = 48;
            canvas.height = 48;
            const context = canvas.getContext("2d", { willReadFrequently: true });
            if (!context) throw new Error("Could not create the face preprocessing canvas.");

            const nextFaces: FaceResult[] = [];
            for (let index = 0; index < detections.length; index += 1) {
              const box = detections[index].boundingBox;
              if (!box || box.width <= 0 || box.height <= 0) continue;

              const marginX = box.width * 0.12;
              const marginY = box.height * 0.12;
              const sourceX = Math.max(0, box.originX - marginX);
              const sourceY = Math.max(0, box.originY - marginY);
              const sourceRight = Math.min(currentVideo.videoWidth, box.originX + box.width + marginX);
              const sourceBottom = Math.min(currentVideo.videoHeight, box.originY + box.height + marginY);
              const sourceWidth = sourceRight - sourceX;
              const sourceHeight = sourceBottom - sourceY;
              if (sourceWidth <= 0 || sourceHeight <= 0) continue;

              context.clearRect(0, 0, 48, 48);
              context.drawImage(currentVideo, sourceX, sourceY, sourceWidth, sourceHeight, 0, 0, 48, 48);
              const pixels = context.getImageData(0, 0, 48, 48).data;
              const grayscale = new Float32Array(48 * 48);
              for (let pixel = 0; pixel < grayscale.length; pixel += 1) {
                const offset = pixel * 4;
                grayscale[pixel] =
                  (0.299 * pixels[offset] + 0.587 * pixels[offset + 1] + 0.114 * pixels[offset + 2]) / 255;
              }

              const result = await predictLocalFace(grayscale);
              nextFaces.push({
                id: index,
                x: box.originX,
                y: box.originY,
                width: box.width,
                height: box.height,
                result,
              });
            }
            if (mountedRef.current) setFaces(nextFaces);
          } catch (cause) {
            if (mountedRef.current) {
              setError(cause instanceof Error ? cause.message : "Local face analysis failed.");
            }
          } finally {
            busyRef.current = false;
          }
        }
        if (mountedRef.current && streamRef.current) {
          animationRef.current = requestAnimationFrame((nextTimestamp) => void tick(nextTimestamp));
        }
      };
      animationRef.current = requestAnimationFrame((timestamp) => void tick(timestamp));
    } catch (cause) {
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
      detectorRef.current?.close();
      detectorRef.current = null;
      if (mountedRef.current) {
        setError(cause instanceof Error ? cause.message : "Could not start offline detection.");
        setStatus("Could not start.");
      }
    } finally {
      if (mountedRef.current) setStarting(false);
    }
  }

  function stopCamera() {
    if (animationRef.current !== null) cancelAnimationFrame(animationRef.current);
    animationRef.current = null;
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    detectorRef.current?.close();
    detectorRef.current = null;
    setRunning(false);
    setFaces([]);
    setStatus("Camera is off.");
  }

  return (
    <main className="mx-auto min-h-screen max-w-6xl px-5 py-10 text-slate-900 sm:px-8">
      <header className="mb-8">
        <p className="text-xs font-semibold uppercase tracking-[0.22em] text-slate-500">EmoSense · Offline mode</p>
        <h1 className="mt-2 text-3xl font-bold tracking-tight">Local camera detection</h1>
        <p className="mt-2 max-w-3xl text-slate-600">
          Face detection and emotion-model inference run in this browser using locally served model and WASM files.
          Camera frames are processed on this device and are not sent to the EmoSense API.
        </p>
      </header>

      <section className="grid gap-6 lg:grid-cols-[minmax(0,1.5fr)_minmax(280px,1fr)]">
        <div className="rounded-2xl border border-slate-200 bg-slate-950 p-3">
          <div className="relative aspect-[4/3] overflow-hidden rounded-xl bg-slate-900">
            <video ref={videoRef} autoPlay muted playsInline className="h-full w-full object-cover" />
            {!running && (
              <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 px-6 text-center text-white">
                <span className="text-lg font-semibold">Camera preview</span>
                <span className="text-sm text-slate-300">Start offline detection to enable your camera.</span>
              </div>
            )}
            {running && faces.map((face) => (
              <div
                key={face.id}
                className="absolute border-2 border-emerald-400"
                style={{
                  left: `${(face.x / (videoRef.current?.videoWidth || 1)) * 100}%`,
                  top: `${(face.y / (videoRef.current?.videoHeight || 1)) * 100}%`,
                  width: `${(face.width / (videoRef.current?.videoWidth || 1)) * 100}%`,
                  height: `${(face.height / (videoRef.current?.videoHeight || 1)) * 100}%`,
                }}
              >
                <span className="absolute -top-7 left-0 whitespace-nowrap rounded bg-emerald-500 px-2 py-1 text-xs font-semibold text-white">
                  {face.result.label} · {(face.result.confidence * 100).toFixed(1)}%
                </span>
              </div>
            ))}
          </div>
          <div className="flex flex-wrap items-center justify-between gap-3 px-1 pt-4">
            <p className="text-sm text-slate-300" role="status">{status}</p>
            {running ? (
              <button onClick={stopCamera} className="rounded-xl bg-white px-5 py-3 text-sm font-semibold text-slate-900" type="button">
                Stop camera
              </button>
            ) : (
              <button onClick={() => void startCamera()} disabled={starting} className="rounded-xl bg-emerald-400 px-5 py-3 text-sm font-semibold text-slate-950 disabled:opacity-50" type="button">
                {starting ? "Preparing offline models…" : "Start offline detection"}
              </button>
            )}
          </div>
        </div>

        <aside className="rounded-2xl border border-slate-200 p-5">
          <h2 className="text-lg font-semibold">Current detections</h2>
          <p className="mt-1 text-sm text-slate-500">Updates locally when a face is detected.</p>
          {error && <p role="alert" className="mt-4 rounded-lg bg-red-50 p-3 text-sm text-red-700">{error}</p>}
          {faces.length === 0 && !error && (
            <p className="mt-6 text-sm text-slate-500">No face result yet. Position your face in the camera preview.</p>
          )}
          <ul className="mt-4 space-y-3">
            {faces.map((face) => (
              <li key={face.id} className="rounded-xl bg-slate-50 p-4">
                <div className="flex items-center justify-between gap-3">
                  <span className="font-semibold">{face.result.label}</span>
                  <span className="text-sm font-mono">{(face.result.confidence * 100).toFixed(1)}%</span>
                </div>
                <div className="mt-2 h-2 overflow-hidden rounded-full bg-slate-200">
                  <div className="h-full rounded-full bg-emerald-500" style={{ width: `${face.result.confidence * 100}%` }} />
                </div>
                <p className="mt-2 text-xs text-slate-500">Model runtime: {face.result.processingMs.toFixed(1)} ms</p>
              </li>
            ))}
          </ul>
          <p className="mt-6 text-xs leading-5 text-slate-500">
            These are model scores, not verified measurements of a person&apos;s emotional state. Lighting, camera angle,
            expression, and model limitations can affect results.
          </p>
        </aside>
      </section>
    </main>
  );
}
