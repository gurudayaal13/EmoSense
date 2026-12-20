"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import {
  assertApiConfigured,
  predictFrame,
  type EmotionLabel,
  type PredictionResponse,
} from "@/lib/emotion-api";
import {
  updateFaceTracks,
  type TrackedFace,
} from "@/lib/face-tracking";

const FRAME_INTERVAL_MS = 1000;
const JPEG_QUALITY = 0.82;

type CameraState = "idle" | "requesting" | "running";
type EmotionCounts = Record<EmotionLabel, number>;

const emptyEmotionCounts = (): EmotionCounts => ({
  Angry: 0,
  Disgust: 0,
  Fear: 0,
  Happy: 0,
  Sad: 0,
  Surprise: 0,
  Neutral: 0,
});

function cameraErrorMessage(error: unknown) {
  if (error instanceof DOMException) {
    if (error.name === "NotAllowedError" || error.name === "SecurityError") {
      return "Camera access was denied. Allow camera permission in your browser settings, then try again.";
    }
    if (error.name === "NotFoundError" || error.name === "DevicesNotFoundError") {
      return "No camera was found. Connect a camera and try again.";
    }
    if (error.name === "NotReadableError" || error.name === "TrackStartError") {
      return "The camera is unavailable or already in use by another application.";
    }
  }
  return error instanceof Error ? error.message : "The camera could not be started.";
}

function blobFromCanvas(canvas: HTMLCanvasElement) {
  return new Promise<Blob>((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (blob) {
          resolve(blob);
        } else {
          reject(new Error("The current camera frame could not be encoded."));
        }
      },
      "image/jpeg",
      JPEG_QUALITY,
    );
  });
}

export function useEmotionDetection() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const requestRef = useRef<AbortController | null>(null);
  const inFlightRef = useRef(false);
  const generationRef = useRef(0);
  const trackedFacesRef = useRef<TrackedFace[]>([]);
  const nextFaceIdRef = useRef(0);

  const [cameraState, setCameraState] = useState<CameraState>("idle");
  const [isProcessing, setIsProcessing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [displayFaces, setDisplayFaces] = useState<
    ReturnType<typeof updateFaceTracks>["displayFaces"]
  >([]);
  const [emotionCounts, setEmotionCounts] = useState<EmotionCounts>(emptyEmotionCounts);
  const [sampleCount, setSampleCount] = useState(0);
  const [videoDimensions, setVideoDimensions] = useState({ width: 4, height: 3 });

  const releaseResources = useCallback(() => {
    if (intervalRef.current !== null) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
    requestRef.current?.abort();
    requestRef.current = null;
    inFlightRef.current = false;
    trackedFacesRef.current = [];
    nextFaceIdRef.current = 0;

    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, []);

  const captureAndPredict = useCallback(async (generation: number) => {
    const video = videoRef.current;
    if (
      generation !== generationRef.current ||
      inFlightRef.current ||
      !video ||
      video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
      video.videoWidth === 0 ||
      video.videoHeight === 0
    ) {
      return;
    }

    inFlightRef.current = true;
    setIsProcessing(true);
    setPrediction(null);
    const controller = new AbortController();
    requestRef.current = controller;

    try {
      const canvas = document.createElement("canvas");
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const context = canvas.getContext("2d");
      if (!context) {
        throw new Error("The browser could not prepare a camera frame.");
      }

      context.drawImage(video, 0, 0, canvas.width, canvas.height);
      const frame = await blobFromCanvas(canvas);
      const result = await predictFrame(frame, controller.signal);
      if (generation !== generationRef.current) {
        return;
      }

      setPrediction(result);
      const tracking = updateFaceTracks(
        trackedFacesRef.current,
        result.faces,
        nextFaceIdRef.current,
      );
      trackedFacesRef.current = tracking.tracks;
      nextFaceIdRef.current = tracking.nextId;
      setDisplayFaces(tracking.displayFaces);
      setSampleCount((count) => count + 1);
      setEmotionCounts((counts) => {
        const nextCounts = { ...counts };
        for (const face of result.faces) {
          nextCounts[face.label] += 1;
        }
        return nextCounts;
      });
      setError(null);
    } catch (captureError) {
      if (
        generation === generationRef.current &&
        !(captureError instanceof DOMException && captureError.name === "AbortError")
      ) {
        const message =
          captureError instanceof TypeError
            ? "Cannot reach the EmoSense API. Check that the backend is running and that its CORS settings allow this website."
            : captureError instanceof Error
              ? captureError.message
              : "The camera frame could not be processed.";
        setError(message);
        setPrediction(null);
        trackedFacesRef.current = [];
        nextFaceIdRef.current = 0;
        setDisplayFaces([]);
      }
    } finally {
      if (generation === generationRef.current) {
        requestRef.current = null;
        inFlightRef.current = false;
        setIsProcessing(false);
      }
    }
  }, []);

  const start = useCallback(async () => {
    if (cameraState !== "idle") {
      return;
    }

    const generation = generationRef.current + 1;
    generationRef.current = generation;
    releaseResources();
    setError(null);
    setPrediction(null);
    setDisplayFaces([]);
    trackedFacesRef.current = [];
    nextFaceIdRef.current = 0;
    setEmotionCounts(emptyEmotionCounts());
    setSampleCount(0);
    setIsProcessing(false);
    setVideoDimensions({ width: 4, height: 3 });
    setCameraState("requesting");

    try {
      assertApiConfigured();
    } catch (configurationError) {
      setError(cameraErrorMessage(configurationError));
      setCameraState("idle");
      return;
    }

    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("This browser does not support webcam access.");
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      });

      if (generation !== generationRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }

      streamRef.current = stream;
      const video = videoRef.current;
      if (!video) {
        throw new Error("The webcam preview is unavailable.");
      }

      video.srcObject = stream;
      await video.play();
      if (generation !== generationRef.current) {
        releaseResources();
        return;
      }

      setVideoDimensions({ width: video.videoWidth, height: video.videoHeight });
      setCameraState("running");
      void captureAndPredict(generation);
      intervalRef.current = setInterval(() => {
        void captureAndPredict(generation);
      }, FRAME_INTERVAL_MS);
    } catch (cameraError) {
      if (generation === generationRef.current) {
        releaseResources();
        setError(cameraErrorMessage(cameraError));
        setCameraState("idle");
      }
    }
  }, [cameraState, captureAndPredict, releaseResources]);

  const stop = useCallback(() => {
    generationRef.current += 1;
    releaseResources();
    setCameraState("idle");
    setIsProcessing(false);
    setPrediction(null);
    setDisplayFaces([]);
  }, [releaseResources]);

  useEffect(
    () => () => {
      generationRef.current += 1;
      releaseResources();
    },
    [releaseResources],
  );

  return {
    cameraState,
    emotionCounts,
    error,
    displayFaces,
    isProcessing,
    prediction,
    sampleCount,
    videoDimensions,
    start,
    stop,
    videoRef,
  };
}
