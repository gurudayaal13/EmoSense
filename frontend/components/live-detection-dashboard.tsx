"use client";

import Link from "next/link";
import type { CSSProperties } from "react";

import { Brand } from "@/components/brand";
import { useEmotionDetection } from "@/hooks/use-emotion-detection";
import { EMOTION_LABELS } from "@/lib/emotion-api";

const emotionColors: Record<(typeof EMOTION_LABELS)[number], string> = {
  Angry: "#f17f83",
  Disgust: "#a6c779",
  Fear: "#b69df4",
  Happy: "#66e4ba",
  Sad: "#7ea8ef",
  Surprise: "#f1bf70",
  Neutral: "#9aa8bd",
};

export function LiveDetectionDashboard() {
  const {
    cameraState,
    emotionCounts,
    error,
    displayFaces,
    isProcessing,
    prediction,
    sampleCount,
    start,
    stop,
    videoRef,
    videoDimensions,
  } = useEmotionDetection();
  const totalPredictions = Object.values(emotionCounts).reduce(
    (total, count) => total + count,
    0,
  );
  const videoWidth = videoDimensions.width;
  const videoHeight = videoDimensions.height;
  const cameraIsActive = cameraState !== "idle";

  return (
    <main className="dashboard-page">
      <header className="dashboard-header">
        <div className="dashboard-header-inner">
          <div className="dashboard-brand">
            <Brand />
          </div>
          <Link className="dashboard-back-link" href="/">
            <span aria-hidden="true">←</span> Back to project
          </Link>
        </div>
      </header>

      <div className="dashboard-content page-width">
        <div className="dashboard-intro">
          <div>
            <p className="eyebrow">
              <span className="eyebrow-dot" />
              EMOSENSE / LIVE EXPRESSION ANALYSIS
            </p>
            <h1>Live detection</h1>
            <p className="dashboard-description">
              Explore facial-expression predictions from your camera using the EmoSense model.
            </p>
          </div>
          <div
            aria-live="polite"
            className={`camera-status ${cameraIsActive ? "camera-status-active" : ""}`}
          >
            <span aria-hidden="true" />
            {cameraState === "requesting"
              ? "Requesting camera"
              : cameraState === "running"
                ? "Camera active"
                : "Camera off"}
          </div>
        </div>

        {error && (
          <div className="dashboard-alert" role="alert">
            <span aria-hidden="true">!</span>
            <p>{error}</p>
          </div>
        )}

        <div className="dashboard-grid">
          <section aria-label="Webcam preview" className="preview-card">
            <div className="preview-card-header">
              <div>
                <p className="card-overline">CAMERA FEED</p>
                <h2>Live preview</h2>
              </div>
              <span className={`feed-indicator ${cameraIsActive ? "feed-indicator-active" : ""}`}>
                <span aria-hidden="true" />
                {cameraState === "running" ? "LIVE" : cameraState === "requesting" ? "WAIT" : "OFF"}
              </span>
            </div>

            <div
              className={`video-stage ${cameraState === "running" ? "video-stage-active" : ""}`}
              style={{ aspectRatio: `${videoWidth} / ${videoHeight}` }}
            >
              <video
                aria-label="Live webcam preview"
                autoPlay
                className="webcam-video"
                muted
                playsInline
                ref={videoRef}
              />
              {!cameraIsActive && (
                <div className="preview-placeholder">
                  <div aria-hidden="true" className="preview-camera-icon">
                    <svg fill="none" viewBox="0 0 32 32">
                      <rect
                        height="19"
                        rx="3"
                        stroke="currentColor"
                        strokeWidth="1.5"
                        width="22"
                        x="2.5"
                        y="6.5"
                      />
                      <path
                        d="m25 13 5-3v12l-5-3"
                        stroke="currentColor"
                        strokeLinejoin="round"
                        strokeWidth="1.5"
                      />
                      <path d="M7 25h13" stroke="currentColor" strokeLinecap="round" />
                    </svg>
                  </div>
                  <strong>Your camera preview appears here</strong>
                  <span>Start detection to request camera access.</span>
                </div>
              )}
              {cameraState === "requesting" && (
                <div aria-live="polite" className="preview-loading">
                  <span className="loading-spinner" />
                  <span>Waiting for camera access…</span>
                </div>
              )}
              {cameraState === "running" &&
                displayFaces.map((face) => (
                  <div
                    aria-label={
                      face.label && face.confidence !== undefined
                        ? `${face.label}, ${(face.confidence * 100).toFixed(1)}% confidence`
                        : "Face detection temporarily missed"
                    }
                    className="face-box"
                    key={face.id}
                    style={{
                      left: `${(face.bbox.x / videoWidth) * 100}%`,
                      top: `${(face.bbox.y / videoHeight) * 100}%`,
                      width: `${(face.bbox.width / videoWidth) * 100}%`,
                      height: `${(face.bbox.height / videoHeight) * 100}%`,
                      "--face-accent": face.label ? emotionColors[face.label] : "#9aa8bd",
                    } as CSSProperties & { "--face-accent": string }}
                  >
                    <span className="face-box-label">
                      {face.label && face.confidence !== undefined
                        ? `${face.label} ${(face.confidence * 100).toFixed(0)}%`
                        : "Detection missed"}
                    </span>
                  </div>
                ))}
              {cameraState === "running" && isProcessing && (
                <div aria-live="polite" className="frame-processing">
                  <span className="loading-spinner" />
                  Analyzing frame
                </div>
              )}
            </div>

            <div className="preview-controls">
              <div className="preview-note">
                <span aria-hidden="true" />
                {cameraState === "requesting"
                  ? "Approve camera access in your browser"
                  : cameraState === "running"
                    ? "Frame checks run every second; pending requests never overlap"
                    : "Camera permission is requested only after you start"}
              </div>
              {cameraState === "idle" ? (
                <button
                  className="button button-primary dashboard-control"
                  onClick={() => void start()}
                  type="button"
                >
                  Start detection <span aria-hidden="true">↗</span>
                </button>
              ) : (
                <button
                  className="button button-secondary dashboard-control"
                  onClick={stop}
                  type="button"
                >
                  Stop camera
                </button>
              )}
            </div>
          </section>

          <aside className="analytics-column" aria-label="Live analytics">
            <section aria-labelledby="emotion-distribution-title" className="analytics-card">
              <div className="analytics-card-header">
                <div>
                  <p className="card-overline">SESSION ANALYTICS</p>
                  <h2 id="emotion-distribution-title">Emotion distribution</h2>
                </div>
                <span className="sample-count">{sampleCount} frames</span>
              </div>
              <p className="chart-caption">
                Based on {totalPredictions} face prediction{totalPredictions === 1 ? "" : "s"}{" "}
                returned by the model.
              </p>
              <div className="emotion-chart">
                {EMOTION_LABELS.map((label) => {
                  const count = emotionCounts[label];
                  const percentage =
                    totalPredictions > 0 ? (count / totalPredictions) * 100 : 0;
                  return (
                    <div className="emotion-row" key={label}>
                      <div className="emotion-row-label">
                        <span style={{ backgroundColor: emotionColors[label] }} />
                        <span>{label}</span>
                      </div>
                      <div
                        aria-label={`${label}: ${count} predictions, ${percentage.toFixed(1)} percent`}
                        className="emotion-bar-track"
                        role="img"
                      >
                        <span
                          className="emotion-bar-fill"
                          style={{
                            width: `${percentage}%`,
                            backgroundColor: emotionColors[label],
                          }}
                        />
                      </div>
                      <span className="emotion-count">{count}</span>
                    </div>
                  );
                })}
              </div>
              <p className="chart-footnote">
                Counts update only when the backend returns a face prediction.
              </p>
            </section>

            <section aria-labelledby="detections-title" className="analytics-card detections-card">
              <div className="analytics-card-header">
                <div>
                  <p className="card-overline">LATEST FRAME</p>
                  <h2 id="detections-title">Detected faces</h2>
                </div>
                {prediction && <span className="face-count">{prediction.face_count}</span>}
              </div>
              {isProcessing && (
                <p aria-live="polite" className="detection-loading">
                  <span className="loading-spinner" />
                  Waiting for model results…
                </p>
              )}
              {!isProcessing && prediction && prediction.faces.length === 0 && (
                <p className="detection-empty">No faces detected in the latest frame.</p>
              )}
              {prediction && prediction.faces.length > 0 && (
                <ul className="detection-list">
                  {prediction.faces.map((face, index) => (
                    <li className="detection-item" key={`${face.bbox.x}-${face.bbox.y}-${index}`}>
                      <span
                        aria-hidden="true"
                        className="detection-swatch"
                        style={{ backgroundColor: emotionColors[face.label] }}
                      />
                      <span className="detection-emotion">{face.label}</span>
                      <span className="detection-confidence">
                        {(face.confidence * 100).toFixed(1)}%
                      </span>
                    </li>
                  ))}
                </ul>
              )}
              {!prediction && !isProcessing && (
                <p className="detection-empty">Start detection to see model results.</p>
              )}
              {prediction && (
                <p className="inference-time">
                  Model processing <strong>{prediction.processing_ms.toFixed(0)} ms</strong>
                </p>
              )}
            </section>
          </aside>
        </div>
        <p className="privacy-note">
          Camera frames are sent to the configured EmoSense API for analysis and are not saved by
          the backend.
        </p>
      </div>
    </main>
  );
}
