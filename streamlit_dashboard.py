"""Streamlit dashboard for real-time facial-expression estimates."""

from __future__ import annotations

import sys
import time
import os
from pathlib import Path
from typing import Any

import cv2
import plotly.graph_objects as go
import streamlit as st

from emotion_model import EMOTION_LABELS, ModelLoadError, load_emotion_model, predict_expression
from webcam_emotion import CAMERA_BACKENDS, CASCADE_FILENAME


CAMERA_INDEX = 0
FRAME_INTERVAL_SECONDS = 0.2
PREDICTION_INTERVAL_SECONDS = 5.0
MAX_FPS_SAMPLES = 20
MAX_TIMING_SAMPLES = 20
FRAME_TIMING_METRICS = (
    ("camera_read_ms", "Camera read"),
    ("grayscale_ms", "Grayscale conversion"),
    ("haar_detection_ms", "Haar detection"),
    ("cnn_inference_ms", "CNN prediction (all faces)"),
    ("annotation_conversion_ms", "Annotation + image conversion"),
    ("total_frame_ms", "Total frame processing"),
)


class CameraOpenError(RuntimeError):
    """Raised when no configured webcam backend can produce a frame."""


def _empty_statistics() -> dict[str, Any]:
    """Create fresh session statistics."""

    return {
        "started_at": time.perf_counter(),
        "ended_at": None,
        "frames_processed": 0,
        "total_face_detections": 0,
        "confidence_sum": 0.0,
        "confidence_samples": 0,
        "current_label": "No face detected",
        "current_confidence": 0.0,
        "class_counts": {label: 0 for label in EMOTION_LABELS},
        "frame_timestamps": [],
        "frame_timing_samples": [],
        "timing_error": None,
        "last_prediction_at": None,
        "cached_face_predictions": [],
    }


def _ensure_session_state() -> None:
    """Initialize dashboard state without recreating active resources."""

    defaults: dict[str, Any] = {
        "camera": None,
        "camera_backend": None,
        "face_cascade": None,
        "camera_active": False,
        "camera_error": None,
        "statistics": _empty_statistics(),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    statistics = st.session_state.statistics
    statistics.setdefault("frame_timing_samples", [])
    statistics.setdefault("timing_error", None)
    statistics.setdefault("last_prediction_at", None)
    statistics.setdefault("cached_face_predictions", [])


@st.cache_resource(show_spinner="Loading the EmoSense CNN model...")
def _get_model():
    """Load the existing trained model once per Streamlit process."""

    return load_emotion_model()


def _create_face_detector() -> cv2.CascadeClassifier:
    """Load the OpenCV Haar cascade used by the webcam application."""

    cascade_path = Path(cv2.data.haarcascades) / CASCADE_FILENAME
    if not cascade_path.is_file():
        raise FileNotFoundError(f"Haar cascade was not found: {cascade_path}")

    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise RuntimeError(f"Haar cascade could not be loaded: {cascade_path}")
    return detector


def _open_camera_for_dashboard(camera_index: int) -> tuple[cv2.VideoCapture, str]:
    """Open one camera, trying DirectShow before Media Foundation.

    Each failed probe is released before the next backend is attempted. The
    successful capture remains owned by the current Streamlit session.
    """

    attempts: list[str] = []
    for backend_name, backend in CAMERA_BACKENDS:
        camera: cv2.VideoCapture | None = None
        keep_camera = False
        try:
            camera = cv2.VideoCapture(camera_index, backend)
            if not camera.isOpened():
                attempts.append(f"{backend_name}: isOpened() returned False")
                continue

            ok, frame = camera.read()
            if not ok or frame is None or frame.size == 0:
                attempts.append(f"{backend_name}: first frame was invalid")
                continue

            print(
                f"Dashboard webcam started: index={camera_index}, backend={backend_name}, "
                f"frame={frame.shape[1]}x{frame.shape[0]}, pid={os.getpid()}"
            )
            keep_camera = True
            return camera, backend_name
        except cv2.error as exc:
            attempts.append(f"{backend_name}: {type(exc).__name__}: {exc}")
        finally:
            if camera is not None and not keep_camera:
                camera.release()

    details = "; ".join(attempts) if attempts else "no backend attempts were completed"
    raise CameraOpenError(
        f"Camera index {camera_index} could not be opened. "
        f"Interpreter={sys.executable}; OpenCV={cv2.__version__}; "
        f"attempts: {details}"
    )


def _release_camera() -> None:
    """Release the session camera safely and make the operation idempotent."""

    if st.session_state.get("camera_active"):
        st.session_state.statistics["ended_at"] = time.perf_counter()
    camera = st.session_state.get("camera")
    if camera is not None:
        try:
            camera.release()
        except cv2.error as exc:
            print(f"Camera release warning: {exc}", file=sys.stderr)
    st.session_state.camera = None
    st.session_state.camera_backend = None
    st.session_state.camera_active = False


def _start_camera(camera_index: int) -> None:
    """Start one camera for this Streamlit session if one is not active."""

    if st.session_state.camera_active and st.session_state.camera is not None:
        return

    _release_camera()
    st.session_state.camera_error = None
    try:
        # Loading before opening the camera avoids holding the device if the model fails.
        _get_model()
        st.session_state.face_cascade = _create_face_detector()
        camera_result = _open_camera_for_dashboard(camera_index)
        camera, backend_name = camera_result
        st.session_state.camera = camera
        st.session_state.camera_backend = backend_name
        st.session_state.camera_active = True
        st.session_state.statistics = _empty_statistics()
    except (CameraOpenError, FileNotFoundError, ModelLoadError, RuntimeError, OSError, cv2.error) as exc:
        _release_camera()
        st.session_state.camera_error = str(exc)


def _reset_statistics() -> None:
    """Reset counters while keeping an active camera running."""

    st.session_state.statistics = _empty_statistics()


def _calculate_fps(timestamps: list[float]) -> float:
    """Calculate an average FPS over the most recent processed frames."""

    if len(timestamps) < 2:
        return 0.0
    elapsed = timestamps[-1] - timestamps[0]
    return (len(timestamps) - 1) / elapsed if elapsed > 0 else 0.0


def _timing_now(statistics: dict[str, Any]) -> float | None:
    """Read the high-resolution clock without allowing timing failures to stop video."""

    try:
        return time.perf_counter()
    except (OSError, OverflowError, RuntimeError) as exc:
        if statistics["timing_error"] is None:
            statistics["timing_error"] = f"{type(exc).__name__}: {exc}"
            print(f"Timing warning: {statistics['timing_error']}", file=sys.stderr)
        return None


def _elapsed_ms(start: float | None, end: float | None) -> float | None:
    """Return a valid elapsed duration in milliseconds, or omit the sample."""

    if start is None or end is None or end < start:
        return None
    return (end - start) * 1000


def _record_frame_timings(
    statistics: dict[str, Any],
    timings: dict[str, float | None],
) -> None:
    """Keep only the latest frame-attempt timing samples."""

    samples: list[dict[str, float | None]] = statistics["frame_timing_samples"]
    samples.append(timings)
    del samples[:-MAX_TIMING_SAMPLES]


def _render_frame_timings(statistics: dict[str, Any]) -> None:
    """Display rolling average and maximum latency for each processing stage."""

    samples: list[dict[str, float | None]] = statistics["frame_timing_samples"]
    rows = []
    for metric, label in FRAME_TIMING_METRICS:
        values = [sample[metric] for sample in samples if sample[metric] is not None]
        if values:
            average = sum(values) / len(values)
            maximum = max(values)
            average_text = f"{average:.2f} ms"
            maximum_text = f"{maximum:.2f} ms"
        else:
            average_text = "—"
            maximum_text = "—"
        rows.append(
            {
                "Stage": label,
                "Rolling average": average_text,
                "Rolling maximum": maximum_text,
            }
        )

    st.markdown("### Frame-processing latency")
    st.caption(f"Last up to {MAX_TIMING_SAMPLES} frame attempts; FPS is shown separately.")
    st.caption("CNN latency averages include prediction updates only.")
    st.caption("Total frame time ends after RGB conversion; Streamlit rendering and transport are not included.")
    st.table(rows)
    if statistics["timing_error"]:
        st.warning(f"Timing measurements unavailable for some samples: {statistics['timing_error']}")


def _process_frame() -> tuple[Any, int]:
    """Read, annotate, and classify one webcam frame."""

    camera = st.session_state.camera
    face_cascade = st.session_state.face_cascade
    if camera is None or face_cascade is None:
        raise RuntimeError("The camera is not initialized.")

    statistics = st.session_state.statistics
    frame_start = _timing_now(statistics)
    timings: dict[str, float | None] = {
        metric: None for metric, _ in FRAME_TIMING_METRICS
    }

    try:
        stage_start = _timing_now(statistics)
        ok, frame = camera.read()
        timings["camera_read_ms"] = _elapsed_ms(stage_start, _timing_now(statistics))
        if not ok or frame is None or frame.size == 0:
            raise RuntimeError("The webcam returned an invalid frame.")

        stage_start = _timing_now(statistics)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        timings["grayscale_ms"] = _elapsed_ms(stage_start, _timing_now(statistics))

        stage_start = _timing_now(statistics)
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
        )
        timings["haar_detection_ms"] = _elapsed_ms(stage_start, _timing_now(statistics))

        statistics["frames_processed"] += 1
        if faces is None or len(faces) == 0:
            faces = ()
            has_faces = False
        else:
            has_faces = True
        statistics["total_face_detections"] += len(faces)

        prediction_check_time = _timing_now(statistics)
        cached_face_predictions: list[tuple[str, float]] = statistics["cached_face_predictions"]
        prediction_interval = float(st.session_state.prediction_interval_seconds)
        if prediction_check_time is None:
            prediction_due = not cached_face_predictions
        else:
            last_prediction_at = statistics["last_prediction_at"]
            prediction_due = (
                last_prediction_at is None
                or prediction_check_time - last_prediction_at >= prediction_interval
            )

        if not has_faces:
            cached_face_predictions = []
            statistics["cached_face_predictions"] = cached_face_predictions

        predictions: list[tuple[int, str, float]] = []
        annotations: list[tuple[int, int, int, int, str, float]] = []
        cnn_inference_total_ms = 0.0
        cnn_timing_valid = True
        updated_face_predictions: list[tuple[str, float]] = []
        if prediction_due:
            for x, y, width, height in faces:
                face_gray = gray[y : y + height, x : x + width]
                inference_start = _timing_now(statistics)
                try:
                    label, confidence = predict_expression(_get_model(), face_gray)
                except (ValueError, cv2.error) as exc:
                    label = "Unavailable"
                    confidence = 0.0
                    print(f"Prediction warning: {exc}", file=sys.stderr)
                finally:
                    inference_ms = _elapsed_ms(inference_start, _timing_now(statistics))
                    if inference_ms is None:
                        cnn_timing_valid = False
                    else:
                        cnn_inference_total_ms += inference_ms

                updated_face_predictions.append((label, confidence))
                if label in statistics["class_counts"]:
                    statistics["class_counts"][label] += 1
                    statistics["confidence_sum"] += confidence
                    statistics["confidence_samples"] += 1
            if has_faces:
                cached_face_predictions = updated_face_predictions
                statistics["cached_face_predictions"] = cached_face_predictions
                completed_prediction_at = _timing_now(statistics)
                if completed_prediction_at is not None:
                    statistics["last_prediction_at"] = completed_prediction_at
        if prediction_due:
            frame_predictions = updated_face_predictions
        elif len(cached_face_predictions) == len(faces):
            frame_predictions = cached_face_predictions
        else:
            frame_predictions = [("Prediction pending", 0.0) for _ in faces]

        for (x, y, width, height), (label, confidence) in zip(faces, frame_predictions):
            predictions.append((int(width * height), label, confidence))
            annotations.append((x, y, width, height, label, confidence))
        if prediction_due and has_faces and cnn_timing_valid:
            timings["cnn_inference_ms"] = cnn_inference_total_ms

        if predictions:
            _, label, confidence = max(predictions, key=lambda item: item[0])
            statistics["current_label"] = label
            statistics["current_confidence"] = confidence
        else:
            statistics["current_label"] = "No face detected"
            statistics["current_confidence"] = 0.0

        stage_start = _timing_now(statistics)
        for x, y, width, height, label, confidence in annotations:
            color = (
                (245, 158, 11)
                if label in {"Unavailable", "Prediction pending"}
                else (35, 197, 94)
            )
            cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
            text = (
                label
                if label == "Prediction pending"
                else f"Estimate: {label} ({confidence:.1%})"
            )
            text_y = y - 10 if y >= 30 else y + height + 25
            cv2.putText(
                frame,
                text,
                (x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2,
                cv2.LINE_AA,
            )

        cv2.putText(
            frame,
            "Visible facial-expression estimate | Streamlit dashboard",
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        timings["annotation_conversion_ms"] = _elapsed_ms(stage_start, _timing_now(statistics))

        timestamp = _timing_now(statistics)
        if timestamp is not None:
            timestamps: list[float] = statistics["frame_timestamps"]
            timestamps.append(timestamp)
            del timestamps[:-MAX_FPS_SAMPLES]
        return frame_rgb, len(faces)
    finally:
        timings["total_frame_ms"] = _elapsed_ms(frame_start, _timing_now(statistics))
        _record_frame_timings(statistics, timings)


def _format_duration(seconds: float) -> str:
    """Format a duration for the session-statistics card."""

    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _distribution_chart(class_counts: dict[str, int]) -> go.Figure:
    """Build the seven-class Plotly distribution chart."""

    colors = [
        "#fb7185",
        "#c084fc",
        "#a78bfa",
        "#34d399",
        "#60a5fa",
        "#fbbf24",
        "#94a3b8",
    ]
    figure = go.Figure(
        go.Bar(
            x=list(class_counts.keys()),
            y=list(class_counts.values()),
            marker_color=colors,
            hovertemplate="%{x}: %{y} detections<extra></extra>",
        )
    )
    figure.update_layout(
        template="plotly_dark",
        height=320,
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#cbd5e1"},
        xaxis={"title": "Visible expression estimate", "showgrid": False},
        yaxis={"title": "Face detections", "rangemode": "tozero", "gridcolor": "#243244"},
    )
    return figure


def _render_metric(label: str, value: str, detail: str = "") -> None:
    """Render a consistently styled metric card."""

    detail_markup = f'<div class="metric-detail">{detail}</div>' if detail else ""
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>{detail_markup}</div>',
        unsafe_allow_html=True,
    )


@st.fragment(run_every=FRAME_INTERVAL_SECONDS)
def _render_live_dashboard() -> None:
    """Render and refresh the live dashboard section."""

    statistics = st.session_state.statistics
    if st.session_state.camera_active:
        try:
            frame, face_count = _process_frame()
            left_column, right_column = st.columns([1.45, 1], gap="large")
            with left_column:
                st.image(frame, channels="RGB", width="stretch")
                backend = st.session_state.camera_backend or "OpenCV"
                st.caption(f"Camera active · {backend} · {face_count} face(s) visible")
            with right_column:
                _render_metric(
                    "Current estimate",
                    statistics["current_label"],
                    f'Latest result retained between {st.session_state.prediction_interval_seconds:.0f}s CNN updates',
                )
                _render_metric("Confidence", f'{statistics["current_confidence"]:.1%}', "Model probability for the current estimate")
                _render_metric(
                    "Processed FPS",
                    f"{_calculate_fps(statistics['frame_timestamps']):.1f}",
                    "Recent completed-frame cadence; separate from processing latency",
                )
                _render_metric("Face detections", f'{statistics["total_face_detections"]:,}', "Cumulative detections this session")
        except (RuntimeError, cv2.error, OSError) as exc:
            _release_camera()
            st.session_state.camera_error = str(exc)
            st.error(f"Camera stopped: {exc}")
    else:
        st.info("Camera is stopped. Select **Start Camera** to begin live facial-expression estimates.")

    end_time = statistics["ended_at"] or time.perf_counter()
    elapsed = end_time - statistics["started_at"] if statistics["frames_processed"] else 0.0
    average_confidence = (
        statistics["confidence_sum"] / statistics["confidence_samples"]
        if statistics["confidence_samples"]
        else 0.0
    )
    stat_one, stat_two, stat_three, stat_four = st.columns(4)
    with stat_one:
        _render_metric("Session duration", _format_duration(elapsed))
    with stat_two:
        _render_metric("Frames processed", f'{statistics["frames_processed"]:,}')
    with stat_three:
        _render_metric("Average confidence", f"{average_confidence:.1%}")
    with stat_four:
        _render_metric("Prediction samples", f'{statistics["confidence_samples"]:,}')

    _render_frame_timings(statistics)
    st.markdown("### Seven-class expression distribution")
    st.plotly_chart(_distribution_chart(statistics["class_counts"]), width="stretch", config={"displayModeBar": False})


def _apply_dark_theme() -> None:
    """Apply the dashboard's dark visual system."""

    st.markdown(
        """
        <style>
        .stApp { background: #0b1220; color: #e2e8f0; }
        [data-testid="stAppViewContainer"] { background: #0b1220; }
        [data-testid="stSidebar"] { background: #111827; border-right: 1px solid #243244; }
        [data-testid="stHeader"] { background: rgba(11, 18, 32, 0.85); }
        .block-container { padding-top: 2.5rem; padding-bottom: 3rem; max-width: 1400px; }
        .hero { padding: 1.5rem 1.75rem; border: 1px solid #243244; border-radius: 18px;
                background: linear-gradient(135deg, #172554 0%, #111827 58%, #0f172a 100%);
                margin-bottom: 1.25rem; }
        .hero h1 { margin: 0; color: #f8fafc; font-size: 2.15rem; letter-spacing: -0.03em; }
        .hero p { color: #cbd5e1; margin: 0.5rem 0 0; font-size: 1rem; }
        .metric-card { background: #111c2f; border: 1px solid #243244; border-radius: 14px;
                       padding: 0.9rem 1rem; min-height: 84px; margin-bottom: 0.7rem; }
        .metric-label { color: #94a3b8; font-size: 0.75rem; text-transform: uppercase;
                        letter-spacing: 0.08em; font-weight: 700; }
        .metric-value { color: #f8fafc; font-size: 1.45rem; font-weight: 750; margin-top: 0.25rem; }
        .metric-detail { color: #64748b; font-size: 0.72rem; margin-top: 0.2rem; }
        .disclaimer { color: #cbd5e1; background: #172033; border-left: 4px solid #60a5fa;
                      padding: 0.75rem 1rem; border-radius: 8px; margin-bottom: 1.25rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Run the EmoSense Streamlit dashboard."""

    st.set_page_config(page_title="EmoSense Dashboard", page_icon="🎭", layout="wide")
    _ensure_session_state()
    _apply_dark_theme()

    st.markdown(
        '<div class="hero"><h1>EmoSense</h1><p>Real-time facial-expression estimation dashboard</p></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="disclaimer"><strong>Important:</strong> Predictions estimate visible facial expressions from the camera image. '
        'They do not determine or measure a person\'s actual emotional state.</div>',
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("## Controls")
        camera_index = st.number_input(
            "Camera index",
            min_value=0,
            max_value=9,
            value=CAMERA_INDEX,
            step=1,
            disabled=st.session_state.camera_active,
            help="The default webcam is usually index 0.",
        )
        st.number_input(
            "CNN prediction interval (seconds)",
            min_value=1.0,
            max_value=30.0,
            value=PREDICTION_INTERVAL_SECONDS,
            step=1.0,
            key="prediction_interval_seconds",
            help="Minimum delay after one prediction batch finishes before another begins.",
        )
        start_camera, stop_camera = st.columns(2)
        with start_camera:
            if st.button("Start Camera", type="primary", width="stretch", disabled=st.session_state.camera_active):
                _start_camera(int(camera_index))
                st.rerun()
        with stop_camera:
            if st.button("Stop Camera", width="stretch", disabled=not st.session_state.camera_active):
                _release_camera()
                st.rerun()

        if st.button("Reset Statistics", width="stretch"):
            _reset_statistics()
            st.rerun()

        st.markdown("---")
        st.caption("The dashboard opens one webcam stream for this browser session. Stop it before launching another webcam consumer.")

        if st.session_state.camera_error:
            st.error(st.session_state.camera_error)

    st.markdown("### Live monitoring")
    _render_live_dashboard()


if __name__ == "__main__":
    main()
