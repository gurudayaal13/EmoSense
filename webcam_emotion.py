"""Real-time webcam expression-pattern estimation for EmoSense."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

from emotion_model import ModelLoadError, load_emotion_model, predict_expression


WINDOW_NAME = "EmoSense - Facial Expression Estimate"
CASCADE_FILENAME = "haarcascade_frontalface_default.xml"
CAMERA_BACKENDS = (
    ("CAP_DSHOW", cv2.CAP_DSHOW),
    ("CAP_MSMF", cv2.CAP_MSMF),
)


def _open_camera(camera_index: int) -> tuple[cv2.VideoCapture, str] | None:
    """Open index 0 with DirectShow, falling back to Media Foundation."""

    attempts: list[str] = []
    for backend_name, backend in CAMERA_BACKENDS:
        camera: cv2.VideoCapture | None = None
        try:
            camera = cv2.VideoCapture(camera_index, backend)
            if not camera.isOpened():
                attempts.append(f"{backend_name}: isOpened() returned False")
                camera.release()
                continue

            ok, frame = camera.read()
            if not ok or frame is None or frame.size == 0:
                attempts.append(f"{backend_name}: first frame was invalid")
                camera.release()
                continue

            print(
                f"Webcam started: index={camera_index}, backend={backend_name}, "
                f"frame={frame.shape[1]}x{frame.shape[0]}"
            )
            return camera, backend_name
        except cv2.error as exc:
            attempts.append(f"{backend_name}: {exc}")
            if camera is not None:
                camera.release()

    print(
        f"Webcam error: could not open camera index {camera_index}. "
        f"Attempts: {'; '.join(attempts)}",
        file=sys.stderr,
    )
    return None


def run_webcam(camera_index: int = 0, model_path: str | Path | None = None) -> None:
    """Run webcam face detection and expression-pattern estimation."""

    try:
        model = load_emotion_model(model_path)
    except ModelLoadError as exc:
        print(f"Model error: {exc}", file=sys.stderr)
        return

    cascade_path = Path(cv2.data.haarcascades) / CASCADE_FILENAME
    cascade_classifier = getattr(cv2, "CascadeClassifier", None)
    if cascade_classifier is None:
        print(
            "Face detector error: this OpenCV build does not expose "
            "CascadeClassifier; install an OpenCV build with Haar-cascade support.",
            file=sys.stderr,
        )
        return
    if not cascade_path.is_file():
        print(f"Face detector error: Haar cascade was not found: {cascade_path}", file=sys.stderr)
        return

    face_cascade = cascade_classifier(str(cascade_path))
    if face_cascade.empty():
        print(f"Face detector error: could not load {cascade_path}", file=sys.stderr)
        return

    camera_result = _open_camera(camera_index)
    if camera_result is None:
        return
    camera, backend_name = camera_result

    print(f"Press Q to quit ({backend_name}).")
    try:
        while True:
            ok, frame = camera.read()
            if not ok or frame is None or frame.size == 0:
                print("Webcam error: received an invalid frame", file=sys.stderr)
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
            )

            for x, y, width, height in faces:
                face_gray = gray[y : y + height, x : x + width]
                try:
                    label, confidence = predict_expression(model, face_gray)
                except (ValueError, cv2.error) as exc:
                    label = "Unavailable"
                    confidence = 0.0
                    print(f"Prediction warning: {exc}", file=sys.stderr)

                cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 0), 2)
                text = f"Estimate: {label} ({confidence:.1%})"
                text_y = y - 10 if y >= 30 else y + height + 25
                cv2.putText(
                    frame,
                    text,
                    (x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            cv2.putText(
                frame,
                "Visible expression pattern estimate | Q: quit",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(WINDOW_NAME, frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Webcam stopped.")


if __name__ == "__main__":
    run_webcam()
