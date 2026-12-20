"""One-shot webcam diagnostics for Windows OpenCV backends."""

from __future__ import annotations

import cv2


BACKENDS = (
    ("CAP_DSHOW", cv2.CAP_DSHOW),
    ("CAP_MSMF", cv2.CAP_MSMF),
)


def test_camera(camera_index: int, backend_name: str, backend: int) -> None:
    """Open one camera/backend combination, read once, and release it."""

    camera = None
    opened = False
    frame_read = False
    frame_dimensions = None
    error = None

    try:
        camera = cv2.VideoCapture(camera_index, backend)
        opened = camera.isOpened()
        if opened:
            frame_read, frame = camera.read()
            if frame_read and frame is not None:
                frame_dimensions = tuple(frame.shape)
    except cv2.error as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        if camera is not None:
            camera.release()

    result = (
        f"index={camera_index} backend={backend_name} "
        f"isOpened={opened} frame_read={frame_read} "
        f"frame_dimensions={frame_dimensions}"
    )
    if error is not None:
        result += f" error={error}"
    print(result, flush=True)


def main() -> None:
    print(f"cv2_version={cv2.__version__}", flush=True)
    for camera_index in range(4):
        for backend_name, backend in BACKENDS:
            test_camera(camera_index, backend_name, backend)


if __name__ == "__main__":
    main()
