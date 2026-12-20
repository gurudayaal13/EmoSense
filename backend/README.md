# EmoSense API

The API reuses the project-root `emotion_model.py` helpers, the existing
`models/emotion_model.h5` weights, and OpenCV's frontal-face Haar Cascade.
The model and detector are initialized once during application startup. The
backend does not open a webcam or write uploaded frames to disk.

## Run

From the EmoSense project root, activate the existing Python environment and
install `backend\requirements.txt` if needed:

```powershell
python -m pip install -r backend\requirements.txt
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

`backend\.env.example` documents supported environment variables. The process
reads environment variables directly; copy any values needed into the shell
environment before starting Uvicorn. Relative model and cascade paths resolve
from the project root.

## Endpoints

- `GET /api/v1/health` is a liveness check and does not depend on model startup.
- `GET /api/v1/health/ready` returns `200` after the model and detector load;
  otherwise it returns `503`.
- `POST /api/v1/predictions` accepts a multipart `frame` field with
  `Content-Type: image/jpeg`. The response contains each face's pixel bounding
  box, the existing model's emotion label and confidence, and processing time.

The default upload limit is 1 MiB and the decoded image limit is 16 megapixels.
The Haar Cascade uses `scaleFactor=1.1`; `EMOSENSE_HAAR_MIN_NEIGHBORS` and
`EMOSENSE_HAAR_MIN_SIZE` configure its minimum-neighbor threshold and square
minimum face window in pixels. Defaults are `4` and `25` respectively.
`EMOSENSE_HAAR_CLAHE_ENABLED` optionally applies CLAHE to the grayscale
detection image only; it defaults to `false`. The CNN continues to receive
face crops from the original grayscale frame.
Only one inference request is processed at a time; concurrent requests receive
`503` with a retry hint instead of queuing stale webcam frames.

## Tests

From the project root:

```powershell
python -m pip install -r backend\requirements-dev.txt
python -m pytest backend\tests -q
```

The end-to-end prediction test creates a JPEG face fixture in memory and runs
the real Haar detector and loaded CNN; it does not assert a particular
emotion, and it does not save the image.

## Cloud Run container

The repository-root `Dockerfile` builds the API from the project root so the
image contains `backend/`, `emotion_model.py`, and the existing model weights.
It installs the Linux CPU/headless runtime from
`backend/requirements-cloudrun.lock`; `backend/requirements-cloudrun.in`
contains the pinned direct dependencies used to produce that lock.

Regenerate the Linux Python 3.11 lock with `uv`:

```powershell
uv pip compile backend\requirements-cloudrun.in `
  --python-version 3.11 `
  --python-platform x86_64-unknown-linux-gnu `
  --generate-hashes `
  --no-emit-index-url `
  --no-annotate `
  --output-file backend\requirements-cloudrun.lock
```

Build from the repository root and run locally with Docker:

```powershell
docker build --platform linux/amd64 -t emosense-api .
docker run --rm -p 8000:8080 -e PORT=8080 `
  -e EMOSENSE_ALLOWED_ORIGINS=http://localhost:3000 emosense-api
```

The container defaults `EMOSENSE_MODEL_PATH` to
`/app/models/emotion_model.h5` and binds Uvicorn to `0.0.0.0` using Cloud Run's
`PORT` value (or `8080` locally). Configure Cloud Run's readiness probe to
`/api/v1/health/ready`. Set `EMOSENSE_ALLOWED_ORIGINS` to the exact HTTPS
frontend origin in the service environment; do not put production settings or
secrets in this repository.
