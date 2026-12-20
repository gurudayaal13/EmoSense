# EmoSense frontend

The responsive Next.js application includes a project landing page and a live
emotion-detection dashboard. The dashboard requests webcam access only after
the user starts detection, sends JPEG frames to the configured FastAPI service,
and displays only the predictions returned by the existing model.

## Run locally

Use Node.js 22.18 or newer for supported dependency engines. Next.js itself requires Node.js 20.9+, but this workspace's Node 21 runtime produces engine warnings for some development dependencies.

```powershell
npm install
npm run dev
```

Set `NEXT_PUBLIC_EMOSENSE_API_URL` to the FastAPI API base URL before starting
the frontend. For local development, copy `.env.example` to `.env.local`; the
example value points to the local backend and is not a production default.
Start the backend separately as described in `../backend/README.md`.

Open [http://localhost:3000](http://localhost:3000). Type-check and lint with:

```powershell
npx tsc --noEmit
npm run lint
```

The dashboard submits one JPEG frame immediately after camera startup and
checks for another every second. A new request is not started while the
previous request is pending. Stopping detection or leaving the page stops the
camera tracks, cancels the polling timer, and aborts any pending request.
Face boxes are matched independently across frames and are retained for one
missed frame, then removed after the second consecutive miss. Emotion labels
are shown only for the latest completed prediction and are cleared while a new
frame is being processed.

The seven-emotion chart counts model predictions returned during the current
camera session. Frames are processed by the backend and are not saved there.
This frontend is isolated in its own directory; existing Streamlit and AI files
at the project root are not modified by the website.
