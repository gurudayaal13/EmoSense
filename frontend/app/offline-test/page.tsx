"use client";

import { useState } from "react";
import {
  initializeLocalEmotionModel,
  predictLocalFace,
  type LocalEmotionResult,
} from "@/lib/local-emotion-runtime";

export default function OfflineModelTestPage() {
  const [status, setStatus] = useState("Not tested");
  const [result, setResult] = useState<LocalEmotionResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function runTest() {
    setBusy(true);
    setError(null);
    setResult(null);
    setStatus("Loading local model…");
    try {
      await initializeLocalEmotionModel();
      setStatus("Running a synthetic 48 × 48 grayscale input…");
      const sample = new Float32Array(48 * 48);
      for (let i = 0; i < sample.length; i += 1) {
        sample[i] = ((i * 37) % 256) / 255;
      }
      const prediction = await predictLocalFace(sample);
      setResult(prediction);
      setStatus("Offline inference completed successfully.");
    } catch (cause) {
      const message = cause instanceof Error ? cause.message : "Unknown runtime error.";
      setError(message);
      setStatus("Offline inference test failed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="mx-auto min-h-screen max-w-3xl px-6 py-16 text-slate-900">
      <p className="text-sm font-semibold uppercase tracking-[0.2em] text-slate-500">
        EmoSense · Developer check
      </p>
      <h1 className="mt-3 text-3xl font-bold">Offline model test</h1>
      <p className="mt-3 max-w-2xl text-slate-600">
        This page loads the model and WebAssembly files from this app&apos;s own
        public assets, then runs one synthetic input. It does not access the
        camera or send a prediction to the backend.
      </p>

      <section className="mt-8 rounded-2xl border border-slate-200 p-6 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <h2 className="font-semibold">Runtime status</h2>
          <button
            type="button"
            onClick={runTest}
            disabled={busy}
            className="rounded-xl bg-slate-900 px-5 py-3 text-sm font-semibold text-white disabled:cursor-wait disabled:opacity-50"
          >
            {busy ? "Testing…" : "Run offline test"}
          </button>
        </div>
        <p className="mt-4 text-sm text-slate-700" role="status">{status}</p>

        {error && (
          <pre className="mt-4 overflow-auto whitespace-pre-wrap rounded-xl bg-red-50 p-4 text-sm text-red-800">
            {error}
          </pre>
        )}

        {result && (
          <div className="mt-6 space-y-4">
            <div className="rounded-xl bg-emerald-50 p-4">
              <p className="text-sm text-emerald-800">Synthetic-input output (not a real facial-expression result)</p>
              <p className="mt-1 text-2xl font-bold text-emerald-950">{result.label}</p>
              <p className="mt-1 text-sm text-emerald-900">
                Output score: {(result.confidence * 100).toFixed(2)}% · Runtime: {result.processingMs.toFixed(1)} ms
              </p>
            </div>
            <div>
              <h3 className="font-semibold">Output values</h3>
              <ul className="mt-2 grid gap-2 sm:grid-cols-2">
                {Object.entries(result.probabilities).map(([label, value]) => (
                  <li key={label} className="flex justify-between rounded-lg bg-slate-50 px-3 py-2 text-sm">
                    <span>{label}</span>
                    <span className="font-mono">{(value * 100).toFixed(3)}%</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        )}
      </section>
      <p className="mt-6 text-xs text-slate-500">
        A successful synthetic test verifies model execution only. Camera preprocessing
        and real-world prediction quality must be tested separately.
      </p>
    </main>
  );
}
