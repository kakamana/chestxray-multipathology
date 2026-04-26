"use client";

import { useState } from "react";

const API = process.env.NEXT_PUBLIC_API ?? "http://localhost:8000";

type ClassifyResponse = {
  pathologies: Record<string, number>;
  attention_map_b64: string;
  disclaimer: string;
};

const PATHOLOGIES = [
  "cardiomegaly",
  "edema",
  "consolidation",
  "atelectasis",
  "pleural_effusion",
];

export default function Home() {
  const [pred, setPred] = useState<ClassifyResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);

  async function onUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setPred(null);
    setPreviewUrl(URL.createObjectURL(file));
    setLoading(true);
    const buf = await file.arrayBuffer();
    const b64 = btoa(
      String.fromCharCode(...new Uint8Array(buf))
    );
    const res = await fetch(`${API}/classify`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_b64: b64 }),
    });
    setPred(await res.json());
    setLoading(false);
  }

  return (
    <main className="min-h-screen p-8 max-w-4xl mx-auto">
      <DisclaimerBanner />
      <h1 className="text-3xl font-bold mt-4">
        Chest X-Ray Multi-Pathology (synthetic)
      </h1>
      <p className="opacity-70 mb-6">
        Research demo of multi-label classification + saliency on procedural
        chest-x-ray-style images.
      </p>

      <label className="inline-block rounded-xl border px-4 py-2 cursor-pointer hover:bg-gray-50">
        <input
          type="file"
          accept="image/*"
          onChange={onUpload}
          className="hidden"
        />
        Upload an image
      </label>

      {loading && <p className="mt-4 text-sm opacity-70">Scoring...</p>}

      {previewUrl && (
        <div className="mt-8 grid grid-cols-2 gap-6">
          <figure>
            <figcaption className="text-xs uppercase opacity-60 mb-1">
              Input
            </figcaption>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={previewUrl}
              alt="input"
              className="w-full border rounded-xl"
            />
          </figure>
          {pred && (
            <figure>
              <figcaption className="text-xs uppercase opacity-60 mb-1">
                Saliency (approx. attention)
              </figcaption>
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={`data:image/png;base64,${pred.attention_map_b64}`}
                alt="saliency"
                className="w-full border rounded-xl"
              />
            </figure>
          )}
        </div>
      )}

      {pred && (
        <section className="mt-8 rounded-2xl border p-4">
          <div className="text-xs uppercase opacity-60 mb-2">
            Per-pathology probabilities
          </div>
          <ul className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {PATHOLOGIES.map((k) => {
              const p = pred.pathologies[k] ?? 0;
              return (
                <li key={k} className="flex items-center justify-between">
                  <span className="capitalize">{k.replace("_", " ")}</span>
                  <ProgressBar value={p} />
                  <span className="ml-2 tabular-nums w-12 text-right">
                    {(p * 100).toFixed(0)}%
                  </span>
                </li>
              );
            })}
          </ul>
        </section>
      )}

      {pred && (
        <p className="mt-6 text-xs opacity-60 italic">{pred.disclaimer}</p>
      )}
    </main>
  );
}

function DisclaimerBanner() {
  return (
    <div className="rounded-xl border border-red-300 bg-red-50 text-red-900 px-4 py-3 text-sm">
      <strong>Non-clinical disclaimer.</strong> Research demonstration on
      synthetic images. NOT for diagnostic use. Do not use this output to
      inform any patient-care decision.
    </div>
  );
}

function ProgressBar({ value }: { value: number }) {
  return (
    <div className="w-32 h-2 bg-gray-100 rounded">
      <div
        className="h-2 bg-black rounded"
        style={{ width: `${Math.round(value * 100)}%` }}
      />
    </div>
  );
}
