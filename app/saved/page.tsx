"use client";
import { useEffect, useState } from "react";
import Link from "next/link";
import { inr } from "../../lib/ml";
import { loadSaved, persistSaved, type SavedPrediction } from "../../lib/store";

const FURN = ["Unfurnished", "Semi-furnished", "Fully furnished"];

export default function SavedPage() {
  const [list, setList] = useState<SavedPrediction[]>([]);
  useEffect(() => { setList(loadSaved()); }, []);

  const remove = (id: string) => {
    const next = list.filter((p) => p.id !== id);
    setList(next); persistSaved(next);
  };
  const clear = () => { setList([]); persistSaved([]); };
  const exportJson = () => {
    const blob = new Blob([JSON.stringify(list, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "price-prophet-saved.json";
    a.click();
    URL.revokeObjectURL(a.href);
  };

  return (
    <main className="mx-auto max-w-6xl px-4 py-6 sm:px-6">
      <p className="label">▸ Saved predictions · stored on this device</p>
      <h1 className="mt-2 text-3xl font-extrabold">SAVED <span className="glow">({list.length})</span></h1>

      {list.length === 0 ? (
        <section className="panel mt-6 p-8 text-center">
          <p className="text-[#7fa68a]">No saved predictions yet.</p>
          <Link href="/" className="btn mt-4 inline-block">Open the predictor</Link>
        </section>
      ) : (
        <>
          <div className="mt-5 flex gap-2">
            <button className="btn-ghost" onClick={exportJson}>Export JSON</button>
            <button className="btn-ghost !text-[#ff5a4e]" onClick={clear}>Clear all</button>
          </div>
          <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {list.map((p) => (
              <article key={p.id} className="panel p-4">
                <div className="flex items-start justify-between gap-2">
                  <p className="font-bold">{p.note}</p>
                  <button onClick={() => remove(p.id)} aria-label="Delete"
                    className="text-[#ff5a4e] hover:font-bold">✕</button>
                </div>
                <p className="glow mt-1 text-3xl font-extrabold">{inr(p.value)}<span className="text-sm text-[#7fa68a]">/mo</span></p>
                <p className="text-[12px] text-[#7fa68a]">95% interval {inr(p.low)} – {inr(p.high)}</p>
                <p className="mt-2 text-[12.5px] leading-relaxed text-[#a9cbb2]">
                  {p.input.city} · {p.input.bhk} BHK · {p.input.areaSqft} sq ft · {p.input.bathrooms} bath ·
                  floor {p.input.floor} · {p.input.ageYears}y old · {FURN[p.input.furnishing]} ·
                  metro {p.input.metroKm} km · locality {p.input.locality}/10 · parking {p.input.parking ? "yes" : "no"}
                </p>
                <p className="mt-2 text-[11px] uppercase tracking-widest text-[#7fa68a]">
                  {new Date(p.savedAt).toLocaleString("en-IN")}
                </p>
              </article>
            ))}
          </div>
        </>
      )}
    </main>
  );
}
