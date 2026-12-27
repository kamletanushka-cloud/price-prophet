"use client";
import { useMemo, useState } from "react";
import { CITIES, inr, trainModel } from "../../lib/ml";

const FURN = ["Unfurn.", "Semi", "Full"];

function Histogram({ values, label, fmt }: { values: number[]; label: string; fmt: (v: number) => string }) {
  const bins = 14;
  const min = Math.min(...values), max = Math.max(...values);
  const counts = new Array(bins).fill(0);
  values.forEach((v) => counts[Math.min(bins - 1, Math.floor(((v - min) / (max - min || 1)) * bins))]++);
  const peak = Math.max(...counts);
  return (
    <div className="panel p-4">
      <p className="label">{label}</p>
      <div className="mt-3 flex h-24 items-end gap-[3px]">
        {counts.map((c, i) => (
          <div key={i} className="flex-1 bg-[#3dff7a]/80" style={{ height: `${(c / peak) * 100}%` }} title={String(c)} />
        ))}
      </div>
      <div className="mt-1 flex justify-between text-[11px] text-[#7fa68a]">
        <span>{fmt(min)}</span><span>{fmt(max)}</span>
      </div>
    </div>
  );
}

export default function DataPage() {
  const m = useMemo(trainModel, []);
  const [city, setCity] = useState("All");
  const [bhk, setBhk] = useState(0);
  const [maxRent, setMaxRent] = useState(90000);
  const [sortDesc, setSortDesc] = useState(true);

  const rows = m.all
    .filter((r) => (city === "All" || r.city === city) && (!bhk || r.bhk === bhk) && r.rent <= maxRent)
    .sort((a, b) => (sortDesc ? b.rent - a.rent : a.rent - b.rent));

  return (
    <main className="mx-auto max-w-6xl px-4 py-6 sm:px-6">
      <p className="label">▸ Dataset explorer · 420 synthetic-but-realistic flats</p>
      <h1 className="mt-2 text-3xl font-extrabold">THE <span className="glow">DATA</span></h1>
      <p className="mt-2 max-w-2xl text-sm text-[#7fa68a]">
        Generated deterministically from a documented ground-truth formula plus Gaussian noise —
        realistic structure, honest provenance. Not scraped listings.
      </p>

      <div className="mt-6 grid gap-4 sm:grid-cols-3">
        <Histogram values={m.all.map((r) => r.rent)} label="Rent distribution" fmt={inr} />
        <Histogram values={m.all.map((r) => r.areaSqft)} label="Area (sq ft)" fmt={(v) => String(Math.round(v))} />
        <Histogram values={m.all.map((r) => r.metroKm)} label="Metro distance (km)" fmt={(v) => v.toFixed(1)} />
      </div>

      <section className="panel mt-5 p-5">
        <div className="flex flex-wrap items-end gap-4">
          <div>
            <label className="label" htmlFor="city">City</label>
            <select id="city" className="mt-1 block" value={city} onChange={(e) => setCity(e.target.value)}>
              <option>All</option>{CITIES.map((c) => <option key={c}>{c}</option>)}
            </select>
          </div>
          <div>
            <label className="label" htmlFor="bhk">BHK</label>
            <select id="bhk" className="mt-1 block" value={bhk} onChange={(e) => setBhk(Number(e.target.value))}>
              <option value={0}>All</option>{[1, 2, 3, 4].map((n) => <option key={n} value={n}>{n} BHK</option>)}
            </select>
          </div>
          <div>
            <label className="label" htmlFor="maxrent">Max rent ₹</label>
            <input id="maxrent" type="number" className="mt-1 block" value={maxRent} step={1000}
              onChange={(e) => setMaxRent(Number(e.target.value) || 90000)} />
          </div>
          <button className="btn-ghost" onClick={() => setSortDesc((s) => !s)}>
            Rent {sortDesc ? "▼ high→low" : "▲ low→high"}
          </button>
          <p className="ml-auto text-[12px] text-[#7fa68a]">{rows.length} of {m.all.length} flats</p>
        </div>

        <div className="mt-4 max-h-[520px] overflow-auto">
          <table>
            <thead className="sticky top-0 bg-[#0a120d]">
              <tr><th>#</th><th>City</th><th>Area</th><th>BHK</th><th>Bath</th><th>Floor</th><th>Age</th><th>Furn.</th><th>Metro</th><th>Locality</th><th>Parking</th><th>Rent</th></tr>
            </thead>
            <tbody>
              {rows.slice(0, 200).map((r) => (
                <tr key={r.id}>
                  <td className="text-[#7fa68a]">{r.id}</td><td className="!text-left">{r.city}</td>
                  <td>{r.areaSqft}</td><td>{r.bhk}</td><td>{r.bathrooms}</td><td>{r.floor}</td>
                  <td>{r.ageYears}y</td><td>{FURN[r.furnishing]}</td><td>{r.metroKm}km</td>
                  <td>{r.locality}/10</td><td>{r.parking ? "✓" : "—"}</td>
                  <td className="text-[#3dff7a]">{inr(r.rent)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {rows.length > 200 && <p className="mt-2 text-[11.5px] text-[#7fa68a]">Showing first 200 — narrow the filters to see the rest.</p>}
      </section>
    </main>
  );
}
