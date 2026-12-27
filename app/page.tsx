"use client";
import { useMemo, useState } from "react";
import { CITIES, inr, neighbours, predict, trainModel, type City, type FlatInput } from "../lib/ml";
import { addSaved } from "../lib/store";

type NumKey = "areaSqft" | "bhk" | "bathrooms" | "floor" | "ageYears" | "metroKm" | "locality";
const SLIDERS: { key: NumKey; label: string; min: number; max: number; step: number; unit: string }[] = [
  { key: "areaSqft", label: "Area", min: 300, max: 2400, step: 10, unit: "sq ft" },
  { key: "bhk", label: "BHK", min: 1, max: 4, step: 1, unit: "" },
  { key: "bathrooms", label: "Bathrooms", min: 1, max: 4, step: 1, unit: "" },
  { key: "floor", label: "Floor", min: 0, max: 20, step: 1, unit: "" },
  { key: "ageYears", label: "Building age", min: 0, max: 30, step: 1, unit: "yrs" },
  { key: "metroKm", label: "Metro distance", min: 0, max: 12, step: 0.1, unit: "km" },
  { key: "locality", label: "Locality score", min: 1, max: 10, step: 1, unit: "/10" },
];
const FURN = ["Unfurnished", "Semi-furnished", "Fully furnished"];

export default function Predictor() {
  const m = useMemo(trainModel, []);
  const [input, setInput] = useState<FlatInput>({
    city: "Indore", areaSqft: 900, bhk: 2, bathrooms: 2, floor: 4,
    ageYears: 5, furnishing: 1, metroKm: 1.5, locality: 7, parking: 1,
  });
  const [note, setNote] = useState("");
  const [savedMsg, setSavedMsg] = useState("");
  const p = predict(m, input);
  const comps = neighbours(m, input, 5);
  const set = (patch: Partial<FlatInput>) => setInput((s) => ({ ...s, ...patch }));

  // Combine one-hot city terms into a single readable "City: X" line
  const cityTotal = p.contributions.filter((c) => c.feature.startsWith("city:"))
    .reduce((s, c) => s + c.amount, 0);
  const displayContribs = [
    ...p.contributions.filter((c) => !c.feature.startsWith("city:")),
    { feature: "city", label: `City: ${input.city}`, amount: cityTotal, standardisedCoef: 0 },
  ];
  const sorted = [...displayContribs].sort((a, b) => Math.abs(b.amount) - Math.abs(a.amount));
  const maxAbs = Math.max(...sorted.map((c) => Math.abs(c.amount)), 1);

  // What-if sensitivity: one-step change per feature
  const whatIf: { label: string; delta: number }[] = [
    { label: "+100 sq ft area", delta: predict(m, { ...input, areaSqft: input.areaSqft + 100 }).value - p.value },
    { label: "+1 BHK", delta: predict(m, { ...input, bhk: input.bhk + 1 }).value - p.value },
    { label: "1 km closer to metro", delta: predict(m, { ...input, metroKm: Math.max(0, input.metroKm - 1) }).value - p.value },
    { label: "+1 locality point", delta: predict(m, { ...input, locality: Math.min(10, input.locality + 1) }).value - p.value },
    { label: "Fully furnished", delta: predict(m, { ...input, furnishing: 2 }).value - p.value },
    { label: "5 yrs newer building", delta: predict(m, { ...input, ageYears: Math.max(0, input.ageYears - 5) }).value - p.value },
  ];

  return (
    <main className="mx-auto max-w-6xl px-4 py-6 sm:px-6">
      <p className="label">▸ Indian apartment rent · linear regression from scratch</p>
      <h1 className="mt-2 text-3xl font-extrabold tracking-tight sm:text-4xl">
        WHAT WILL IT <span className="glow">RENT</span> FOR<span className="amber">?</span>
      </h1>
      <p className="mt-2 max-w-2xl text-sm text-[#7fa68a]">
        Drag, type, toggle — the model reprices live and shows its working.
        Test R² {m.testMetrics.r2.toFixed(3)} · MAE {inr(m.testMetrics.mae)} on {m.test.length} held-out flats.
      </p>

      <div className="mt-6 grid gap-5 lg:grid-cols-[1fr_1.15fr]">
        {/* Controls */}
        <section className="panel p-5">
          <p className="label">01 · The flat</p>
          <div className="mt-4 flex flex-wrap gap-2">
            {CITIES.map((c) => (
              <button key={c} onClick={() => set({ city: c as City })}
                className={"px-3 py-1.5 text-[12px] uppercase tracking-widest " +
                  (input.city === c ? "bg-[#3dff7a] font-bold text-[#04140a]" : "border border-[#1d3323] text-[#7fa68a] hover:text-[#3dff7a]")}>
                {c}
              </button>
            ))}
          </div>

          <div className="mt-5 space-y-4">
            {SLIDERS.map((s) => (
              <div key={s.key}>
                <div className="flex items-center justify-between gap-3">
                  <label className="label" htmlFor={s.key}>{s.label}</label>
                  <span className="flex items-center gap-1 text-[12px] text-[#7fa68a]">
                    <input id={s.key} type="number" min={s.min} max={s.max * 2} step={s.step}
                      value={input[s.key]}
                      onChange={(e) => set({ [s.key]: Number(e.target.value) || 0 } as Partial<FlatInput>)} />
                    {s.unit}
                  </span>
                </div>
                <input type="range" min={s.min} max={s.max} step={s.step} value={Math.min(s.max, Math.max(s.min, input[s.key]))}
                  onChange={(e) => set({ [s.key]: Number(e.target.value) } as Partial<FlatInput>)}
                  aria-label={s.label} />
              </div>
            ))}
          </div>

          <div className="mt-5 grid grid-cols-2 gap-4">
            <div>
              <label className="label" htmlFor="furn">Furnishing</label>
              <select id="furn" className="mt-1 block w-full" value={input.furnishing}
                onChange={(e) => set({ furnishing: Number(e.target.value) })}>
                {FURN.map((f, i) => <option key={f} value={i}>{f}</option>)}
              </select>
            </div>
            <div>
              <span className="label">Parking</span>
              <div className="mt-1 flex gap-2">
                {[1, 0].map((v) => (
                  <button key={v} onClick={() => set({ parking: v })}
                    className={"flex-1 py-1.5 text-[12px] uppercase tracking-widest " +
                      (input.parking === v ? "bg-[#3dff7a] font-bold text-[#04140a]" : "border border-[#1d3323] text-[#7fa68a]")}>
                    {v ? "Yes" : "No"}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </section>

        {/* Prediction */}
        <section className="panel p-5">
          <p className="label">02 · Predicted rent / month</p>
          <p className="glow mt-2 text-5xl font-extrabold tracking-tight">{inr(p.value)}</p>
          <p className="mt-1 text-sm text-[#7fa68a]">
            95% interval <span className="amber">{inr(p.low)} – {inr(p.high)}</span>
            {" "}(±1.96 × residual σ {inr(m.residualStd)})
          </p>
          {/* interval bar */}
          <div className="relative mt-4 h-2 bg-[#0e1a11]">
            <div className="absolute inset-y-0 bg-[#ffb02e]/50" style={{ left: "8%", right: "8%" }} />
            <div className="absolute inset-y-[-4px] w-[3px] bg-[#3dff7a]" style={{ left: "50%" }} />
          </div>
          <div className="mt-1 flex justify-between text-[11px] text-[#7fa68a]">
            <span>{inr(p.low)}</span><span>point estimate</span><span>{inr(p.high)}</span>
          </div>

          <p className="label mt-6">Price breakdown — waterfall</p>
          <div className="mt-3 space-y-1.5 text-[12.5px]">
            <div className="flex justify-between border-b border-[#1d3323] pb-1.5">
              <span className="text-[#7fa68a]">Base (average flat)</span><span>{inr(p.base)}</span>
            </div>
            {sorted.map((c) => (
              <div key={c.feature} className="flex items-center gap-2">
                <span className="w-40 shrink-0 truncate text-[#7fa68a]">{c.label}</span>
                <span className="relative h-3.5 flex-1 bg-[#0e1a11]">
                  <span className="absolute inset-y-0"
                    style={{
                      left: c.amount >= 0 ? "50%" : `${50 - (Math.abs(c.amount) / maxAbs) * 50}%`,
                      width: `${(Math.abs(c.amount) / maxAbs) * 50}%`,
                      background: c.amount >= 0 ? "#3dff7a" : "#ff5a4e",
                    }} />
                  <span className="absolute inset-y-0 left-1/2 w-px bg-[#1d3323]" />
                </span>
                <span className={"w-24 shrink-0 text-right " + (c.amount >= 0 ? "text-[#3dff7a]" : "text-[#ff5a4e]")}>
                  {c.amount >= 0 ? "+" : "−"}{inr(Math.abs(c.amount)).slice(0)}
                </span>
              </div>
            ))}
            <div className="flex justify-between border-t border-[#1d3323] pt-1.5 font-bold">
              <span>Prediction</span><span className="glow">{inr(p.value)}</span>
            </div>
          </div>

          <div className="mt-6 flex flex-wrap items-center gap-2">
            <input type="text" placeholder="Note (e.g. Vijay Nagar 2BHK)" value={note}
              onChange={(e) => setNote(e.target.value)} className="!w-56" />
            <button className="btn" onClick={() => {
              addSaved({ input, value: p.value, low: p.low, high: p.high, note: note || `${input.bhk}BHK ${input.city}` });
              setSavedMsg("Saved ✓ — see Saved tab");
            }}>Save prediction</button>
            {savedMsg && <span className="text-[12px] text-[#7ee2a0]">{savedMsg}</span>}
          </div>
        </section>
      </div>

      <div className="mt-5 grid gap-5 lg:grid-cols-2">
        <section className="panel p-5">
          <p className="label">03 · Comparable listings (nearest neighbours)</p>
          <div className="mt-3 overflow-x-auto">
            <table>
              <thead><tr><th>City</th><th>Area</th><th>BHK</th><th>Locality</th><th>Metro</th><th>Actual rent</th></tr></thead>
              <tbody>
                {comps.map(({ flat }) => (
                  <tr key={flat.id}>
                    <td>{flat.city}</td><td>{flat.areaSqft}</td><td>{flat.bhk}</td>
                    <td>{flat.locality}/10</td><td>{flat.metroKm} km</td>
                    <td className="text-[#3dff7a]">{inr(flat.rent)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-2 text-[11.5px] text-[#7fa68a]">Closest flats in standardised feature space, from the 420-row dataset.</p>
        </section>

        <section className="panel p-5">
          <p className="label">04 · What-if sensitivity</p>
          <div className="mt-3 space-y-2 text-[13px]">
            {whatIf.map((w) => (
              <div key={w.label} className="flex justify-between border-b border-[#1d3323] pb-2">
                <span className="text-[#7fa68a]">{w.label}</span>
                <span className={w.delta >= 0 ? "text-[#3dff7a]" : "text-[#ff5a4e]"}>
                  {w.delta >= 0 ? "▲ +" : "▼ −"}{inr(Math.abs(w.delta)).replace("₹", "₹")}
                </span>
              </div>
            ))}
          </div>
          <p className="mt-2 text-[11.5px] text-[#7fa68a]">Each delta re-runs the model with one feature changed. Nothing else moves.</p>
        </section>
      </div>
    </main>
  );
}
