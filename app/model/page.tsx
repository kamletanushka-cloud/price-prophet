"use client";
import { useMemo } from "react";
import { FEATURE_LABELS, FEATURE_NAMES, TRUTH, inr, rawCoef, trainModel } from "../../lib/ml";

export default function ModelPage() {
  const m = useMemo(trainModel, []);
  const coefs = FEATURE_NAMES.map((name, j) => ({
    name, label: FEATURE_LABELS[name], std: m.weights[j], raw: rawCoef(m, j),
  })).sort((a, b) => Math.abs(b.std) - Math.abs(a.std));
  const maxStd = Math.max(...coefs.map((c) => Math.abs(c.std)));

  // residual scatter geometry
  const W = 640, H = 300, pad = 44;
  const xs = m.residuals.map((r) => r.predicted), ys = m.residuals.map((r) => r.residual);
  const xMin = Math.min(...xs), xMax = Math.max(...xs);
  const yMax = Math.max(...ys.map(Math.abs)) * 1.1;
  const sx = (v: number) => pad + ((v - xMin) / (xMax - xMin)) * (W - pad * 2);
  const sy = (v: number) => H / 2 - (v / yMax) * (H / 2 - 24);

  const gd = m.gdLosses;
  const gdMax = Math.max(...gd), gdMin = Math.min(...gd);
  const gdPts = gd.map((v, i) =>
    `${pad + (i / (gd.length - 1)) * (W - pad * 2)},${24 + (1 - (v - gdMin) / (gdMax - gdMin || 1)) * (H - 70)}`).join(" ");

  return (
    <main className="mx-auto max-w-6xl px-4 py-6 sm:px-6">
      <p className="label">▸ Model card · ridge regression, implemented from scratch</p>
      <h1 className="mt-2 text-3xl font-extrabold">THE <span className="glow">MODEL</span></h1>

      <div className="mt-6 grid grid-cols-2 gap-4 lg:grid-cols-4">
        {[
          ["Test R²", m.testMetrics.r2.toFixed(3)],
          ["Test MAE", inr(m.testMetrics.mae)],
          ["Test RMSE", inr(m.testMetrics.rmse)],
          ["Residual σ", inr(m.residualStd)],
          ["Train R²", m.trainMetrics.r2.toFixed(3)],
          ["Train / Test", `${m.train.length} / ${m.test.length}`],
          ["Features", "12 (9 + 3 city)"],
          ["Ridge λ", "1.0"],
        ].map(([k, v]) => (
          <div key={k} className="panel p-4">
            <p className="label">{k}</p>
            <p className="glow mt-1 text-2xl font-bold">{v}</p>
          </div>
        ))}
      </div>

      <section className="panel mt-5 p-5">
        <p className="label">Feature importance — standardised coefficients (₹ per 1σ)</p>
        <div className="mt-4 space-y-2 text-[12.5px]">
          {coefs.map((c) => (
            <div key={c.name} className="flex items-center gap-2">
              <span className="w-40 shrink-0 truncate text-[#7fa68a]">{c.label}</span>
              <span className="relative h-4 flex-1 bg-[#0e1a11]">
                <span className="absolute inset-y-0" style={{
                  left: c.std >= 0 ? "50%" : `${50 - (Math.abs(c.std) / maxStd) * 50}%`,
                  width: `${(Math.abs(c.std) / maxStd) * 50}%`,
                  background: c.std >= 0 ? "#3dff7a" : "#ff5a4e",
                }} />
                <span className="absolute inset-y-0 left-1/2 w-px bg-[#1d3323]" />
              </span>
              <span className="w-28 shrink-0 text-right">{c.std >= 0 ? "+" : "−"}{inr(Math.abs(c.std))}</span>
              <span className="hidden w-36 shrink-0 text-right text-[#7fa68a] sm:block">
                {inr(c.raw)}/unit
              </span>
            </div>
          ))}
        </div>
        <p className="mt-3 text-[12px] text-[#7fa68a]">
          City and area dominate. Metro distance and building age pull rent down.
          Recovered area coefficient ≈ {inr(rawCoef(m, 0))}/sq ft vs ground truth ₹13.5 — the model finds the formula it was never shown.
        </p>
      </section>

      <div className="mt-5 grid gap-5 lg:grid-cols-2">
        <section className="panel p-5">
          <p className="label">Residuals on test set (actual − predicted)</p>
          <svg viewBox={`0 0 ${W} ${H}`} className="mt-3 w-full" role="img" aria-label="Residual scatter plot">
            {[0.25, 0.5, 0.75].map((f) => (
              <line key={f} x1={pad} x2={W - pad} y1={H * f} y2={H * f} stroke="#1d3323" strokeDasharray="3 4" />
            ))}
            <line x1={pad} x2={W - pad} y1={H / 2} y2={H / 2} stroke="#3dff7a" strokeWidth="1" />
            <line x1={pad} x2={W - pad} y1={sy(1.96 * m.residualStd)} y2={sy(1.96 * m.residualStd)} stroke="#ffb02e" strokeDasharray="5 4" />
            <line x1={pad} x2={W - pad} y1={sy(-1.96 * m.residualStd)} y2={sy(-1.96 * m.residualStd)} stroke="#ffb02e" strokeDasharray="5 4" />
            {m.residuals.map((r, i) => (
              <circle key={i} cx={sx(r.predicted)} cy={sy(r.residual)} r="3.2" fill="#3dff7a" fillOpacity="0.75" />
            ))}
            <text x={pad} y={H - 8} fill="#7fa68a" fontSize="11">predicted →</text>
            <text x={W - pad} y={sy(1.96 * m.residualStd) - 5} fill="#ffb02e" fontSize="11" textAnchor="end">+1.96σ</text>
          </svg>
          <p className="text-[12px] text-[#7fa68a]">No funnel, no curve — errors are structureless noise around zero, as they should be if the model captured the signal.</p>
        </section>

        <section className="panel p-5">
          <p className="label">Gradient descent loss (RMSE by epoch)</p>
          <svg viewBox={`0 0 ${W} ${H}`} className="mt-3 w-full" role="img" aria-label="Gradient descent loss curve">
            {[0.25, 0.5, 0.75].map((f) => (
              <line key={f} x1={pad} x2={W - pad} y1={H * f} y2={H * f} stroke="#1d3323" strokeDasharray="3 4" />
            ))}
            <polyline points={gdPts} fill="none" stroke="#ffb02e" strokeWidth="2.5" />
            <text x={pad} y={20} fill="#ffb02e" fontSize="12">{inr(gd[0])}</text>
            <text x={W - pad} y={H - 26} fill="#3dff7a" fontSize="12" textAnchor="end">{inr(gd[gd.length - 1])}</text>
            <text x={pad} y={H - 8} fill="#7fa68a" fontSize="11">epoch 0 → 600</text>
          </svg>
          <p className="text-[12px] text-[#7fa68a]">
            Two solvers, same answer: normal-equation ridge (used for predictions) and gradient descent
            converge to near-identical weights — both written from scratch in <span className="text-[#7ee2a0]">lib/ml.ts</span>.
          </p>
        </section>
      </div>

      <section className="panel mt-5 p-5 text-sm leading-relaxed text-[#a9cbb2]">
        <p className="label">How it works — and its limits</p>
        <ol className="mt-3 list-decimal space-y-2 pl-5">
          <li><b className="text-[#d8f5df]">Data:</b> 420 synthetic-but-realistic flats generated deterministically (seed 42) from a documented formula — base ₹5,200 + city premium (Mumbai +₹16,800 … Indore +₹0) + ₹13.5/sq ft + ₹2,400/BHK + locality, metro, furnishing terms + Gaussian noise σ ₹{TRUTH.noiseStd.toLocaleString("en-IN")}. <span className="amber">Not scraped listings.</span> Synthetic data proves the pipeline; it does not prove real-world accuracy.</li>
          <li><b className="text-[#d8f5df]">Split:</b> seeded 80/20 train/test. Metrics above are on flats the model never trained on.</li>
          <li><b className="text-[#d8f5df]">Features:</b> standardised (zero mean, unit variance) so coefficients are comparable; city one-hot encoded with Indore as baseline.</li>
          <li><b className="text-[#d8f5df]">Fit:</b> ridge regression (λ=1) via normal equations solved with Gauss–Jordan elimination. Gradient descent implemented alongside as a cross-check.</li>
          <li><b className="text-[#d8f5df]">Interval:</b> prediction ± 1.96 × test residual σ. Honest uncertainty, not a single magic number.</li>
          <li><b className="text-[#d8f5df]">Limits:</b> linear model — no interactions (e.g. area may matter more in Mumbai), no real market shocks, extrapolation beyond the data range is unreliable. Next steps: real dataset, gradient boosting comparison, cross-validation.</li>
        </ol>
      </section>
    </main>
  );
}
