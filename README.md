# Price Prophet 📈

![CI](https://github.com/kamletanushka-cloud/price-prophet/actions/workflows/ci.yml/badge.svg)

**Live demo:** https://price-prophet-mocha.vercel.app

A financial-terminal rent predictor for Indian apartments — with the machine learning
implemented **from scratch**. No ML libraries, no API keys, no env vars. The model trains
in your browser in milliseconds and shows all of its working.

## What it does

- **Live prediction** — city, area, BHK, bathrooms, floor, age, furnishing, metro distance,
  locality score, parking. Sliders *and* manually typed number inputs, repricing instantly.
- **95% prediction interval** — ±1.96 × test residual σ, not a single magic number.
- **Price breakdown waterfall** — every feature's ₹ contribution, summing exactly to the prediction.
- **Comparable listings** — 5 nearest neighbours in standardised feature space.
- **What-if sensitivity** — "+100 sq ft", "1 km closer to metro", … each delta re-runs the model.
- **Model page** — test/train metrics, standardised-coefficient importance chart, residual
  scatter with ±1.96σ bands, gradient-descent loss curve.
- **Data page** — dataset explorer with filters, sorting, distribution histograms.
- **Saved predictions** — visible list in localStorage, delete/clear, JSON export.

## The ML, honestly

- **Data:** 420 **synthetic-but-realistic** flats (Indore, Pune, Bengaluru, Mumbai) generated
  deterministically (seed 42) from a documented ground-truth formula — base ₹5,200 + city
  premium (Mumbai +₹16,800 … Indore +₹0) + ₹13.5/sq ft + ₹2,400/BHK + locality/metro/
  furnishing terms + Gaussian noise (σ ₹1,750). **This is not scraped or real listings data.**
  Synthetic data proves the pipeline end-to-end; it does not prove real-world accuracy.
- **Split:** seeded 80/20 train/test (336/84). All headline metrics are held-out.
- **Features:** standardised (zero mean, unit variance); city one-hot encoded, Indore baseline.
- **Fit:** ridge regression (λ = 1) via normal equations + Gauss–Jordan elimination,
  written from scratch in `lib/ml.ts`. Gradient descent is implemented alongside and
  converges to near-identical weights — two solvers, same answer.
- **Results (test set):** R² **0.974**, MAE **₹1,525**, RMSE **₹1,912**.
  Recovered area coefficient ₹13.6/sq ft vs ground truth ₹13.5; Mumbai premium ₹16,798
  vs truth ₹16,800 — the model rediscovers a formula it was never shown.
- **Limits:** linear model (no feature interactions), extrapolation beyond the data range
  is unreliable, no real market shocks. Next: real dataset, gradient-boosting comparison,
  cross-validation.

## Screenshots

### Predictor
![Predictor](screenshots/s1-predictor.png)

### Model
![Model](screenshots/s2-model.png)

### Data
![Data](screenshots/s3-data.png)

### Saved
![Saved](screenshots/s4-saved.png)

## Tech stack

Next.js (App Router) · TypeScript · Tailwind CSS · Vitest · GitHub Actions CI.
Charts are hand-drawn SVG — no chart library.

## Tests

23 Vitest tests: dataset determinism, ground-truth formula, split determinism/disjointness,
standardisation, linear solver, coefficient recovery on noiseless data, gradient-descent
convergence, test R²/MAE thresholds, recovered coefficients vs truth, waterfall sums to
prediction, interval coverage on test set, neighbour search.

```bash
npm install --legacy-peer-deps
npm test
npm run dev
```

Built by Tanushka Kamle.
