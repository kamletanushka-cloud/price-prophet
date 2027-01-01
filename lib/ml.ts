// Price Prophet — linear regression from scratch. No ML libraries.
// Dataset: synthetic-but-realistic Indian apartment rents, generated
// deterministically from a documented ground-truth formula + Gaussian noise.
// It is NOT scraped/real listings data. See README / model page.

export type City = "Indore" | "Pune" | "Bengaluru" | "Mumbai";
export const CITIES: City[] = ["Indore", "Pune", "Bengaluru", "Mumbai"];
export const CITY_PREMIUM: Record<City, number> = {
  Indore: 0, Pune: 4200, Bengaluru: 9100, Mumbai: 16800,
};

export type Flat = {
  id: number; city: City; areaSqft: number; bhk: number; bathrooms: number;
  floor: number; ageYears: number; furnishing: number; // 0 unfurnished 1 semi 2 full
  metroKm: number; locality: number; // 1..10
  parking: number; rent: number;
};

export type FlatInput = Omit<Flat, "id" | "rent">;

// Ground truth (documented, honest): rent =
// 5200 + cityPremium + 13.5*area + 2400*bhk + 1150*bathrooms + 140*floor
// - 95*age + 1750*furnishing - 680*metroKm + 880*locality + 820*parking + N(0, 1750)
export const TRUTH = {
  intercept: 5200, areaSqft: 13.5, bhk: 2400, bathrooms: 1150, floor: 140,
  ageYears: -95, furnishing: 1750, metroKm: -680, locality: 880, parking: 820,
  noiseStd: 1750,
};

export function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function gaussian(rand: () => number): number {
  let u = 0, v = 0;
  while (u === 0) u = rand();
  while (v === 0) v = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

export function trueRent(f: FlatInput): number {
  return TRUTH.intercept + CITY_PREMIUM[f.city] + TRUTH.areaSqft * f.areaSqft +
    TRUTH.bhk * f.bhk + TRUTH.bathrooms * f.bathrooms + TRUTH.floor * f.floor +
    TRUTH.ageYears * f.ageYears + TRUTH.furnishing * f.furnishing +
    TRUTH.metroKm * f.metroKm + TRUTH.locality * f.locality + TRUTH.parking * f.parking;
}

export function generateDataset(n = 420, seed = 42): Flat[] {
  const rand = mulberry32(seed);
  const rows: Flat[] = [];
  for (let i = 0; i < n; i++) {
    const city = CITIES[Math.floor(rand() * CITIES.length)];
    const bhk = 1 + Math.floor(rand() * 4); // 1..4
    const areaSqft = Math.round(clamp(320 + bhk * 260 + gaussian(rand) * 170, 300, 2400));
    const f: FlatInput = {
      city, bhk, areaSqft,
      bathrooms: clamp(Math.round(bhk * (0.6 + rand() * 0.7)), 1, 4),
      floor: Math.floor(rand() * 21),
      ageYears: Math.round(clamp(Math.abs(gaussian(rand)) * 7, 0, 30)),
      furnishing: Math.floor(rand() * 3),
      metroKm: Math.round(clamp(Math.abs(gaussian(rand)) * 2.4 + 0.2, 0.1, 12) * 10) / 10,
      locality: clamp(Math.round(5.5 + gaussian(rand) * 2.1), 1, 10),
      parking: rand() < 0.55 ? 1 : 0,
    };
    const rent = Math.max(4500, Math.round((trueRent(f) + gaussian(rand) * TRUTH.noiseStd) / 50) * 50);
    rows.push({ id: i + 1, ...f, rent });
  }
  return rows;
}

// ---- Feature encoding -------------------------------------------------
export const FEATURE_NAMES = [
  "areaSqft", "bhk", "bathrooms", "floor", "ageYears", "furnishing",
  "metroKm", "locality", "parking", "city:Pune", "city:Bengaluru", "city:Mumbai",
] as const;
export const FEATURE_LABELS: Record<string, string> = {
  areaSqft: "Area (sq ft)", bhk: "BHK", bathrooms: "Bathrooms", floor: "Floor",
  ageYears: "Building age (yrs)", furnishing: "Furnishing", metroKm: "Metro distance (km)",
  locality: "Locality score", parking: "Parking",
  "city:Pune": "City: Pune", "city:Bengaluru": "City: Bengaluru", "city:Mumbai": "City: Mumbai",
};

export function encode(f: FlatInput): number[] {
  return [
    f.areaSqft, f.bhk, f.bathrooms, f.floor, f.ageYears, f.furnishing,
    f.metroKm, f.locality, f.parking,
    f.city === "Pune" ? 1 : 0, f.city === "Bengaluru" ? 1 : 0, f.city === "Mumbai" ? 1 : 0,
  ];
}

// ---- Train/test split (seeded, deterministic) -------------------------
export function split<T>(rows: T[], testFrac = 0.2, seed = 7): { train: T[]; test: T[] } {
  const rand = mulberry32(seed);
  const idx = rows.map((_, i) => i);
  for (let i = idx.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [idx[i], idx[j]] = [idx[j], idx[i]];
  }
  const cut = Math.round(rows.length * (1 - testFrac));
  return {
    train: idx.slice(0, cut).map((i) => rows[i]),
    test: idx.slice(cut).map((i) => rows[i]),
  };
}

// ---- Standardisation --------------------------------------------------
export type Scaler = { means: number[]; stds: number[] };
export function fitScaler(X: number[][]): Scaler {
  const d = X[0].length, means = new Array(d).fill(0), stds = new Array(d).fill(0);
  for (const row of X) row.forEach((v, j) => (means[j] += v / X.length));
  for (const row of X) row.forEach((v, j) => (stds[j] += (v - means[j]) ** 2 / X.length));
  return { means, stds: stds.map((s) => Math.sqrt(s) || 1) };
}
export const standardise = (x: number[], s: Scaler) => x.map((v, j) => (v - s.means[j]) / s.stds[j]);

// ---- Linear algebra: solve A w = b (Gauss–Jordan, partial pivot) ------
export function solve(Ain: number[][], bin: number[]): number[] {
  const n = bin.length;
  const A = Ain.map((row, i) => [...row, bin[i]]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(A[r][col]) > Math.abs(A[piv][col])) piv = r;
    [A[col], A[piv]] = [A[piv], A[col]];
    const d = A[col][col];
    for (let j = col; j <= n; j++) A[col][j] /= d;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = A[r][col];
      for (let j = col; j <= n; j++) A[r][j] -= f * A[col][j];
    }
  }
  return A.map((row) => row[n]);
}

/** Ridge regression via normal equations on standardised features. */
export function ridgeFit(X: number[][], y: number[], lambda = 1.0): { weights: number[]; intercept: number } {
  const d = X[0].length;
  const yMean = y.reduce((a, b) => a + b, 0) / y.length;
  const A = Array.from({ length: d }, () => new Array(d).fill(0));
  const b = new Array(d).fill(0);
  X.forEach((row, i) => {
    for (let j = 0; j < d; j++) {
      b[j] += row[j] * (y[i] - yMean);
      for (let k = 0; k < d; k++) A[j][k] += row[j] * row[k];
    }
  });
  for (let j = 0; j < d; j++) A[j][j] += lambda;
  return { weights: solve(A, b), intercept: yMean };
}

/** Gradient descent on standardised features (for comparison/teaching). */
export function gradientDescent(X: number[][], y: number[], lr = 0.08, epochs = 600, lambda = 1.0) {
  const d = X[0].length;
  const yMean = y.reduce((a, b) => a + b, 0) / y.length;
  const w = new Array(d).fill(0);
  const losses: number[] = [];
  for (let e = 0; e < epochs; e++) {
    const grad = new Array(d).fill(0);
    let loss = 0;
    X.forEach((row, i) => {
      const pred = yMean + row.reduce((s, v, j) => s + v * w[j], 0);
      const err = pred - y[i];
      loss += err * err;
      row.forEach((v, j) => (grad[j] += (2 / X.length) * err * v));
    });
    for (let j = 0; j < d; j++) w[j] -= lr * (grad[j] + (2 * lambda / X.length) * w[j]);
    if (e % 50 === 0 || e === epochs - 1) losses.push(Math.sqrt(loss / X.length));
  }
  return { weights: w, intercept: yMean, losses };
}

// ---- Metrics ------------------------------------------------------------
export function metrics(yTrue: number[], yPred: number[]) {
  const n = yTrue.length;
  const mean = yTrue.reduce((a, b) => a + b, 0) / n;
  let ssRes = 0, ssTot = 0, abs = 0;
  yTrue.forEach((y, i) => {
    ssRes += (y - yPred[i]) ** 2; ssTot += (y - mean) ** 2; abs += Math.abs(y - yPred[i]);
  });
  return { r2: 1 - ssRes / ssTot, mae: abs / n, rmse: Math.sqrt(ssRes / n) };
}

// ---- Trained model ------------------------------------------------------
export type Model = {
  scaler: Scaler; weights: number[]; intercept: number; residualStd: number;
  trainMetrics: ReturnType<typeof metrics>; testMetrics: ReturnType<typeof metrics>;
  gdLosses: number[]; gdWeights: number[];
  train: Flat[]; test: Flat[]; all: Flat[];
  residuals: { actual: number; predicted: number; residual: number }[];
};

let cached: Model | null = null;
export function trainModel(): Model {
  if (cached) return cached;
  const all = generateDataset(420, 42);
  const { train, test } = split(all, 0.2, 7);
  const XtrRaw = train.map(encode), ytr = train.map((r) => r.rent);
  const scaler = fitScaler(XtrRaw);
  const Xtr = XtrRaw.map((x) => standardise(x, scaler));
  const { weights, intercept } = ridgeFit(Xtr, ytr, 1.0);
  const gd = gradientDescent(Xtr, ytr);
  const predictRow = (f: FlatInput) =>
    intercept + standardise(encode(f), scaler).reduce((s, v, j) => s + v * weights[j], 0);
  const testPred = test.map(predictRow);
  const residuals = test.map((r, i) => ({ actual: r.rent, predicted: testPred[i], residual: r.rent - testPred[i] }));
  const residualStd = Math.sqrt(residuals.reduce((s, r) => s + r.residual ** 2, 0) / residuals.length);
  cached = {
    scaler, weights, intercept, residualStd, train, test, all, residuals,
    trainMetrics: metrics(ytr, train.map(predictRow)),
    testMetrics: metrics(test.map((r) => r.rent), testPred),
    gdLosses: gd.losses, gdWeights: gd.weights,
  };
  return cached;
}

export function predict(m: Model, f: FlatInput) {
  const z = standardise(encode(f), m.scaler);
  const contributions = z.map((v, j) => ({
    feature: FEATURE_NAMES[j], label: FEATURE_LABELS[FEATURE_NAMES[j]],
    amount: v * m.weights[j], standardisedCoef: m.weights[j],
  }));
  const value = m.intercept + contributions.reduce((s, c) => s + c.amount, 0);
  const half = 1.96 * m.residualStd;
  return { value, low: value - half, high: value + half, base: m.intercept, contributions };
}

/** Raw-space coefficient: ₹ per unit of the original feature. */
export const rawCoef = (m: Model, j: number) => m.weights[j] / m.scaler.stds[j];

export function neighbours(m: Model, f: FlatInput, k = 5): { flat: Flat; distance: number }[] {
  const z = standardise(encode(f), m.scaler);
  return m.all
    .map((flat) => {
      const zz = standardise(encode(flat), m.scaler);
      const distance = Math.sqrt(zz.reduce((s, v, j) => s + (v - z[j]) ** 2, 0));
      return { flat, distance };
    })
    .sort((a, b) => a.distance - b.distance)
    .slice(0, k);
}

export const inr = (v: number) =>
  "₹" + Math.round(v).toLocaleString("en-IN");
export const CITIES_ALL=["Mumbai","Delhi","Bengaluru","Hyderabad","Chennai","Pune","Kolkata","Ahmedabad","Jaipur","Lucknow","Indore","Bhopal","Nagpur","Surat","Kochi","Coimbatore","Chandigarh","Goa","Patna","Vadodara","Visakhapatnam","Mysuru","Guwahati","Bhubaneswar","Dubai"] as const;
export type CityAll=typeof CITIES_ALL[number];
// City expansion: metro + tier-2 India, plus Dubai. Premiums are synthetic
// monthly INR offsets in the same scale as CITY_PREMIUM above; the model
// logic (features, ridge, contributions) is unchanged.
const EXTRA_CITY_PREMIUM:Record<string,number>={Delhi:14200,Hyderabad:7800,Chennai:7200,Kolkata:5600,Ahmedabad:3800,Jaipur:3400,Lucknow:1800,Bhopal:600,Nagpur:900,Surat:2400,Kochi:3600,Coimbatore:2600,Chandigarh:5200,Goa:6800,Patna:200,Vadodara:1600,Visakhapatnam:3000,Mysuru:2200,Guwahati:1400,Bhubaneswar:1500,Dubai:62000};
for(const city of CITIES_ALL){if(!(CITIES as string[]).includes(city))(CITIES as string[]).push(city)}
Object.assign(CITY_PREMIUM,EXTRA_CITY_PREMIUM);
// Assumed conversion for display only — not a live exchange rate.
export const INR_PER_AED=24.5;
