import { describe, expect, it } from "vitest";
import {
  TRUTH, encode, fitScaler, generateDataset, gradientDescent, metrics,
  neighbours, predict, rawCoef, ridgeFit, solve, split, standardise,
  trainModel, trueRent, type FlatInput,
} from "./ml";

const base: FlatInput = {
  city: "Indore", areaSqft: 900, bhk: 2, bathrooms: 2, floor: 4,
  ageYears: 5, furnishing: 1, metroKm: 1.5, locality: 7, parking: 1,
};

describe("dataset", () => {
  it("is deterministic and ~420 rows", () => {
    const a = generateDataset(420, 42), b = generateDataset(420, 42);
    expect(a).toEqual(b);
    expect(a.length).toBe(420);
  });
  it("rents are plausible and positive", () => {
    for (const r of generateDataset()) {
      expect(r.rent).toBeGreaterThanOrEqual(4500);
      expect(r.rent).toBeLessThan(90000);
    }
  });
  it("trueRent matches documented formula", () => {
    expect(trueRent(base)).toBeCloseTo(
      5200 + 13.5 * 900 + 2400 * 2 + 1150 * 2 + 140 * 4 - 95 * 5 + 1750 - 680 * 1.5 + 880 * 7 + 820, 6);
  });
  it("Mumbai premium exceeds Indore", () => {
    expect(trueRent({ ...base, city: "Mumbai" }) - trueRent(base)).toBe(16800);
  });
});

describe("split & scaling", () => {
  it("split is deterministic, disjoint, 80/20", () => {
    const rows = generateDataset();
    const s1 = split(rows), s2 = split(rows);
    expect(s1.train.map((r) => r.id)).toEqual(s2.train.map((r) => r.id));
    expect(s1.train.length).toBe(336);
    expect(s1.test.length).toBe(84);
    const ids = new Set([...s1.train, ...s1.test].map((r) => r.id));
    expect(ids.size).toBe(420);
  });
  it("standardised columns have ~0 mean, ~1 std", () => {
    const X = generateDataset().map(encode);
    const sc = fitScaler(X);
    const Z = X.map((x) => standardise(x, sc));
    for (let j = 0; j < Z[0].length; j++) {
      const col = Z.map((r) => r[j]);
      const mean = col.reduce((a, b) => a + b, 0) / col.length;
      const std = Math.sqrt(col.reduce((s, v) => s + (v - mean) ** 2, 0) / col.length);
      expect(Math.abs(mean)).toBeLessThan(1e-9);
      expect(std).toBeCloseTo(1, 6);
    }
  });
});

describe("linear algebra & fitting", () => {
  it("solve recovers known solution", () => {
    const x = solve([[2, 1], [1, 3]], [5, 10]);
    expect(x[0]).toBeCloseTo(1, 9);
    expect(x[1]).toBeCloseTo(3, 9);
  });
  it("ridge recovers known coefficients on noiseless data", () => {
    const raw = [[1, 0], [0, 1], [1, 1], [2, 1], [1, 2], [3, 0], [0, 3], [2, 2]];
    const y = raw.map(([a, b]) => 100 + 5 * a - 3 * b);
    const means = [0, 1].map((j) => raw.reduce((s, r) => s + r[j], 0) / raw.length);
    const X = raw.map((r) => r.map((v, j) => v - means[j])); // ridgeFit expects centred features
    const { weights, intercept } = ridgeFit(X, y, 1e-8);
    X.forEach((row, i) => {
      const p = intercept + row[0] * weights[0] + row[1] * weights[1];
      expect(p).toBeCloseTo(y[i], 4);
    });
    expect(weights[0]).toBeCloseTo(5, 3);
    expect(weights[1]).toBeCloseTo(-3, 3);
  });
  it("gradient descent converges near ridge weights and loss falls", () => {
    const m = trainModel();
    expect(m.gdLosses[m.gdLosses.length - 1]).toBeLessThan(m.gdLosses[0]);
    m.gdWeights.forEach((w, j) => expect(Math.abs(w - m.weights[j])).toBeLessThan(60));
  });
  it("metrics: perfect prediction gives R²=1, MAE=0", () => {
    const r = metrics([1, 2, 3], [1, 2, 3]);
    expect(r.r2).toBe(1); expect(r.mae).toBe(0); expect(r.rmse).toBe(0);
  });
});

describe("trained model quality", () => {
  const m = trainModel();
  it("test R² is high (>0.9)", () => expect(m.testMetrics.r2).toBeGreaterThan(0.9));
  it("test MAE is small relative to rent (< ₹1,800)", () => expect(m.testMetrics.mae).toBeLessThan(1800));
  it("recovers area coefficient near truth 13.5 ₹/sqft", () => {
    expect(rawCoef(m, 0)).toBeGreaterThan(11);
    expect(rawCoef(m, 0)).toBeLessThan(16);
  });
  it("recovers signs: metro negative, locality positive, age negative", () => {
    expect(rawCoef(m, 6)).toBeLessThan(0);
    expect(rawCoef(m, 7)).toBeGreaterThan(0);
    expect(rawCoef(m, 4)).toBeLessThan(0);
  });
  it("recovers Mumbai premium near ₹16,800", () => {
    expect(rawCoef(m, 11)).toBeGreaterThan(14000);
    expect(rawCoef(m, 11)).toBeLessThan(19500);
  });
  it("residual std is near the true noise level", () => {
    expect(m.residualStd).toBeGreaterThan(TRUTH.noiseStd * 0.7);
    expect(m.residualStd).toBeLessThan(TRUTH.noiseStd * 1.45);
  });
});

describe("prediction", () => {
  const m = trainModel();
  it("contributions + base sum exactly to prediction", () => {
    const p = predict(m, base);
    const sum = p.base + p.contributions.reduce((s, c) => s + c.amount, 0);
    expect(sum).toBeCloseTo(p.value, 8);
  });
  it("prediction for a typical flat is near ground truth", () => {
    const p = predict(m, base);
    expect(Math.abs(p.value - trueRent(base))).toBeLessThan(2500);
  });
  it("interval contains ~95% of test actuals (at least 85%)", () => {
    let inside = 0;
    for (const r of m.test) {
      const p = predict(m, r);
      if (r.rent >= p.low && r.rent <= p.high) inside++;
    }
    expect(inside / m.test.length).toBeGreaterThan(0.85);
  });
  it("bigger area → higher prediction; farther metro → lower", () => {
    expect(predict(m, { ...base, areaSqft: 1400 }).value).toBeGreaterThan(predict(m, base).value);
    expect(predict(m, { ...base, metroKm: 6 }).value).toBeLessThan(predict(m, base).value);
  });
  it("manually typed extreme values still produce finite prediction", () => {
    const p = predict(m, { ...base, areaSqft: 5000, bhk: 6, locality: 10 });
    expect(Number.isFinite(p.value)).toBe(true);
    expect(p.high).toBeGreaterThan(p.low);
  });
});

describe("neighbours", () => {
  const m = trainModel();
  it("returns k sorted by distance, closest is very similar", () => {
    const ns = neighbours(m, base, 5);
    expect(ns.length).toBe(5);
    for (let i = 1; i < ns.length; i++) expect(ns[i].distance).toBeGreaterThanOrEqual(ns[i - 1].distance);
    expect(ns[0].distance).toBeLessThan(2.5);
  });
  it("exact dataset row is its own nearest neighbour at distance 0", () => {
    const row = m.all[10];
    const ns = neighbours(m, row, 3);
    expect(ns[0].flat.id).toBe(row.id);
    expect(ns[0].distance).toBeCloseTo(0, 9);
  });
});
