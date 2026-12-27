import type { FlatInput } from "./ml";

export type SavedPrediction = {
  id: string; savedAt: string; input: FlatInput;
  value: number; low: number; high: number; note: string;
};

const KEY = "price-prophet:saved";

export function loadSaved(): SavedPrediction[] {
  try {
    const raw = localStorage.getItem(KEY);
    return raw ? (JSON.parse(raw) as SavedPrediction[]) : [];
  } catch { return []; }
}
export function persistSaved(list: SavedPrediction[]) {
  try { localStorage.setItem(KEY, JSON.stringify(list)); } catch { /* private mode */ }
}
export function addSaved(p: Omit<SavedPrediction, "id" | "savedAt">): SavedPrediction[] {
  const list = [{ ...p, id: Math.random().toString(36).slice(2, 9), savedAt: new Date().toISOString() }, ...loadSaved()];
  persistSaved(list);
  return list;
}
