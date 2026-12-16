/**
 * Общие математические и форматирующие утилиты фронтенда LoFi Forge.
 */

export function fmtTime(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${String(r).padStart(2, "0")}`;
}

export function evalCosine(points, t) {
  if (!points || points.length === 0) return 0.5;
  const pts = [...points].sort((a, b) => a.t - b.t);
  if (pts.length === 1 || t <= pts[0].t) return pts[0].v;
  if (t >= pts[pts.length - 1].t) return pts[pts.length - 1].v;

  for (let i = 0; i < pts.length - 1; i++) {
    const p0 = pts[i];
    const p1 = pts[i + 1];
    if (t >= p0.t && t <= p1.t) {
      const span = p1.t - p0.t;
      if (span < 1e-6) return p1.v;
      const alpha = (t - p0.t) / span;
      const mu = (1 - Math.cos(Math.PI * alpha)) * 0.5;
      return p0.v * (1 - mu) + p1.v * mu;
    }
  }
  return pts[pts.length - 1].v;
}

export function randRange(min, max) {
  return min + Math.random() * (max - min);
}

export function clamp01(v) {
  return Number(Math.max(0.03, Math.min(0.95, v)).toFixed(3));
}

export function snapToBar(sec, barSec, minSec, maxSec) {
  if (!barSec || barSec <= 0.5) return Math.max(minSec, Math.min(maxSec, sec));
  const snapped = Math.round(sec / barSec) * barSec;
  return Math.max(minSec, Math.min(maxSec, snapped));
}
