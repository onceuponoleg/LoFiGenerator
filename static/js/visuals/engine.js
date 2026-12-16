/**
 * LoFiVisualEngine — управление пулами частиц, анализатором спектра и плавным кроссфейдом сцен.
 */

import { renderVisualScene } from "./scenes.js";

const VALID_MOODS = [
  "rainy", "coffee", "night", "tokyo", "warm", "autumn",
  "forest", "dreamy", "summer", "cyber", "dawn", "vintage",
];

function createRng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

export class LoFiVisualEngine {
  constructor() {
    const rng = createRng(202603);
    this.time = 0;
    this.lastTs = 0;
    this.smoothBass = 0;
    this.smoothMid = 0;
    this.smoothEnergy = 0;
    this.bins = new Uint8Array(64);

    this.currentMood = "rainy";
    this.prevMood = null;
    this.transition = 1.0;

    // Предвыделенные пулы частиц (ноль аллокаций на каждом кадре)
    this.rainDrops = Array.from({ length: 75 }, () => ({
      x: rng(), y: rng(), speed: 0.45 + rng() * 0.55, len: 10 + rng() * 16,
    }));
    this.glassDrops = Array.from({ length: 18 }, () => ({
      x: rng(), y: rng(), r: 1.4 + rng() * 2.4, vy: 0.015 + rng() * 0.035,
    }));
    this.stars = Array.from({ length: 55 }, () => ({
      x: rng(), y: rng() * 0.65, r: 0.7 + rng() * 1.4, phase: rng() * Math.PI * 2,
    }));
    this.buildings = Array.from({ length: 22 }, (_, i) => ({
      x: i / 22,
      w: 0.035 + rng() * 0.032,
      h: 0.20 + rng() * 0.44,
      winSeed: Math.floor(rng() * 1000),
      neon: rng() > 0.55 ? (rng() > 0.5 ? "#22d3ee" : "#f472b6") : null,
    }));
    this.leaves = Array.from({ length: 24 }, () => ({
      x: rng(), y: rng(), vy: 0.03 + rng() * 0.04, sway: rng() * Math.PI * 2,
      size: 3.5 + rng() * 4, color: rng() > 0.5 ? "#f59e0b" : "#ea580c",
    }));
    this.embers = Array.from({ length: 28 }, () => ({
      x: 0.68 + rng() * 0.24, y: 0.55 + rng() * 0.45,
      vy: 0.05 + rng() * 0.09, phase: rng() * Math.PI * 2, r: 1.2 + rng() * 2.2,
    }));
    this.fireflies = Array.from({ length: 26 }, () => ({
      x: rng(), y: 0.25 + rng() * 0.68, phase: rng() * Math.PI * 2, speed: 0.4 + rng() * 0.8,
    }));
    this.steam = Array.from({ length: 10 }, (_, i) => ({
      offset: i / 10, phase: rng() * Math.PI * 2,
    }));
    this.clouds = Array.from({ length: 7 }, () => ({
      x: rng(), y: 0.14 + rng() * 0.36, w: 0.14 + rng() * 0.16, speed: 0.008 + rng() * 0.012,
    }));
    this.bokeh = Array.from({ length: 16 }, () => ({
      x: rng(), y: 0.35 + rng() * 0.55, r: 6 + rng() * 16,
      hue: rng() > 0.5 ? "rgba(251, 191, 36, 0.14)" : "rgba(56, 189, 248, 0.12)",
      phase: rng() * Math.PI * 2,
    }));
    this.dust = Array.from({ length: 30 }, () => ({
      x: rng(), y: rng(), r: 0.6 + rng() * 1.2, phase: rng() * Math.PI * 2,
    }));

    this.trainX = -0.4;
    this.carX = 0.0;
    this.vinylAngle = 0;
    this.lightning = 0;
  }

  _updateAudio(analyser, isPlaying, dt) {
    let targetBass = 0.06 + 0.03 * Math.sin(this.time * 1.4);
    let targetMid = 0.05 + 0.02 * Math.cos(this.time * 1.1);
    let targetEnergy = 0.05;

    if (analyser && isPlaying) {
      if (this.bins.length !== analyser.frequencyBinCount) {
        this.bins = new Uint8Array(analyser.frequencyBinCount);
      }
      analyser.getByteFrequencyData(this.bins);
      const n = this.bins.length;
      let bSum = 0, mSum = 0, tSum = 0;
      const bEnd = Math.max(4, Math.floor(n * 0.16));
      const mEnd = Math.max(bEnd + 4, Math.floor(n * 0.55));
      for (let i = 0; i < n; i++) {
        const v = this.bins[i] / 255;
        tSum += v;
        if (i < bEnd) bSum += v;
        else if (i < mEnd) mSum += v;
      }
      targetBass = bSum / bEnd;
      targetMid = mSum / (mEnd - bEnd);
      targetEnergy = tSum / n;
    }

    const k = Math.min(1, dt * 8.5);
    this.smoothBass += (targetBass - this.smoothBass) * k;
    this.smoothMid += (targetMid - this.smoothMid) * k;
    this.smoothEnergy += (targetEnergy - this.smoothEnergy) * k;
  }

  _setMood(mood) {
    const normalized = VALID_MOODS.includes(mood) ? mood : "dreamy";
    if (normalized !== this.currentMood) {
      this.prevMood = this.currentMood;
      this.currentMood = normalized;
      this.transition = 0.0;
    }
  }

  draw(ctx, w, h, opts) {
    const now = performance.now();
    const dt = this.lastTs ? Math.min(0.05, (now - this.lastTs) / 1000) : 0.016;
    this.lastTs = now;
    this.time += dt * (opts.isPlaying ? 1.0 : 0.45);

    this._setMood(opts.mood);
    this._updateAudio(opts.analyser, opts.isPlaying, dt);

    if (this.transition < 1.0) {
      this.transition = Math.min(1.0, this.transition + dt * 0.85);
    }

    this.trainX += dt * (opts.isPlaying ? 0.14 : 0.05);
    if (this.trainX > 1.35) this.trainX = -0.45;
    this.carX = (this.carX + dt * 0.18) % 1.4;
    if (opts.isPlaying) this.vinylAngle += dt * 1.15;

    ctx.save();
    ctx.clearRect(0, 0, w, h);

    // Плавный кроссфейд между предыдущей и новой сценой
    if (this.prevMood && this.transition < 1.0) {
      ctx.save();
      ctx.globalAlpha = 1.0;
      renderVisualScene(this, ctx, w, h, this.prevMood, dt, opts.isPlaying);
      ctx.restore();

      ctx.save();
      ctx.globalAlpha = this.transition;
      renderVisualScene(this, ctx, w, h, this.currentMood, dt, opts.isPlaying);
      ctx.restore();
    } else {
      renderVisualScene(this, ctx, w, h, this.currentMood, dt, opts.isPlaying);
    }

    // Деликатная аудио-реактивная полоса спектра по самому низу сцены
    this._drawSubtleSpectrum(ctx, w, h, opts.isPlaying);

    // Лёгкая кинематографичная виньетка
    const vig = ctx.createRadialGradient(w * 0.5, h * 0.5, Math.min(w, h) * 0.28, w * 0.5, h * 0.5, Math.max(w, h) * 0.72);
    vig.addColorStop(0, "rgba(0,0,0,0)");
    vig.addColorStop(1, "rgba(0,0,0,0.34)");
    ctx.fillStyle = vig;
    ctx.fillRect(0, 0, w, h);

    ctx.restore();
  }

  _drawSubtleSpectrum(ctx, w, h, isPlaying) {
    const bars = 36;
    const span = Math.min(w * 0.42, 320);
    const startX = w - span - 18;
    const baseY = h - 14;
    const gap = 3;
    const bw = (span - (bars - 1) * gap) / bars;

    ctx.save();
    for (let i = 0; i < bars; i++) {
      const val = isPlaying
        ? (this.bins[Math.min(this.bins.length - 1, i)] || 0) / 255
        : 0.06 + 0.04 * Math.sin(this.time * 2.2 + i * 0.4);
      const bh = Math.max(2, val * 28);
      ctx.fillStyle = "rgba(255, 255, 255, 0.32)";
      ctx.fillRect(startX + i * (bw + gap), baseY - bh, bw, bh);
    }
    ctx.restore();
  }

  _grad(ctx, h, stops) {
    const g = ctx.createLinearGradient(0, 0, 0, h);
    for (const [p, c] of stops) g.addColorStop(p, c);
    return g;
  }

  _drawStars(ctx, w, h, maxAlpha = 0.85) {
    for (const s of this.stars) {
      const tw = 0.35 + 0.65 * (0.5 + 0.5 * Math.sin(this.time * 1.9 + s.phase));
      ctx.fillStyle = `rgba(255, 252, 240, ${(tw * maxAlpha).toFixed(3)})`;
      ctx.beginPath();
      ctx.arc(s.x * w, s.y * h, s.r, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  _drawRain(ctx, w, h, dt, color, slant = -0.18, speedMul = 1.0) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.15;
    ctx.beginPath();
    for (const d of this.rainDrops) {
      d.y += d.speed * speedMul * dt;
      d.x += slant * d.speed * 0.35 * dt;
      if (d.y > 1.05) { d.y = -0.05; d.x = (d.x + 1.13) % 1.0; }
      if (d.x < -0.05) d.x += 1.1;
      const px = d.x * w;
      const py = d.y * h;
      ctx.moveTo(px, py);
      ctx.lineTo(px + slant * d.len, py + d.len);
    }
    ctx.stroke();
  }

  _drawSkyline(ctx, w, h, baseColor, winColor, neonMode = false) {
    for (const b of this.buildings) {
      const bx = b.x * w;
      const bw = b.w * w + 2;
      const bh = b.h * h;
      const by = h - bh;
      ctx.fillStyle = baseColor;
      ctx.fillRect(bx, by, bw, bh);

      // Огоньки в окнах
      const cols = Math.max(2, Math.floor(bw / 10));
      const rows = Math.max(3, Math.floor(bh / 14));
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const hash = Math.sin(b.winSeed + r * 31.7 + c * 17.3) * 43758.5453;
          const frac = hash - Math.floor(hash);
          if (frac > 0.66) {
            const pulse = 0.72 + 0.28 * Math.sin(this.time * 0.7 + frac * 20);
            ctx.fillStyle = winColor;
            ctx.globalAlpha = pulse * (0.65 + this.smoothMid * 0.35);
            ctx.fillRect(bx + 4 + c * 9, by + 6 + r * 12, 4, 6);
          }
        }
      }
      ctx.globalAlpha = 1;

      if (neonMode && b.neon) {
        ctx.fillStyle = b.neon;
        ctx.globalAlpha = 0.55 + this.smoothBass * 0.45;
        ctx.fillRect(bx + bw * 0.15, by + 10, 3, Math.min(34, bh * 0.4));
        ctx.globalAlpha = 1;
      }
    }
  }
}
