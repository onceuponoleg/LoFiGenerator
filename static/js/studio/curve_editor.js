/**
 * Редактор «Режиссёрская карта» (HTML5 Canvas: 4 кривые, маркеры, волна, playhead, пресеты).
 */

import { clamp01, evalCosine, fmtTime, randRange } from "../utils.js";
import {
  PAD,
  PRESETS,
  clampMarkerT,
  getMarkerLimits,
  getStudioDuration,
  studioState,
} from "./state.js";

export class CurveEditor {
  constructor(canvas, mixer) {
    this.canvas = canvas;
    this.ctx = canvas ? canvas.getContext("2d") : null;
    this.mixer = mixer;
    this.noticeTimer = null;
    this._bindPointerEvents();
  }

  showNotice(text) {
    const bar = document.getElementById("sectionsBar");
    if (!bar) return;
    let el = bar.querySelector(".map-notice");
    if (!el) {
      el = document.createElement("span");
      el.className = "map-notice";
      bar.appendChild(el);
    }
    el.textContent = text;
    clearTimeout(this.noticeTimer);
    this.noticeTimer = setTimeout(() => {
      if (el) el.remove();
    }, 3200);
  }

  resize() {
    if (!this.canvas || !this.ctx) return;
    const w = this.canvas.clientWidth;
    const h = this.canvas.clientHeight;
    if (w < 20 || h < 20) return;
    const dpr = window.devicePixelRatio || 1;
    this.canvas.width = Math.floor(w * dpr);
    this.canvas.height = Math.floor(h * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.draw();
  }

  _toCanvas(t, v) {
    const plotW = this.canvas.clientWidth - PAD.left - PAD.right;
    const plotH = this.canvas.clientHeight - PAD.top - PAD.bottom;
    return {
      x: PAD.left + t * plotW,
      y: PAD.top + (1 - v) * plotH,
    };
  }

  _fromCanvas(mx, my) {
    const plotW = this.canvas.clientWidth - PAD.left - PAD.right;
    const plotH = this.canvas.clientHeight - PAD.top - PAD.bottom;
    return {
      t: Math.max(0, Math.min(1, (mx - PAD.left) / plotW)),
      v: Math.max(0, Math.min(1, 1 - (my - PAD.top) / plotH)),
    };
  }

  draw() {
    if (!this.canvas || !this.ctx) return;
    const ctx = this.ctx;
    const cw = this.canvas.clientWidth;
    const ch = this.canvas.clientHeight;
    if (cw < 20 || ch < 20) return;

    const plotW = cw - PAD.left - PAD.right;
    const plotH = ch - PAD.top - PAD.bottom;
    const dur = studioState.renderedDuration || getStudioDuration();

    const cs = getComputedStyle(document.documentElement);
    const cBg = cs.getPropertyValue("--canvas-bg").trim() || "#11141c";
    const cGrid = cs.getPropertyValue("--canvas-grid").trim() || "#222738";
    const cText = cs.getPropertyValue("--canvas-text").trim() || "#8b94aa";
    const cWave = cs.getPropertyValue("--canvas-wave").trim() || "rgba(255,255,255,0.08)";
    const cCursor = cs.getPropertyValue("--canvas-cursor").trim() || "#ffffff";
    const cPanel = cs.getPropertyValue("--panel").trim() || "#161922";
    const cAccent = cs.getPropertyValue("--accent").trim() || "#f59e0b";

    const layerColors = {
      drums: cs.getPropertyValue("--drums").trim() || "#f59e0b",
      harmony: cs.getPropertyValue("--harmony").trim() || "#14b8a6",
      melody: cs.getPropertyValue("--melody").trim() || "#a78bfa",
      depth: cs.getPropertyValue("--depth").trim() || "#38bdf8",
    };
    const markerMeta = {
      peak: { color: cs.getPropertyValue("--peak").trim() || "#fb7185", label: "ПИК" },
      breath: { color: cs.getPropertyValue("--breath").trim() || "#60a5fa", label: "ВЫДОХ" },
      shift: { color: cs.getPropertyValue("--shift").trim() || "#34d399", label: "СМЕНА" },
    };

    ctx.save();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1.0;
    ctx.clearRect(0, 0, cw, ch);

    ctx.fillStyle = cBg;
    ctx.fillRect(PAD.left, PAD.top, plotW, plotH);

    ctx.strokeStyle = cGrid;
    ctx.lineWidth = 1;
    ctx.font = "11px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    ctx.fillStyle = cText;
    ctx.textBaseline = "middle";

    ctx.textAlign = "right";
    for (let i = 0; i <= 4; i++) {
      const v = i / 4;
      const y = Math.round(this._toCanvas(0, v).y) + 0.5;
      ctx.beginPath();
      ctx.moveTo(PAD.left, y);
      ctx.lineTo(PAD.left + plotW, y);
      ctx.stroke();
      ctx.fillText(`${Math.round(v * 100)}%`, PAD.left - 8, y);
    }

    const timeTicks = 6;
    for (let i = 0; i <= timeTicks; i++) {
      const t = i / timeTicks;
      const x = Math.round(this._toCanvas(t, 0).x) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x, PAD.top);
      ctx.lineTo(x, PAD.top + plotH);
      ctx.stroke();

      if (i === 0) ctx.textAlign = "left";
      else if (i === timeTicks) ctx.textAlign = "right";
      else ctx.textAlign = "center";
      ctx.fillText(fmtTime(t * dur), x, PAD.top * 0.5);
    }

    if (studioState.waveform.length > 0) {
      ctx.fillStyle = cWave;
      const midY = PAD.top + plotH * 0.5;
      const barW = plotW / studioState.waveform.length;
      for (let idx = 0; idx < studioState.waveform.length; idx++) {
        const bh = studioState.waveform[idx] * plotH * 0.78;
        ctx.fillRect(PAD.left + idx * barW, midY - bh * 0.5, Math.max(1, barW - 0.6), bh);
      }
    }

    const order = Object.keys(layerColors).filter((k) => k !== studioState.activeLayer);
    order.push(studioState.activeLayer);

    for (const layer of order) {
      const isAct = layer === studioState.activeLayer;
      const color = layerColors[layer];
      const pts = studioState.curves[layer] || [];
      if (pts.length === 0) continue;

      ctx.save();
      ctx.setLineDash([]);
      ctx.beginPath();
      const samples = 180;
      for (let i = 0; i <= samples; i++) {
        const t = i / samples;
        const p = this._toCanvas(t, evalCosine(pts, t));
        if (i === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
      }
      ctx.strokeStyle = color;
      ctx.globalAlpha = isAct ? 1.0 : 0.28;
      ctx.lineWidth = isAct ? 2.6 : 1.5;
      ctx.stroke();

      if (isAct) {
        ctx.lineTo(PAD.left + plotW, PAD.top + plotH);
        ctx.lineTo(PAD.left, PAD.top + plotH);
        ctx.closePath();
        ctx.fillStyle = color;
        ctx.globalAlpha = 0.11;
        ctx.fill();
      }
      ctx.restore();

      if (isAct) {
        for (const pt of pts) {
          const p = this._toCanvas(pt.t, pt.v);
          ctx.beginPath();
          ctx.arc(p.x, p.y, 6, 0, Math.PI * 2);
          ctx.fillStyle = cPanel;
          ctx.fill();
          ctx.lineWidth = 2.4;
          ctx.strokeStyle = color;
          ctx.stroke();
        }
      }
    }

    for (const m of studioState.markers) {
      const meta = markerMeta[m.type];
      if (!meta) continue;
      const x = Math.round(this._toCanvas(m.t, 1).x) + 0.5;

      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = meta.color;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(x, PAD.top);
      ctx.lineTo(x, PAD.top + plotH);
      ctx.stroke();
      ctx.restore();

      ctx.save();
      ctx.setLineDash([]);
      ctx.font = "700 10px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
      const textW = ctx.measureText(meta.label).width;
      const tagW = Math.max(46, Math.ceil(textW + 14));
      const tagH = 18;
      const tagX = Math.max(PAD.left + 2, Math.min(PAD.left + plotW - tagW - 2, x - tagW / 2));
      const tagY = PAD.top + 4;

      ctx.fillStyle = meta.color;
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(tagX, tagY, tagW, tagH, 4);
      else ctx.rect(tagX, tagY, tagW, tagH);
      ctx.fill();

      ctx.fillStyle = "#ffffff";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(meta.label, tagX + tagW / 2, tagY + tagH / 2 + 0.5);
      ctx.restore();
    }

    const playDur = this.mixer.getDuration();
    const playCur = this.mixer.getCurrentTime();
    const hasTrack = playDur > 0 && (this.mixer.playing || playCur > 0 || studioState.waveform.length > 0);
    if (hasTrack) {
      const playProg = Math.max(0, Math.min(1, playCur / playDur));
      const cx = Math.round(this._toCanvas(playProg, 0).x) + 0.5;

      ctx.save();
      ctx.setLineDash([]);
      ctx.fillStyle = cCursor;
      ctx.globalAlpha = 0.045;
      ctx.fillRect(PAD.left, PAD.top, Math.max(0, cx - PAD.left), plotH);

      ctx.globalAlpha = 0.95;
      ctx.strokeStyle = cCursor;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cx, PAD.top - 4);
      ctx.lineTo(cx, PAD.top + plotH);
      ctx.stroke();

      ctx.fillStyle = cAccent;
      ctx.beginPath();
      ctx.moveTo(cx, PAD.top + 3);
      ctx.lineTo(cx - 5, PAD.top - 5);
      ctx.lineTo(cx + 5, PAD.top - 5);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }

    ctx.restore();
  }

  renderSections(sections, totalDur) {
    const bar = document.getElementById("sectionsBar");
    if (!bar) return;
    if (!sections || sections.length === 0) {
      bar.innerHTML = `<span class="hint">Клик — добавить точку • Перетаскивание — изменить • Правый клик — удалить • Клик по шкале времени — перемотка</span>`;
      return;
    }
    const palette = {
      intro: "#94a3b8",
      chill: "#38bdf8",
      groove: "#14b8a6",
      peak: "#fb7185",
      breath: "#60a5fa",
      shift: "#34d399",
      outro: "#a78bfa",
    };
    bar.innerHTML = "";
    for (const s of sections) {
      const chip = document.createElement("span");
      chip.className = "sec-chip";
      const pct = Math.max(4, ((s.end - s.start) / Math.max(1, totalDur)) * 100);
      chip.style.flex = `${pct} 1 0`;
      chip.style.background = palette[s.kind] || "#cbd5e1";
      chip.textContent = s.label;
      chip.title = `${s.label} (${fmtTime(s.start)} – ${fmtTime(s.end)})`;
      bar.appendChild(chip);
    }
  }

  applyPreset(name) {
    const p = PRESETS[name] || PRESETS.arc;
    studioState.curves = {
      drums: p.curves.drums.map((pt) => ({ ...pt })),
      harmony: p.curves.harmony.map((pt) => ({ ...pt })),
      melody: p.curves.melody.map((pt) => ({ ...pt })),
      depth: p.curves.depth.map((pt) => ({ ...pt })),
    };
    studioState.markers = p.markers.map((m) => ({ ...m }));
    const vo = document.getElementById("voiceoverMode");
    if (vo) vo.checked = Boolean(p.voiceover);
    this.draw();
  }

  generateRandomMap() {
    const midCount = 4 + Math.floor(Math.random() * 2);
    const times = [0];
    for (let i = 1; i <= midCount; i++) {
      const base = i / (midCount + 1);
      const jitter = randRange(-0.04, 0.04);
      times.push(Number(Math.max(0.08, Math.min(0.92, base + jitter)).toFixed(3)));
    }
    times.push(1);

    const peakIdx = 1 + Math.floor(Math.random() * midCount);
    let breathIdx = 1 + Math.floor(Math.random() * midCount);
    if (breathIdx === peakIdx) {
      breathIdx = peakIdx < midCount ? peakIdx + 1 : peakIdx - 1;
    }

    const drums = [];
    const harmony = [];
    const melody = [];
    const depth = [];
    const markers = [];

    times.forEach((t, i) => {
      if (i === 0) {
        drums.push({ t, v: clamp01(randRange(0.04, 0.14)) });
        harmony.push({ t, v: clamp01(randRange(0.28, 0.45)) });
        melody.push({ t, v: clamp01(randRange(0.04, 0.14)) });
        depth.push({ t, v: clamp01(randRange(0.18, 0.35)) });
        return;
      }
      if (i === times.length - 1) {
        drums.push({ t, v: clamp01(randRange(0.04, 0.1)) });
        harmony.push({ t, v: clamp01(randRange(0.2, 0.35)) });
        melody.push({ t, v: clamp01(randRange(0.04, 0.12)) });
        depth.push({ t, v: clamp01(randRange(0.15, 0.3)) });
        return;
      }

      if (i === peakIdx) {
        drums.push({ t, v: clamp01(randRange(0.74, 0.92)) });
        harmony.push({ t, v: clamp01(randRange(0.72, 0.9)) });
        melody.push({ t, v: clamp01(randRange(0.55, 0.85)) });
        depth.push({ t, v: clamp01(randRange(0.7, 0.9)) });
        markers.push({ t, type: "peak" });
      } else if (i === breathIdx) {
        drums.push({ t, v: clamp01(randRange(0.1, 0.28)) });
        harmony.push({ t, v: clamp01(randRange(0.35, 0.58)) });
        melody.push({ t, v: clamp01(randRange(0.1, 0.3)) });
        depth.push({ t, v: clamp01(randRange(0.18, 0.38)) });
        markers.push({ t, type: "breath" });
      } else {
        const energy = randRange(0.42, 0.72);
        drums.push({ t, v: clamp01(energy + randRange(-0.1, 0.1)) });
        harmony.push({ t, v: clamp01(energy + randRange(-0.08, 0.15)) });
        melody.push({ t, v: clamp01(energy * 0.75 + randRange(-0.15, 0.15)) });
        depth.push({ t, v: clamp01(energy + randRange(-0.12, 0.12)) });
        if (Math.random() < 0.55) {
          markers.push({ t, type: "shift" });
        }
      }
    });

    studioState.curves = { drums, harmony, melody, depth };
    studioState.markers = markers;
    this.draw();
  }

  _bindPointerEvents() {
    if (!this.canvas) return;

    this.canvas.addEventListener("mousedown", (e) => {
      if (e.button !== 0) return;
      const rect = this.canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;

      if (my < PAD.top) {
        const dur = this.mixer.getDuration();
        if (dur > 0) {
          const { t } = this._fromCanvas(mx, my);
          this.mixer.seek(t * dur);
          this.draw();
          return;
        }
      }

      const { t, v } = this._fromCanvas(mx, my);

      for (let i = 0; i < studioState.markers.length; i++) {
        const mxPos = this._toCanvas(studioState.markers[i].t, 1).x;
        if (Math.abs(mx - mxPos) < 22 && my >= PAD.top && my <= PAD.top + 28) {
          studioState.dragging = { kind: "marker", idx: i };
          return;
        }
      }

      if (studioState.tool === "curve") {
        const pts = studioState.curves[studioState.activeLayer];
        for (let i = 0; i < pts.length; i++) {
          const p = this._toCanvas(pts[i].t, pts[i].v);
          if (Math.hypot(mx - p.x, my - p.y) < 12) {
            studioState.dragging = { kind: "point", idx: i };
            return;
          }
        }
        const newPt = {
          t: Number(Math.max(0.02, Math.min(0.98, t)).toFixed(3)),
          v: Number(v.toFixed(3)),
        };
        pts.push(newPt);
        pts.sort((a, b) => a.t - b.t);
        studioState.dragging = { kind: "point", idx: pts.indexOf(newPt) };
        this.draw();
      } else {
        const { maxCount } = getMarkerLimits();
        if (studioState.markers.length >= maxCount) {
          this.showNotice(`Максимум ${maxCount} флажков для этой длины (ПКМ — удалить лишний)`);
          return;
        }
        const safeT = clampMarkerT(t);
        if (safeT === null) {
          this.showNotice("Слишком близко к соседнему флажку (минимум 16с между событиями)");
          return;
        }
        studioState.markers.push({ t: safeT, type: studioState.tool });
        studioState.markers.sort((a, b) => a.t - b.t);
        const idx = studioState.markers.findIndex((m) => m.t === safeT && m.type === studioState.tool);
        studioState.dragging = { kind: "marker", idx };
        this.draw();
      }
    });

    this.canvas.addEventListener("contextmenu", (e) => {
      e.preventDefault();
      const rect = this.canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;

      for (let i = 0; i < studioState.markers.length; i++) {
        const mxPos = this._toCanvas(studioState.markers[i].t, 1).x;
        if (Math.abs(mx - mxPos) < 22 && my >= PAD.top && my <= PAD.top + 32) {
          studioState.markers.splice(i, 1);
          this.draw();
          return;
        }
      }

      const pts = studioState.curves[studioState.activeLayer];
      for (let i = 1; i < pts.length - 1; i++) {
        const p = this._toCanvas(pts[i].t, pts[i].v);
        if (Math.hypot(mx - p.x, my - p.y) < 14) {
          pts.splice(i, 1);
          this.draw();
          return;
        }
      }
    });

    window.addEventListener("mousemove", (e) => {
      if (!studioState.dragging || !this.canvas) return;
      const rect = this.canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const { t, v } = this._fromCanvas(mx, my);

      if (studioState.dragging.kind === "point") {
        const pts = studioState.curves[studioState.activeLayer];
        const idx = studioState.dragging.idx;
        if (!pts[idx]) return;
        pts[idx].v = Number(v.toFixed(3));
        if (idx > 0 && idx < pts.length - 1) {
          const minT = pts[idx - 1].t + 0.02;
          const maxT = pts[idx + 1].t - 0.02;
          pts[idx].t = Number(Math.max(minT, Math.min(maxT, t)).toFixed(3));
        }
      } else if (studioState.dragging.kind === "marker") {
        const safeT = clampMarkerT(t, studioState.dragging.idx);
        if (safeT !== null && studioState.markers[studioState.dragging.idx]) {
          studioState.markers[studioState.dragging.idx].t = safeT;
        }
      }
      this.draw();
    });

    window.addEventListener("mouseup", () => {
      studioState.dragging = null;
    });
  }
}
