const STEM_NAMES = ["drums", "bass", "harmony", "lead", "ambience", "texture", "vox"];
const DEFAULT_MIX = {
  drums: 0.85,
  bass: 1.05,
  harmony: 1.0,
  lead: 0.90,
  ambience: 0.65,
  texture: 0.55,
  vox: 0.70,
};
const MIX_INPUTS = {
  drums: ["mixDrums", "valMixDrums"],
  bass: ["mixBass", "valMixBass"],
  harmony: ["mixHarmony", "valMixHarmony"],
  lead: ["mixLead", "valMixLead"],
  ambience: ["mixAmbience", "valMixAmbience"],
  texture: ["mixTexture", "valMixTexture"],
  vox: ["mixVox", "valMixVox"],
};

const PAD = { top: 32, right: 20, bottom: 22, left: 44 };

const PRESETS = {
  arc: {
    voiceover: false,
    curves: {
      drums:   [{ t: 0, v: 0.08 }, { t: 0.14, v: 0.58 }, { t: 0.48, v: 0.80 }, { t: 0.62, v: 0.22 }, { t: 0.78, v: 0.76 }, { t: 1, v: 0.08 }],
      harmony: [{ t: 0, v: 0.42 }, { t: 0.20, v: 0.76 }, { t: 0.55, v: 0.82 }, { t: 0.82, v: 0.74 }, { t: 1, v: 0.34 }],
      melody:  [{ t: 0, v: 0.08 }, { t: 0.26, v: 0.52 }, { t: 0.52, v: 0.72 }, { t: 0.65, v: 0.18 }, { t: 0.84, v: 0.60 }, { t: 1, v: 0.08 }],
      depth:   [{ t: 0, v: 0.28 }, { t: 0.22, v: 0.60 }, { t: 0.52, v: 0.78 }, { t: 0.64, v: 0.32 }, { t: 0.80, v: 0.68 }, { t: 1, v: 0.24 }],
    },
    markers: [
      { t: 0.48, type: "peak" },
      { t: 0.62, type: "breath" },
      { t: 0.76, type: "shift" },
    ],
  },
  wave: {
    voiceover: false,
    curves: {
      drums:   [{ t: 0, v: 0.12 }, { t: 0.25, v: 0.66 }, { t: 0.50, v: 0.30 }, { t: 0.75, v: 0.72 }, { t: 1, v: 0.10 }],
      harmony: [{ t: 0, v: 0.50 }, { t: 0.30, v: 0.74 }, { t: 0.60, v: 0.68 }, { t: 0.85, v: 0.76 }, { t: 1, v: 0.40 }],
      melody:  [{ t: 0, v: 0.10 }, { t: 0.28, v: 0.55 }, { t: 0.52, v: 0.22 }, { t: 0.78, v: 0.62 }, { t: 1, v: 0.10 }],
      depth:   [{ t: 0, v: 0.34 }, { t: 0.30, v: 0.64 }, { t: 0.52, v: 0.36 }, { t: 0.78, v: 0.66 }, { t: 1, v: 0.30 }],
    },
    markers: [
      { t: 0.50, type: "breath" },
      { t: 0.74, type: "shift" },
    ],
  },
  voice: {
    voiceover: true,
    curves: {
      drums:   [{ t: 0, v: 0.10 }, { t: 0.15, v: 0.46 }, { t: 0.55, v: 0.52 }, { t: 0.85, v: 0.44 }, { t: 1, v: 0.08 }],
      harmony: [{ t: 0, v: 0.44 }, { t: 0.20, v: 0.62 }, { t: 0.80, v: 0.60 }, { t: 1, v: 0.36 }],
      melody:  [{ t: 0, v: 0.06 }, { t: 0.30, v: 0.24 }, { t: 0.70, v: 0.26 }, { t: 1, v: 0.06 }],
      depth:   [{ t: 0, v: 0.26 }, { t: 0.25, v: 0.42 }, { t: 0.75, v: 0.40 }, { t: 1, v: 0.24 }],
    },
    markers: [{ t: 0.55, type: "shift" }],
  },
  chill: {
    voiceover: false,
    curves: {
      drums:   [{ t: 0, v: 0.12 }, { t: 0.16, v: 0.54 }, { t: 0.84, v: 0.54 }, { t: 1, v: 0.10 }],
      harmony: [{ t: 0, v: 0.52 }, { t: 0.20, v: 0.72 }, { t: 0.82, v: 0.70 }, { t: 1, v: 0.42 }],
      melody:  [{ t: 0, v: 0.10 }, { t: 0.25, v: 0.46 }, { t: 0.78, v: 0.44 }, { t: 1, v: 0.10 }],
      depth:   [{ t: 0, v: 0.34 }, { t: 0.25, v: 0.54 }, { t: 0.78, v: 0.52 }, { t: 1, v: 0.30 }],
    },
    markers: [],
  },
};

const state = {
  activeLayer: "drums",
  tool: "curve",
  curves: {
    drums: [],
    harmony: [],
    melody: [],
    depth: [],
  },
  markers: [],
  dragging: null,
  trackId: null,
  waveform: [],
  renderedDuration: 0,
  seeking: false,
  mix: { ...DEFAULT_MIX },
  muted: {
    drums: false,
    bass: false,
    harmony: false,
    lead: false,
    ambience: false,
    texture: false,
    vox: false,
  },
};

const canvas = document.getElementById("mapCanvas");
const ctx = canvas ? canvas.getContext("2d") : null;

// ==================== БАЗОВЫЕ УТИЛИТЫ ====================

function fmtTime(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${String(r).padStart(2, "0")}`;
}

function getDuration() {
  const raw = Number(document.getElementById("duration")?.value);
  return Number.isFinite(raw) && raw >= 60 ? raw : 180;
}

function evalCosine(points, t) {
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

function collectMix() {
  const out = {};
  for (const name of STEM_NAMES) {
    out[name] = state.muted[name] ? 0.0 : state.mix[name];
  }
  return out;
}

function syncMixUI() {
  for (const name of STEM_NAMES) {
    const [inpId, valId] = MIX_INPUTS[name];
    const inp = document.getElementById(inpId);
    const valEl = document.getElementById(valId);
    const ch = document.querySelector(`.mix-ch[data-stem="${name}"]`);
    const mBtn = document.querySelector(`.mute-btn[data-mute="${name}"]`);

    if (inp) inp.value = String(state.mix[name]);
    if (valEl) valEl.textContent = `${Math.round(state.mix[name] * 100)}%`;
    if (ch) ch.classList.toggle("muted", Boolean(state.muted[name]));
    if (mBtn) mBtn.classList.toggle("active", Boolean(state.muted[name]));
  }
}

function updateDownloadLinks() {
  if (!state.trackId) return;
  const m = collectMix();
  const baseParams = {
    drums: m.drums.toFixed(2),
    bass: m.bass.toFixed(2),
    harmony: m.harmony.toFixed(2),
    lead: m.lead.toFixed(2),
    ambience: m.ambience.toFixed(2),
    texture: m.texture.toFixed(2),
    vox: m.vox.toFixed(2),
  };
  const qWav = new URLSearchParams({ fmt: "wav", ...baseParams });
  const qMp3 = new URLSearchParams({ fmt: "mp3", ...baseParams });

  const dlWav = document.getElementById("dlWav");
  const dlMp3 = document.getElementById("dlMp3");
  if (dlWav) dlWav.href = `/api/download/${encodeURIComponent(state.trackId)}?${qWav}`;
  if (dlMp3) dlMp3.href = `/api/download/${encodeURIComponent(state.trackId)}?${qMp3}`;
}

function collectBlueprint() {
  const rawDur = Number(document.getElementById("duration")?.value);
  const rawBpm = Number(document.getElementById("bpm")?.value);
  const rawSeed = Number(document.getElementById("seed")?.value);
  

  const duration_sec = Number.isFinite(rawDur) && rawDur >= 60 ? Math.min(600, Math.round(rawDur)) : 180;
  const bpm = Number.isFinite(rawBpm) && rawBpm >= 60 ? Math.min(92, Math.round(rawBpm)) : 74;
  const seed = Number.isFinite(rawSeed) && rawSeed >= 0 ? Math.floor(rawSeed) : 42;

  return {
    duration_sec,
    bpm,
    seed,
    mood: document.getElementById("mood")?.value || "rainy",
    harmony_instrument: document.getElementById("harmonyInstrument")?.value || "auto",
    ambience: document.getElementById("ambience")?.value || "auto",
    ambience_level: Number(document.getElementById("ambienceLevel")?.value ?? 1.0),
    tape_age: Number(document.getElementById("tapeAge")?.value ?? 0.40),
    swing: Number(document.getElementById("swing")?.value ?? 0.55),
    voiceover_mode: Boolean(document.getElementById("voiceoverMode")?.checked),
    vox_mode: document.getElementById("voxMode")?.value || "auto",
    mix: collectMix(),
    curves: state.curves,
    markers: state.markers,
    sound_pack: document.getElementById("soundPack")?.value || "organic",
  };
}

// ==================== ОГРАНИЧЕНИЯ МАРКЕРОВ ====================

let mapNoticeTimer = null;
function showMapNotice(text) {
  const bar = document.getElementById("sectionsBar");
  if (!bar) return;
  let el = bar.querySelector(".map-notice");
  if (!el) {
    el = document.createElement("span");
    el.className = "map-notice";
    bar.appendChild(el);
  }
  el.textContent = text;
  clearTimeout(mapNoticeTimer);
  mapNoticeTimer = setTimeout(() => {
    if (el) el.remove();
  }, 3200);
}

function getMarkerLimits() {
  const dur = state.renderedDuration || getDuration();
  const maxCount = Math.max(4, Math.min(8, Math.round(dur / 30)));
  const minGapT = Math.max(0.06, 16 / Math.max(60, dur));
  return { maxCount, minGapT, dur };
}

function clampMarkerT(t, ignoreIdx = -1) {
  const { minGapT } = getMarkerLimits();
  const clamped = Math.max(0.08, Math.min(0.92, t));
  for (let i = 0; i < state.markers.length; i++) {
    if (i === ignoreIdx) continue;
    if (Math.abs(clamped - state.markers[i].t) < minGapT) {
      return null;
    }
  }
  return Number(clamped.toFixed(3));
}

// ==================== МНОГОДОРОЖЕЧНЫЙ ПЛЕЕР (WEB AUDIO + BLOB) ====================
const studioFxRack = window.LoFiFXRack ? new window.LoFiFXRack({ scope: "studio" }) : null;
window.studioFxRack = studioFxRack;
if (studioFxRack) {
  studioFxRack.mountUI(document.getElementById("studioFxRack"));
}

const mixerEngine = {
  ctx: null,
  masterGain: null,
  masterVolume: 0.9,
  masterMuted: false,
  els: {},
  gains: {},
  blobUrls: {},
  playing: false,
  lastSyncMs: 0,

  init() {
    if (this.ctx) return;
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    this.ctx = new AudioCtx();

    const comp = this.ctx.createDynamicsCompressor();
    comp.threshold.value = -3;
    comp.knee.value = 6;
    comp.ratio.value = 12;
    comp.attack.value = 0.004;
    comp.release.value = 0.15;

    this.masterGain = this.ctx.createGain();
    this.masterGain.gain.value = this.masterMuted ? 0 : this.masterVolume;
    if (studioFxRack) {
      const { input, output } = studioFxRack.attachAudio(this.ctx);
      comp.connect(input);
      output.connect(this.masterGain);
    } else {
      comp.connect(this.masterGain);
    }
    this.masterGain.connect(this.ctx.destination);

    for (const name of STEM_NAMES) {
      const el = new Audio();
      el.preload = "auto";
      const src = this.ctx.createMediaElementSource(el);
      const gain = this.ctx.createGain();
      src.connect(gain);
      gain.connect(comp);
      this.els[name] = el;
      this.gains[name] = gain;
    }

    this.els.harmony.addEventListener("ended", () => {
      this.pause();
      this.seek(0);
    });
    this.applyAllGains();
  },

  setMasterVolume(v) {
    this.masterVolume = Math.max(0, Math.min(1, v));
    if (this.masterVolume > 0 && this.masterMuted) this.masterMuted = false;
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(this.masterMuted ? 0 : this.masterVolume, this.ctx.currentTime, 0.02);
    }
  },

  toggleMasterMute() {
    this.masterMuted = !this.masterMuted;
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(this.masterMuted ? 0 : this.masterVolume, this.ctx.currentTime, 0.02);
    }
    return this.masterMuted;
  },

  releaseConnections() {
    this.pause();
    for (const name of STEM_NAMES) {
      const el = this.els[name];
      if (el) {
        el.removeAttribute("src");
        el.load();
      }
      if (this.blobUrls[name]) {
        URL.revokeObjectURL(this.blobUrls[name]);
        delete this.blobUrls[name];
      }
    }
  },

  getMasterEl() {
    return this.els.harmony || null;
  },

  async loadStems(stemUrls) {
    this.init();
    this.releaseConnections();

    for (let i = 0; i < STEM_NAMES.length; i += 3) {
      const batch = STEM_NAMES.slice(i, i + 3);
      await Promise.all(
        batch.map(async (name) => {
          const resp = await fetch(stemUrls[name]);
          if (!resp.ok) throw new Error(`Не удалось загрузить дорожку ${name}`);
          const blob = await resp.blob();
          const url = URL.createObjectURL(blob);
          this.blobUrls[name] = url;

          const el = this.els[name];
          await new Promise((resolve) => {
            const timer = setTimeout(resolve, 3000);
            const done = () => {
              clearTimeout(timer);
              el.removeEventListener("canplay", done);
              el.removeEventListener("error", done);
              resolve();
            };
            el.addEventListener("canplay", done);
            el.addEventListener("error", done);
            el.src = url;
            el.load();
          });
        })
      );
    }

    this.applyAllGains();
    this.seek(0);
  },

  applyAllGains() {
    if (!this.ctx) return;
    const mix = collectMix();
    const now = this.ctx.currentTime;
    for (const name of STEM_NAMES) {
      if (this.gains[name]) {
        this.gains[name].gain.setTargetAtTime(mix[name], now, 0.015);
      }
    }
  },

  async play() {
    this.init();
    if (this.ctx.state === "suspended") {
      await this.ctx.resume();
    }
    const t = this.els.harmony.currentTime || 0;
    for (const name of STEM_NAMES) {
      this.els[name].currentTime = t;
    }
    await Promise.all(STEM_NAMES.map((name) => this.els[name].play().catch(() => {})));
    this.playing = true;
    const btn = document.getElementById("btnPlayPause");
    if (btn) btn.textContent = "⏸";
  },

  pause() {
    if (!this.ctx) return;
    for (const name of STEM_NAMES) {
      this.els[name].pause();
    }
    this.playing = false;
    const btn = document.getElementById("btnPlayPause");
    if (btn) btn.textContent = "▶";
  },

  seek(sec) {
    if (!this.ctx) return;
    const dur = this.getDuration();
    const clamped = Math.max(0, Math.min(dur || 0, sec));
    for (const name of STEM_NAMES) {
      try {
        this.els[name].currentTime = clamped;
      } catch (_) {}
    }
    updateTransportUI();
    draw();
  },

  getCurrentTime() {
    const m = this.getMasterEl();
    return m && !isNaN(m.currentTime) ? m.currentTime : 0;
  },

  getDuration() {
    const m = this.getMasterEl();
    if (m && m.duration && !isNaN(m.duration)) return m.duration;
    return state.renderedDuration || 0;
  },

  syncCheck() {
    if (!this.playing || !this.ctx) return;
    const now = performance.now();
    if (now - this.lastSyncMs < 400) return;
    this.lastSyncMs = now;
    const refT = this.els.harmony.currentTime;
    for (const name of STEM_NAMES) {
      if (name === "harmony") continue;
      if (Math.abs(this.els[name].currentTime - refT) > 0.05) {
        this.els[name].currentTime = refT;
      }
    }
  },
};

// ==================== ХОЛСТ РЕЖИССЁРСКОЙ КАРТЫ ====================

function resizeCanvas() {
  if (!canvas || !ctx) return;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (w < 20 || h < 20) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.floor(w * dpr);
  canvas.height = Math.floor(h * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}

function toCanvas(t, v) {
  const plotW = canvas.clientWidth - PAD.left - PAD.right;
  const plotH = canvas.clientHeight - PAD.top - PAD.bottom;
  return {
    x: PAD.left + t * plotW,
    y: PAD.top + (1 - v) * plotH,
  };
}

function fromCanvas(mx, my) {
  const plotW = canvas.clientWidth - PAD.left - PAD.right;
  const plotH = canvas.clientHeight - PAD.top - PAD.bottom;
  return {
    t: Math.max(0, Math.min(1, (mx - PAD.left) / plotW)),
    v: Math.max(0, Math.min(1, 1 - (my - PAD.top) / plotH)),
  };
}

function draw() {
  if (!canvas || !ctx) return;
  const cw = canvas.clientWidth;
  const ch = canvas.clientHeight;
  if (cw < 20 || ch < 20) return;

  const plotW = cw - PAD.left - PAD.right;
  const plotH = ch - PAD.top - PAD.bottom;
  const dur = state.renderedDuration || getDuration();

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
    peak:   { color: cs.getPropertyValue("--peak").trim()   || "#fb7185", label: "ПИК" },
    breath: { color: cs.getPropertyValue("--breath").trim() || "#60a5fa", label: "ВЫДОХ" },
    shift:  { color: cs.getPropertyValue("--shift").trim()  || "#34d399", label: "СМЕНА" },
  };

  ctx.save();
  ctx.setLineDash([]);
  ctx.globalAlpha = 1.0;
  ctx.clearRect(0, 0, cw, ch);

  // 1. Фон графика
  ctx.fillStyle = cBg;
  ctx.fillRect(PAD.left, PAD.top, plotW, plotH);

  // 2. Ровная сетка и подписи (проценты слева, время сверху)
  ctx.strokeStyle = cGrid;
  ctx.lineWidth = 1;
  ctx.font = "11px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillStyle = cText;
  ctx.textBaseline = "middle";

  ctx.textAlign = "right";
  for (let i = 0; i <= 4; i++) {
    const v = i / 4;
    const y = Math.round(toCanvas(0, v).y) + 0.5;
    ctx.beginPath();
    ctx.moveTo(PAD.left, y);
    ctx.lineTo(PAD.left + plotW, y);
    ctx.stroke();
    ctx.fillText(`${Math.round(v * 100)}%`, PAD.left - 8, y);
  }

  const timeTicks = 6;
  for (let i = 0; i <= timeTicks; i++) {
    const t = i / timeTicks;
    const x = Math.round(toCanvas(t, 0).x) + 0.5;
    ctx.beginPath();
    ctx.moveTo(x, PAD.top);
    ctx.lineTo(x, PAD.top + plotH);
    ctx.stroke();

    if (i === 0) ctx.textAlign = "left";
    else if (i === timeTicks) ctx.textAlign = "right";
    else ctx.textAlign = "center";
    ctx.fillText(fmtTime(t * dur), x, PAD.top * 0.5);
  }

  // 3. Огибающая волны сгенерированного трека
  if (state.waveform.length > 0) {
    ctx.fillStyle = cWave;
    const midY = PAD.top + plotH * 0.5;
    const barW = plotW / state.waveform.length;
    for (let idx = 0; idx < state.waveform.length; idx++) {
      const bh = state.waveform[idx] * plotH * 0.78;
      ctx.fillRect(PAD.left + idx * barW, midY - bh * 0.5, Math.max(1, barW - 0.6), bh);
    }
  }

  // 4. Кривые слоёв
  const order = Object.keys(layerColors).filter((k) => k !== state.activeLayer);
  order.push(state.activeLayer);

  for (const layer of order) {
    const isAct = layer === state.activeLayer;
    const color = layerColors[layer];
    const pts = state.curves[layer] || [];
    if (pts.length === 0) continue;

    ctx.save();
    ctx.setLineDash([]);
    ctx.beginPath();
    const samples = 180;
    for (let i = 0; i <= samples; i++) {
      const t = i / samples;
      const p = toCanvas(t, evalCosine(pts, t));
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
        const p = toCanvas(pt.t, pt.v);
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

  // 5. Флажки маркеров
  for (const m of state.markers) {
    const meta = markerMeta[m.type];
    if (!meta) continue;
    const x = Math.round(toCanvas(m.t, 1).x) + 0.5;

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

  // 6. Живой курсор воспроизведения (Playhead)
  const playDur = mixerEngine.getDuration();
  const playCur = mixerEngine.getCurrentTime();
  const hasTrack = playDur > 0 && (mixerEngine.playing || playCur > 0 || state.waveform.length > 0);
  if (hasTrack) {
    const playProg = Math.max(0, Math.min(1, playCur / playDur));
    const cx = Math.round(toCanvas(playProg, 0).x) + 0.5;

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

function renderSections(sections, totalDur) {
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

function updateTransportUI() {
  const cur = mixerEngine.getCurrentTime();
  const dur = mixerEngine.getDuration();
  const elCur = document.getElementById("timeCurrent");
  const elTot = document.getElementById("timeTotal");
  const elSeek = document.getElementById("seekBar");

  if (elTot) elTot.textContent = fmtTime(dur);
  if (!state.seeking) {
    if (elCur) elCur.textContent = fmtTime(cur);
    if (elSeek && dur > 0) {
      elSeek.value = String(Math.min(1000, Math.round((cur / dur) * 1000)));
    }
  }
}

// ==================== ПРЕСЕТЫ И СЛУЧАЙНАЯ КАРТА ====================

function applyPreset(name) {
  const p = PRESETS[name] || PRESETS.arc;
  state.curves = {
    drums: p.curves.drums.map((pt) => ({ ...pt })),
    harmony: p.curves.harmony.map((pt) => ({ ...pt })),
    melody: p.curves.melody.map((pt) => ({ ...pt })),
    depth: p.curves.depth.map((pt) => ({ ...pt })),
  };
  state.markers = p.markers.map((m) => ({ ...m }));
  const vo = document.getElementById("voiceoverMode");
  if (vo) vo.checked = Boolean(p.voiceover);
  draw();
}

function randRange(min, max) {
  return min + Math.random() * (max - min);
}
function clamp01(v) {
  return Number(Math.max(0.03, Math.min(0.95, v)).toFixed(3));
}

function generateRandomMap() {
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
      drums.push({ t, v: clamp01(randRange(0.04, 0.10)) });
      harmony.push({ t, v: clamp01(randRange(0.20, 0.35)) });
      melody.push({ t, v: clamp01(randRange(0.04, 0.12)) });
      depth.push({ t, v: clamp01(randRange(0.15, 0.30)) });
      return;
    }

    if (i === peakIdx) {
      drums.push({ t, v: clamp01(randRange(0.74, 0.92)) });
      harmony.push({ t, v: clamp01(randRange(0.72, 0.90)) });
      melody.push({ t, v: clamp01(randRange(0.55, 0.85)) });
      depth.push({ t, v: clamp01(randRange(0.70, 0.90)) });
      markers.push({ t, type: "peak" });
    } else if (i === breathIdx) {
      drums.push({ t, v: clamp01(randRange(0.10, 0.28)) });
      harmony.push({ t, v: clamp01(randRange(0.35, 0.58)) });
      melody.push({ t, v: clamp01(randRange(0.10, 0.30)) });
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

  state.curves = { drums, harmony, melody, depth };
  state.markers = markers;
  draw();
}

// ==================== ГЕНЕРАЦИЯ ТРЕКА ====================

async function generate(reroll = false) {
  if (reroll) {
    const seedEl = document.getElementById("seed");
    if (seedEl) seedEl.value = String(Math.floor(Math.random() * 999999));
  }
  const btn = document.getElementById("btnGenerate");
  const btn2 = document.getElementById("btnRerollGen");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Рендер трека...";
  }
  if (btn2) btn2.disabled = true;

  mixerEngine.releaseConnections();

  try {
    const res = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(collectBlueprint()),
    });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();

    state.trackId = data.track_id;
    state.waveform = data.waveform || [];
    state.renderedDuration = data.duration_sec || getDuration();
    renderSections(data.sections, data.duration_sec);

    const playerBar = document.getElementById("playerBar");
    if (playerBar) playerBar.hidden = false;

    if (btn) btn.textContent = "Загрузка дорожек...";
    await mixerEngine.loadStems(data.stem_urls);
    updateDownloadLinks();
    updateTransportUI();

    const keyInfo = data.meta?.key ? ` • ${data.meta.key}` : "";
    const infoEl = document.getElementById("renderInfo");
    if (infoEl) {
      infoEl.textContent = `Готово за ${data.render_time_sec}с • ${fmtTime(data.duration_sec)} • Seed ${data.seed}${keyInfo}`;
    }

    const logBody = document.getElementById("studioLogBody");
    if (logBody) {
      const logItems = [
        [
          "Гармония и грув",
          data.meta
            ? `${data.meta.key || "—"} • ${data.meta.drum_style} / ${data.meta.comping_style} (${data.meta.prog_a || "—"})`
            : "—",
        ],
        ["Инструменты", (data.instruments_used || []).join(", ") || "synth"],
        ["Ударные", (data.custom_drums_used || []).join(", ") || "synth"],
        ["Атмосфера / Фоли / Vox", data.ambience_used || "none"],
      ];
      logBody.innerHTML = logItems
        .map(
          ([label, val]) =>
            `<div class="log-item"><span class="log-label">${label}</span><span class="log-val">${val}</span></div>`
        )
        .join("");
    }

    draw();
    await mixerEngine.play();
  } catch (err) {
    alert("Ошибка генерации: " + err.message);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "▶ Сгенерировать трек";
    }
    if (btn2) btn2.disabled = false;
  }
}

// ==================== ВЗАИМОДЕЙСТВИЕ С ХОЛСТОМ ====================

if (canvas) {
  canvas.addEventListener("mousedown", (e) => {
    if (e.button !== 0) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    // Клик по верхней шкале времени — перемотка плеера
    if (my < PAD.top) {
      const dur = mixerEngine.getDuration();
      if (dur > 0) {
        const { t } = fromCanvas(mx, my);
        mixerEngine.seek(t * dur);
        draw();
        return;
      }
    }

    const { t, v } = fromCanvas(mx, my);

    // Проверяем, кликнули ли по существующему флажку маркера
    for (let i = 0; i < state.markers.length; i++) {
      const mxPos = toCanvas(state.markers[i].t, 1).x;
      if (Math.abs(mx - mxPos) < 22 && my >= PAD.top && my <= PAD.top + 28) {
        state.dragging = { kind: "marker", idx: i };
        return;
      }
    }

    if (state.tool === "curve") {
      const pts = state.curves[state.activeLayer];
      for (let i = 0; i < pts.length; i++) {
        const p = toCanvas(pts[i].t, pts[i].v);
        if (Math.hypot(mx - p.x, my - p.y) < 12) {
          state.dragging = { kind: "point", idx: i };
          return;
        }
      }
      const newPt = { t: Number(Math.max(0.02, Math.min(0.98, t)).toFixed(3)), v: Number(v.toFixed(3)) };
      pts.push(newPt);
      pts.sort((a, b) => a.t - b.t);
      const idx = pts.indexOf(newPt);
      state.dragging = { kind: "point", idx };
      draw();
    } else {
      const { maxCount } = getMarkerLimits();
      if (state.markers.length >= maxCount) {
        showMapNotice(`Максимум ${maxCount} флажков для этой длины (ПКМ — удалить лишний)`);
        return;
      }
      const safeT = clampMarkerT(t);
      if (safeT === null) {
        showMapNotice("Слишком близко к соседнему флажку (минимум 16с между событиями)");
        return;
      }
      state.markers.push({ t: safeT, type: state.tool });
      state.markers.sort((a, b) => a.t - b.t);
      const idx = state.markers.findIndex((m) => m.t === safeT && m.type === state.tool);
      state.dragging = { kind: "marker", idx };
      draw();
    }
  });

  canvas.addEventListener("contextmenu", (e) => {
    e.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    // Удаление маркера ПКМ
    for (let i = 0; i < state.markers.length; i++) {
      const mxPos = toCanvas(state.markers[i].t, 1).x;
      if (Math.abs(mx - mxPos) < 22 && my >= PAD.top && my <= PAD.top + 32) {
        state.markers.splice(i, 1);
        draw();
        return;
      }
    }

    // Удаление внутренней точки кривой ПКМ
    const pts = state.curves[state.activeLayer];
    for (let i = 1; i < pts.length - 1; i++) {
      const p = toCanvas(pts[i].t, pts[i].v);
      if (Math.hypot(mx - p.x, my - p.y) < 14) {
        pts.splice(i, 1);
        draw();
        return;
      }
    }
  });
}

window.addEventListener("mousemove", (e) => {
  if (!state.dragging || !canvas) return;
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const my = e.clientY - rect.top;
  const { t, v } = fromCanvas(mx, my);

  if (state.dragging.kind === "point") {
    const pts = state.curves[state.activeLayer];
    const idx = state.dragging.idx;
    if (!pts[idx]) return;
    pts[idx].v = Number(v.toFixed(3));
    if (idx > 0 && idx < pts.length - 1) {
      const minT = pts[idx - 1].t + 0.02;
      const maxT = pts[idx + 1].t - 0.02;
      pts[idx].t = Number(Math.max(minT, Math.min(maxT, t)).toFixed(3));
    }
  } else if (state.dragging.kind === "marker") {
    const safeT = clampMarkerT(t, state.dragging.idx);
    if (safeT !== null && state.markers[state.dragging.idx]) {
      state.markers[state.dragging.idx].t = safeT;
    }
  }
  draw();
});

window.addEventListener("mouseup", () => {
  state.dragging = null;
});

// ==================== ОБРАБОТЧИКИ UI СТУДИИ ====================

document.querySelectorAll("#layerTabs .tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#layerTabs .tab").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.activeLayer = btn.dataset.layer;
    draw();
  });
});

document.querySelectorAll("#toolModes .mode").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#toolModes .mode").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.tool = btn.dataset.tool;
  });
});

document.getElementById("presetSelect")?.addEventListener("change", (e) => {
  applyPreset(e.target.value);
});

document.getElementById("btnRandomMap")?.addEventListener("click", generateRandomMap);

document.getElementById("btnReroll")?.addEventListener("click", () => {
  const seedEl = document.getElementById("seed");
  if (seedEl) seedEl.value = String(Math.floor(Math.random() * 999999));
});

document.getElementById("btnGenerate")?.addEventListener("click", () => generate(false));
document.getElementById("btnRerollGen")?.addEventListener("click", () => generate(true));

document.getElementById("duration")?.addEventListener("input", (e) => {
  const valEl = document.getElementById("valDuration");
  if (valEl) valEl.textContent = fmtTime(Number(e.target.value));
  if (!state.renderedDuration) draw();
});

document.getElementById("tapeAge")?.addEventListener("input", (e) => {
  const valEl = document.getElementById("valTape");
  if (valEl) valEl.textContent = `${Math.round(Number(e.target.value) * 100)}%`;
});

document.getElementById("swing")?.addEventListener("input", (e) => {
  const valEl = document.getElementById("valSwing");
  if (valEl) valEl.textContent = `${Math.round(Number(e.target.value) * 100)}%`;
});

// Транспорт плеера Студии
document.getElementById("btnPlayPause")?.addEventListener("click", () => {
  if (mixerEngine.playing) mixerEngine.pause();
  else mixerEngine.play();
});

const seekBarEl = document.getElementById("seekBar");
if (seekBarEl) {
  seekBarEl.addEventListener("mousedown", () => { state.seeking = true; });
  seekBarEl.addEventListener("touchstart", () => { state.seeking = true; }, { passive: true });
  seekBarEl.addEventListener("input", () => {
    const dur = mixerEngine.getDuration();
    const curEl = document.getElementById("timeCurrent");
    if (dur > 0 && curEl) {
      curEl.textContent = fmtTime((Number(seekBarEl.value) / 1000) * dur);
    }
  });
  const finishSeek = () => {
    const dur = mixerEngine.getDuration();
    if (dur > 0) mixerEngine.seek((Number(seekBarEl.value) / 1000) * dur);
    state.seeking = false;
  };
  seekBarEl.addEventListener("change", finishSeek);
  seekBarEl.addEventListener("mouseup", () => { state.seeking = false; });
}

// Микшер 7 дорожек
for (const name of STEM_NAMES) {
  const [inpId] = MIX_INPUTS[name];
  document.getElementById(inpId)?.addEventListener("input", (e) => {
    state.mix[name] = Number(e.target.value);
    syncMixUI();
    mixerEngine.applyAllGains();
    updateDownloadLinks();
  });

  document.querySelector(`.mute-btn[data-mute="${name}"]`)?.addEventListener("click", () => {
    state.muted[name] = !state.muted[name];
    syncMixUI();
    mixerEngine.applyAllGains();
    updateDownloadLinks();
  });
}

document.getElementById("btnResetMix")?.addEventListener("click", () => {
  state.mix = { ...DEFAULT_MIX };
  for (const name of STEM_NAMES) state.muted[name] = false;
  syncMixUI();
  mixerEngine.applyAllGains();
  updateDownloadLinks();
});

// Общая громкость и Mute Студии
(() => {
  const volEl = document.getElementById("studioVolume");
  const valEl = document.getElementById("valStudioVolume");
  const muteEl = document.getElementById("btnStudioMute");

  const syncStudioVolUI = () => {
    if (!valEl || !muteEl) return;
    const pct = Math.round(mixerEngine.masterVolume * 100);
    valEl.textContent = mixerEngine.masterMuted ? "0%" : `${pct}%`;
    muteEl.textContent = mixerEngine.masterMuted || pct === 0 ? "🔇" : (pct < 45 ? "🔉" : "🔊");
  };

  volEl?.addEventListener("input", (e) => {
    mixerEngine.setMasterVolume(parseFloat(e.target.value));
    syncStudioVolUI();
  });

  muteEl?.addEventListener("click", () => {
    mixerEngine.toggleMasterMute();
    syncStudioVolUI();
  });

  syncStudioVolUI();
})();

// Экспорт и Импорт JSON Blueprint
document.getElementById("btnExportJson")?.addEventListener("click", () => {
  const bp = collectBlueprint();
  const blob = new Blob([JSON.stringify(bp, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `lofi_blueprint_${bp.mood}_s${bp.seed}.json`;
  a.click();
  URL.revokeObjectURL(a.href);
});

document.getElementById("importJsonInput")?.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  try {
    const bp = JSON.parse(await file.text());
    window.applyBlueprintToStudio(bp);
  } catch (err) {
    alert("Некорректный JSON: " + err.message);
  } finally {
    e.target.value = "";
  }
});

// ==================== МОСТ ИЗ РЕЖИМА DJ В СТУДИЮ ====================

window.applyBlueprintToStudio = function (bp) {
  if (!bp) return;

  if (studioFxRack && bp.bpm) studioFxRack.setBpm(bp.bpm);

  const setControl = (id, val, suffix = "") => {
    const el = document.getElementById(id);
    if (!el || val === undefined || val === null) return;

    if (el.tagName === "SELECT") {
      const strVal = String(val);
      const exists = Array.from(el.options).some((o) => o.value === strVal);
      if (!exists) {
        const opt = document.createElement("option");
        opt.value = strVal;
        opt.textContent = suffix ? `${strVal}${suffix} (из DJ)` : `${strVal} (из DJ)`;
        el.appendChild(opt);
      }
      el.value = strVal;
    } else {
      let v = val;
      if (typeof v === "number") {
        if (el.min !== "" && v < Number(el.min)) el.min = String(v);
        if (el.max !== "" && v > Number(el.max)) el.max = String(v);
      }
      el.value = String(v);
    }

    el.dispatchEvent(new Event("input", { bubbles: true }));
    el.dispatchEvent(new Event("change", { bubbles: true }));
  };

  setControl("mood", bp.mood);
  setControl("soundPack", bp.sound_pack);
  refreshHarmonyInstrumentOptions(bp.harmony_instrument || "auto");
  setControl("harmonyInstrument", bp.harmony_instrument);
  setControl("bpm", bp.bpm, " BPM");
  setControl("seed", bp.seed);
  setControl("duration", bp.duration_sec, "с");
  setControl("ambience", bp.ambience);
  setControl("voxMode", bp.vox_mode);
  setControl("tapeAge", bp.tape_age);
  setControl("swing", bp.swing);
  setControl("harmonyInstrument", bp.harmony_instrument);

  const voEl = document.getElementById("voiceoverMode");
  if (voEl) voEl.checked = Boolean(bp.voiceover_mode);

  if (bp.mix) {
    for (const name of STEM_NAMES) {
      if (typeof bp.mix[name] === "number") {
        state.mix[name] = bp.mix[name];
        state.muted[name] = bp.mix[name] <= 0.001;
      }
    }
    syncMixUI();
  }

  if (bp.curves) {
    const srcDrums = bp.curves.drums || bp.curves.beat;
    if (Array.isArray(srcDrums) && srcDrums.length >= 2) {
      state.curves.drums = srcDrums.map((p) => ({ t: Number(p.t ?? p.x ?? 0), v: Number(p.v ?? p.y ?? 0.5) }));
    }
    for (const k of ["harmony", "melody", "depth"]) {
      if (Array.isArray(bp.curves[k]) && bp.curves[k].length >= 2) {
        state.curves[k] = bp.curves[k].map((p) => ({ t: Number(p.t ?? p.x ?? 0), v: Number(p.v ?? p.y ?? 0.5) }));
      }
    }
  }

  if (Array.isArray(bp.markers)) {
    state.markers = bp.markers.map((m) => ({ ...m }));
  }

  resizeCanvas();
};

// ==================== ПОДГРУЗКА ПАКОВ И ЦИКЛ АНИМАЦИИ ====================

let allInstrumentPacks = [];

function refreshHarmonyInstrumentOptions(preferredValue = null) {
  const sel = document.getElementById("harmonyInstrument");
  if (!sel) return;
  const packMode = document.getElementById("soundPack")?.value || "organic";
  const targetVal = preferredValue !== null ? String(preferredValue) : sel.value;

  sel.innerHTML = "";

  const autoOpt = document.createElement("option");
  autoOpt.value = "auto";
  autoOpt.textContent =
    packMode === "chiptune"
      ? "Авто (все 8-Bit паки)"
      : packMode === "auto"
      ? "Авто (все паки)"
      : "Авто (органические паки)";
  sel.appendChild(autoOpt);

  if (packMode !== "chiptune") {
    const synthOpt = document.createElement("option");
    synthOpt.value = "synth";
    synthOpt.textContent = "Встроенный тёплый синт";
    sel.appendChild(synthOpt);
  }

  const filtered = allInstrumentPacks.filter((p) => {
    const isChip = p.id.split("/").pop().startsWith("chip_");
    if (packMode === "chiptune") return isChip;
    if (packMode === "organic") return !isChip;
    return true;
  });

  for (const p of filtered) {
    const isChip = p.id.split("/").pop().startsWith("chip_");
    const opt = document.createElement("option");
    opt.value = p.id;
    opt.textContent = `${isChip ? "[8-bit] " : ""}${p.id} (${p.notes} нот)`;
    sel.appendChild(opt);
  }

  const exists = Array.from(sel.options).some((o) => o.value === targetVal);
  sel.value = exists ? targetVal : "auto";
}

async function loadAvailableInstruments() {
  try {
    const res = await fetch("/api/assets");
    if (!res.ok) return;
    const data = await res.json();
    allInstrumentPacks = (data.assets?.instruments || []).filter((p) => p.category !== "bass");
    refreshHarmonyInstrumentOptions();
  } catch (_) {}
}

document.getElementById("soundPack")?.addEventListener("change", () => {
  refreshHarmonyInstrumentOptions();
});

function animLoop() {
  if (mixerEngine.playing) {
    mixerEngine.syncCheck();
    updateTransportUI();
    draw();
  }
  requestAnimationFrame(animLoop);
}

window.addEventListener("resize", resizeCanvas);
window.addEventListener("themechange", draw);

syncMixUI();
applyPreset("arc");
loadAvailableInstruments();
resizeCanvas();
requestAnimationFrame(animLoop);

const studioBpmEl = document.getElementById("bpm");
if (studioBpmEl && studioFxRack) {
  studioFxRack.setBpm(parseFloat(studioBpmEl.value));
  studioBpmEl.addEventListener("change", () => studioFxRack.setBpm(parseFloat(studioBpmEl.value)));
}