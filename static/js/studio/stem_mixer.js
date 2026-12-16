/**
 * 7-дорожечный Web Audio плеер Студии (загрузка через Blob + синхронизация + Live FX Rack).
 */

import { STEM_NAMES, collectMix, studioState } from "./state.js";

export class StudioStemMixer {
  constructor({ fxRack = null, onSeek = null } = {}) {
    this.fxRack = fxRack;
    this.onSeek = onSeek;
    this.ctx = null;
    this.masterGain = null;
    this.masterVolume = 0.9;
    this.masterMuted = false;
    this.els = {};
    this.gains = {};
    this.blobUrls = {};
    this.playing = false;
    this.lastSyncMs = 0;
  }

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

    if (this.fxRack) {
      const { input, output } = this.fxRack.attachAudio(this.ctx);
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
  }

  setMasterVolume(v) {
    this.masterVolume = Math.max(0, Math.min(1, v));
    if (this.masterVolume > 0 && this.masterMuted) this.masterMuted = false;
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(
        this.masterMuted ? 0 : this.masterVolume,
        this.ctx.currentTime,
        0.02
      );
    }
  }

  toggleMasterMute() {
    this.masterMuted = !this.masterMuted;
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(
        this.masterMuted ? 0 : this.masterVolume,
        this.ctx.currentTime,
        0.02
      );
    }
    return this.masterMuted;
  }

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
  }

  getMasterEl() {
    return this.els.harmony || null;
  }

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
  }

  applyAllGains() {
    if (!this.ctx) return;
    const mix = collectMix();
    const now = this.ctx.currentTime;
    for (const name of STEM_NAMES) {
      if (this.gains[name]) {
        this.gains[name].gain.setTargetAtTime(mix[name], now, 0.015);
      }
    }
  }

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
  }

  pause() {
    if (!this.ctx) return;
    for (const name of STEM_NAMES) {
      this.els[name].pause();
    }
    this.playing = false;
    const btn = document.getElementById("btnPlayPause");
    if (btn) btn.textContent = "▶";
  }

  seek(sec) {
    if (!this.ctx) return;
    const dur = this.getDuration();
    const clamped = Math.max(0, Math.min(dur || 0, sec));
    for (const name of STEM_NAMES) {
      try {
        this.els[name].currentTime = clamped;
      } catch (_) {}
    }
    if (this.onSeek) this.onSeek();
  }

  getCurrentTime() {
    const m = this.getMasterEl();
    return m && !isNaN(m.currentTime) ? m.currentTime : 0;
  }

  getDuration() {
    const m = this.getMasterEl();
    if (m && m.duration && !isNaN(m.duration)) return m.duration;
    return studioState.renderedDuration || 0;
  }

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
  }
}
