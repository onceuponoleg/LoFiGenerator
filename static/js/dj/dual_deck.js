/**
 * Двухдековый Web Audio кроссфейдер DJ с анализатором спектра и встроенной стойкой Live FX.
 */

import { LoFiFXRack } from "../fx/fx_rack.js";

export class DualDeckPlayer {
  constructor() {
    this.ctx = null;
    this.masterGain = null;
    this.analyser = null;
    this.decks = [this._createDeck(), this._createDeck()];
    this.activeIdx = 0;
    this.isPlaying = false;
    this.crossfading = false;
    this.volume = 0.9;
    this.muted = false;
    this.fxRack = new LoFiFXRack({ scope: "dj", autoDJ: true });
  }

  _createDeck() {
    const audio = new Audio();
    audio.crossOrigin = "anonymous";
    audio.preload = "auto";
    return { audio, source: null, gain: null, trackId: null };
  }

  _ensureContext() {
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AudioCtx();

      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = this.muted ? 0 : this.volume;

      this.analyser = this.ctx.createAnalyser();
      this.analyser.fftSize = 128;
      this.analyser.smoothingTimeConstant = 0.84;

      this.masterGain.connect(this.analyser);
      this.analyser.connect(this.ctx.destination);

      const { input, output } = this.fxRack.attachAudio(this.ctx);
      output.connect(this.masterGain);

      for (const d of this.decks) {
        d.source = this.ctx.createMediaElementSource(d.audio);
        d.gain = this.ctx.createGain();
        d.gain.gain.value = 0.0;
        d.source.connect(d.gain);
        d.gain.connect(input);
      }
    }
    if (this.ctx.state === "suspended") {
      this.ctx.resume();
    }
  }

  _applyMasterGain() {
    if (this.masterGain && this.ctx) {
      const target = this.muted ? 0.0 : this.volume;
      this.masterGain.gain.setTargetAtTime(target, this.ctx.currentTime, 0.025);
    }
  }

  setVolume(v) {
    this.volume = Math.max(0, Math.min(1, v));
    if (this.volume > 0 && this.muted) this.muted = false;
    this._applyMasterGain();
  }

  toggleMute() {
    this.muted = !this.muted;
    this._applyMasterGain();
    return this.muted;
  }

  get activeDeck() {
    return this.decks[this.activeIdx];
  }

  seek(sec) {
    const a = this.activeDeck.audio;
    if (!a.duration || isNaN(a.duration)) return;
    a.currentTime = Math.max(0, Math.min(a.duration - 0.5, sec));
  }

  async playTrack(url, trackId, crossfadeSec = 0) {
    this._ensureContext();
    const now = this.ctx.currentTime;

    if (!this.isPlaying || crossfadeSec <= 0.2 || !this.activeDeck.trackId) {
      const d = this.activeDeck;
      d.audio.pause();
      d.audio.src = url;
      d.audio.currentTime = 0;
      d.trackId = trackId;

      d.gain.gain.cancelScheduledValues(now);
      d.gain.gain.setValueAtTime(0.001, now);
      d.gain.gain.linearRampToValueAtTime(1.0, now + 0.55);

      await d.audio.play();
      this.isPlaying = true;
      return;
    }

    this.crossfading = true;
    const oldIdx = this.activeIdx;
    const newIdx = 1 - oldIdx;
    const oldDeck = this.decks[oldIdx];
    const newDeck = this.decks[newIdx];

    newDeck.audio.pause();
    newDeck.audio.src = url;
    newDeck.audio.currentTime = 0;
    newDeck.trackId = trackId;

    const steps = 64;
    const fadeOutCurve = new Float32Array(steps);
    const fadeInCurve = new Float32Array(steps);
    for (let i = 0; i < steps; i++) {
      const x = i / (steps - 1);
      fadeOutCurve[i] = Math.cos(x * Math.PI * 0.5);
      fadeInCurve[i] = Math.sin(x * Math.PI * 0.5);
    }

    const t0 = this.ctx.currentTime + 0.05;
    newDeck.gain.gain.cancelScheduledValues(t0);
    newDeck.gain.gain.setValueAtTime(0.0, t0);
    newDeck.gain.gain.setValueCurveAtTime(fadeInCurve, t0, crossfadeSec);

    oldDeck.gain.gain.cancelScheduledValues(t0);
    oldDeck.gain.gain.setValueAtTime(oldDeck.gain.gain.value || 1.0, t0);
    oldDeck.gain.gain.setValueCurveAtTime(fadeOutCurve, t0, crossfadeSec);

    await newDeck.audio.play();
    this.activeIdx = newIdx;
    this.isPlaying = true;

    setTimeout(() => {
      oldDeck.audio.pause();
      oldDeck.audio.currentTime = 0;
      oldDeck.trackId = null;
      this.crossfading = false;
    }, (crossfadeSec + 0.35) * 1000);
  }

  pause() {
    this.decks.forEach((d) => d.audio.pause());
    this.isPlaying = false;
  }

  async resume() {
    this._ensureContext();
    if (this.activeDeck.audio.src) {
      await this.activeDeck.audio.play();
      this.isPlaying = true;
    }
  }
}
