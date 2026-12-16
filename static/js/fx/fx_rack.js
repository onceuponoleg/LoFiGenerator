/**
 * LoFiFXRack — интерактивная стойка live-эффектов (SP-404 style) на Web Audio API.
 */

import { buildAutoFxPlan } from "./auto_dj.js";
import { FX_DEFS, makeTubeCurve, makeVinylCrackleBuffer, makeWarmReverbIR } from "./fx_defs.js";

export class LoFiFXRack {
  constructor(options = {}) {
    this.scope = options.scope || "default";
    this.allowAutoDJ = Boolean(options.autoDJ);
    this.storagePrefix = `lofi_fx_${this.scope}_`;

    this.enabled = this._loadBool("enabled", true);
    this.strength = this._loadFloat("strength", 0.65);
    this.triggerMode = this._loadStr("mode", "pulse");
    this.autoEnabled = this.allowAutoDJ ? this._loadBool("auto_dj", true) : false;
    this.bpm = 74;

    this.ctx = null;
    this.inputNode = null;
    this.outputNode = null;
    this.nodes = null;

    this.manualActive = new Set();
    this.pulseTimers = new Map();
    this.brakeLockUntil = 0;

    this.autoPlan = [];
    this.autoTrackId = null;
    this.autoActiveMap = new Map();
    this.autoBrakeFired = new Set();
    this.lastRenderedSig = new Map();

    this.container = null;
    this.padButtons = new Map();
  }

  _loadBool(key, def) {
    const v = localStorage.getItem(this.storagePrefix + key);
    if (v === "true") return true;
    if (v === "false") return false;
    return def;
  }

  _loadFloat(key, def) {
    const v = parseFloat(localStorage.getItem(this.storagePrefix + key));
    return Number.isFinite(v) ? Math.max(0, Math.min(1, v)) : def;
  }

  _loadStr(key, def) {
    const v = localStorage.getItem(this.storagePrefix + key);
    return v === "pulse" || v === "toggle" ? v : def;
  }

  attachAudio(ctx) {
    if (this.ctx === ctx && this.nodes) {
      return { input: this.inputNode, output: this.outputNode };
    }
    this.ctx = ctx;
    this.lastRenderedSig.clear();

    const input = ctx.createGain();
    input.gain.value = 1.0;

    // 1. UNDERWATER (Low-pass с логарифмическим свипом)
    const uwFilter = ctx.createBiquadFilter();
    uwFilter.type = "lowpass";
    uwFilter.frequency.value = 20000;
    uwFilter.Q.value = 0.707;
    input.connect(uwFilter);

    // 2. OLD RADIO (Тихий винтажный приёмник: нормализованная лампа + band-pass)
    const radioDry = ctx.createGain();
    radioDry.gain.value = 1.0;
    const radioWet = ctx.createGain();
    radioWet.gain.value = 0.0;
    const radioHP = ctx.createBiquadFilter();
    radioHP.type = "highpass";
    radioHP.frequency.value = 440;
    radioHP.Q.value = 0.82;
    const radioLP = ctx.createBiquadFilter();
    radioLP.type = "lowpass";
    radioLP.frequency.value = 2550;
    radioLP.Q.value = 0.95;
    const radioDrive = ctx.createWaveShaper();
    radioDrive.curve = makeTubeCurve(2.2, 0.1);
    radioDrive.oversample = "2x";
    const radioMakeup = ctx.createGain();
    radioMakeup.gain.value = 0.8;
    const radioSum = ctx.createGain();

    uwFilter.connect(radioDry);
    radioDry.connect(radioSum);
    uwFilter.connect(radioHP);
    radioHP.connect(radioLP);
    radioLP.connect(radioDrive);
    radioDrive.connect(radioMakeup);
    radioMakeup.connect(radioWet);
    radioWet.connect(radioSum);

    // 3. TAPE WOBBLE (Wow/Flutter кассеты)
    const wobbleDry = ctx.createGain();
    wobbleDry.gain.value = 1.0;
    const wobbleWet = ctx.createGain();
    wobbleWet.gain.value = 0.0;
    const wobbleDelay = ctx.createDelay(0.12);
    wobbleDelay.delayTime.value = 0.015;
    const wobbleLP = ctx.createBiquadFilter();
    wobbleLP.type = "lowpass";
    wobbleLP.frequency.value = 5400;
    const wobbleSum = ctx.createGain();

    const lfoWow = ctx.createOscillator();
    lfoWow.type = "sine";
    lfoWow.frequency.value = 0.54;
    const lfoWowGain = ctx.createGain();
    lfoWowGain.gain.value = 0.0;
    lfoWow.connect(lfoWowGain);
    lfoWowGain.connect(wobbleDelay.delayTime);
    lfoWow.start();

    const lfoFlut = ctx.createOscillator();
    lfoFlut.type = "sine";
    lfoFlut.frequency.value = 2.95;
    const lfoFlutGain = ctx.createGain();
    lfoFlutGain.gain.value = 0.0;
    lfoFlut.connect(lfoFlutGain);
    lfoFlutGain.connect(wobbleDelay.delayTime);
    lfoFlut.start();

    radioSum.connect(wobbleDry);
    wobbleDry.connect(wobbleSum);
    radioSum.connect(wobbleDelay);
    wobbleDelay.connect(wobbleLP);
    wobbleLP.connect(wobbleWet);
    wobbleWet.connect(wobbleSum);

    // 4. VINYL CRACKLE (Треск иглы и пылинки пластинки)
    const crackleSum = ctx.createGain();
    wobbleSum.connect(crackleSum);

    const crackleSrc = ctx.createBufferSource();
    crackleSrc.buffer = makeVinylCrackleBuffer(ctx, 12.0);
    crackleSrc.loop = true;
    const crackleHP = ctx.createBiquadFilter();
    crackleHP.type = "highpass";
    crackleHP.frequency.value = 340;
    const crackleLP = ctx.createBiquadFilter();
    crackleLP.type = "lowpass";
    crackleLP.frequency.value = 4400;
    const crackleGain = ctx.createGain();
    crackleGain.gain.value = 0.0;

    crackleSrc.connect(crackleHP);
    crackleHP.connect(crackleLP);
    crackleLP.connect(crackleGain);
    crackleGain.connect(crackleSum);
    crackleSrc.start();

    // 5. TAPE BRAKE (Плавная остановка плёнки без рассинхрона стемов)
    const brakeDry = ctx.createGain();
    brakeDry.gain.value = 1.0;
    const brakeWet = ctx.createGain();
    brakeWet.gain.value = 0.0;
    const brakeDelay = ctx.createDelay(2.0);
    brakeDelay.delayTime.value = 0.002;
    const brakeLP = ctx.createBiquadFilter();
    brakeLP.type = "lowpass";
    brakeLP.frequency.value = 16000;
    const brakeSum = ctx.createGain();

    crackleSum.connect(brakeDry);
    brakeDry.connect(brakeSum);
    crackleSum.connect(brakeDelay);
    brakeDelay.connect(brakeLP);
    brakeLP.connect(brakeWet);
    brakeWet.connect(brakeSum);

    // 6. DUB SPACE (BPM ping-pong дилэй + тёплый тёмный реверб)
    const postSum = ctx.createGain();
    brakeSum.connect(postSum);

    const dubSend = ctx.createGain();
    dubSend.gain.value = 0.0;
    const dubHP = ctx.createBiquadFilter();
    dubHP.type = "highpass";
    dubHP.frequency.value = 280;
    const dubLP = ctx.createBiquadFilter();
    dubLP.type = "lowpass";
    dubLP.frequency.value = 2650;

    const dubDelayL = ctx.createDelay(1.5);
    const dubDelayR = ctx.createDelay(1.5);
    const dt = this._calcDubDelayTime();
    dubDelayL.delayTime.value = dt;
    dubDelayR.delayTime.value = dt * 0.96;

    const dubFeedback = ctx.createGain();
    dubFeedback.gain.value = 0.44;
    const dubMerger = ctx.createChannelMerger(2);
    const dubDelayRet = ctx.createGain();
    dubDelayRet.gain.value = 0.7;

    const dubConvolver = ctx.createConvolver();
    dubConvolver.buffer = makeWarmReverbIR(ctx, 2.5);
    const dubRevRet = ctx.createGain();
    dubRevRet.gain.value = 0.56;

    brakeSum.connect(dubSend);
    dubSend.connect(dubHP);
    dubHP.connect(dubLP);

    dubLP.connect(dubDelayL);
    dubDelayL.connect(dubDelayR);
    dubDelayR.connect(dubFeedback);
    dubFeedback.connect(dubLP);
    dubDelayL.connect(dubMerger, 0, 0);
    dubDelayR.connect(dubMerger, 0, 1);
    dubMerger.connect(dubDelayRet);
    dubDelayRet.connect(postSum);

    dubLP.connect(dubConvolver);
    dubConvolver.connect(dubRevRet);
    dubRevRet.connect(postSum);

    const safetyComp = ctx.createDynamicsCompressor();
    safetyComp.threshold.value = -2.0;
    safetyComp.knee.value = 6.0;
    safetyComp.ratio.value = 4.0;
    safetyComp.attack.value = 0.005;
    safetyComp.release.value = 0.14;
    postSum.connect(safetyComp);

    this.inputNode = input;
    this.outputNode = safetyComp;
    this.nodes = {
      uwFilter,
      radioDry,
      radioWet,
      wobbleDry,
      wobbleWet,
      lfoWowGain,
      lfoFlutGain,
      crackleGain,
      brakeDry,
      brakeWet,
      brakeDelay,
      brakeLP,
      dubSend,
      dubDelayL,
      dubDelayR,
      dubFeedback,
    };

    this._applyAllParams(0.15, true);
    return { input: this.inputNode, output: this.outputNode };
  }

  _calcDubDelayTime() {
    const bpm = Math.max(55, Math.min(130, Number(this.bpm) || 74));
    return Math.max(0.24, Math.min(0.68, (60 / bpm) * 0.75));
  }

  setBpm(bpm) {
    const val = Number(bpm);
    if (!Number.isFinite(val) || val < 40 || val > 180) return;
    this.bpm = val;
    if (this.ctx && this.nodes) {
      const now = this.ctx.currentTime;
      const dt = this._calcDubDelayTime();
      this.nodes.dubDelayL.delayTime.setTargetAtTime(dt, now, 0.15);
      this.nodes.dubDelayR.delayTime.setTargetAtTime(dt * 0.96, now, 0.15);
    }
  }

  setEnabled(flag) {
    this.enabled = Boolean(flag);
    localStorage.setItem(this.storagePrefix + "enabled", String(this.enabled));
    if (!this.enabled) {
      this._clearManualTimers();
      this.manualActive.clear();
      this.autoActiveMap.clear();
    }
    this._applyAllParams(0.55, true);
    this._syncUI();
  }

  setAutoEnabled(flag) {
    if (!this.allowAutoDJ) return;
    this.autoEnabled = Boolean(flag);
    localStorage.setItem(this.storagePrefix + "auto_dj", String(this.autoEnabled));
    if (!this.autoEnabled) {
      this.autoActiveMap.clear();
      this._applyAllParams(1.2, true);
    }
    this._syncUI();
  }

  setStrength(val) {
    this.strength = Math.max(0, Math.min(1, Number(val) || 0));
    localStorage.setItem(this.storagePrefix + "strength", String(this.strength));
    this._applyAllParams(0.2, true);
    this._syncUI();
  }

  setTriggerMode(mode) {
    this.triggerMode = mode === "toggle" ? "toggle" : "pulse";
    localStorage.setItem(this.storagePrefix + "mode", this.triggerMode);
    this._syncUI();
  }

  clearAll() {
    this._clearManualTimers();
    this.manualActive.clear();
    this.autoActiveMap.clear();
    this._applyAllParams(0.65, true);
    this._syncUI();
  }

  _clearManualTimers() {
    for (const timer of this.pulseTimers.values()) {
      clearTimeout(timer);
    }
    this.pulseTimers.clear();
    this.brakeLockUntil = 0;
    if (this.ctx && this.nodes) {
      const now = this.ctx.currentTime;
      const n = this.nodes;
      n.brakeDry.gain.cancelScheduledValues(now);
      n.brakeWet.gain.cancelScheduledValues(now);
      n.brakeDelay.delayTime.cancelScheduledValues(now);
      n.brakeLP.frequency.cancelScheduledValues(now);
      n.brakeDry.gain.setTargetAtTime(1.0, now, 0.04);
      n.brakeWet.gain.setTargetAtTime(0.0, now, 0.04);
      n.brakeDelay.delayTime.setTargetAtTime(0.002, now + 0.12, 0.04);
      n.brakeLP.frequency.setTargetAtTime(16000, now + 0.12, 0.04);
    }
  }

  planAutoTrack(trackObj, opts = {}) {
    if (!this.allowAutoDJ) return;
    const trackId = trackObj?.track_id || null;
    if (!trackId || trackId === this.autoTrackId) return;

    this.autoTrackId = trackId;
    this.autoActiveMap.clear();
    this.autoBrakeFired.clear();
    this._applyAllParams(1.0, true);

    this.autoPlan = buildAutoFxPlan(trackObj, {
      crossfadeSec: opts.crossfadeSec ?? 6.5,
      fallbackBpm: this.bpm,
    });
    this._syncUI();
  }

  updateAutoPlayback(currentSec, _durationSec, isLiveAndNotCrossfading) {
    if (!this.allowAutoDJ) return;

    const canRun = this.enabled && this.autoEnabled && isLiveAndNotCrossfading && this.autoPlan.length > 0;
    const nextMap = new Map();

    if (canRun) {
      for (let i = 0; i < this.autoPlan.length; i++) {
        const ev = this.autoPlan[i];
        if (ev.id === "brake") {
          const key = `${this.autoTrackId}_${i}`;
          if (!this.autoBrakeFired.has(key) && currentSec >= ev.startSec && currentSec <= ev.startSec + 0.65) {
            this.autoBrakeFired.add(key);
            this._fireTapeBrake(ev.scale);
          }
          continue;
        }
        if (currentSec >= ev.startSec && currentSec < ev.endSec) {
          nextMap.set(ev.id, {
            scale: ev.scale,
            fadeIn: ev.fadeInSec,
            fadeOut: ev.fadeOutSec,
            label: ev.label,
          });
        }
      }
    }

    let changed = nextMap.size !== this.autoActiveMap.size;
    if (!changed) {
      for (const [id, info] of nextMap.entries()) {
        const prev = this.autoActiveMap.get(id);
        if (!prev || Math.abs(prev.scale - info.scale) > 0.02) {
          changed = true;
          break;
        }
      }
    }

    if (changed) {
      const prevMap = this.autoActiveMap;
      this.autoActiveMap = nextMap;
      this._applyAllParams(null, false, prevMap);
      this._syncUI();
    }
  }

  triggerPad(id) {
    if (!this.enabled) return;
    const def = FX_DEFS.find((d) => d.id === id);
    if (!def) return;

    if (def.oneShot) {
      this._fireTapeBrake(1.0);
      return;
    }

    if (this.autoActiveMap.has(id) && !this.manualActive.has(id)) {
      this.autoPlan = this.autoPlan.filter((ev) => ev.id !== id);
      const prevMap = new Map(this.autoActiveMap);
      this.autoActiveMap.delete(id);
      this._applyAllParams(0.65, false, prevMap);
      this._syncUI();
      return;
    }

    if (this.triggerMode === "pulse") {
      if (this.pulseTimers.has(id)) {
        clearTimeout(this.pulseTimers.get(id));
        this.pulseTimers.delete(id);
        this.manualActive.delete(id);
        this._applyAllParams(0.75, false);
        this._syncUI();
        return;
      }
      this.manualActive.add(id);
      this._applyAllParams(0.45, false);
      this._syncUI();

      const btn = this.padButtons.get(id);
      if (btn) {
        btn.style.setProperty("--fx-pulse-ms", `${def.pulseMs}ms`);
        btn.classList.remove("pulsing");
        void btn.offsetWidth;
        btn.classList.add("pulsing");
      }

      const tid = setTimeout(() => {
        this.pulseTimers.delete(id);
        this.manualActive.delete(id);
        this._applyAllParams(0.85, false);
        this._syncUI();
      }, def.pulseMs);
      this.pulseTimers.set(id, tid);
      return;
    }

    if (this.manualActive.has(id)) {
      this.manualActive.delete(id);
      this._applyAllParams(0.7, false);
    } else {
      this.manualActive.add(id);
      this._applyAllParams(0.45, false);
    }
    this._syncUI();
  }

  _fireTapeBrake(scale = 1.0) {
    const nowMs = Date.now();
    if (nowMs < this.brakeLockUntil) return;

    const s = Math.max(0.16, this.strength * scale);
    const brakeDur = 0.64 + 0.34 * s;
    const holdDur = 0.16 + 0.12 * s;
    const recoverDur = 0.42;
    const totalMs = Math.round((brakeDur + holdDur + recoverDur) * 1000);
    this.brakeLockUntil = nowMs + totalMs + 120;

    this.manualActive.add("brake");
    this._syncUI();

    const btn = this.padButtons.get("brake");
    if (btn) {
      btn.style.setProperty("--fx-pulse-ms", `${totalMs}ms`);
      btn.classList.remove("pulsing");
      void btn.offsetWidth;
      btn.classList.add("pulsing");
    }

    if (this.ctx && this.nodes) {
      const n = this.nodes;
      const t0 = this.ctx.currentTime + 0.015;
      const maxDrop = 0.38 + 0.56 * s;
      const maxDelay = 0.5 * maxDrop * brakeDur;

      const steps = 64;
      const delayCurve = new Float32Array(steps);
      for (let i = 0; i < steps; i++) {
        const u = i / (steps - 1);
        delayCurve[i] = 0.002 + maxDelay * u * u;
      }

      n.brakeDry.gain.cancelScheduledValues(t0);
      n.brakeWet.gain.cancelScheduledValues(t0);
      n.brakeDelay.delayTime.cancelScheduledValues(t0);
      n.brakeLP.frequency.cancelScheduledValues(t0);

      n.brakeDry.gain.setValueAtTime(n.brakeDry.gain.value, t0);
      n.brakeDry.gain.linearRampToValueAtTime(0.0, t0 + 0.025);

      n.brakeWet.gain.setValueAtTime(0.0, t0);
      n.brakeWet.gain.linearRampToValueAtTime(1.0, t0 + 0.025);
      n.brakeWet.gain.setValueAtTime(1.0, t0 + brakeDur * 0.58);
      n.brakeWet.gain.linearRampToValueAtTime(0.06, t0 + brakeDur);
      n.brakeWet.gain.linearRampToValueAtTime(0.0, t0 + brakeDur + holdDur * 0.7);

      n.brakeDelay.delayTime.setValueAtTime(0.002, t0);
      n.brakeDelay.delayTime.setValueCurveAtTime(delayCurve, t0 + 0.02, brakeDur);

      n.brakeLP.frequency.setValueAtTime(15000, t0);
      n.brakeLP.frequency.exponentialRampToValueAtTime(520, t0 + brakeDur);

      const tRec = t0 + brakeDur + holdDur;
      n.brakeDry.gain.setValueAtTime(0.0, tRec);
      n.brakeDry.gain.linearRampToValueAtTime(1.0, tRec + recoverDur);

      n.brakeDelay.delayTime.setValueAtTime(0.002, tRec + 0.05);
      n.brakeLP.frequency.setValueAtTime(16000, tRec + 0.05);
    }

    const prevTimer = this.pulseTimers.get("brake");
    if (prevTimer) clearTimeout(prevTimer);
    const tid = setTimeout(() => {
      this.pulseTimers.delete("brake");
      this.manualActive.delete("brake");
      this._syncUI();
    }, totalMs);
    this.pulseTimers.set("brake", tid);
  }

  _rampLin(param, target, durSec) {
    const now = this.ctx.currentTime;
    const cur = Number.isFinite(param.value) ? param.value : target;
    param.cancelScheduledValues(now);
    param.setValueAtTime(cur, now);
    param.linearRampToValueAtTime(target, now + Math.max(0.03, durSec));
  }

  _rampExp(param, target, durSec, floorVal = 220) {
    const now = this.ctx.currentTime;
    const cur = Math.max(floorVal, Number.isFinite(param.value) ? param.value : target);
    const tgt = Math.max(floorVal, target);
    param.cancelScheduledValues(now);
    param.setValueAtTime(cur, now);
    param.exponentialRampToValueAtTime(tgt, now + Math.max(0.03, durSec));
  }

  _resolveEffectState(id, prevAutoMap = null) {
    if (!this.enabled || this.strength <= 0.005) {
      const prevA = prevAutoMap ? prevAutoMap.get(id) : null;
      return { on: false, s: 0, rampSec: prevA ? prevA.fadeOut : 0.65 };
    }
    if (this.manualActive.has(id)) {
      return { on: true, s: this.strength, rampSec: 0.45 };
    }
    const autoInfo = this.autoActiveMap.get(id);
    if (autoInfo) {
      return {
        on: true,
        s: Math.max(0, Math.min(1, this.strength * autoInfo.scale)),
        rampSec: autoInfo.fadeIn,
      };
    }
    const prevA = prevAutoMap ? prevAutoMap.get(id) : null;
    return {
      on: false,
      s: 0,
      rampSec: prevA ? prevA.fadeOut : 0.7,
    };
  }

  _applyAllParams(overrideRampSec = null, force = false, prevAutoMap = null) {
    if (!this.ctx || !this.nodes) return;
    const n = this.nodes;

    for (const id of ["underwater", "radio", "wobble", "crackle", "dub"]) {
      const st = this._resolveEffectState(id, prevAutoMap);
      const sig = `${st.on ? 1 : 0}:${st.s.toFixed(3)}`;
      if (!force && this.lastRenderedSig.get(id) === sig) continue;
      this.lastRenderedSig.set(id, sig);

      const dur = overrideRampSec !== null ? overrideRampSec : st.rampSec;
      const s = st.s;

      if (id === "underwater") {
        const targetHz = st.on ? Math.max(280, 1400 - 1020 * s) : 20000;
        const targetQ = st.on ? 0.85 + 1.85 * s : 0.707;
        this._rampExp(n.uwFilter.frequency, targetHz, dur, 220);
        this._rampLin(n.uwFilter.Q, targetQ, dur);
      } else if (id === "radio") {
        const mix = st.on ? 0.35 + 0.65 * s : 0.0;
        this._rampLin(n.radioDry.gain, 1.0 - mix, dur);
        this._rampLin(n.radioWet.gain, mix, dur);
      } else if (id === "wobble") {
        const mix = st.on ? 0.4 + 0.55 * s : 0.0;
        this._rampLin(n.wobbleDry.gain, 1.0 - mix * 0.85, dur);
        this._rampLin(n.wobbleWet.gain, mix, dur);
        this._rampLin(n.lfoWowGain.gain, st.on ? 0.0012 + 0.0036 * s : 0.0, dur);
        this._rampLin(n.lfoFlutGain.gain, st.on ? 0.00024 + 0.00072 * s : 0.0, dur);
      } else if (id === "crackle") {
        const g = st.on ? 0.14 + 0.48 * s : 0.0;
        this._rampLin(n.crackleGain.gain, g, dur);
      } else if (id === "dub") {
        const sendAmt = st.on ? 0.22 + 0.48 * s : 0.0;
        const fbAmt = st.on ? 0.36 + 0.28 * s : 0.34;
        this._rampLin(n.dubSend.gain, sendAmt, dur);
        this._rampLin(n.dubFeedback.gain, fbAmt, dur);
      }
    }
  }

  mountUI(container) {
    if (!container) return;
    this.container = container;
    this.padButtons.clear();

    const pct = Math.round(this.strength * 100);
    const autoToggleHtml = this.allowAutoDJ
      ? `
        <label class="fx-auto-pill" title="Разрешить диджею гармонично включать эффекты в нужных местах трека">
          <input type="checkbox" class="fx-auto-cb" ${this.autoEnabled ? "checked" : ""} />
          <span>🎧 Авто DJ</span>
        </label>
        <span class="fx-auto-status" hidden></span>
      `
      : "";

    container.innerHTML = `
      <div class="fx-rack-head">
        <div class="fx-rack-title">
          <label class="fx-master-toggle" title="Включить или отключить эффекты глобально">
            <input type="checkbox" class="fx-enable-cb" ${this.enabled ? "checked" : ""} />
            <span class="fx-switch-track"></span>
            <span class="fx-switch-label">Live FX</span>
          </label>
          ${autoToggleHtml}
          <div class="fx-mode-pills" title="Режим ручного клика: Вброс сам уходит через ~4.5с, Фикс держит до повторного клика">
            <button type="button" class="fx-mode-btn ${this.triggerMode === "pulse" ? "active" : ""}" data-fx-mode="pulse">Вброс</button>
            <button type="button" class="fx-mode-btn ${this.triggerMode === "toggle" ? "active" : ""}" data-fx-mode="toggle">Фикс</button>
          </div>
        </div>

        <div class="fx-strength-wrap">
          <span class="fx-strength-lbl">Сила FX: <strong class="fx-strength-val">${pct}%</strong></span>
          <input type="range" class="fx-strength-slider" min="0" max="1" step="0.02" value="${this.strength.toFixed(2)}" />
          <button type="button" class="btn ghost fx-clear-btn" title="Плавно выключить все активные эффекты" hidden>Сброс</button>
        </div>
      </div>

      <div class="fx-pads-grid">
        ${FX_DEFS.map(
          (d) => `
          <button type="button" class="fx-pad" data-fx-id="${d.id}" title="${d.hint}">
            <span class="fx-pad-bar"></span>
            <span class="fx-pad-auto-tag">AUTO</span>
            <span class="fx-pad-icon">${d.icon}</span>
            <span class="fx-pad-name">${d.name}</span>
            <span class="fx-pad-sub">${d.oneShot ? "импульс" : d.hint}</span>
          </button>
        `
        ).join("")}
      </div>
    `;

    const cb = container.querySelector(".fx-enable-cb");
    const autoCb = container.querySelector(".fx-auto-cb");
    const slider = container.querySelector(".fx-strength-slider");
    const clearBtn = container.querySelector(".fx-clear-btn");

    cb.addEventListener("change", () => this.setEnabled(cb.checked));
    if (autoCb) {
      autoCb.addEventListener("change", () => this.setAutoEnabled(autoCb.checked));
    }
    slider.addEventListener("input", () => this.setStrength(parseFloat(slider.value)));
    clearBtn.addEventListener("click", () => this.clearAll());

    container.querySelectorAll(".fx-mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => this.setTriggerMode(btn.dataset.fxMode));
    });

    container.querySelectorAll(".fx-pad").forEach((btn) => {
      const id = btn.dataset.fxId;
      this.padButtons.set(id, btn);
      btn.addEventListener("click", () => this.triggerPad(id));
    });

    this._syncUI();
  }

  _syncUI() {
    if (!this.container) return;
    this.container.classList.toggle("fx-disabled", !this.enabled);

    const cb = this.container.querySelector(".fx-enable-cb");
    if (cb) cb.checked = this.enabled;

    const autoCb = this.container.querySelector(".fx-auto-cb");
    if (autoCb) {
      autoCb.checked = this.autoEnabled;
      autoCb.disabled = !this.enabled;
    }

    const autoStatusEl = this.container.querySelector(".fx-auto-status");
    if (autoStatusEl) {
      const labels = Array.from(this.autoActiveMap.values()).map((v) => v.label);
      if (this.enabled && this.autoEnabled && labels.length > 0) {
        autoStatusEl.textContent = `• ${labels.join(" + ")}`;
        autoStatusEl.hidden = false;
      } else {
        autoStatusEl.hidden = true;
      }
    }

    const slider = this.container.querySelector(".fx-strength-slider");
    const valEl = this.container.querySelector(".fx-strength-val");
    if (slider) {
      slider.disabled = !this.enabled;
      slider.value = this.strength.toFixed(2);
    }
    if (valEl) valEl.textContent = `${Math.round(this.strength * 100)}%`;

    this.container.querySelectorAll(".fx-mode-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.fxMode === this.triggerMode);
      btn.disabled = !this.enabled;
    });

    const anyActive = this.manualActive.size > 0 || this.autoActiveMap.size > 0;
    const clearBtn = this.container.querySelector(".fx-clear-btn");
    if (clearBtn) {
      clearBtn.hidden = !this.enabled || !anyActive;
    }

    for (const [id, btn] of this.padButtons.entries()) {
      const isManual = this.enabled && this.manualActive.has(id);
      const isAuto = this.enabled && !isManual && this.autoActiveMap.has(id);
      btn.disabled = !this.enabled;
      btn.classList.toggle("active", isManual);
      btn.classList.toggle("auto-active", isAuto);
      if (!isManual) {
        btn.classList.remove("pulsing");
      }
    }
  }
}
