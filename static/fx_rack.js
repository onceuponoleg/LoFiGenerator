/**
 * LoFi Forge — Interactive Performance FX Rack v2 (SP-404 Style + Musical DJ Auto-FX)
 * Подключается в реальном времени к Web Audio графу DJ и Студии (Ручной режим),
 * совместим с OfflineAudioContext (для экспорта Студии с запечёнными FX).
 */
(function () {
  const FX_DEFS = [
    {
      id: "underwater",
      icon: "🌊",
      name: "Под водой",
      hint: "Тёплый low-pass фильтр",
      oneShot: false,
      pulseMs: 4600,
    },
    {
      id: "radio",
      icon: "📻",
      name: "Старое радио",
      hint: "Тихий винтажный приёмник",
      oneShot: false,
      pulseMs: 4400,
    },
    {
      id: "dub",
      icon: "🌌",
      name: "Космо-эхо",
      hint: "Плёночный дилэй в BPM + реверб",
      oneShot: false,
      pulseMs: 5200,
    },
    {
      id: "wobble",
      icon: "📼",
      name: "Волны плёнки",
      hint: "Плавающий wow/flutter кассеты",
      oneShot: false,
      pulseMs: 4800,
    },
    {
      id: "crackle",
      icon: "💿",
      name: "Треск иглы",
      hint: "Тёплый винил и пылинки иглы",
      oneShot: false,
      pulseMs: 5200,
    },
    {
      id: "brake",
      icon: "⏸",
      name: "Тормоз плёнки",
      hint: "Плавный стоп и возврат в бит",
      oneShot: true,
      pulseMs: 1750,
    },
  ];

  // Настроения, для которых естественно ложится длинное «Космо-эхо» или «Треск иглы»
  const DUB_WHOLE_MOODS = new Set(["dreamy", "night", "tokyo", "dawn", "rainy", "cyber"]);
  const CRACKLE_WHOLE_MOODS = new Set(["vintage", "autumn", "coffee", "warm"]);

  function makeTubeCurve(drive = 2.2, bias = 0.1, samples = 1024) {
    // Нормализованное ламповое насыщение (единичный коэффициент усиления на малых сигналах — без скачка громкости!)
    const curve = new Float32Array(samples);
    const tb = Math.tanh(drive * bias);
    const slope0 = Math.max(1e-5, drive * (1.0 - tb * tb));
    for (let i = 0; i < samples; i++) {
      const x = (i * 2) / (samples - 1) - 1;
      const y = (Math.tanh(drive * (x + bias)) - tb) / slope0;
      curve[i] = Math.max(-1, Math.min(1, y));
    }
    return curve;
  }

  function makeWarmReverbIR(ctx, durationSec = 2.5) {
    const sr = ctx.sampleRate;
    const len = Math.floor(sr * durationSec);
    const buf = ctx.createBuffer(2, len, sr);
    for (let ch = 0; ch < 2; ch++) {
      const data = buf.getChannelData(ch);
      let lp = 0;
      let lp2 = 0;
      for (let i = 0; i < len; i++) {
        const t = i / len;
        const env = Math.pow(1 - t, 2.55);
        const white = Math.random() * 2 - 1;
        lp = lp * 0.68 + white * 0.32;
        lp2 = lp2 * 0.56 + lp * 0.44;
        const pre = Math.min(1, i / (sr * 0.022));
        data[i] = lp2 * env * pre * 0.72;
      }
    }
    return buf;
  }

  function makeVinylCrackleBuffer(ctx, durationSec = 12.0) {
    // Процедурный бесшовный луп тёплого треска иглы и виниловых пылинок (без резкого шипения)
    const sr = ctx.sampleRate;
    const len = Math.floor(sr * durationSec);
    const buf = ctx.createBuffer(2, len, sr);
    const L = buf.getChannelData(0);
    const R = buf.getChannelData(1);

    // 1. Едва заметное тёплое дыхание канавки пластинки
    let pL = 0, pR = 0;
    for (let i = 0; i < len; i++) {
      pL = pL * 0.88 + (Math.random() * 2 - 1) * 0.12;
      pR = pR * 0.88 + (Math.random() * 2 - 1) * 0.12;
      L[i] = pL * 0.022;
      R[i] = pR * 0.022;
    }

    // 2. Мелкие тёплые пылинки (~22 в секунду, разной яркости и панорамы)
    const numDust = Math.floor(durationSec * 22);
    for (let k = 0; k < numDust; k++) {
      const pos = Math.floor(Math.random() * (len - 200));
      const amp = (0.06 + 0.24 * Math.pow(Math.random(), 2.6)) * (Math.random() < 0.5 ? 1 : -1);
      const decaySamples = Math.floor(sr * (0.0005 + Math.random() * 0.0014));
      const pan = Math.random(); // 0..1
      const gL = Math.cos(pan * Math.PI * 0.5);
      const gR = Math.sin(pan * Math.PI * 0.5);
      let prev = 0;
      for (let j = 0; j < decaySamples && pos + j < len; j++) {
        const w = (Math.random() * 2 - 1) * Math.exp(-j / (decaySamples * 0.34));
        prev = prev * 0.45 + w * 0.55;
        L[pos + j] += prev * amp * gL;
        R[pos + j] += prev * amp * gR;
      }
    }

    // 3. Редкие уютные «щелчки иглы» (1–2 раза за 2.5 секунды)
    const numPops = Math.max(4, Math.floor(durationSec * 0.55));
    for (let k = 0; k < numPops; k++) {
      const pos = Math.floor(Math.random() * (len - 400));
      const amp = (0.20 + 0.26 * Math.random()) * (Math.random() < 0.5 ? 1 : -1);
      const popLen = Math.floor(sr * (0.0022 + Math.random() * 0.0028));
      const fPop = 750 + Math.random() * 1450;
      const pan = 0.2 + 0.6 * Math.random();
      for (let j = 0; j < popLen && pos + j < len; j++) {
        const env = Math.exp(-j / (popLen * 0.26));
        const val = Math.sin((2 * Math.PI * fPop * j) / sr) * env * amp;
        L[pos + j] += val * (1 - pan * 0.5);
        R[pos + j] += val * (0.5 + pan * 0.5);
      }
    }

    // 4. Бесшовный кроссфейд стыка 60 мс
    const xf = Math.min(Math.floor(sr * 0.06), Math.floor(len / 8));
    for (let i = 0; i < xf; i++) {
      const a = i / xf;
      L[i] = L[i] * a + L[len - xf + i] * (1 - a);
      R[i] = R[i] * a + R[len - xf + i] * (1 - a);
    }
    return buf;
  }

  function randRange(lo, hi) {
    return lo + Math.random() * (hi - lo);
  }

  function snapToBar(sec, barSec, minSec, maxSec) {
    if (!barSec || barSec <= 0.5) return Math.max(minSec, Math.min(maxSec, sec));
    const snapped = Math.round(sec / barSec) * barSec;
    return Math.max(minSec, Math.min(maxSec, snapped));
  }

  class LoFiFXRack {
    constructor(options = {}) {
      this.scope = options.scope || "default";
      this.allowAutoDJ = Boolean(options.autoDJ);
      this.storagePrefix = `lofi_fx_${this.scope}_`;

      this.enabled = this._loadBool("enabled", true);
      this.strength = this._loadFloat("strength", 0.65);
      this.triggerMode = this._loadStr("mode", "pulse"); // "pulse" | "toggle"
      this.autoEnabled = this.allowAutoDJ ? this._loadBool("auto_dj", true) : false;
      this.bpm = 74;

      this.ctx = null;
      this.inputNode = null;
      this.outputNode = null;
      this.nodes = null;

      // Ручные эффекты пользователя
      this.manualActive = new Set();
      this.pulseTimers = new Map();
      this.brakeLockUntil = 0;

      // Автоматический дирижёр DJ
      this.autoPlan = [];
      this.autoTrackId = null;
      this.autoActiveMap = new Map(); // id -> { scale, fadeIn, fadeOut, label }
      this.autoBrakeFired = new Set();
      this.lastRenderedSig = new Map(); // id -> "on:scale" чтобы не перепланировать рампы каждые 250мс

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

    /**
     * Подключает FX-стойку внутрь любого BaseAudioContext (AudioContext или OfflineAudioContext).
     */
    attachAudio(ctx) {
      if (this.ctx === ctx && this.nodes) {
        return { input: this.inputNode, output: this.outputNode };
      }
      this.ctx = ctx;
      this.lastRenderedSig.clear();

      const input = ctx.createGain();
      input.gain.value = 1.0;

      // 1. UNDERWATER (Тёплый low-pass с мягким резонансом и логарифмическим свипом)
      const uwFilter = ctx.createBiquadFilter();
      uwFilter.type = "lowpass";
      uwFilter.frequency.value = 20000;
      uwFilter.Q.value = 0.707;
      input.connect(uwFilter);

      // 2. OLD RADIO (Тише и мягче: нормализованная лампа + band-pass 440..2550 Гц + makeup 0.80)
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
      radioMakeup.gain.value = 0.8; // Умеренно тише основного микса, как приёмник в комнате
      const radioSum = ctx.createGain();

      uwFilter.connect(radioDry);
      radioDry.connect(radioSum);
      uwFilter.connect(radioHP);
      radioHP.connect(radioLP);
      radioLP.connect(radioDrive);
      radioDrive.connect(radioMakeup);
      radioMakeup.connect(radioWet);
      radioWet.connect(radioSum);

      // 3. TAPE WOBBLE (Двухчастотный wow/flutter кассеты)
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

      // 4. VINYL CRACKLE (Тёплый треск иглы и пылинок пластинки поверх трека)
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

      // 5. TAPE BRAKE (Плавная остановка плёнки через delay line без рассинхрона)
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

      // Защитный мягкий лимитер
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

    /** Возвращает снимок текущих активных эффектов (пригодится для экспорта Студии). */
    getExportState() {
      return {
        enabled: this.enabled,
        strength: this.strength,
        bpm: this.bpm,
        activeIds: Array.from(this.manualActive).filter((id) => id !== "brake"),
      };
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

    // ==================== МУЗЫКАЛЬНЫЙ АВТО-ДИРИЖЁР ДЛЯ DJ ====================

    /**
     * Строит музыкальный план FX для нового трека DJ на основе его blueprint, маркеров и BPM.
     */
    planAutoTrack(trackObj, opts = {}) {
      if (!this.allowAutoDJ) return;
      const trackId = trackObj?.track_id || null;
      if (!trackId || trackId === this.autoTrackId) return;

      this.autoTrackId = trackId;
      this.autoPlan = [];
      this.autoActiveMap.clear();
      this.autoBrakeFired.clear();
      this._applyAllParams(1.0, true);

      const bp = trackObj.blueprint || {};
      const sum = trackObj.summary || {};
      const dur = Number(trackObj.duration_sec || bp.duration_sec || 150);
      const bpm = Number(bp.bpm || sum.bpm || this.bpm || 74);
      const mood = String(bp.mood || sum.mood || "rainy");
      const crossfadeSec = Number(opts.crossfadeSec || 6.5);
      const barSec = (60 / Math.max(55, Math.min(130, bpm))) * 4;
      const safeEnd = Math.max(24, dur - crossfadeSec - 4.5);

      if (dur < 55) {
        this._syncUI();
        return;
      }

      const plan = [];
      const blockedRanges = []; // для эпизодических (не-фоновых) эффектов

      const isOverlapping = (s, e, pad = 18) =>
        blockedRanges.some((r) => !(e + pad <= r.s || s - pad >= r.e));

      const addEpisode = (item) => {
        if (item.endSec - item.startSec < 5.0 && item.id !== "brake") return false;
        if (item.endSec > safeEnd && !item.wholeTrack) {
          item.endSec = safeEnd;
          if (item.endSec - item.startSec < 5.5) return false;
        }
        if (!item.wholeTrack && isOverlapping(item.startSec, item.endSec, 18)) return false;
        plan.push(item);
        if (!item.wholeTrack) {
          blockedRanges.push({ s: item.startSec, e: item.endSec });
        }
        return true;
      };

      // ~18% треков оставляем полностью чистыми, чтобы эффекты ощущались особенными
      if (Math.random() < 0.18) {
        this.autoPlan = [];
        this._syncUI();
        return;
      }

      let hasWholeDub = false;
      let hasWholeCrackle = false;

      // 1. Фоновый эффект на ВЕСЬ трек (Космо-эхо или мягкий Треск иглы)
      const dubWholeChance = DUB_WHOLE_MOODS.has(mood) ? 0.28 : 0.14;
      const crackleWholeChance = CRACKLE_WHOLE_MOODS.has(mood) ? 0.24 : 0.10;
      const rollBed = Math.random();

      if (rollBed < dubWholeChance) {
        hasWholeDub = true;
        plan.push({
          id: "dub",
          startSec: 1.5,
          endSec: safeEnd,
          fadeInSec: randRange(4.5, 6.0),
          fadeOutSec: randRange(4.8, 6.2),
          scale: randRange(0.55, 0.72),
          wholeTrack: true,
          label: "Космо-эхо (весь трек)",
        });
      } else if (rollBed < dubWholeChance + crackleWholeChance) {
        hasWholeCrackle = true;
        plan.push({
          id: "crackle",
          startSec: 0.5,
          endSec: safeEnd,
          fadeInSec: randRange(3.8, 5.2),
          fadeOutSec: randRange(4.0, 5.2),
          scale: randRange(0.52, 0.68),
          wholeTrack: true,
          label: "Треск иглы (весь трек)",
        });
      }

      // 2. Вступительный «фильтр-приоткрытие» на интро (~34% треков)
      if (Math.random() < 0.34) {
        const introKind = Math.random() < 0.45 ? "radio" : Math.random() < 0.78 ? "underwater" : "crackle";
        if (!(introKind === "crackle" && hasWholeCrackle)) {
          const introLen = snapToBar(randRange(10, 16), barSec, 8.5, Math.min(20, dur * 0.18));
          addEpisode({
            id: introKind,
            startSec: 0.2,
            endSec: introLen,
            fadeInSec: 1.2,
            fadeOutSec: randRange(3.2, 4.4),
            scale: introKind === "radio" ? randRange(0.75, 0.92) : randRange(0.70, 0.88),
            wholeTrack: false,
            label: introKind === "radio" ? "Радио-интро" : introKind === "underwater" ? "Подводное интро" : "Винил-интро",
          });
        }
      }

      // 3. Эпизоды по музыкальным маркерам трека (breath / shift)
      const markers = Array.isArray(bp.markers) ? bp.markers : [];
      const breathMarker = markers.find((m) => m.type === "breath");
      const shiftMarker = markers.find((m) => m.type === "shift");

      if (breathMarker) {
        const tBreath = Number(breathMarker.t) * dur;
        if (tBreath > 24 && tBreath < safeEnd - 14) {
          // С шансом 28% перед выдохом делаем редкий мягкий тормоз плёнки
          if (Math.random() < 0.28) {
            plan.push({
              id: "brake",
              startSec: Math.max(10, tBreath - 1.1),
              endSec: tBreath + 0.8,
              fadeInSec: 0.05,
              fadeOutSec: 0.3,
              scale: randRange(0.62, 0.85),
              wholeTrack: false,
              label: "Тормоз на выдохе",
            });
          } else {
            const choices = hasWholeDub
              ? ["underwater", "wobble", "radio"]
              : ["underwater", "dub", "wobble", "radio"];
            const chosen = choices[Math.floor(Math.random() * choices.length)];
            const ep = this._makeEpisodeTiming(chosen, tBreath - 1.2, barSec, safeEnd, "на выдохе");
            addEpisode(ep);
          }
        }
      }

      if (shiftMarker && Math.random() < 0.72) {
        const tShift = Number(shiftMarker.t) * dur;
        if (tShift > 26 && tShift < safeEnd - 14) {
          const choices = [];
          if (!hasWholeDub) choices.push("dub", "dub");
          choices.push("wobble", "underwater");
          if (!hasWholeCrackle) choices.push("crackle");
          choices.push("radio");
          const chosen = choices[Math.floor(Math.random() * choices.length)];
          const ep = this._makeEpisodeTiming(chosen, tShift - 0.8, barSec, safeEnd, "на смене");
          addEpisode(ep);
        }
      }

      // 4. Если маркеров не было (или ничего не выпало кроме фона) — ставим 1–2 деликатные волны по сетке тактов
      const episodesCount = plan.filter((p) => !p.wholeTrack).length;
      if (episodesCount === 0 && !hasWholeDub) {
        const anchor = snapToBar(dur * randRange(0.36, 0.56), barSec, 24, safeEnd - 16);
        const pool = hasWholeCrackle
          ? ["dub", "underwater", "wobble", "radio"]
          : ["dub", "underwater", "wobble", "crackle", "radio"];
        const chosen = pool[Math.floor(Math.random() * pool.length)];
        addEpisode(this._makeEpisodeTiming(chosen, anchor, barSec, safeEnd, "в потоке"));
      }

      this.autoPlan = plan.sort((a, b) => a.startSec - b.startSec);
      this._syncUI();
    }

    _makeEpisodeTiming(id, startRaw, barSec, safeEnd, suffix) {
      const startSec = snapToBar(startRaw, barSec, 14, Math.max(16, safeEnd - 10));
      if (id === "dub") {
        const dur = snapToBar(randRange(16, 28), barSec, 14, 30);
        return {
          id,
          startSec,
          endSec: Math.min(safeEnd, startSec + dur),
          fadeInSec: randRange(3.2, 4.4),
          fadeOutSec: randRange(4.0, 5.2),
          scale: randRange(0.68, 0.90),
          wholeTrack: false,
          label: `Космо-эхо ${suffix}`,
        };
      }
      if (id === "underwater") {
        const dur = snapToBar(randRange(9, 16), barSec, 8.5, 18);
        return {
          id,
          startSec,
          endSec: Math.min(safeEnd, startSec + dur),
          fadeInSec: randRange(2.4, 3.4),
          fadeOutSec: randRange(2.8, 4.0),
          scale: randRange(0.68, 0.88),
          wholeTrack: false,
          label: `Под водой ${suffix}`,
        };
      }
      if (id === "radio") {
        const dur = snapToBar(randRange(8, 14), barSec, 8.0, 16);
        return {
          id,
          startSec,
          endSec: Math.min(safeEnd, startSec + dur),
          fadeInSec: randRange(2.2, 3.2),
          fadeOutSec: randRange(2.6, 3.6),
          scale: randRange(0.75, 0.95),
          wholeTrack: false,
          label: `Старое радио ${suffix}`,
        };
      }
      if (id === "wobble") {
        const dur = snapToBar(randRange(10, 18), barSec, 9.5, 20);
        return {
          id,
          startSec,
          endSec: Math.min(safeEnd, startSec + dur),
          fadeInSec: randRange(2.5, 3.5),
          fadeOutSec: randRange(3.0, 4.0),
          scale: randRange(0.68, 0.90),
          wholeTrack: false,
          label: `Волны плёнки ${suffix}`,
        };
      }
      // crackle
      const dur = snapToBar(randRange(14, 24), barSec, 12, 26);
      return {
        id: "crackle",
        startSec,
        endSec: Math.min(safeEnd, startSec + dur),
        fadeInSec: randRange(2.6, 3.8),
        fadeOutSec: randRange(3.2, 4.4),
        scale: randRange(0.65, 0.88),
        wholeTrack: false,
        label: `Треск иглы ${suffix}`,
      };
    }

    /**
     * Вызывается из таймера DJ (каждые 250мс) с текущей позицией воспроизведения трека.
     */
    updateAutoPlayback(currentSec, durationSec, isLiveAndNotCrossfading) {
      if (!this.allowAutoDJ) return;

      const canRun = this.enabled && this.autoEnabled && isLiveAndNotCrossfading && this.autoPlan.length > 0;
      const nextMap = new Map();

      if (canRun) {
        for (let i = 0; i < this.autoPlan.length; i++) {
          const ev = this.autoPlan[i];
          if (ev.id === "brake") {
            const key = `${this.autoTrackId}_${i}`;
            if (
              !this.autoBrakeFired.has(key) &&
              currentSec >= ev.startSec &&
              currentSec <= ev.startSec + 0.65
            ) {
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

      // Проверяем, изменился ли состав авто-эффектов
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

    // ==================== РУЧНОЕ УПРАВЛЕНИЕ ПЭДАМИ ====================

    triggerPad(id) {
      if (!this.enabled) return;
      const def = FX_DEFS.find((d) => d.id === id);
      if (!def) return;

      if (def.oneShot) {
        this._fireTapeBrake(1.0);
        return;
      }

      // Если этот эффект сейчас ведёт авто-DJ — клик пользователя его мягко отменяет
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

      // Режим «Фикс»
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

    // ==================== ПЛАВНОЕ РАМПИРОВАНИЕ ПАРАМЕТРОВ ====================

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

      const ids = ["underwater", "radio", "wobble", "crackle", "dub"];
      for (const id of ids) {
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
          const mix = st.on ? 0.40 + 0.55 * s : 0.0;
          this._rampLin(n.wobbleDry.gain, 1.0 - mix * 0.85, dur);
          this._rampLin(n.wobbleWet.gain, mix, dur);
          this._rampLin(n.lfoWowGain.gain, st.on ? 0.0012 + 0.0036 * s : 0.0, dur);
          this._rampLin(n.lfoFlutGain.gain, st.on ? 0.00024 + 0.00072 * s : 0.0, dur);
        } else if (id === "crackle") {
          // Тёплый виниловый треск — комфортный уровень поверх микса без перебора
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

    // ==================== ИНТЕРФЕЙС СТОЙКИ ====================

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

  window.LoFiFXRack = LoFiFXRack;
})();