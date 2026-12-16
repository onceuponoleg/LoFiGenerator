(() => {
  const fmt = (sec) => {
    const s = Math.max(0, Math.floor(sec || 0));
    return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  };

  // ==================== ТЕМА (ТЁМНАЯ / СВЕТЛАЯ) ====================
  const btnTheme = document.getElementById("btnThemeToggle");
  const themeIcon = document.getElementById("themeIcon");
  const themeLabel = document.getElementById("themeLabel");

  function applyTheme(theme) {
    const t = theme === "light" ? "light" : "dark";
    document.documentElement.dataset.theme = t;
    localStorage.setItem("lofi_theme", t);
    if (themeIcon) themeIcon.textContent = t === "light" ? "🌙" : "☀️";
    if (themeLabel) themeLabel.textContent = t === "light" ? "Тёмная" : "Светлая";
    window.dispatchEvent(new Event("themechange"));
  }

  applyTheme(document.documentElement.dataset.theme || localStorage.getItem("lofi_theme") || "dark");
  btnTheme?.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
    applyTheme(next);
  });

  // ==================== ПЕРЕКЛЮЧЕНИЕ РЕЖИМОВ ====================
  const djView = document.getElementById("djView");
  const studioView = document.getElementById("studioView");
  const globalLiveDot = document.getElementById("globalLiveDot");

  function setMainMode(mode) {
    document.querySelectorAll(".mode-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.mainMode === mode);
    });
    const isDJ = mode === "dj";
    djView.hidden = !isDJ;
    studioView.hidden = isDJ;

    if (!isDJ && djDeck.isPlaying) {
      djDeck.pause();
      if (djState.lastServerState) renderDJUI(djState.lastServerState);
    }
    requestAnimationFrame(() => {
      resizeDjCanvas();
      window.dispatchEvent(new Event("resize"));
    });
    window.scrollTo({ top: 0, behavior: "instant" });
  }

  function setStudioSubMode(sub) {
    document.querySelectorAll(".sub-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.studioMode === sub);
    });
    studioView.classList.toggle("studio-mode-auto", sub === "auto");
    studioView.classList.toggle("studio-mode-manual", sub === "manual");
    if (sub === "manual") {
      requestAnimationFrame(() => window.dispatchEvent(new Event("resize")));
    }
    if (sub === "auto" && window.studioFxRack) {
      window.studioFxRack.clearAll();
    }
  }

  document.querySelectorAll(".mode-tab").forEach((btn) => {
    btn.addEventListener("click", () => setMainMode(btn.dataset.mainMode));
  });
  document.querySelectorAll(".sub-tab").forEach((btn) => {
    btn.addEventListener("click", () => setStudioSubMode(btn.dataset.studioMode));
  });

  // ==================== ДВУХДЕКОВЫЙ КРОССФЕЙДЕР + ANALYSER ====================
  class DualDeckPlayer {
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
      this.fxRack = window.LoFiFXRack
        ? new window.LoFiFXRack({ scope: "dj", autoDJ: true })
        : null;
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

        // Экспортируем анализатор для будущих анимированных сцен Этапа 3
        window.djAnalyser = this.analyser;

        let deckTarget = this.masterGain;
        if (this.fxRack) {
          const { input, output } = this.fxRack.attachAudio(this.ctx);
          output.connect(this.masterGain);
          deckTarget = input;
        }

        for (const d of this.decks) {
          d.source = this.ctx.createMediaElementSource(d.audio);
          d.gain = this.ctx.createGain();
          d.gain.gain.value = 0.0;
          d.source.connect(d.gain);
          d.gain.connect(deckTarget);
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

  const djDeck = new DualDeckPlayer();

  if (djDeck.fxRack) {
    djDeck.fxRack.mountUI(document.getElementById("djFxRack"));
  }

  // ==================== CANVAS ====================
  const djCanvas = document.getElementById("djVisualCanvas");
  const djCtx = djCanvas ? djCanvas.getContext("2d") : null;
  let djReelAngle = 0;
  let freqBins = new Uint8Array(64);

  function resizeDjCanvas() {
    if (!djCanvas || !djCtx) return;
    const dpr = window.devicePixelRatio || 1;
    const w = djCanvas.clientWidth;
    const h = djCanvas.clientHeight;
    if (w < 10 || h < 10) return;
    djCanvas.width = Math.floor(w * dpr);
    djCanvas.height = Math.floor(h * dpr);
    djCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function renderDjStageFrame() {
    if (djCtx && !djView.hidden && djCanvas.clientWidth > 10) {
      const w = djCanvas.clientWidth;
      const h = djCanvas.clientHeight;
      const activeMood =
        djState.lastServerState?.current?.summary?.mood ||
        document.getElementById("djMood")?.value ||
        "rainy";

      if (window.LoFiVisuals) {
        window.LoFiVisuals.draw(djCtx, w, h, {
          mood: activeMood,
          isPlaying: djDeck.isPlaying,
          analyser: djDeck.analyser,
          crossfading: djDeck.crossfading,
          theme: document.documentElement.dataset.theme || "dark",
        });
      }
    }
    requestAnimationFrame(renderDjStageFrame);
  }

  // ==================== СОСТОЯНИЕ И УПРАВЛЕНИЕ DJ ====================
  const djState = {
    started: false,
    busyNext: false,
    seeking: false,
    lastServerState: null,
    crossfadeSec: 6.5,
  };

  const elPlay = document.getElementById("btnDjPlay");
  const elNext = document.getElementById("btnDjNext");
  const elSave = document.getElementById("btnDjSave");
  const elToStudio = document.getElementById("btnDjToStudio");
  const elSwitchNow = document.getElementById("btnDjSwitchNow");
  const elBadge = document.getElementById("djBadge");
  const elQueueBadge = document.getElementById("djQueueBadge");
  const elTitle = document.getElementById("djTrackTitle");
  const elMeta = document.getElementById("djTrackMeta");
  const elSeek = document.getElementById("djSeekBar");
  const elTimeCur = document.getElementById("djTimeCur");
  const elTimeTotal = document.getElementById("djTimeTotal");
  const elSaveNotice = document.getElementById("djSaveNotice");
  const elTape = document.getElementById("djTape");
  const elTapeVal = document.getElementById("djTapeVal");
  const elVol = document.getElementById("djVolume");
  const elVolVal = document.getElementById("valDjVolume");
  const elMute = document.getElementById("btnDjMute");
  const elLogSummary = document.getElementById("djLogSummary");
  const elLogBody = document.getElementById("djLogBody");
  const elHistoryWrap = document.getElementById("djHistoryWrap");
  const elHistoryList = document.getElementById("djHistoryList");

  function collectDJSettings() {
    return {
      mood: document.getElementById("djMood").value,
      energy: document.getElementById("djEnergy").value,
      sound_pack: document.getElementById("djSoundPack")?.value || "organic",
      vox_mode: document.getElementById("djVox").value,
      tape_age: parseFloat(elTape.value),
      duration_min_sec: 105,
      duration_max_sec: 215,
      ambience: "auto",
      crossfade_sec: djState.crossfadeSec,
    };
  }

  function renderDJLog(cur, history) {
    if (!cur) return;
    const s = cur.summary;
    elLogSummary.textContent = `${s.mood} • ${s.key || "—"} • ${s.bpm} BPM • рендер ${cur.render_time_sec}с`;

    const cells = [
      ["Гармония и грув", `${s.key || "—"} • ${s.drum_style} / ${s.comping_style} (${s.progression || "—"})`],
      ["Инструменты", (s.instruments || []).join(", ") || "synth"],
      ["Ударные", (s.drums || []).join(", ") || "synth"],
      ["Атмосфера / Фоли / Vox", s.ambience || "none"],
      ["Параметры", `Seed ${s.seed} • Энергия: ${s.energy} • Длина: ${fmt(cur.duration_sec)} • Рендер: ${cur.render_time_sec}с`],
    ];

    elLogBody.innerHTML = cells
      .map(
        ([label, val]) =>
          `<div class="log-item"><span class="log-label">${label}</span><span class="log-val">${val}</span></div>`
      )
      .join("");

    if (Array.isArray(history) && history.length > 0) {
      elHistoryWrap.hidden = false;
      elHistoryList.innerHTML = "";
      history.forEach((item) => {
        const sm = item.summary;
        const row = document.createElement("div");
        row.className = "history-row";

        const info = document.createElement("div");
        info.className = "history-row-info";
        info.innerHTML = `<strong>${sm.mood.toUpperCase()}</strong><span>${sm.bpm} BPM • ${sm.key || "—"} • Seed ${sm.seed} • ${fmt(item.duration_sec)}</span>`;

        const actions = document.createElement("div");
        actions.className = "history-row-actions";

        const bSave = document.createElement("button");
        bSave.type = "button";
        bSave.className = "btn ghost btn-sm";
        bSave.textContent = "❤️";
        bSave.title = "Сохранить в output/favorites";
        bSave.addEventListener("click", () => saveTrackById(item.track_id));

        const bStudio = document.createElement("button");
        bStudio.type = "button";
        bStudio.className = "btn ghost btn-sm";
        bStudio.textContent = "В Студию";
        bStudio.addEventListener("click", () => sendBlueprintToStudio(item.blueprint));

        actions.append(bSave, bStudio);
        row.append(info, actions);
        elHistoryList.appendChild(row);
      });
    }
  }

  function renderDJUI(data) {
    djState.lastServerState = data;
    const cur = data.current;

    if (cur) {
      const s = cur.summary;
      elTitle.textContent = `${s.mood.toUpperCase()} • ${s.bpm} BPM • ${s.key || "Lo-Fi"}`;
      elMeta.textContent = `Seed ${s.seed} • ${s.drum_style} / ${s.comping_style} • ${fmt(cur.duration_sec)}`;
      elNext.disabled = false;
      elSave.disabled = false;
      elToStudio.disabled = false;
      elSwitchNow.disabled = false;
      elSeek.disabled = false;
      renderDJLog(cur, data.history);
      if (djDeck.fxRack) {
        if (s.bpm) djDeck.fxRack.setBpm(s.bpm);
        djDeck.fxRack.planAutoTrack(cur, { crossfadeSec: djState.crossfadeSec });
      }
    }

    if (djDeck.isPlaying) {
      elBadge.textContent = djDeck.crossfading ? "Плавное сведение..." : "В эфире • LIVE";
      elBadge.classList.add("live");
      globalLiveDot?.classList.add("live");
      elPlay.textContent = "⏸ Пауза";
    } else if (djState.started) {
      elBadge.textContent = "Пауза";
      elBadge.classList.remove("live");
      globalLiveDot?.classList.remove("live");
      elPlay.textContent = "▶ Продолжить";
    }

    if (data.immediate_pending) {
      elQueueBadge.textContent = "⚡ Готовлю новый вайб...";
    } else if (data.next_status === "ready" && data.next_preview) {
      const np = data.next_preview;
      elQueueBadge.textContent = `В буфере: ${np.mood} (${np.bpm} BPM, ${np.key})`;
    } else if (data.next_status === "rendering") {
      elQueueBadge.textContent = "Фоновый рендер следующего...";
    } else {
      elQueueBadge.textContent = "Буфер: ожидание";
    }
  }

  async function saveTrackById(trackId) {
    try {
      const res = await fetch(`/api/dj/save/${encodeURIComponent(trackId)}`, { method: "POST" });
      if (!res.ok) throw new Error(await res.text());
      const saved = await res.json();
      elSaveNotice.textContent = `Сохранено: ${saved.wav_file}`;
    } catch (err) {
      alert("Не удалось сохранить: " + err.message);
    }
  }

  function sendBlueprintToStudio(bp) {
    if (!bp) {
      alert("Сначала запустите поток DJ, чтобы появился трек для переноса.");
      return;
    }
    setMainMode("studio");
    setStudioSubMode("manual");
    if (typeof window.applyBlueprintToStudio === "function") {
      window.applyBlueprintToStudio(bp);
    }
    requestAnimationFrame(() => window.dispatchEvent(new Event("resize")));
  }

  async function advanceTrack(crossfadeSec = 6.0) {
    if (djState.busyNext) return;
    djState.busyNext = true;
    elNext.disabled = true;
    elSaveNotice.textContent = "";

    try {
      const res = await fetch("/api/dj/next", { method: "POST" });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      if (data.current) {
        await djDeck.playTrack(data.current.audio_url, data.current.track_id, crossfadeSec);
      }
      renderDJUI(data);
    } catch (err) {
      console.error("DJ advance error:", err);
    } finally {
      djState.busyNext = false;
      elNext.disabled = false;
    }
  }

  async function pushSettings(immediate = false) {
    if (!djState.started) return;
    const payload = { ...collectDJSettings(), immediate };
    const res = await fetch("/api/dj/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (res.ok) {
      renderDJUI(await res.json());
    }
  }

  // Обработчики DJ
  elPlay.addEventListener("click", async () => {
    if (!djState.started) {
      elPlay.disabled = true;
      elPlay.textContent = "Готовлю трек...";
      try {
        playSysVoice("stream_start");
        const res = await fetch("/api/dj/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(collectDJSettings()),
        });
        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();
        djState.started = true;
        if (data.current) {
          await djDeck.playTrack(data.current.audio_url, data.current.track_id, 0);
        }
        renderDJUI(data);
      } catch (err) {
        alert("Ошибка запуска DJ: " + err.message);
        elPlay.textContent = "▶ Запустить поток";
      } finally {
        elPlay.disabled = false;
      }
      return;
    }

    if (djDeck.isPlaying) {
      djDeck.pause();
    } else {
      await djDeck.resume();
    }
    if (djState.lastServerState) renderDJUI(djState.lastServerState);
  });

  elNext.addEventListener("click", () => advanceTrack(5.5));
  elSwitchNow.addEventListener("click", () => {
    playSysVoice("mood_switch");
    pushSettings(true);
  });

  elSave.addEventListener("click", async () => {
    const cur = djState.lastServerState?.current;
    if (!cur) return;
    elSave.disabled = true;
    await saveTrackById(cur.track_id);
    elSave.disabled = false;
  });

  elToStudio.addEventListener("click", () => {
    sendBlueprintToStudio(djState.lastServerState?.current?.blueprint);
  });

  // Интерактивная перемотка DJ-плеера
  elSeek.addEventListener("mousedown", () => { djState.seeking = true; });
  elSeek.addEventListener("touchstart", () => { djState.seeking = true; }, { passive: true });
  elSeek.addEventListener("input", () => {
    const dur = djDeck.activeDeck.audio.duration || djState.lastServerState?.current?.duration_sec || 0;
    if (dur > 0) {
      elTimeCur.textContent = fmt((Number(elSeek.value) / 1000) * dur);
    }
  });
  const finishDjSeek = () => {
    const dur = djDeck.activeDeck.audio.duration || 0;
    if (dur > 0) {
      djDeck.seek((Number(elSeek.value) / 1000) * dur);
    }
    djState.seeking = false;
  };
  elSeek.addEventListener("change", finishDjSeek);
  elSeek.addEventListener("mouseup", () => { djState.seeking = false; });

  // Громкость и Mute DJ
  function syncDjVolUI() {
    const pct = Math.round(djDeck.volume * 100);
    elVolVal.textContent = djDeck.muted ? "0%" : `${pct}%`;
    elMute.textContent = djDeck.muted || pct === 0 ? "🔇" : (pct < 45 ? "🔉" : "🔊");
  }

  elVol.addEventListener("input", (e) => {
    djDeck.setVolume(parseFloat(e.target.value));
    syncDjVolUI();
  });

  elMute.addEventListener("click", () => {
    djDeck.toggleMute();
    syncDjVolUI();
  });

  ["djMood", "djEnergy", "djVox", "djSoundPack"].forEach((id) => {
    document.getElementById(id).addEventListener("change", () => pushSettings(false));
  });
  elTape.addEventListener("input", () => {
    elTapeVal.textContent = `${Math.round(parseFloat(elTape.value) * 100)}%`;
  });
  elTape.addEventListener("change", () => pushSettings(false));

  // Опрос состояния буфера DJ
  setInterval(async () => {
    if (!djState.started) return;
    try {
      const res = await fetch("/api/dj/state");
      if (!res.ok) return;
      const data = await res.json();
      renderDJUI(data);

      if (data.last_error && data.last_error !== lastSpokenError) {
        lastSpokenError = data.last_error;
        playSysVoice("engine_error");
      }
    } catch (_) {}
  }, 1500);

  // Обновление ползунка времени + авто-кроссфейд за 6.5с до конца
  setInterval(() => {
    if (!djDeck.isPlaying) {
      djDeck.fxRack?.updateAutoPlayback(0, 0, false);
      return;
    }
    const a = djDeck.activeDeck.audio;
    const dur = a.duration || djState.lastServerState?.current?.duration_sec || 0;
    const cur = a.currentTime || 0;
    if (dur > 0) {
      if (!djState.seeking) {
        elSeek.value = String(Math.min(1000, Math.round((cur / dur) * 1000)));
        elTimeCur.textContent = fmt(cur);
      }
      elTimeTotal.textContent = fmt(dur);

      const remaining = dur - cur;
      const nextReady = djState.lastServerState?.next_status === "ready";
      if (remaining <= djState.crossfadeSec && remaining > 0.2 && nextReady && !djState.busyNext && !djDeck.crossfading) {
        advanceTrack(djState.crossfadeSec);
      }
    }
  }, 250);

  // ==================== РАДИО-ГОЛОС СИСТЕМЫ ====================
  let sysVoiceEnabled = localStorage.getItem("lofi_sys_voice") !== "off";
  let lastSpokenError = null;
  const sysVoiceAudio = new Audio();
  const elBtnSysVoice = document.getElementById("btnDjSysVoice");

  function syncSysVoiceBtn() {
    if (!elBtnSysVoice) return;
    elBtnSysVoice.textContent = sysVoiceEnabled ? "📻 Радио-голос: Вкл" : "📻 Радио-голос: Выкл";
  }

  function playSysVoice(cueId, force = false) {
    if (!force && (!sysVoiceEnabled || djDeck.muted)) return;
    sysVoiceAudio.pause();
    sysVoiceAudio.src = `/api/voice/${encodeURIComponent(cueId)}`;
    sysVoiceAudio.volume = Math.max(0.15, Math.min(1.0, djDeck.volume * 0.85));
    sysVoiceAudio.play().catch(() => {});
  }

  elBtnSysVoice?.addEventListener("click", () => {
    sysVoiceEnabled = !sysVoiceEnabled;
    localStorage.setItem("lofi_sys_voice", sysVoiceEnabled ? "on" : "off");
    syncSysVoiceBtn();
  });
  syncSysVoiceBtn();

  // Загружаем кнопки предпрослушивания системного голоса в сворачиваемый лог
  fetch("/api/voice/list")
    .then((r) => (r.ok ? r.json() : null))
    .then((data) => {
      const wrap = document.getElementById("sysVoiceTestWrap");
      const list = document.getElementById("sysVoiceList");
      if (!data || !data.cues?.length || !wrap || !list) return;
      wrap.hidden = false;
      list.innerHTML = "";
      data.cues.forEach((cue) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "btn ghost btn-sm";
        b.textContent = `▶ ${cue.label}`;
        b.addEventListener("click", () => playSysVoice(cue.id, true));
        list.appendChild(b);
      });
    })
    .catch(() => {});

  window.addEventListener("resize", resizeDjCanvas);
  syncDjVolUI();
  setMainMode("dj");
  requestAnimationFrame(renderDjStageFrame);
})();