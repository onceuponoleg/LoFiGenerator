/**
 * Контроллер режима DJ: бесконечный поток, кроссфейд, Canvas-сцены, Авто-FX и история эфира.
 */

import {
  djGetState,
  djNextTrack,
  djSaveFavorite,
  djStart,
  djUpdateSettings,
} from "../api.js";
import { fmtTime } from "../utils.js";
import { LoFiVisualEngine } from "../visuals/engine.js";
import { DualDeckPlayer } from "./dual_deck.js";
import { SysVoiceController } from "./sys_voice.js";

export function initDJ({ onOpenInStudio }) {
  const djView = document.getElementById("djView");
  const globalLiveDot = document.getElementById("globalLiveDot");

  const djDeck = new DualDeckPlayer();
  djDeck.fxRack.mountUI(document.getElementById("djFxRack"));

  const sysVoice = new SysVoiceController(djDeck);
  const visuals = new LoFiVisualEngine();

  const djCanvas = document.getElementById("djVisualCanvas");
  const djCtx = djCanvas ? djCanvas.getContext("2d") : null;

  const djState = {
    started: false,
    busyNext: false,
    seeking: false,
    lastServerState: null,
    crossfadeSec: 6.5,
    lastSpokenError: null,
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

  function resizeCanvas() {
    if (!djCanvas || !djCtx) return;
    const dpr = window.devicePixelRatio || 1;
    const w = djCanvas.clientWidth;
    const h = djCanvas.clientHeight;
    if (w < 10 || h < 10) return;
    djCanvas.width = Math.floor(w * dpr);
    djCanvas.height = Math.floor(h * dpr);
    djCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function renderStageFrame() {
    if (djCtx && !djView.hidden && djCanvas.clientWidth > 10) {
      const w = djCanvas.clientWidth;
      const h = djCanvas.clientHeight;
      const activeMood =
        djState.lastServerState?.current?.summary?.mood ||
        document.getElementById("djMood")?.value ||
        "rainy";

      visuals.draw(djCtx, w, h, {
        mood: activeMood,
        isPlaying: djDeck.isPlaying,
        analyser: djDeck.analyser,
        crossfading: djDeck.crossfading,
        theme: document.documentElement.dataset.theme || "dark",
      });
    }
    requestAnimationFrame(renderStageFrame);
  }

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
      ["Параметры", `Seed ${s.seed} • Энергия: ${s.energy} • Длина: ${fmtTime(cur.duration_sec)} • Рендер: ${cur.render_time_sec}с`],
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
        info.innerHTML = `<strong>${sm.mood.toUpperCase()}</strong><span>${sm.bpm} BPM • ${sm.key || "—"} • Seed ${sm.seed} • ${fmtTime(item.duration_sec)}</span>`;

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
        bStudio.addEventListener("click", () => openInStudio(item.blueprint));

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
      elMeta.textContent = `Seed ${s.seed} • ${s.drum_style} / ${s.comping_style} • ${fmtTime(cur.duration_sec)}`;
      elNext.disabled = false;
      elSave.disabled = false;
      elToStudio.disabled = false;
      elSwitchNow.disabled = false;
      elSeek.disabled = false;
      renderDJLog(cur, data.history);

      if (s.bpm) djDeck.fxRack.setBpm(s.bpm);
      djDeck.fxRack.planAutoTrack(cur, { crossfadeSec: djState.crossfadeSec });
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
      const saved = await djSaveFavorite(trackId);
      elSaveNotice.textContent = `Сохранено: ${saved.wav_file}`;
    } catch (err) {
      alert("Не удалось сохранить: " + err.message);
    }
  }

  function openInStudio(bp) {
    if (!bp) {
      alert("Сначала запустите поток DJ, чтобы появился трек для переноса.");
      return;
    }
    onOpenInStudio?.(bp);
  }

  async function advanceTrack(crossfadeSec = 6.0) {
    if (djState.busyNext) return;
    djState.busyNext = true;
    elNext.disabled = true;
    elSaveNotice.textContent = "";

    try {
      const data = await djNextTrack();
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
    try {
      const data = await djUpdateSettings({ ...collectDJSettings(), immediate });
      renderDJUI(data);
    } catch (_) {}
  }

  function syncDjVolUI() {
    const pct = Math.round(djDeck.volume * 100);
    elVolVal.textContent = djDeck.muted ? "0%" : `${pct}%`;
    elMute.textContent = djDeck.muted || pct === 0 ? "🔇" : pct < 45 ? "🔉" : "🔊";
  }

  // ==================== ОБРАБОТЧИКИ DJ ====================

  elPlay.addEventListener("click", async () => {
    if (!djState.started) {
      elPlay.disabled = true;
      elPlay.textContent = "Готовлю трек...";
      try {
        sysVoice.play("stream_start");
        const data = await djStart(collectDJSettings());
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
    sysVoice.play("mood_switch");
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
    openInStudio(djState.lastServerState?.current?.blueprint);
  });

  // Интерактивная перемотка DJ
  elSeek.addEventListener("mousedown", () => {
    djState.seeking = true;
  });
  elSeek.addEventListener(
    "touchstart",
    () => {
      djState.seeking = true;
    },
    { passive: true }
  );
  elSeek.addEventListener("input", () => {
    const dur = djDeck.activeDeck.audio.duration || djState.lastServerState?.current?.duration_sec || 0;
    if (dur > 0) {
      elTimeCur.textContent = fmtTime((Number(elSeek.value) / 1000) * dur);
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
  elSeek.addEventListener("mouseup", () => {
    djState.seeking = false;
  });

  elVol.addEventListener("input", (e) => {
    djDeck.setVolume(parseFloat(e.target.value));
    syncDjVolUI();
  });
  elMute.addEventListener("click", () => {
    djDeck.toggleMute();
    syncDjVolUI();
  });

  ["djMood", "djEnergy", "djVox", "djSoundPack"].forEach((id) => {
    document.getElementById(id)?.addEventListener("change", () => pushSettings(false));
  });
  elTape.addEventListener("input", () => {
    elTapeVal.textContent = `${Math.round(parseFloat(elTape.value) * 100)}%`;
  });
  elTape.addEventListener("change", () => pushSettings(false));

  // Опрос состояния буфера DJ (+ авто-переключение при immediate_ready)
  setInterval(async () => {
    if (!djState.started) return;
    try {
      const data = await djGetState();
      renderDJUI(data);

      if (data.immediate_ready && !djState.busyNext && !djDeck.crossfading) {
        await advanceTrack(4.0);
      }

      if (data.last_error && data.last_error !== djState.lastSpokenError) {
        djState.lastSpokenError = data.last_error;
        sysVoice.play("engine_error");
      }
    } catch (_) {}
  }, 1500);

  // Обновление ползунка времени, музыкального Авто-FX дирижёра и авто-кроссфейда
  setInterval(() => {
    if (!djDeck.isPlaying) {
      djDeck.fxRack.updateAutoPlayback(0, 0, false);
      return;
    }
    const a = djDeck.activeDeck.audio;
    const dur = a.duration || djState.lastServerState?.current?.duration_sec || 0;
    const cur = a.currentTime || 0;
    if (dur > 0) {
      djDeck.fxRack.updateAutoPlayback(cur, dur, !djDeck.crossfading);

      if (!djState.seeking) {
        elSeek.value = String(Math.min(1000, Math.round((cur / dur) * 1000)));
        elTimeCur.textContent = fmtTime(cur);
      }
      elTimeTotal.textContent = fmtTime(dur);

      const remaining = dur - cur;
      const nextReady = djState.lastServerState?.next_status === "ready";
      if (
        remaining <= djState.crossfadeSec &&
        remaining > 0.2 &&
        nextReady &&
        !djState.busyNext &&
        !djDeck.crossfading
      ) {
        advanceTrack(djState.crossfadeSec);
      }
    }
  }, 250);

  window.addEventListener("resize", resizeCanvas);
  syncDjVolUI();
  resizeCanvas();
  requestAnimationFrame(renderStageFrame);

  return {
    resize: resizeCanvas,
    pauseIfPlaying: () => {
      if (djDeck.isPlaying) {
        djDeck.pause();
        if (djState.lastServerState) renderDJUI(djState.lastServerState);
      }
    },
  };
}
