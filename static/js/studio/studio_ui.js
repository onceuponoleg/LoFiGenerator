/**
 * Контроллер интерфейса Студии: Blueprint, генерация, микшер, фильтр паков и Live FX.
 */

import { buildDownloadUrl, fetchAssets, generateStudioTrack } from "../api.js";
import { LoFiFXRack } from "../fx/fx_rack.js";
import { fmtTime } from "../utils.js";
import { CurveEditor } from "./curve_editor.js";
import {
  DEFAULT_MIX,
  MIX_INPUTS,
  STEM_NAMES,
  collectMix,
  getStudioDuration,
  studioState,
} from "./state.js";
import { StudioStemMixer } from "./stem_mixer.js";

export function initStudio() {
  const studioFxRack = new LoFiFXRack({ scope: "studio" });
  studioFxRack.mountUI(document.getElementById("studioFxRack"));

  let editor = null;
  const mixer = new StudioStemMixer({
    fxRack: studioFxRack,
    onSeek: () => {
      updateTransportUI();
      editor?.draw();
    },
  });
  editor = new CurveEditor(document.getElementById("mapCanvas"), mixer);

  let allInstrumentPacks = [];

  function syncMixUI() {
    for (const name of STEM_NAMES) {
      const [inpId, valId] = MIX_INPUTS[name];
      const inp = document.getElementById(inpId);
      const valEl = document.getElementById(valId);
      const ch = document.querySelector(`.mix-ch[data-stem="${name}"]`);
      const mBtn = document.querySelector(`.mute-btn[data-mute="${name}"]`);

      if (inp) inp.value = String(studioState.mix[name]);
      if (valEl) valEl.textContent = `${Math.round(studioState.mix[name] * 100)}%`;
      if (ch) ch.classList.toggle("muted", Boolean(studioState.muted[name]));
      if (mBtn) mBtn.classList.toggle("active", Boolean(studioState.muted[name]));
    }
  }

  function updateDownloadLinks() {
    if (!studioState.trackId) return;
    const m = collectMix();
    const dlWav = document.getElementById("dlWav");
    const dlMp3 = document.getElementById("dlMp3");
    if (dlWav) dlWav.href = buildDownloadUrl(studioState.trackId, "wav", m);
    if (dlMp3) dlMp3.href = buildDownloadUrl(studioState.trackId, "mp3", m);
  }

  function updateTransportUI() {
    const cur = mixer.getCurrentTime();
    const dur = mixer.getDuration();
    const elCur = document.getElementById("timeCurrent");
    const elTot = document.getElementById("timeTotal");
    const elSeek = document.getElementById("seekBar");

    if (elTot) elTot.textContent = fmtTime(dur);
    if (!studioState.seeking) {
      if (elCur) elCur.textContent = fmtTime(cur);
      if (elSeek && dur > 0) {
        elSeek.value = String(Math.min(1000, Math.round((cur / dur) * 1000)));
      }
    }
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
      ambience_level: 1.0,
      tape_age: Number(document.getElementById("tapeAge")?.value ?? 0.4),
      swing: Number(document.getElementById("swing")?.value ?? 0.55),
      voiceover_mode: Boolean(document.getElementById("voiceoverMode")?.checked),
      vox_mode: document.getElementById("voxMode")?.value || "auto",
      mix: collectMix(),
      curves: studioState.curves,
      markers: studioState.markers,
      sound_pack: document.getElementById("soundPack")?.value || "organic",
    };
  }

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
      const data = await fetchAssets();
      allInstrumentPacks = (data.assets?.instruments || []).filter((p) => p.category !== "bass");
      refreshHarmonyInstrumentOptions();
    } catch (_) {}
  }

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

    mixer.releaseConnections();

    try {
      const bp = collectBlueprint();
      studioFxRack.setBpm(bp.bpm);
      const data = await generateStudioTrack(bp);

      studioState.trackId = data.track_id;
      studioState.waveform = data.waveform || [];
      studioState.renderedDuration = data.duration_sec || getStudioDuration();
      editor.renderSections(data.sections, data.duration_sec);

      const playerBar = document.getElementById("playerBar");
      if (playerBar) playerBar.hidden = false;

      if (btn) btn.textContent = "Загрузка дорожек...";
      await mixer.loadStems(data.stem_urls);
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

      editor.draw();
      await mixer.play();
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

  function applyBlueprint(bp) {
    if (!bp) return;
    if (bp.bpm) studioFxRack.setBpm(bp.bpm);

    // Сбрасываем старый рендер Студии, чтобы новая карта DJ не смешивалась со старой волной
    studioState.trackId = null;
    studioState.waveform = [];
    studioState.renderedDuration = 0;
    editor.renderSections([], 0);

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
          if (el.type === "range" && id === "duration") el.step = "5";
          if (el.min !== "" && v < Number(el.min)) el.min = String(v);
          if (el.max !== "" && v > Number(el.max)) el.max = String(v);
        }
        el.value = String(v);
      }

      el.dispatchEvent(new Event("input", { bubbles: true }));
      el.dispatchEvent(new Event("change", { bubbles: true }));
    };

    setControl("mood", bp.mood);
    setControl("soundPack", bp.sound_pack || "organic");
    refreshHarmonyInstrumentOptions(bp.harmony_instrument || "auto");
    setControl("harmonyInstrument", bp.harmony_instrument || "auto");
    setControl("bpm", bp.bpm, " BPM");
    setControl("seed", bp.seed);
    setControl("duration", bp.duration_sec, "с");
    setControl("ambience", bp.ambience);
    setControl("voxMode", bp.vox_mode);
    setControl("tapeAge", bp.tape_age);
    setControl("swing", bp.swing);

    const voEl = document.getElementById("voiceoverMode");
    if (voEl) voEl.checked = Boolean(bp.voiceover_mode);

    if (bp.mix) {
      for (const name of STEM_NAMES) {
        if (typeof bp.mix[name] === "number") {
          studioState.mix[name] = bp.mix[name];
          studioState.muted[name] = bp.mix[name] <= 0.001;
        }
      }
      syncMixUI();
    }

    if (bp.curves) {
      const srcDrums = bp.curves.drums || bp.curves.beat;
      if (Array.isArray(srcDrums) && srcDrums.length >= 2) {
        studioState.curves.drums = srcDrums.map((p) => ({
          t: Number(p.t ?? p.x ?? 0),
          v: Number(p.v ?? p.y ?? 0.5),
        }));
      }
      for (const k of ["harmony", "melody", "depth"]) {
        if (Array.isArray(bp.curves[k]) && bp.curves[k].length >= 2) {
          studioState.curves[k] = bp.curves[k].map((p) => ({
            t: Number(p.t ?? p.x ?? 0),
            v: Number(p.v ?? p.y ?? 0.5),
          }));
        }
      }
    }

    studioState.markers = Array.isArray(bp.markers)
      ? bp.markers.map((m) => ({ ...m }))
      : [];

    // Явно показываем в селекте пресетов, что на холсте карта из DJ
    const presetEl = document.getElementById("presetSelect");
    if (presetEl) {
      let opt = presetEl.querySelector('option[value="dj_import"]');
      if (!opt) {
        opt = document.createElement("option");
        opt.value = "dj_import";
        presetEl.prepend(opt);
      }
      opt.textContent = `Карта из DJ (Seed ${bp.seed ?? "?"})`;
      presetEl.value = "dj_import";
    }

    editor.showNotice(
      `Загружена карта из DJ: Seed ${bp.seed ?? "?"} • ${studioState.markers.length} марк.`
    );
    editor.resize();
    requestAnimationFrame(() => editor.resize());
  }

  // ==================== ОБРАБОТЧИКИ UI СТУДИИ ====================

  document.querySelectorAll("#layerTabs .tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#layerTabs .tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      studioState.activeLayer = btn.dataset.layer;
      editor.draw();
    });
  });

  document.querySelectorAll("#toolModes .mode").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#toolModes .mode").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      studioState.tool = btn.dataset.tool;
    });
  });

  document.getElementById("presetSelect")?.addEventListener("change", (e) => {
    if (e.target.value === "dj_import") return;
    editor.applyPreset(e.target.value);
  });
  document.getElementById("btnRandomMap")?.addEventListener("click", () => editor.generateRandomMap());

  document.getElementById("btnReroll")?.addEventListener("click", () => {
    const seedEl = document.getElementById("seed");
    if (seedEl) seedEl.value = String(Math.floor(Math.random() * 999999));
  });

  document.getElementById("btnGenerate")?.addEventListener("click", () => generate(false));
  document.getElementById("btnRerollGen")?.addEventListener("click", () => generate(true));

  document.getElementById("duration")?.addEventListener("input", (e) => {
    const valEl = document.getElementById("valDuration");
    if (valEl) valEl.textContent = fmtTime(Number(e.target.value));
    if (!studioState.renderedDuration) editor.draw();
  });

  document.getElementById("tapeAge")?.addEventListener("input", (e) => {
    const valEl = document.getElementById("valTape");
    if (valEl) valEl.textContent = `${Math.round(Number(e.target.value) * 100)}%`;
  });

  document.getElementById("swing")?.addEventListener("input", (e) => {
    const valEl = document.getElementById("valSwing");
    if (valEl) valEl.textContent = `${Math.round(Number(e.target.value) * 100)}%`;
  });

  document.getElementById("soundPack")?.addEventListener("change", () => {
    refreshHarmonyInstrumentOptions();
  });

  const studioBpmEl = document.getElementById("bpm");
  if (studioBpmEl) {
    studioFxRack.setBpm(parseFloat(studioBpmEl.value));
    studioBpmEl.addEventListener("change", () => studioFxRack.setBpm(parseFloat(studioBpmEl.value)));
  }

  document.getElementById("btnPlayPause")?.addEventListener("click", () => {
    if (mixer.playing) mixer.pause();
    else mixer.play();
  });

  const seekBarEl = document.getElementById("seekBar");
  if (seekBarEl) {
    seekBarEl.addEventListener("mousedown", () => {
      studioState.seeking = true;
    });
    seekBarEl.addEventListener(
      "touchstart",
      () => {
        studioState.seeking = true;
      },
      { passive: true }
    );
    seekBarEl.addEventListener("input", () => {
      const dur = mixer.getDuration();
      const curEl = document.getElementById("timeCurrent");
      if (dur > 0 && curEl) {
        curEl.textContent = fmtTime((Number(seekBarEl.value) / 1000) * dur);
      }
    });
    const finishSeek = () => {
      const dur = mixer.getDuration();
      if (dur > 0) mixer.seek((Number(seekBarEl.value) / 1000) * dur);
      studioState.seeking = false;
    };
    seekBarEl.addEventListener("change", finishSeek);
    seekBarEl.addEventListener("mouseup", () => {
      studioState.seeking = false;
    });
  }

  for (const name of STEM_NAMES) {
    const [inpId] = MIX_INPUTS[name];
    document.getElementById(inpId)?.addEventListener("input", (e) => {
      studioState.mix[name] = Number(e.target.value);
      syncMixUI();
      mixer.applyAllGains();
      updateDownloadLinks();
    });

    document.querySelector(`.mute-btn[data-mute="${name}"]`)?.addEventListener("click", () => {
      studioState.muted[name] = !studioState.muted[name];
      syncMixUI();
      mixer.applyAllGains();
      updateDownloadLinks();
    });
  }

  document.getElementById("btnResetMix")?.addEventListener("click", () => {
    studioState.mix = { ...DEFAULT_MIX };
    for (const name of STEM_NAMES) studioState.muted[name] = false;
    syncMixUI();
    mixer.applyAllGains();
    updateDownloadLinks();
  });

  // Общая громкость и Mute Студии
  const volEl = document.getElementById("studioVolume");
  const valEl = document.getElementById("valStudioVolume");
  const muteEl = document.getElementById("btnStudioMute");

  const syncStudioVolUI = () => {
    if (!valEl || !muteEl) return;
    const pct = Math.round(mixer.masterVolume * 100);
    valEl.textContent = mixer.masterMuted ? "0%" : `${pct}%`;
    muteEl.textContent = mixer.masterMuted || pct === 0 ? "🔇" : pct < 45 ? "🔉" : "🔊";
  };

  volEl?.addEventListener("input", (e) => {
    mixer.setMasterVolume(parseFloat(e.target.value));
    syncStudioVolUI();
  });

  muteEl?.addEventListener("click", () => {
    mixer.toggleMasterMute();
    syncStudioVolUI();
  });
  syncStudioVolUI();

  // Экспорт и импорт JSON Blueprint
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
      applyBlueprint(bp);
    } catch (err) {
      alert("Некорректный JSON: " + err.message);
    } finally {
      e.target.value = "";
    }
  });

  function animLoop() {
    if (mixer.playing) {
      mixer.syncCheck();
      updateTransportUI();
      editor.draw();
    }
    requestAnimationFrame(animLoop);
  }

  window.addEventListener("resize", () => editor.resize());

  syncMixUI();
  editor.applyPreset("arc");
  loadAvailableInstruments();
  editor.resize();
  requestAnimationFrame(animLoop);

  return {
    applyBlueprint,
    clearFx: () => studioFxRack.clearAll(),
    redraw: () => editor.draw(),
    resize: () => editor.resize(),
    pauseIfPlaying: () => {
      if (mixer.playing) mixer.pause();
    },
  };
}
