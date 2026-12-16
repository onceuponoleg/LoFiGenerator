/**
 * Музыкальный авто-дирижёр Live FX для DJ:
 * строит гармоничный план эффектов с привязкой к тактам, маркерам (breath/shift) и настроению.
 */

import { randRange, snapToBar } from "../utils.js";
import { CRACKLE_WHOLE_MOODS, DUB_WHOLE_MOODS } from "./fx_defs.js";

function makeEpisodeTiming(id, startRaw, barSec, safeEnd, suffix) {
  const startSec = snapToBar(startRaw, barSec, 14, Math.max(16, safeEnd - 10));
  if (id === "dub") {
    const dur = snapToBar(randRange(16, 28), barSec, 14, 30);
    return {
      id,
      startSec,
      endSec: Math.min(safeEnd, startSec + dur),
      fadeInSec: randRange(3.2, 4.4),
      fadeOutSec: randRange(4.0, 5.2),
      scale: randRange(0.68, 0.9),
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
      scale: randRange(0.68, 0.9),
      wholeTrack: false,
      label: `Волны плёнки ${suffix}`,
    };
  }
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

export function buildAutoFxPlan(trackObj, { crossfadeSec = 6.5, fallbackBpm = 74 } = {}) {
  const bp = trackObj?.blueprint || {};
  const sum = trackObj?.summary || {};
  const dur = Number(trackObj?.duration_sec || bp.duration_sec || 150);
  const bpm = Number(bp.bpm || sum.bpm || fallbackBpm || 74);
  const mood = String(bp.mood || sum.mood || "rainy");
  const barSec = (60 / Math.max(55, Math.min(130, bpm))) * 4;
  const safeEnd = Math.max(24, dur - Number(crossfadeSec) - 4.5);

  if (dur < 55) return [];

  // ~18% треков оставляем полностью чистыми
  if (Math.random() < 0.18) return [];

  const plan = [];
  const blockedRanges = [];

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

  let hasWholeDub = false;
  let hasWholeCrackle = false;

  // 1. Фоновый эффект на весь трек (Космо-эхо или Треск иглы)
  const dubWholeChance = DUB_WHOLE_MOODS.has(mood) ? 0.28 : 0.14;
  const crackleWholeChance = CRACKLE_WHOLE_MOODS.has(mood) ? 0.24 : 0.1;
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

  // 2. Вступительный фильтр на интро (~34%)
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
        scale: introKind === "radio" ? randRange(0.75, 0.92) : randRange(0.7, 0.88),
        wholeTrack: false,
        label: introKind === "radio" ? "Радио-интро" : introKind === "underwater" ? "Подводное интро" : "Винил-интро",
      });
    }
  }

  // 3. Эпизоды по музыкальным маркерам (breath / shift)
  const markers = Array.isArray(bp.markers) ? bp.markers : [];
  const breathMarker = markers.find((m) => m.type === "breath");
  const shiftMarker = markers.find((m) => m.type === "shift");

  if (breathMarker) {
    const tBreath = Number(breathMarker.t) * dur;
    if (tBreath > 24 && tBreath < safeEnd - 14) {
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
        addEpisode(makeEpisodeTiming(chosen, tBreath - 1.2, barSec, safeEnd, "на выдохе"));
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
      addEpisode(makeEpisodeTiming(chosen, tShift - 0.8, barSec, safeEnd, "на смене"));
    }
  }

  // 4. Запасная волна по сетке тактов, если маркеров не выпало
  const episodesCount = plan.filter((p) => !p.wholeTrack).length;
  if (episodesCount === 0 && !hasWholeDub) {
    const anchor = snapToBar(dur * randRange(0.36, 0.56), barSec, 24, safeEnd - 16);
    const pool = hasWholeCrackle
      ? ["dub", "underwater", "wobble", "radio"]
      : ["dub", "underwater", "wobble", "crackle", "radio"];
    const chosen = pool[Math.floor(Math.random() * pool.length)];
    addEpisode(makeEpisodeTiming(chosen, anchor, barSec, safeEnd, "в потоке"));
  }

  return plan.sort((a, b) => a.startSec - b.startSec);
}
