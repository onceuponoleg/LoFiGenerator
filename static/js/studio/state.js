/**
 * Состояние, константы и пресеты режима Студии.
 */

export const STEM_NAMES = ["drums", "bass", "harmony", "lead", "ambience", "texture", "vox"];

export const DEFAULT_MIX = {
  drums: 0.85,
  bass: 1.05,
  harmony: 1.0,
  lead: 0.9,
  ambience: 0.65,
  texture: 0.55,
  vox: 0.7,
};

export const MIX_INPUTS = {
  drums: ["mixDrums", "valMixDrums"],
  bass: ["mixBass", "valMixBass"],
  harmony: ["mixHarmony", "valMixHarmony"],
  lead: ["mixLead", "valMixLead"],
  ambience: ["mixAmbience", "valMixAmbience"],
  texture: ["mixTexture", "valMixTexture"],
  vox: ["mixVox", "valMixVox"],
};

export const PAD = { top: 32, right: 20, bottom: 22, left: 44 };

export const PRESETS = {
  arc: {
    voiceover: false,
    curves: {
      drums: [
        { t: 0, v: 0.08 }, { t: 0.14, v: 0.58 }, { t: 0.48, v: 0.8 },
        { t: 0.62, v: 0.22 }, { t: 0.78, v: 0.76 }, { t: 1, v: 0.08 },
      ],
      harmony: [
        { t: 0, v: 0.42 }, { t: 0.2, v: 0.76 }, { t: 0.55, v: 0.82 },
        { t: 0.82, v: 0.74 }, { t: 1, v: 0.34 },
      ],
      melody: [
        { t: 0, v: 0.08 }, { t: 0.26, v: 0.52 }, { t: 0.52, v: 0.72 },
        { t: 0.65, v: 0.18 }, { t: 0.84, v: 0.6 }, { t: 1, v: 0.08 },
      ],
      depth: [
        { t: 0, v: 0.28 }, { t: 0.22, v: 0.6 }, { t: 0.52, v: 0.78 },
        { t: 0.64, v: 0.32 }, { t: 0.8, v: 0.68 }, { t: 1, v: 0.24 },
      ],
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
      drums: [
        { t: 0, v: 0.12 }, { t: 0.25, v: 0.66 }, { t: 0.5, v: 0.3 },
        { t: 0.75, v: 0.72 }, { t: 1, v: 0.1 },
      ],
      harmony: [
        { t: 0, v: 0.5 }, { t: 0.3, v: 0.74 }, { t: 0.6, v: 0.68 },
        { t: 0.85, v: 0.76 }, { t: 1, v: 0.4 },
      ],
      melody: [
        { t: 0, v: 0.1 }, { t: 0.28, v: 0.55 }, { t: 0.52, v: 0.22 },
        { t: 0.78, v: 0.62 }, { t: 1, v: 0.1 },
      ],
      depth: [
        { t: 0, v: 0.34 }, { t: 0.3, v: 0.64 }, { t: 0.52, v: 0.36 },
        { t: 0.78, v: 0.66 }, { t: 1, v: 0.3 },
      ],
    },
    markers: [
      { t: 0.5, type: "breath" },
      { t: 0.74, type: "shift" },
    ],
  },
  voice: {
    voiceover: true,
    curves: {
      drums: [
        { t: 0, v: 0.1 }, { t: 0.15, v: 0.46 }, { t: 0.55, v: 0.52 },
        { t: 0.85, v: 0.44 }, { t: 1, v: 0.08 },
      ],
      harmony: [
        { t: 0, v: 0.44 }, { t: 0.2, v: 0.62 }, { t: 0.8, v: 0.6 }, { t: 1, v: 0.36 },
      ],
      melody: [
        { t: 0, v: 0.06 }, { t: 0.3, v: 0.24 }, { t: 0.7, v: 0.26 }, { t: 1, v: 0.06 },
      ],
      depth: [
        { t: 0, v: 0.26 }, { t: 0.25, v: 0.42 }, { t: 0.75, v: 0.4 }, { t: 1, v: 0.24 },
      ],
    },
    markers: [{ t: 0.55, type: "shift" }],
  },
  chill: {
    voiceover: false,
    curves: {
      drums: [
        { t: 0, v: 0.12 }, { t: 0.16, v: 0.54 }, { t: 0.84, v: 0.54 }, { t: 1, v: 0.1 },
      ],
      harmony: [
        { t: 0, v: 0.52 }, { t: 0.2, v: 0.72 }, { t: 0.82, v: 0.7 }, { t: 1, v: 0.42 },
      ],
      melody: [
        { t: 0, v: 0.1 }, { t: 0.25, v: 0.46 }, { t: 0.78, v: 0.44 }, { t: 1, v: 0.1 },
      ],
      depth: [
        { t: 0, v: 0.34 }, { t: 0.25, v: 0.54 }, { t: 0.78, v: 0.52 }, { t: 1, v: 0.3 },
      ],
    },
    markers: [],
  },
};

export const studioState = {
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

export function getStudioDuration() {
  const raw = Number(document.getElementById("duration")?.value);
  return Number.isFinite(raw) && raw >= 60 ? raw : 180;
}

export function collectMix() {
  const out = {};
  for (const name of STEM_NAMES) {
    out[name] = studioState.muted[name] ? 0.0 : studioState.mix[name];
  }
  return out;
}

export function getMarkerLimits() {
  const dur = studioState.renderedDuration || getStudioDuration();
  const maxCount = Math.max(4, Math.min(8, Math.round(dur / 30)));
  const minGapT = Math.max(0.06, 16 / Math.max(60, dur));
  return { maxCount, minGapT, dur };
}

export function clampMarkerT(t, ignoreIdx = -1) {
  const { minGapT } = getMarkerLimits();
  const clamped = Math.max(0.08, Math.min(0.92, t));
  for (let i = 0; i < studioState.markers.length; i++) {
    if (i === ignoreIdx) continue;
    if (Math.abs(clamped - studioState.markers[i].t) < minGapT) {
      return null;
    }
  }
  return Number(clamped.toFixed(3));
}
