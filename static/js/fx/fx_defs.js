/**
 * Конфигурация 6 Live FX эффектов и процедурные DSP-таблицы (лампа, реверб IR, виниловый треск).
 */

export const FX_DEFS = [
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

export const DUB_WHOLE_MOODS = new Set(["dreamy", "night", "tokyo", "dawn", "rainy", "cyber"]);
export const CRACKLE_WHOLE_MOODS = new Set(["vintage", "autumn", "coffee", "warm"]);

export function makeTubeCurve(drive = 2.2, bias = 0.1, samples = 1024) {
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

export function makeWarmReverbIR(ctx, durationSec = 2.5) {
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

export function makeVinylCrackleBuffer(ctx, durationSec = 12.0) {
  const sr = ctx.sampleRate;
  const len = Math.floor(sr * durationSec);
  const buf = ctx.createBuffer(2, len, sr);
  const L = buf.getChannelData(0);
  const R = buf.getChannelData(1);

  let pL = 0;
  let pR = 0;
  for (let i = 0; i < len; i++) {
    pL = pL * 0.88 + (Math.random() * 2 - 1) * 0.12;
    pR = pR * 0.88 + (Math.random() * 2 - 1) * 0.12;
    L[i] = pL * 0.022;
    R[i] = pR * 0.022;
  }

  const numDust = Math.floor(durationSec * 22);
  for (let k = 0; k < numDust; k++) {
    const pos = Math.floor(Math.random() * (len - 200));
    const amp = (0.06 + 0.24 * Math.pow(Math.random(), 2.6)) * (Math.random() < 0.5 ? 1 : -1);
    const decaySamples = Math.floor(sr * (0.0005 + Math.random() * 0.0014));
    const pan = Math.random();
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

  const numPops = Math.max(4, Math.floor(durationSec * 0.55));
  for (let k = 0; k < numPops; k++) {
    const pos = Math.floor(Math.random() * (len - 400));
    const amp = (0.2 + 0.26 * Math.random()) * (Math.random() < 0.5 ? 1 : -1);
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

  const xf = Math.min(Math.floor(sr * 0.06), Math.floor(len / 8));
  for (let i = 0; i < xf; i++) {
    const a = i / xf;
    L[i] = L[i] * a + L[len - xf + i] * (1 - a);
    R[i] = R[i] * a + R[len - xf + i] * (1 - a);
  }
  return buf;
}
