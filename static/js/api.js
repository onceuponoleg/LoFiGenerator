/**
 * Единый слой HTTP-запросов к бэкенду LoFi Forge (/api/*).
 */

async function jsonRequest(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    throw new Error(await res.text());
  }
  return res.json();
}

export function fetchAssets() {
  return jsonRequest("/api/assets");
}

export function generateStudioTrack(blueprint) {
  return jsonRequest("/api/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(blueprint),
  });
}

export function buildDownloadUrl(trackId, fmt, mixLevels) {
  const params = new URLSearchParams({
    fmt,
    drums: mixLevels.drums.toFixed(2),
    bass: mixLevels.bass.toFixed(2),
    harmony: mixLevels.harmony.toFixed(2),
    lead: mixLevels.lead.toFixed(2),
    ambience: mixLevels.ambience.toFixed(2),
    texture: mixLevels.texture.toFixed(2),
    vox: mixLevels.vox.toFixed(2),
  });
  return `/api/download/${encodeURIComponent(trackId)}?${params}`;
}

export function djStart(settings) {
  return jsonRequest("/api/dj/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(settings),
  });
}

export function djGetState() {
  return jsonRequest("/api/dj/state");
}

export function djUpdateSettings(payload) {
  return jsonRequest("/api/dj/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function djNextTrack() {
  return jsonRequest("/api/dj/next", { method: "POST" });
}

export function djSaveFavorite(trackId) {
  return jsonRequest(`/api/dj/save/${encodeURIComponent(trackId)}`, {
    method: "POST",
  });
}

export function fetchVoiceList() {
  return jsonRequest("/api/voice/list");
}

export function voiceCueUrl(cueId) {
  return `/api/voice/${encodeURIComponent(cueId)}`;
}
