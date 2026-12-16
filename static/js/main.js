/**
 * Точка входа фронтенда LoFi Forge v2 (ES Modules, 0 глобальных window.*).
 * Связывает темы, переключение режимов DJ / Студия (Авто / Ручной) и перенос Blueprint.
 */

import { initDJ } from "./dj/dj_ui.js";
import { initStudio } from "./studio/studio_ui.js";

const djView = document.getElementById("djView");
const studioView = document.getElementById("studioView");

const btnTheme = document.getElementById("btnThemeToggle");
const themeIcon = document.getElementById("themeIcon");
const themeLabel = document.getElementById("themeLabel");

const studio = initStudio();

let dj = null;

function setMainMode(mode) {
  document.querySelectorAll(".mode-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.mainMode === mode);
  });
  const isDJ = mode === "dj";
  djView.hidden = !isDJ;
  studioView.hidden = isDJ;

  if (!isDJ) {
    dj?.pauseIfPlaying();
  } else {
    studio.pauseIfPlaying();
  }

  requestAnimationFrame(() => {
    dj?.resize();
    studio.resize();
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
    requestAnimationFrame(() => studio.resize());
  }
  if (sub === "auto") {
    studio.clearFx();
  }
}

dj = initDJ({
  onOpenInStudio: (bp) => {
    setMainMode("studio");
    setStudioSubMode("manual");
    studio.applyBlueprint(bp);
    requestAnimationFrame(() => studio.resize());
  },
});

function applyTheme(theme) {
  const t = theme === "light" ? "light" : "dark";
  document.documentElement.dataset.theme = t;
  localStorage.setItem("lofi_theme", t);
  if (themeIcon) themeIcon.textContent = t === "light" ? "🌙" : "☀️";
  if (themeLabel) themeLabel.textContent = t === "light" ? "Тёмная" : "Светлая";
  studio.redraw();
}

applyTheme(document.documentElement.dataset.theme || localStorage.getItem("lofi_theme") || "dark");
btnTheme?.addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
  applyTheme(next);
});

document.querySelectorAll(".mode-tab").forEach((btn) => {
  btn.addEventListener("click", () => setMainMode(btn.dataset.mainMode));
});

document.querySelectorAll(".sub-tab").forEach((btn) => {
  btn.addEventListener("click", () => setStudioSubMode(btn.dataset.studioMode));
});

setMainMode("dj");
