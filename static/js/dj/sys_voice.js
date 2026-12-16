/**
 * Контроллер винтажного системного радио-голоса (озвучка статусов + предпрослушивание).
 */

import { fetchVoiceList, voiceCueUrl } from "../api.js";

export class SysVoiceController {
  constructor(deck) {
    this.deck = deck;
    this.enabled = localStorage.getItem("lofi_sys_voice") !== "off";
    this.audio = new Audio();
    this.btn = document.getElementById("btnDjSysVoice");

    this.btn?.addEventListener("click", () => {
      this.enabled = !this.enabled;
      localStorage.setItem("lofi_sys_voice", this.enabled ? "on" : "off");
      this._syncButton();
    });
    this._syncButton();
    this._loadCueButtons();
  }

  _syncButton() {
    if (!this.btn) return;
    this.btn.textContent = this.enabled ? "📻 Радио-голос: Вкл" : "📻 Радио-голос: Выкл";
  }

  play(cueId, force = false) {
    if (!force && (!this.enabled || this.deck.muted)) return;
    this.audio.pause();
    this.audio.src = voiceCueUrl(cueId);
    this.audio.volume = Math.max(0.15, Math.min(1.0, this.deck.volume * 0.85));
    this.audio.play().catch(() => {});
  }

  async _loadCueButtons() {
    try {
      const data = await fetchVoiceList();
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
        b.addEventListener("click", () => this.play(cue.id, true));
        list.appendChild(b);
      });
    } catch (_) {}
  }
}
