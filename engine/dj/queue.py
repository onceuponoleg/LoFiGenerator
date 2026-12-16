from __future__ import annotations

import json
import random
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import soundfile as sf

from .. import sys_voice
from ..composer import compose
from ..fx import render_balanced_master
from ..renderer import inspect_assets, render
from ..schema import Blueprint
from .arrangements import DJ_ARC_NAMES, _build_dj_arrangement
from .models import DRIFT_RING, MOOD_PROFILES, DJSettings, DJSettingsRequest, DJTrack


class DJEngine:
    def __init__(self, cache_dir: Path, favorites_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.favorites_dir = favorites_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.favorites_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._render_lock = threading.Lock()

        self.active: bool = False
        self.settings: DJSettings = DJSettings()
        self.epoch: int = 1
        self.immediate_switch_epoch: int = 0

        self.current_track: DJTrack | None = None
        self.next_track: DJTrack | None = None
        self.rendering_next: bool = False
        self.last_error: str | None = None

        self.history: list[dict[str, Any]] = []
        self._recent_seeds: list[int] = []
        self._recent_keys_packs: list[str] = []
        self._last_mood: str = "rainy"
        self._last_bpm: int | None = None

        self._harmony_bag: list[str] = []
        self._arc_bag: list[str] = []
        self._last_arc: str | None = None
        self._last_harmony_pack: str | None = None
        self._last_duration: int | None = None

        self._worker = threading.Thread(target=self._worker_loop, name="LoFi-DJ-Worker", daemon=True)
        self._worker.start()

    # -------------------- Музыкальный планировщик --------------------

    def _choose_next_blueprint(self, settings: DJSettings) -> Blueprint:
        rng = random.Random()

        # 1. Выбор настроения (фиксированное или плавный Auto Drift)
        if settings.mood == "drift":
            if self._last_mood in DRIFT_RING:
                idx = DRIFT_RING.index(self._last_mood)
                step = rng.choice([0, 1, 1, -1])
                chosen_mood = DRIFT_RING[(idx + step) % len(DRIFT_RING)]
            else:
                chosen_mood = rng.choice(DRIFT_RING)
        else:
            chosen_mood = settings.mood

        profile = MOOD_PROFILES.get(chosen_mood, {"bpm": (70, 78), "swing": 0.55})
        lo_bpm, hi_bpm = profile["bpm"]

        # 2. Плавный дрейф темпа (максимум ±3 BPM от прошлого трека, если близко к диапазону)
        if self._last_bpm is not None and (lo_bpm - 4 <= self._last_bpm <= hi_bpm + 4):
            cand_lo = max(lo_bpm, self._last_bpm - 3)
            cand_hi = min(hi_bpm, self._last_bpm + 3)
            bpm = rng.randint(cand_lo, max(cand_lo, cand_hi))
        else:
            bpm = rng.randint(lo_bpm, hi_bpm)

        # 3. Уникальный Seed
        seed = rng.randint(1000, 999_999)
        while seed in self._recent_seeds:
            seed = rng.randint(1000, 999_999)

        # 4. Равномерная ротация паков гармонии с учётом режима sound_pack
        harmony_inst = "auto"
        try:
            assets = inspect_assets()
            all_harmony = [
                p["id"] for p in assets.get("instruments", [])
                if p.get("category") in ("felt_piano", "rhodes", "guitar")
            ]
            if settings.sound_pack == "chiptune":
                filtered = [p for p in all_harmony if p.split("/")[-1].startswith("chip_")]
                all_harmony = filtered or all_harmony
            elif settings.sound_pack == "organic" or (
                settings.sound_pack == "auto" and chosen_mood not in ("cyber", "tokyo")
            ):
                filtered = [p for p in all_harmony if not p.split("/")[-1].startswith("chip_")]
                all_harmony = filtered or all_harmony

            if all_harmony:
                self._harmony_bag = [p for p in self._harmony_bag if p in all_harmony]
                if not self._harmony_bag:
                    self._harmony_bag = list(all_harmony)
                    rng.shuffle(self._harmony_bag)
                    if len(self._harmony_bag) >= 2 and self._harmony_bag[0] == self._last_harmony_pack:
                        self._harmony_bag.append(self._harmony_bag.pop(0))
                harmony_inst = self._harmony_bag.pop(0)
                self._last_harmony_pack = harmony_inst
        except Exception:
            harmony_inst = "auto"

        # 5. Естественный разброс длительности треков (от ~1:45 до ~3:35, не повторяя прошлую подряд)
        d_lo = min(settings.duration_min_sec, settings.duration_max_sec)
        d_hi = max(settings.duration_min_sec, settings.duration_max_sec)
        duration_sec = rng.randrange(d_lo, d_hi + 1, 5) if d_hi > d_lo else d_lo
        if self._last_duration is not None and (d_hi - d_lo) >= 30:
            for _ in range(5):
                if abs(duration_sec - self._last_duration) >= 20:
                    break
                duration_sec = rng.randrange(d_lo, d_hi + 1, 5)
        self._last_duration = duration_sec

        # 6. Сборка Blueprint с разнообразной драматургией (Shuffle Bag из 6 архетипов)
        if not self._arc_bag:
            self._arc_bag = list(DJ_ARC_NAMES)
            rng.shuffle(self._arc_bag)
            if len(self._arc_bag) >= 2 and self._arc_bag[0] == self._last_arc:
                self._arc_bag.append(self._arc_bag.pop(0))
        arc_name = self._arc_bag.pop(0)
        self._last_arc = arc_name

        curves_dict, markers_list = _build_dj_arrangement(settings.energy, rng, arc_name)
        bp_payload: dict[str, Any] = {
            "duration_sec": duration_sec,
            "bpm": bpm,
            "seed": seed,
            "mood": chosen_mood,
            "harmony_instrument": harmony_inst,
            "ambience": settings.ambience,
            "tape_age": settings.tape_age,
            "swing": round(max(0.25, min(0.85, profile["swing"] + rng.uniform(-0.06, 0.06))), 2),
            "voiceover_mode": False,
            "vox_mode": settings.vox_mode,
            "sound_pack": settings.sound_pack,
            "curves": curves_dict,
            "markers": markers_list,
        }
        return Blueprint.model_validate(bp_payload)

    def _render_single_track(self, settings: DJSettings, epoch: int) -> DJTrack:
        with self._render_lock:
            t0 = time.perf_counter()
            bp = self._choose_next_blueprint(settings)
            comp = compose(bp)
            stems = render(comp, bp)
            master_audio, ambience_used = render_balanced_master(stems, bp, comp)

            stamp = int(time.time())
            track_id = f"dj_{bp.mood}_s{bp.seed}_{bp.bpm}bpm_{stamp}"
            wav_path = self.cache_dir / f"{track_id}.wav"
            passport_path = self.cache_dir / f"{track_id}.passport.json"

            sf.write(wav_path, master_audio, stems.sr, subtype="PCM_16")

            duration_sec = round(len(master_audio) / stems.sr, 2)
            elapsed = round(time.perf_counter() - t0, 2)
            created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            passport = {
                "track_id": track_id,
                "created_at": created_at,
                "source": "dj",
                "summary": {
                    "mood": bp.mood,
                    "bpm": bp.bpm,
                    "seed": bp.seed,
                    "duration_sec": duration_sec,
                    "energy": settings.energy,
                    "key": comp.meta.get("key", ""),
                    "drum_style": comp.meta.get("drum_style", ""),
                    "comping_style": comp.meta.get("comping_style", ""),
                    "progression": comp.meta.get("prog_a", ""),
                    "instruments": stems.instruments_used,
                    "drums": stems.custom_drums_used,
                    "ambience": ambience_used,
                },
                "blueprint": bp.model_dump(),
            }
            passport_path.write_text(
                json.dumps(passport, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            # Обновляем память анти-повторов
            self._last_mood = bp.mood
            self._last_bpm = bp.bpm
            self._recent_seeds = (self._recent_seeds + [bp.seed])[-12:]
            if bp.harmony_instrument != "auto":
                self._recent_keys_packs = (self._recent_keys_packs + [bp.harmony_instrument])[-6:]

            print(
                f"[DJ] rendered {track_id} in {elapsed:.2f}s "
                f"(epoch={epoch}, key={comp.meta.get('key', '?')}, bpm={bp.bpm})"
            )

            return DJTrack(
                track_id=track_id,
                epoch=epoch,
                wav_path=wav_path,
                passport_path=passport_path,
                duration_sec=duration_sec,
                render_time_sec=elapsed,
                blueprint=bp,
                passport=passport,
                created_at=created_at,
            )

    def _cleanup_cache(self) -> None:
        keep_ids = set()
        if self.current_track:
            keep_ids.add(self.current_track.track_id)
        if self.next_track:
            keep_ids.add(self.next_track.track_id)

        wavs = sorted(self.cache_dir.glob("dj_*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
        for p in wavs[6:]:
            tid = p.stem
            if tid in keep_ids:
                continue
            p.unlink(missing_ok=True)
            (self.cache_dir / f"{tid}.passport.json").unlink(missing_ok=True)

    # -------------------- Фоновый воркер --------------------

    def _worker_loop(self) -> None:
        while True:
            self._wake.wait(timeout=2.0)
            self._wake.clear()

            while True:
                with self._lock:
                    need_next = (
                        self.active
                        and self.current_track is not None
                        and (self.next_track is None or self.next_track.epoch != self.epoch)
                    )
                    if not need_next:
                        self.rendering_next = False
                        break
                    self.rendering_next = True
                    target_settings = self.settings.model_copy()
                    target_epoch = self.epoch

                try:
                    track = self._render_single_track(target_settings, target_epoch)
                except Exception as exc:
                    with self._lock:
                        self.rendering_next = False
                        self.last_error = str(exc)
                    sys_voice.speak_local("engine_error")
                    print(f"[DJ] background render error: {exc}")
                    time.sleep(1.5)
                    break

                with self._lock:
                    self.rendering_next = False
                    if target_epoch == self.epoch and self.active:
                        self.next_track = track
                        self.last_error = None
                        self._cleanup_cache()
                    else:
                        # Настройки сменились во время рендера — удаляем устаревший трек и крутим цикл ещё раз
                        track.wav_path.unlink(missing_ok=True)
                        track.passport_path.unlink(missing_ok=True)

    # -------------------- Публичное API --------------------

    def _serialize_track(self, t: DJTrack | None) -> dict[str, Any] | None:
        if t is None:
            return None
        return {
            "track_id": t.track_id,
            "epoch": t.epoch,
            "audio_url": f"/api/dj/audio/{t.track_id}",
            "duration_sec": t.duration_sec,
            "render_time_sec": t.render_time_sec,
            "created_at": t.created_at,
            "summary": t.passport["summary"],
            "blueprint": t.passport["blueprint"],
        }

    def start(self, settings: DJSettings) -> dict[str, Any]:
        with self._lock:
            self.settings = settings.model_copy()
            self.active = True
            self.epoch += 1
            self.immediate_switch_epoch = 0
            cur_epoch = self.epoch
            need_first = self.current_track is None

        if need_first:
            first = self._render_single_track(settings, cur_epoch)
            with self._lock:
                self.current_track = first
                self.next_track = None
                self.history = [self._serialize_track(first)]
        else:
            with self._lock:
                self.next_track = None

        self._wake.set()
        return self.get_state()

    def update_settings(self, req: DJSettingsRequest) -> dict[str, Any]:
        with self._lock:
            self.settings = DJSettings(**req.model_dump(exclude={"immediate"}))
            self.epoch += 1
            # Сбрасываем старый пререндер, чтобы следующий трек вышел уже в новом настроении
            self.next_track = None
            if req.immediate:
                self.immediate_switch_epoch = self.epoch
            else:
                self.immediate_switch_epoch = 0
        self._wake.set()
        return self.get_state()

    def advance(self) -> dict[str, Any]:
        """Переключает поток на следующий трек (из буфера или рендерит сразу) и запускает пререндер N+2."""
        # Если фон прямо сейчас дорендеривает трек — ждём его (обычно 1–4с)
        wait_deadline = time.perf_counter() + 25.0
        while True:
            with self._lock:
                if self.next_track is not None:
                    promoted = self.next_track
                    self.current_track = promoted
                    self.next_track = None
                    if self.immediate_switch_epoch == promoted.epoch:
                        self.immediate_switch_epoch = 0
                    self.history = ([self._serialize_track(promoted)] + self.history)[:8]
                    break
                is_busy = self.rendering_next
                cur_settings = self.settings.model_copy()
                cur_epoch = self.epoch

            if not is_busy or time.perf_counter() > wait_deadline:
                promoted = self._render_single_track(cur_settings, cur_epoch)
                with self._lock:
                    self.current_track = promoted
                    self.next_track = None
                    self.immediate_switch_epoch = 0
                    self.history = ([self._serialize_track(promoted)] + self.history)[:8]
                break
            time.sleep(0.15)

        self._wake.set()
        return self.get_state()

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            next_ready = self.next_track is not None and self.next_track.epoch == self.epoch
            next_status = "ready" if next_ready else ("rendering" if self.rendering_next else "idle")
            immediate_ready = (
                self.immediate_switch_epoch > 0
                and self.next_track is not None
                and self.next_track.epoch == self.immediate_switch_epoch
            )
            next_preview = None
            if next_ready and self.next_track is not None:
                s = self.next_track.passport["summary"]
                next_preview = {
                    "track_id": self.next_track.track_id,
                    "mood": s["mood"],
                    "bpm": s["bpm"],
                    "key": s["key"],
                    "seed": s["seed"],
                }

            return {
                "active": self.active,
                "epoch": self.epoch,
                "settings": self.settings.model_dump(),
                "current": self._serialize_track(self.current_track),
                "next_status": next_status,
                "next_preview": next_preview,
                "immediate_pending": self.immediate_switch_epoch > 0 and not immediate_ready,
                "immediate_ready": immediate_ready,
                "last_error": self.last_error,
                "history": self.history[:5],
            }

    def get_track_wav(self, track_id: str) -> Path | None:
        safe_id = Path(track_id).name
        p = (self.cache_dir / f"{safe_id}.wav").resolve()
        if p.exists() and p.parent == self.cache_dir.resolve():
            return p
        fav = (self.favorites_dir / f"{safe_id}.wav").resolve()
        if fav.exists() and fav.parent == self.favorites_dir.resolve():
            return fav
        return None

    def save_favorite(self, track_id: str) -> dict[str, str]:
        safe_id = Path(track_id).name
        src_wav = self.cache_dir / f"{safe_id}.wav"
        src_pass = self.cache_dir / f"{safe_id}.passport.json"
        if not src_wav.exists():
            raise FileNotFoundError(f"Трек {safe_id} не найден в кэше DJ")

        dst_wav = self.favorites_dir / f"{safe_id}.wav"
        dst_pass = self.favorites_dir / f"{safe_id}.passport.json"
        shutil.copy2(src_wav, dst_wav)
        if src_pass.exists():
            shutil.copy2(src_pass, dst_pass)

        return {
            "track_id": safe_id,
            "wav_file": str(dst_wav.relative_to(self.favorites_dir.parent)),
            "passport_file": str(dst_pass.relative_to(self.favorites_dir.parent)),
        }
