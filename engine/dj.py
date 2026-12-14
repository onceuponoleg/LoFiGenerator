from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import random
import shutil
import threading
import time
from typing import Any, Literal

from pydantic import BaseModel, Field
import soundfile as sf

from .composer import compose
from .fx_chain import render_balanced_master
from .renderer import inspect_assets, render
from .schema import AmbienceType, Blueprint, VoxMode

from . import sys_voice

DJMoodType = Literal[
    "drift",
    "rainy",
    "warm",
    "night",
    "dreamy",
    "coffee",
    "forest",
    "tokyo",
    "summer",
    "autumn",
    "cyber",
    "dawn",
    "vintage",
]
EnergyPreset = Literal["chill", "balanced", "groove"]

# Кольцо плавного дрейфа настроений для режима "Auto Drift"
DRIFT_RING: list[str] = [
    "rainy", "coffee", "warm", "summer", "autumn",
    "night", "tokyo", "cyber", "dreamy", "dawn", "forest", "vintage",
]

# Естественные диапазоны BPM и свинга для каждого настроения
MOOD_PROFILES: dict[str, dict[str, Any]] = {
    "rainy":   {"bpm": (68, 76), "swing": 0.56},
    "warm":    {"bpm": (70, 78), "swing": 0.54},
    "night":   {"bpm": (70, 78), "swing": 0.58},
    "dreamy":  {"bpm": (66, 74), "swing": 0.50},
    "coffee":  {"bpm": (72, 80), "swing": 0.60},
    "forest":  {"bpm": (68, 75), "swing": 0.48},
    "tokyo":   {"bpm": (74, 82), "swing": 0.56},
    "summer":  {"bpm": (74, 82), "swing": 0.54},
    "autumn":  {"bpm": (68, 76), "swing": 0.55},
    "cyber":   {"bpm": (74, 83), "swing": 0.52},
    "dawn":    {"bpm": (66, 73), "swing": 0.48},
    "vintage": {"bpm": (75, 84), "swing": 0.64},
}


class DJSettings(BaseModel):
    mood: DJMoodType = "rainy"
    energy: EnergyPreset = "balanced"
    duration_min_sec: int = Field(105, ge=60, le=360)
    duration_max_sec: int = Field(215, ge=90, le=420)
    tape_age: float = Field(0.42, ge=0.0, le=1.0)
    ambience: AmbienceType = "auto"
    vox_mode: VoxMode = "auto"
    crossfade_sec: float = Field(6.5, ge=2.0, le=12.0)


class DJSettingsRequest(DJSettings):
    immediate: bool = False


@dataclass
class DJTrack:
    track_id: str
    epoch: int
    wav_path: Path
    passport_path: Path
    duration_sec: float
    render_time_sec: float
    blueprint: Blueprint
    passport: dict[str, Any]
    created_at: str


def _detect_curve_schema() -> tuple[str, str, str]:
    """Определяет имя первой кривой (drums/beat) и имена координат точек (t/v или x/y)."""
    sample_bp = Blueprint()
    curve_fields = list(sample_bp.curves.model_fields.keys())
    drums_key = "drums" if "drums" in curve_fields else (curve_fields[0] if curve_fields else "drums")

    for field_name in curve_fields:
        pts = getattr(sample_bp.curves, field_name, None)
        if pts and len(pts) > 0:
            d = pts[0].model_dump() if hasattr(pts[0], "model_dump") else dict(pts[0])
            keys = list(d.keys())
            if len(keys) >= 2:
                return drums_key, keys[0], keys[1]
    return drums_key, "t", "v"


_CURVE_DRUMS_KEY, _CURVE_X_KEY, _CURVE_Y_KEY = _detect_curve_schema()


def _build_curves_for_energy(energy: EnergyPreset, rng: random.Random) -> dict[str, list[dict[str, float]]]:
    """Строит плавные DJ-кривые с мягким интро и аутро под бесшовный кроссфейд."""
    k_d, k_x, k_y = _CURVE_DRUMS_KEY, _CURVE_X_KEY, _CURVE_Y_KEY

    def pts(raw: list[tuple[float, float]]) -> list[dict[str, float]]:
        return [{k_x: round(t, 3), k_y: round(max(0.05, min(0.98, v)), 3)} for t, v in raw]

    j = lambda spread: rng.uniform(-spread, spread)

    if energy == "chill":
        return {
            k_d:       pts([(0.0, 0.12), (0.14, 0.42), (0.48, 0.48 + j(0.06)), (0.65, 0.18), (0.82, 0.44), (1.0, 0.10)]),
            "harmony": pts([(0.0, 0.55), (0.20, 0.72), (0.60, 0.68), (0.85, 0.70), (1.0, 0.48)]),
            "melody":  pts([(0.0, 0.08), (0.25, 0.42), (0.55, 0.52 + j(0.08)), (0.72, 0.15), (0.88, 0.38), (1.0, 0.08)]),
            "depth":   pts([(0.0, 0.34), (0.25, 0.52), (0.60, 0.46), (0.82, 0.54), (1.0, 0.30)]),
        }
    if energy == "groove":
        return {
            k_d:       pts([(0.0, 0.22), (0.10, 0.78), (0.48, 0.86 + j(0.05)), (0.64, 0.32), (0.76, 0.85), (0.92, 0.62), (1.0, 0.16)]),
            "harmony": pts([(0.0, 0.60), (0.15, 0.82), (0.55, 0.86), (0.80, 0.84), (1.0, 0.52)]),
            "melody":  pts([(0.0, 0.12), (0.20, 0.62), (0.50, 0.74 + j(0.06)), (0.68, 0.26), (0.84, 0.68), (1.0, 0.12)]),
            "depth":   pts([(0.0, 0.42), (0.18, 0.68), (0.52, 0.74), (0.66, 0.42), (0.82, 0.72), (1.0, 0.36)]),
        }
    return {
        k_d:       pts([(0.0, 0.16), (0.12, 0.62), (0.46, 0.68 + j(0.06)), (0.62, 0.22), (0.75, 0.66), (0.92, 0.44), (1.0, 0.12)]),
        "harmony": pts([(0.0, 0.58), (0.18, 0.78), (0.55, 0.80), (0.82, 0.76), (1.0, 0.50)]),
        "melody":  pts([(0.0, 0.10), (0.22, 0.54), (0.52, 0.62 + j(0.08)), (0.68, 0.20), (0.84, 0.56), (1.0, 0.10)]),
        "depth":   pts([(0.0, 0.38), (0.20, 0.60), (0.54, 0.64), (0.66, 0.40), (0.82, 0.62), (1.0, 0.34)]),
    }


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

        # 4. Равномерная ротация ВСЕХ паков гармонии (felt_piano + rhodes + guitar) через Shuffle Bag
        harmony_inst = "auto"
        try:
            assets = inspect_assets()
            all_harmony = [
                p["id"] for p in assets.get("instruments", [])
                if p.get("category") in ("felt_piano", "rhodes", "guitar")
            ]
            if all_harmony:
                # Оставляем в колоде только реально существующие сейчас паки
                self._harmony_bag = [p for p in self._harmony_bag if p in all_harmony]
                if not self._harmony_bag:
                    self._harmony_bag = list(all_harmony)
                    rng.shuffle(self._harmony_bag)
                    # Не начинаем новую колоду с того же пака, которым закончили прошлую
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

        # 6. Сборка Blueprint
        curves_dict = _build_curves_for_energy(settings.energy, rng)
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
            "curves": curves_dict,
            "markers": [],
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