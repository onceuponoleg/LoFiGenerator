from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any

from engine.paths import (
    APP_DIR,
    ASSETS_DIR,
    FAVORITES_DIR,
    IS_FROZEN,
    OUTPUT_DIR,
    STATIC_DIR,
    ensure_runtime_dirs,
)

os.chdir(APP_DIR)
ensure_runtime_dirs()

LOG_PATH = OUTPUT_DIR / "lofi_forge.log"

_SETUP_LOCK = threading.Lock()
_SETUP_STATE: dict[str, Any] = {
    "active": False,
    "step": 0,
    "total_steps": 4,
    "percent": 0,
    "stage": "",
    "detail": "",
    "started_at": 0.0,
    "error": None,
}
_TRAY_ICON: Any = None


def _setup_logging_for_noconsole() -> None:
    """В режиме --noconsole sys.stdout/stderr равны None — перенаправляем вывод в лог-файл."""
    if IS_FROZEN or sys.stdout is None or sys.stderr is None:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(LOG_PATH, "a", encoding="utf-8", buffering=1)
        sys.stdout = log_file
        sys.stderr = log_file
        print(f"\n=== LoFi Forge старт ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===")


def _notify_tray(title: str, message: str) -> None:
    """Показывает нативное уведомление Windows от иконки в трее."""
    icon = _TRAY_ICON
    if icon is None:
        return
    try:
        if getattr(icon, "HAS_NOTIFICATION", False):
            icon.notify(message, title)
    except Exception:
        pass


def _update_setup(**kwargs: Any) -> None:
    with _SETUP_LOCK:
        _SETUP_STATE.update(kwargs)


def _get_setup_snapshot() -> dict[str, Any]:
    with _SETUP_LOCK:
        snap = dict(_SETUP_STATE)
    started = float(snap.get("started_at") or 0.0)
    snap["elapsed_sec"] = round(max(0.0, time.time() - started), 1) if started > 0 else 0.0
    return snap


def _is_setup_active() -> bool:
    with _SETUP_LOCK:
        return bool(_SETUP_STATE["active"])


def _needs_asset_setup() -> bool:
    drums_ok = (ASSETS_DIR / "drums" / "kick").exists() and any(
        (ASSETS_DIR / "drums" / "kick").glob("*.wav")
    )
    inst_ok = (ASSETS_DIR / "instruments").exists() and any(
        (ASSETS_DIR / "instruments").rglob("*.wav")
    )
    return not (drums_ok and inst_ok)


def _check_already_running(port: int = 8000) -> bool:
    """Проверяет, не запущен ли уже сервер LoFi Forge (включая этап первой настройки)."""
    for endpoint in ("/api/setup_status", "/api/assets"):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{endpoint}", timeout=0.6) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                    if "assets" in data or "active" in data:
                        return True
        except Exception:
            continue
    return False


def _pick_free_port(preferred: int = 8000) -> int:
    for port in (preferred, 8008, 8080, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return int(sock.getsockname()[1])
            except OSError:
                continue
    return preferred


def _run_asset_generation(force: bool = False) -> None:
    """Синтезирует автономную базу DSP v2 с обновлением прогресса для экрана настройки."""
    _update_setup(
        active=True,
        step=1,
        total_steps=4,
        percent=6,
        stage="Синтез ударных (56 семплов)",
        detail="Модальные бочки, снейры, бронзовые хэты и 8-bit перкуссия...",
        started_at=time.time(),
        error=None,
    )
    print(f"[Launcher] Генерация синтетической базы DSP v2 в '{ASSETS_DIR}' (force={force})...")
    try:
        import numpy as np

        from tools.synth import (
            generate_ambience,
            generate_drums,
            generate_foley,
            generate_instruments,
        )

        rng = np.random.default_rng(2026)

        n_d = generate_drums(ASSETS_DIR, force, rng)
        _update_setup(
            step=2,
            percent=22,
            stage="Синтез инструментов (22 пака, 432 ноты)",
            detail="Felt Piano, Rhodes, Wurlitzer, гитары, контрабас и 8-bit паки — это самый долгий шаг (~15 сек)...",
        )

        n_i = generate_instruments(ASSETS_DIR, force, rng)
        _update_setup(
            step=3,
            percent=80,
            stage="Синтез фоновых сцен (24 стерео-лупа)",
            detail="Дождь, кофейня, лес, ночной город, море, ветер, камин и винил...",
        )

        n_a = generate_ambience(ASSETS_DIR, force, rng)
        _update_setup(
            step=4,
            percent=93,
            stage="Синтез фоли-деталей (30 звуков)",
            detail="Кассетная дека, игла винила, кружки, далёкий гром и природные детали...",
        )

        n_f = generate_foley(ASSETS_DIR, force, rng)

        # Сбрасываем кэш нот, чтобы работающий сервер сразу подхватил свежие семплы
        try:
            from engine.renderer import samples as renderer_samples

            renderer_samples._INST_CACHE.clear()
        except Exception:
            pass

        print(
            f"[Launcher] Синтетические ассеты готовы: "
            f"drums={n_d}, instruments={n_i}, ambience={n_a}, foley={n_f}"
        )
        _update_setup(
            step=4,
            percent=100,
            stage="Готово! Запускаем LoFi Forge...",
            detail=f"Создано файлов: {n_d + n_i + n_a + n_f}. Страница откроется автоматически.",
            error=None,
        )
        time.sleep(0.55)
        _update_setup(active=False)
        _notify_tray(
            "LoFi Forge готов",
            "Библиотека звуков собрана. Приложение работает в фоне — иконка в трее возле часов (ПКМ → Выход).",
        )
    except Exception as exc:
        print(f"[Launcher] Не удалось сгенерировать ассеты: {exc}")
        _update_setup(
            stage="Ошибка при создании звуковой базы",
            detail="Проверьте журнал (ПКМ по иконке в трее → Открыть журнал).",
            error=str(exc),
        )


_SETUP_PAGE_HTML = """<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>LoFi Forge — Первая настройка</title>
  <link rel="icon" href="/favicon.ico" sizes="any" />
  <style>
    :root {
      color-scheme: dark;
      --bg: #0e1118;
      --card: #161b26;
      --border: #262f42;
      --text: #e6eaf2;
      --muted: #9aa5bc;
      --accent: #f59e0b;
      --accent2: #6366f1;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px;
      background: radial-gradient(circle at top, #1b2234 0%, var(--bg) 62%);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    .card {
      width: 100%;
      max-width: 560px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 18px;
      padding: 28px 30px;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45);
      display: flex;
      flex-direction: column;
      gap: 18px;
    }
    .head {
      display: flex;
      align-items: center;
      gap: 14px;
    }
    .cassette {
      width: 48px;
      height: 48px;
      border-radius: 12px;
      background: linear-gradient(135deg, rgba(245, 158, 11, 0.22), rgba(99, 102, 241, 0.22));
      border: 1px solid rgba(245, 158, 11, 0.4);
      display: grid;
      place-items: center;
      font-size: 24px;
      animation: pulse 2s ease-in-out infinite;
    }
    @keyframes pulse {
      0%, 100% { transform: scale(1); }
      50% { transform: scale(1.06); }
    }
    h1 { font-size: 1.25rem; font-weight: 700; }
    .sub { font-size: 0.9rem; color: var(--muted); margin-top: 2px; }
    .stage-row {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 10px;
      font-size: 0.94rem;
      font-weight: 600;
    }
    .pct { color: var(--accent); font-variant-numeric: tabular-nums; }
    .detail { font-size: 0.85rem; color: var(--muted); line-height: 1.45; min-height: 2.5em; }
    .bar-wrap {
      height: 10px;
      border-radius: 999px;
      background: #0c1018;
      border: 1px solid var(--border);
      overflow: hidden;
    }
    .bar-fill {
      height: 100%;
      width: 6%;
      border-radius: 999px;
      background: linear-gradient(90deg, var(--accent), var(--accent2));
      transition: width 0.5s ease;
    }
    .meta {
      display: flex;
      justify-content: space-between;
      font-size: 0.8rem;
      color: var(--muted);
    }
    .tray-tip {
      background: rgba(99, 102, 241, 0.10);
      border: 1px solid rgba(99, 102, 241, 0.30);
      border-radius: 12px;
      padding: 14px 16px;
      font-size: 0.86rem;
      line-height: 1.5;
      color: #d6dcf0;
    }
    .tray-tip strong { color: #ffffff; }
    .tray-tip ul { margin: 8px 0 0 18px; color: var(--muted); }
    .tray-tip li { margin-bottom: 3px; }
    .err-box {
      display: none;
      background: rgba(244, 63, 94, 0.12);
      border: 1px solid rgba(244, 63, 94, 0.4);
      border-radius: 10px;
      padding: 12px 14px;
      font-size: 0.84rem;
      color: #fecdd3;
    }
    .btn {
      display: none;
      align-self: flex-start;
      padding: 9px 16px;
      border-radius: 10px;
      border: none;
      background: var(--accent);
      color: #111827;
      font-weight: 700;
      cursor: pointer;
    }
  </style>
</head>
<body>
  <main class="card">
    <div class="head">
      <div class="cassette">📼</div>
      <div>
        <h1>LoFi Forge — Первая настройка</h1>
        <p class="sub">Локально синтезируем библиотеку из 542 студийных и 8-bit семплов</p>
      </div>
    </div>

    <div>
      <div class="stage-row">
        <span id="stageText">Подготовка...</span>
        <span class="pct" id="pctText">0%</span>
      </div>
      <p class="detail" id="detailText">Это делается один раз и занимает около 20–30 секунд. Страница откроется сама.</p>
    </div>

    <div class="bar-wrap"><div class="bar-fill" id="barFill"></div></div>

    <div class="meta">
      <span id="stepText">Шаг 1 из 4</span>
      <span id="elapsedText">Прошло: 0с</span>
    </div>

    <div class="err-box" id="errBox"></div>
    <button type="button" class="btn" id="btnContinue">Продолжить без ожидания</button>

    <section class="tray-tip">
      <strong>💡 Где потом искать LoFi Forge?</strong><br />
      Приложение работает локально в фоне. Его иконка кассеты находится в <strong>трее Windows</strong> (правый нижний угол панели задач возле часов; если скрыта — нажмите стрелку <strong>^</strong>).
      <ul>
        <li><strong>Клик / «Открыть LoFi Forge»</strong> — снова открыть интерфейс в браузере.</li>
        <li><strong>«Сохранённые треки (Favorites)»</strong> — папка с вашими треками.</li>
        <li><strong>ПКМ → «Выход»</strong> — полностью остановить сервер и закрыть программу.</li>
      </ul>
    </section>
  </main>

  <script>
    const stageEl = document.getElementById("stageText");
    const detailEl = document.getElementById("detailText");
    const pctEl = document.getElementById("pctText");
    const barEl = document.getElementById("barFill");
    const stepEl = document.getElementById("stepText");
    const elapsedEl = document.getElementById("elapsedText");
    const errBox = document.getElementById("errBox");
    const btnCont = document.getElementById("btnContinue");

    let displayedPct = 6;

    btnCont.addEventListener("click", () => {
      window.location.href = "/?skip_setup=1";
    });

    async function poll() {
      try {
        const res = await fetch("/api/setup_status", { cache: "no-store" });
        if (!res.ok) return;
        const st = await res.json();

        if (!st.active) {
          barEl.style.width = "100%";
          pctEl.textContent = "100%";
          stageEl.textContent = "Готово! Открываем LoFi Forge...";
          setTimeout(() => window.location.reload(), 250);
          return;
        }

        // Плавно подтягиваем прогресс во время долгого 2-го шага (инструменты)
        let targetPct = Number(st.percent || 0);
        if (st.step === 2 && displayedPct < 76) {
          targetPct = Math.max(targetPct, displayedPct + 2.2);
        }
        displayedPct = Math.min(99, Math.max(displayedPct, targetPct));

        barEl.style.width = `${Math.round(displayedPct)}%`;
        pctEl.textContent = `${Math.round(displayedPct)}%`;
        stageEl.textContent = st.stage || "Синтез ассетов...";
        if (st.detail) detailEl.textContent = st.detail;
        stepEl.textContent = `Шаг ${st.step || 1} из ${st.total_steps || 4}`;
        elapsedEl.textContent = `Прошло: ${Math.floor(st.elapsed_sec || 0)}с`;

        if (st.error) {
          errBox.style.display = "block";
          errBox.textContent = `Ошибка: ${st.error}`;
          btnCont.style.display = "inline-block";
          return;
        }
      } catch (_) {}
      setTimeout(poll, 500);
    }

    poll();
  </script>
</body>
</html>
"""

_SETUP_PAGE_BYTES = _SETUP_PAGE_HTML.encode("utf-8")


async def _send_raw_response(send, status: int, content_type: str, body: bytes) -> None:
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", content_type.encode("ascii")),
                (b"cache-control", b"no-store, max-age=0"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class _SetupGateASGI:
    """Лёгкая ASGI-обёртка: показывает страницу прогресса, пока синтезируются ассеты."""

    def __init__(self, inner_app) -> None:
        self.inner_app = inner_app

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") == "http":
            path = scope.get("path", "")
            qs = scope.get("query_string", b"")
            if path == "/api/setup_status":
                body = json.dumps(_get_setup_snapshot(), ensure_ascii=False).encode("utf-8")
                await _send_raw_response(send, 200, "application/json; charset=utf-8", body)
                return
            if _is_setup_active() and path in ("/", "/index.html") and b"skip_setup=1" not in qs:
                await _send_raw_response(send, 200, "text/html; charset=utf-8", _SETUP_PAGE_BYTES)
                return
        await self.inner_app(scope, receive, send)


def _wait_and_open_browser(url: str) -> None:
    for _ in range(80):
        try:
            with urllib.request.urlopen(f"{url}/api/setup_status", timeout=0.4) as resp:
                if resp.status == 200:
                    webbrowser.open(url)
                    return
        except Exception:
            time.sleep(0.12)
    webbrowser.open(url)


def _open_path(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if sys.platform.startswith("win"):
        os.startfile(str(path))  # type: ignore[attr-defined]


def _run_tray(url: str, server, initial_setup: bool) -> None:
    global _TRAY_ICON
    try:
        import pystray
        from PIL import Image
    except ImportError:
        print(f"[Launcher] pystray не установлен — сервер работает на {url} (Ctrl+C для выхода).")
        while not server.should_exit:
            time.sleep(0.5)
        return

    icon_path = STATIC_DIR / "favicon.ico"
    if not icon_path.exists():
        icon_path = STATIC_DIR / "favicon-32x32.png"

    if icon_path.exists():
        img = Image.open(icon_path)
    else:
        img = Image.new("RGBA", (64, 64), (245, 158, 11, 255))

    rebuild_lock = threading.Lock()

    def on_open(_icon, _item) -> None:
        webbrowser.open(url)

    def on_favorites(_icon, _item) -> None:
        _open_path(FAVORITES_DIR)

    def on_assets(_icon, _item) -> None:
        _open_path(ASSETS_DIR)

    def on_rebuild_assets(_icon, _item) -> None:
        def _job() -> None:
            if not rebuild_lock.acquire(blocking=False):
                webbrowser.open(url)
                return
            try:
                _update_setup(active=True, percent=5, step=1, stage="Запуск пересборки семплов...")
                webbrowser.open(url)
                _run_asset_generation(force=True)
            finally:
                rebuild_lock.release()

        threading.Thread(target=_job, name="LoFi-Rebuild-Assets", daemon=True).start()

    def on_log(_icon, _item) -> None:
        if LOG_PATH.exists() and sys.platform.startswith("win"):
            os.startfile(str(LOG_PATH))  # type: ignore[attr-defined]

    def on_quit(icon, _item) -> None:
        server.should_exit = True
        icon.stop()

    menu = pystray.Menu(
        pystray.MenuItem("Открыть LoFi Forge", on_open, default=True),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Сохранённые треки (Favorites)", on_favorites),
        pystray.MenuItem("Папка ассетов (assets)", on_assets),
        pystray.MenuItem("Пересобрать синтетические семплы", on_rebuild_assets),
        pystray.MenuItem("Открыть журнал (log)", on_log),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Выход", on_quit),
    )

    tray = pystray.Icon("LoFiForge", img, "LoFi Forge v2 (ПКМ — меню и выход)", menu)
    _TRAY_ICON = tray

    def on_tray_ready(icon) -> None:
        icon.visible = True
        time.sleep(0.6)
        if initial_setup:
            _notify_tray(
                "Первая настройка LoFi Forge",
                "Создаём 542 семпла (~20–30 сек). Прогресс открыт в браузере; управление и выход — здесь, в трее.",
            )
        else:
            _notify_tray(
                "LoFi Forge запущен",
                "Работает в фоне. Нажмите по иконке кассеты в трее (возле часов), чтобы открыть окно или выйти.",
            )

    tray.run(setup=on_tray_ready)


def main() -> None:
    _setup_logging_for_noconsole()

    if _check_already_running(8000):
        webbrowser.open("http://127.0.0.1:8000")
        return

    need_setup = _needs_asset_setup()
    if need_setup:
        _update_setup(
            active=True,
            step=1,
            total_steps=4,
            percent=4,
            stage="Подготовка синтезатора DSP v2...",
            detail="Это делается один раз и занимает ~20–30 секунд. Страница откроется автоматически.",
            started_at=time.time(),
            error=None,
        )

    port = _pick_free_port(8000)
    url = f"http://127.0.0.1:{port}"

    import uvicorn

    from app import app as fastapi_app

    gated_app = _SetupGateASGI(fastapi_app)

    config = uvicorn.Config(
        gated_app,
        host="127.0.0.1",
        port=port,
        log_config=None,
        access_log=False,
    )
    server = uvicorn.Server(config)

    srv_thread = threading.Thread(target=server.run, name="LoFi-HTTP-Server", daemon=True)
    srv_thread.start()

    if need_setup:
        threading.Thread(
            target=_run_asset_generation,
            kwargs={"force": False},
            name="LoFi-Initial-Setup",
            daemon=True,
        ).start()

    threading.Thread(target=_wait_and_open_browser, args=(url,), daemon=True).start()

    try:
        _run_tray(url, server, initial_setup=need_setup)
    except KeyboardInterrupt:
        server.should_exit = True

    server.should_exit = True
    srv_thread.join(timeout=2.0)
    os._exit(0)


if __name__ == "__main__":
    main()
