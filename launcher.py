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


def _setup_logging_for_noconsole() -> None:
    """В режиме --noconsole sys.stdout/stderr равны None — перенаправляем вывод в лог-файл."""
    if IS_FROZEN or sys.stdout is None or sys.stderr is None:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(LOG_PATH, "a", encoding="utf-8", buffering=1)
        sys.stdout = log_file
        sys.stderr = log_file
        print(f"\n=== LoFi Forge старт ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===")


def _check_already_running(port: int = 8000) -> bool:
    """Проверяет, не запущен ли уже сервер LoFi Forge на стандартном порту."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/assets", timeout=0.6) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                return "assets" in data
    except Exception:
        return False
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


def _ensure_assets_present(force: bool = False) -> None:
    """Самовосстановление: если папка assets пуста (или запрошен сброс), синтезирует базу оффлайн."""
    drums_ok = (ASSETS_DIR / "drums" / "kick").exists() and any(
        (ASSETS_DIR / "drums" / "kick").glob("*.wav")
    )
    inst_ok = (ASSETS_DIR / "instruments").exists() and any(
        (ASSETS_DIR / "instruments").rglob("*.wav")
    )
    if not force and drums_ok and inst_ok:
        return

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
        n_i = generate_instruments(ASSETS_DIR, force, rng)
        n_a = generate_ambience(ASSETS_DIR, force, rng)
        n_f = generate_foley(ASSETS_DIR, force, rng)
        print(
            f"[Launcher] Синтетические ассеты готовы: "
            f"drums={n_d}, instruments={n_i}, ambience={n_a}, foley={n_f}"
        )
    except Exception as exc:
        print(f"[Launcher] Не удалось сгенерировать ассеты: {exc}")


def _wait_and_open_browser(url: str) -> None:
    for _ in range(80):
        try:
            with urllib.request.urlopen(f"{url}/api/assets", timeout=0.4) as resp:
                if resp.status == 200:
                    webbrowser.open(url)
                    return
        except Exception:
            time.sleep(0.15)
    webbrowser.open(url)


def _open_path(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if sys.platform.startswith("win"):
        os.startfile(str(path))  # type: ignore[attr-defined]


def _run_tray(url: str, server) -> None:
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
                return
            try:
                _ensure_assets_present(force=True)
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

    tray = pystray.Icon("LoFiForge", img, "LoFi Forge v2", menu)
    tray.run()


def main() -> None:
    _setup_logging_for_noconsole()

    if _check_already_running(8000):
        webbrowser.open("http://127.0.0.1:8000")
        return

    _ensure_assets_present(force=False)

    port = _pick_free_port(8000)
    url = f"http://127.0.0.1:{port}"

    import uvicorn

    from app import app as fastapi_app

    config = uvicorn.Config(
        fastapi_app,
        host="127.0.0.1",
        port=port,
        log_config=None,
        access_log=False,
    )
    server = uvicorn.Server(config)

    srv_thread = threading.Thread(target=server.run, name="LoFi-HTTP-Server", daemon=True)
    srv_thread.start()

    threading.Thread(target=_wait_and_open_browser, args=(url,), daemon=True).start()

    try:
        _run_tray(url, server)
    except KeyboardInterrupt:
        server.should_exit = True

    server.should_exit = True
    srv_thread.join(timeout=2.0)
    os._exit(0)


if __name__ == "__main__":
    main()
