from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

# Позволяет запускать скрипт напрямую: python tools/gen_synth_assets.py
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from engine.paths import ASSETS_DIR  # noqa: E402
from tools.synth import (  # noqa: E402
    generate_ambience,
    generate_drums,
    generate_foley,
    generate_instruments,
    generate_vox,
)

__all__ = [
    "generate_drums",
    "generate_instruments",
    "generate_ambience",
    "generate_foley",
    "generate_vox",
    "main",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LoFi Forge DSP v2 — генератор автономной базы студийных и 8-bit семплов."
    )
    parser.add_argument("--out", type=Path, default=ASSETS_DIR, help="Корневая папка ассетов (по умолчанию: assets)")
    parser.add_argument("--force", action="store_true", help="Перезаписать существующие файлы")
    parser.add_argument("--seed", type=int, default=2026, help="Seed для воспроизводимости")
    parser.add_argument(
        "--only",
        choices=["all", "drums", "instruments", "ambience", "foley", "vox"],
        default="all",
        help="Сгенерировать только выбранную группу",
    )
    parser.add_argument("--no-vox", action="store_true", help="Пропустить сетевую генерацию фраз edge-tts")
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    print(f"=== LoFi Forge DSP v2 -> '{args.out}' (only={args.only}, force={args.force}) ===")

    n_drums = generate_drums(args.out, args.force, rng) if args.only in ("all", "drums") else 0
    n_inst = generate_instruments(args.out, args.force, rng) if args.only in ("all", "instruments") else 0
    n_amb = generate_ambience(args.out, args.force, rng) if args.only in ("all", "ambience") else 0
    n_foley = generate_foley(args.out, args.force, rng) if args.only in ("all", "foley") else 0
    n_vox = generate_vox(args.out, args.force) if (args.only in ("all", "vox") and not args.no_vox) else 0

    total = n_drums + n_inst + n_amb + n_foley + n_vox
    dt = time.perf_counter() - t0
    print(
        f"\nГотово за {dt:.1f}с! Создано файлов: {total} "
        f"(drums={n_drums}, instruments={n_inst}, ambience={n_amb}, foley={n_foley}, vox={n_vox})"
    )


if __name__ == "__main__":
    main()
