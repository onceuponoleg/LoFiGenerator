from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from engine.paths import (  # noqa: E402
    ASSETS_AMBIENCE_DIR,
    ASSETS_DRUMS_DIR,
    ASSETS_FOLEY_DIR,
    ASSETS_INSTRUMENTS_DIR,
    ASSETS_VOX_DIR,
    RAW_SAMPLES_DIR,
)
from tools.prep import (  # noqa: E402
    cmd_ambience,
    cmd_drums,
    cmd_foley,
    cmd_instruments,
    cmd_vox,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Конвейер подготовки живых аудио-семплов для LoFi Forge."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_drums = sub.add_parser("drums", help="Подготовить ударные и фоли-перкуссию")
    p_drums.add_argument("--raw", type=Path, default=RAW_SAMPLES_DIR / "drums")
    p_drums.add_argument("--out", type=Path, default=ASSETS_DRUMS_DIR)
    p_drums.add_argument("--clear", action="store_true", help="Очистить старые WAV перед генерацией")

    p_amb = sub.add_parser("ambience", help="Подготовить бесшовные лупы атмосферы")
    p_amb.add_argument("--raw", type=Path, default=RAW_SAMPLES_DIR / "ambience")
    p_amb.add_argument("--out", type=Path, default=ASSETS_AMBIENCE_DIR)
    p_amb.add_argument("--loop-sec", type=float, default=16.0, help="Длина готового лупа в секундах (по умолчанию 16)")
    p_amb.add_argument("--clear", action="store_true", help="Очистить старые WAV перед генерацией")

    p_inst = sub.add_parser("instruments", help="Подготовить мультисемплы инструментов (felt_piano, rhodes, guitar, bass)")
    p_inst.add_argument("--raw", type=Path, default=RAW_SAMPLES_DIR / "instruments")
    p_inst.add_argument("--out", type=Path, default=ASSETS_INSTRUMENTS_DIR)
    p_inst.add_argument("--step", type=int, default=2, help="Минимальный шаг в полутонах между сохранёнными нотами (по умолчанию 2)")
    p_inst.add_argument("--clear", action="store_true", help="Очистить старые WAV перед генерацией")

    p_foley = sub.add_parser("foley", help="Вырезать чистые короткие фоли-детали (кассета, кружки, гром, страницы)")
    p_foley.add_argument("--raw-amb", type=Path, default=RAW_SAMPLES_DIR / "ambience")
    p_foley.add_argument("--raw-foley", type=Path, default=RAW_SAMPLES_DIR / "foley")
    p_foley.add_argument("--out", type=Path, default=ASSETS_FOLEY_DIR)
    p_foley.add_argument("--clear", action="store_true", help="Очистить старые WAV перед генерацией")

    p_vox = sub.add_parser("vox", help="Сгенерировать и обработать винтажные голосовые фразы (EN / JA / FR)")
    p_vox.add_argument("--raw", type=Path, default=RAW_SAMPLES_DIR / "vox")
    p_vox.add_argument("--out", type=Path, default=ASSETS_VOX_DIR)
    p_vox.add_argument("--no-tts", action="store_true", help="Не использовать edge-tts, обработать только свои файлы из raw_samples/vox")
    p_vox.add_argument("--clear", action="store_true", help="Очистить старые WAV перед генерацией")

    args = parser.parse_args()
    if args.cmd == "drums":
        cmd_drums(args.raw, args.out, clear=args.clear)
    elif args.cmd == "ambience":
        cmd_ambience(args.raw, args.out, loop_sec=args.loop_sec, clear=args.clear)
    elif args.cmd == "instruments":
        cmd_instruments(args.raw, args.out, semitone_step=args.step, clear=args.clear)
    elif args.cmd == "foley":
        cmd_foley(args.raw_amb, args.raw_foley, args.out, clear=args.clear)
    elif args.cmd == "vox":
        cmd_vox(args.raw, args.out, use_tts=not args.no_tts, clear=args.clear)


if __name__ == "__main__":
    main()
