from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter


def _rounded_mask(size: int, radius_ratio: float = 0.22) -> Image.Image:
    """Сглаженная маска со скруглёнными углами (4x supersampling без «лесенки»)."""
    scale = 4
    big = size * scale
    rad = int(big * radius_ratio)
    mask = Image.new("L", (big, big), 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle((0, 0, big - 1, big - 1), radius=rad, fill=255)
    return mask.resize((size, size), Image.Resampling.LANCZOS)


def _crop_logo_square(img: Image.Image, pad_ratio: float = 0.07) -> Image.Image:
    """Находит логотип, игнорируя водяной знак в правом нижнем углу, и вырезает плотный квадрат."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    bg_color = rgb.getpixel((4, 4))

    # Временно закрашиваем правый нижний угол фоном, чтобы возможный водяной знак не сломал bbox
    probe = rgb.copy()
    cut_w, cut_h = int(w * 0.14), int(h * 0.14)
    ImageDraw.Draw(probe).rectangle((w - cut_w, h - cut_h, w, h), fill=bg_color)

    bg_img = Image.new("RGB", (w, h), bg_color)
    diff = ImageChops.difference(probe, bg_img).convert("L")
    binary = diff.point(lambda p: 255 if p > 22 else 0)
    bbox = binary.getbbox()

    if not bbox:
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        return rgb.crop((left, top, left + side, top + side))

    x0, y0, x1, y1 = bbox
    bw, bh = x1 - x0, y1 - y0
    side = int(max(bw, bh) * (1.0 + pad_ratio * 2.0))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2

    # Собираем ровный квадрат на том же фоне (если логотип близко к краю, края дольются цветом фона)
    square = Image.new("RGB", (side, side), bg_color)
    paste_x = side // 2 - cx
    paste_y = side // 2 - cy
    square.paste(probe, (paste_x, paste_y))
    return square


def build_favicons(src_path: Path, out_dir: Path, square_edges: bool = False) -> None:
    if not src_path.exists():
        raise FileNotFoundError(f"Файл не найден: {src_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    src = Image.open(src_path)
    cropped = _crop_logo_square(src, pad_ratio=0.07)

    # Мастер 512x512 RGBA с аккуратными скруглёнными углами
    master_size = 512
    master = cropped.resize((master_size, master_size), Image.Resampling.LANCZOS).convert("RGBA")
    if not square_edges:
        master.putalpha(_rounded_mask(master_size, radius_ratio=0.22))

    # Лёгкая резкость для мелких размеров (16/32/48), чтобы катушки и наушники не мылились
    ico_master = master.resize((256, 256), Image.Resampling.LANCZOS)
    ico_master = ico_master.filter(ImageFilter.UnsharpMask(radius=1.0, percent=75, threshold=3))

    ico_path = out_dir / "favicon.ico"
    ico_master.save(
        ico_path,
        format="ICO",
        sizes=[(16, 16), (32, 32), (48, 48), (64, 64)],
    )

    png32_path = out_dir / "favicon-32x32.png"
    ico_master.resize((32, 32), Image.Resampling.LANCZOS).save(png32_path, format="PNG", optimize=True)

    # Иконка для ярлыка на телефоне (iOS / Android) — без прозрачности по углам (ОС скругляет сама)
    apple_path = out_dir / "apple-touch-icon.png"
    cropped.resize((180, 180), Image.Resampling.LANCZOS).save(apple_path, format="PNG", optimize=True)

    print(f"Готово:\n  • {ico_path} (16/32/48/64px)\n  • {png32_path}\n  • {apple_path} (180x180)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Конвертация логотипа в набор favicon для LoFi Forge.")
    parser.add_argument("input", type=Path, help="Путь к исходной картинке (JPG/PNG)")
    parser.add_argument("--out", type=Path, default=Path("static"), help="Папка назначения (по умолчанию: static)")
    parser.add_argument("--square", action="store_true", help="Не скруглять углы на favicon")
    args = parser.parse_args()
    build_favicons(args.input, args.out, square_edges=args.square)


if __name__ == "__main__":
    main()
