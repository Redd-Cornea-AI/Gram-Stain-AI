"""Create a tiny toy image for smoke-testing the CLI."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    output = Path("examples/synthetic_slide.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (512, 512), "white")
    draw = ImageDraw.Draw(image)
    for index in range(12):
        x0 = 30 + index * 35
        y0 = 60 + (index % 4) * 80
        draw.ellipse((x0, y0, x0 + 24, y0 + 24), fill=(90, 30, 160))
        draw.line((x0 - 10, y0 + 40, x0 + 70, y0 + 50), fill=(120, 120, 120), width=4)
    image.save(output)
    print(output)


if __name__ == "__main__":
    main()
