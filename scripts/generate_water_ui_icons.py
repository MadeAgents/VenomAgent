# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Render the original geometric Water UI icons as PNG files."""

from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    icons = Path(__file__).resolve().parents[1] / "frontend" / "water-ui" / "icons"
    canvas = Image.new("RGB", (1024, 1024), "#14161a")
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((137, 137, 887, 887), radius=185, fill="#242b37")

    # The mark is drawn from geometric primitives and uses no font or artwork.
    stroke = "#87e8d1"
    points = ((326, 357), (512, 674), (698, 357))
    width = 68
    draw.line(points, fill=stroke, width=width)
    radius = width // 2
    for x, y in points:
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=stroke)

    for size in (192, 512):
        icon = canvas.resize((size, size), Image.Resampling.LANCZOS)
        icon.save(icons / f"venom-{size}.png", optimize=True)


if __name__ == "__main__":
    main()
