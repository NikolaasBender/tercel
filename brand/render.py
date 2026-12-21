"""Render the brand PNGs from the SVG sources.

    uv run --with cairosvg --with pillow python brand/render.py

Writes brand/glyph-512.png, brand/og.png and brand/explorations/contact-sheet.png.
"""

import io
import re
from pathlib import Path

import cairosvg
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent
INK, PAPER, ACCENT = "#16181d", "#f6f4ef", "#e3a03c"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def png(svg: str, width: int, bg: str | None = None) -> Image.Image:
    data = cairosvg.svg2png(bytestring=svg.encode(), output_width=width, background_color=bg)
    return Image.open(io.BytesIO(data)).convert("RGBA")


def light(svg: str) -> str:
    # cairosvg ignores prefers-color-scheme, but strip the media block anyway so the
    # light palette is explicit.
    return re.sub(r"@media[^}]*}\s*}", "", svg)


glyph = light((HERE / "glyph.svg").read_text())
png(glyph, 512).save(HERE / "glyph-512.png")

# Open Graph card, 1200x630.
og = Image.new("RGBA", (1200, 630), PAPER)
og.alpha_composite(png(glyph, 380), (90, 125))
d = ImageDraw.Draw(og)
d.text((520, 200), "tercel", font=ImageFont.truetype(FONT, 120), fill=INK)
sub = ImageFont.truetype(FONT, 30)
d.text((526, 350), "ternary fill-in-the-middle", font=sub, fill=INK)
d.text((526, 395), "for CPU code autocomplete", font=sub, fill=INK)
d.text((526, 470), "Qwen2.5-Coder-0.5B -> {-1, 0, +1}", font=ImageFont.truetype(FONT, 24), fill="#6b6f78")
og.convert("RGB").save(HERE / "og.png")

# Contact sheet of the glyph explorations, in the order they were drawn.
ex = HERE / "explorations"
names = ["A", "B", "C", "D", "E", "F"]
sheet = Image.new("RGBA", (6 * 200 + 20, 240), "white")
label = ImageFont.truetype(FONT, 20)
for i, n in enumerate(names):
    sheet.alpha_composite(png((ex / f"{n}.svg").read_text(), 180), (20 + i * 200, 10))
    ImageDraw.Draw(sheet).text((100 + i * 200, 200), n, font=label, fill=INK)
sheet.convert("RGB").save(ex / "contact-sheet.png")
