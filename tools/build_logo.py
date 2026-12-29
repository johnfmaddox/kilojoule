# /// script
# requires-python = ">=3.10"
# dependencies = ["fonttools>=4.40", "uharfbuzz", "resvg-py", "pillow>=10"]
# ///
"""
    build_logo
    ~~~~~~~~~~
    Build the kiloJoule logo files in ``docs/_static/logo`` from the
    Space Grotesk typeface (SIL Open Font License).

    The logo is an element tile (``kJ`` on a navy tile, ``10³`` in the
    corner for kilo, the J in orange) and a wordmark (``kilo`` in
    Regular, ``Joule`` in Bold, the J in orange). The letters are
    converted to outlines, so the files don't depend on the font being
    installed where they are shown.

    A banner is the logo with the tagline, "Calculations that show their
    work", its last three words underlined in orange. The strip has the
    two on one line with a rule between them; the centred one has the
    tagline under the logo.

    Usage::

        uv run tools/build_logo.py [--font SpaceGrotesk.ttf] [--out DIR]

    Without ``--font``, the variable font is downloaded from the Google
    Fonts repository. Files written:

    - ``kilojoule-logo.svg``, ``.png``: tile and wordmark, for light
      backgrounds.
    - ``kilojoule-logo-dark.svg``, ``.png``: the same for dark
      backgrounds (white wordmark, a light edge on the tile).
    - ``kilojoule-logo-mono.svg``: one colour, for grayscale print.
    - ``kilojoule-icon.svg``, ``kilojoule-icon-512.png``: the tile alone.
    - ``kilojoule-banner.svg``, ``.png``: the strip, for light backgrounds;
      ``kilojoule-banner-dark`` for dark ones.
    - ``kilojoule-banner-centered.svg``, ``.png`` and
      ``kilojoule-banner-centered-dark``: the centred banner.
    - ``favicon.ico``: 16, 32 and 48 px, each drawn for its size.

    The tile drops detail as it shrinks: the name under ``kJ`` only at
    96 px and up, ``10³`` at 48 px and up, and at 16 px a plain white
    ``kJ``, since the orange J is too faint against navy at that size.
"""

import argparse
import io
import logging
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import resvg_py
import uharfbuzz as hb
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from PIL import Image

log = logging.getLogger("build_logo")

FONT_URL = (
    "https://github.com/google/fonts/raw/main/ofl/spacegrotesk/"
    "SpaceGrotesk%5Bwght%5D.ttf"
)
OUT = Path(__file__).resolve().parents[1] / "docs" / "_static" / "logo"

PRIMARY = "#1F4E79"  # navy
ACCENT = "#E07A2F"  # orange
WHITE = "#FFFFFF"
INK = "#1A1A1A"

# Tile layouts on a 100 x 100 tile: (font size, baseline) for each line,
# ``10³`` starting at x = 10, ``kJ`` and the name centred on their ink.
TILES = {
    "full": dict(rx=12, exp=(13, 21), kj=(46, 66), name=(11.5, 87)),
    "mid": dict(rx=12, exp=(15, 23), kj=(52, 76)),
    "small": dict(rx=12, kj=(56, 71)),
    "tiny": dict(rx=14, kj=(62, 73), plain=True),
}

# Lockup, in px at its drawn size: tile, gap, wordmark size, tracking (em).
TILE, GAP, WORD, TRACK = 112, 28, 88, -0.01

# Banners, in px at the lockup's drawn size: the tagline's size, the gap
# either side of the rule, and the rule's (width, height). A tagline has no
# full stop: it isn't a sentence.
TAGLINE, UNDERLINED = "Calculations that show their work", "show their work"
BANNERS = {
    "strip": dict(tag=35, gap=52, rule=(2.5, 88)),
    "centered": dict(tag=30, gap=26, rule=(78, 2.5)),
}
# The line under the tagline's last words, in em of the tagline: how far
# below the baseline it starts, and its thickness.
UNDER_DROP, UNDER_LINE = 0.28, 0.13


@dataclass
class Glyph:
    name: str
    weight: int
    size: float
    x: float
    y: float
    fill: str
    opacity: float = 1.0


class Font:
    """Space Grotesk at any weight: shaping by HarfBuzz, outlines by fontTools."""

    def __init__(self, path):
        data = Path(path).read_bytes()
        self.tt = TTFont(io.BytesIO(data))
        self.upm = self.tt["head"].unitsPerEm
        self.hb = hb.Font(hb.Face(hb.Blob(data)))
        self._sets = {}

    def glyph_set(self, weight):
        if weight not in self._sets:
            self._sets[weight] = self.tt.getGlyphSet(location={"wght": weight})
        return self._sets[weight]

    def outline(self, g):
        """The glyph's outline, components resolved, in font units."""
        pen = DecomposingRecordingPen(self.glyph_set(g.weight))
        self.glyph_set(g.weight)[g.name].draw(pen)
        return pen

    def set(self, segments, size, tracking=0.0, x=0.0):
        """Lay out ``(text, weight, fill, opacity)`` segments on a baseline at
        y = 0, from ``x``. ``fill`` is one colour, or a list with one per
        character. Returns the glyphs and the x after the last one."""
        glyphs = []
        scale = size / self.upm
        for text, weight, fill, opacity in segments:
            fills = fill if isinstance(fill, list) else [fill] * len(text)
            self.hb.set_variations({"wght": weight})
            buf = hb.Buffer()
            buf.add_str(text)
            buf.guess_segment_properties()
            hb.shape(self.hb, buf, {"kern": True, "liga": True})
            for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
                glyphs.append(Glyph(
                    self.tt.getGlyphName(info.codepoint), weight, size,
                    x + pos.x_offset * scale, -pos.y_offset * scale,
                    fills[info.cluster], opacity,
                ))
                x += pos.x_advance * scale + tracking * size
        return glyphs, x

    def _transform(self, g, dx, dy):
        s = g.size / self.upm
        return (s, 0, 0, -s, dx + g.x, dy + g.y)

    def bounds(self, glyphs):
        """Ink bounds (left, top, right, bottom) of glyphs set at the origin."""
        pen = BoundsPen(None)
        for g in glyphs:
            self.outline(g).replay(TransformPen(pen, self._transform(g, 0, 0)))
        return pen.bounds

    def paths(self, glyphs, dx, dy):
        """SVG <path> elements for the glyphs moved by (dx, dy): one per
        colour and opacity."""
        pens = {}
        for g in glyphs:
            pen = pens.setdefault((g.fill, g.opacity), SVGPathPen(None, _num))
            self.outline(g).replay(TransformPen(pen, self._transform(g, dx, dy)))
        out = []
        for (fill, opacity), pen in pens.items():
            alpha = "" if opacity == 1 else f' fill-opacity="{_num(opacity)}"'
            out.append(f'<path fill="{fill}"{alpha} d="{pen.getCommands()}"/>')
        return out


def _num(v):
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def tile(font, detail="mid", x=0.0, y=0.0, size=100.0, fill=PRIMARY,
         text=WHITE, j=ACCENT, exp_opacity=0.7, edge=False):
    """SVG elements for the tile at (x, y), ``size`` px square."""
    spec = TILES[detail]
    k = size / 100
    out = []
    if edge:
        # A light edge, so the navy tile holds on dark backgrounds.
        out.append(
            f'<rect x="{_num(x + 1.5 * k)}" y="{_num(y + 1.5 * k)}" '
            f'width="{_num(97 * k)}" height="{_num(97 * k)}" '
            f'rx="{_num(11 * k)}" fill="{fill}" stroke="{WHITE}" '
            f'stroke-opacity="0.4" stroke-width="{_num(3 * k)}"/>'
        )
    else:
        out.append(
            f'<rect x="{_num(x)}" y="{_num(y)}" width="{_num(size)}" '
            f'height="{_num(size)}" rx="{_num(spec["rx"] * k)}" fill="{fill}"/>'
        )
    if "exp" in spec:
        fs, base = spec["exp"]
        glyphs, _ = font.set([("10³", 600, text, exp_opacity)], fs * k)
        out += font.paths(glyphs, x + 10 * k, y + base * k)
    fs, base = spec["kj"]
    colours = [text, text] if spec.get("plain") else [text, j]
    glyphs, _ = font.set([("kJ", 700, colours, 1.0)], fs * k)
    left, _, right, _ = font.bounds(glyphs)
    out += font.paths(glyphs, x + 50 * k - (left + right) / 2, y + base * k)
    if "name" in spec:
        fs, base = spec["name"]
        glyphs, _ = font.set([("kiloJoule", 500, text, 0.85)], fs * k)
        left, _, right, _ = font.bounds(glyphs)
        out += font.paths(glyphs, x + 50 * k - (left + right) / 2, y + base * k)
    return out


def wordmark(font, colour=PRIMARY, j=ACCENT, size=WORD):
    """The wordmark's glyphs on a baseline at y = 0, and their ink bounds."""
    glyphs, _ = font.set(
        [("kilo", 400, colour, 1.0), ("Joule", 700, [j] + [colour] * 4, 1.0)],
        size, tracking=TRACK,
    )
    return glyphs, font.bounds(glyphs)


def lockup(font, dark=False, mono=False, x=0.0):
    """The tile and wordmark side by side from ``x``, the wordmark's ink
    centred on the tile. Returns (width, height, elements) in px."""
    if mono:
        parts = tile(font, "mid", x=x, size=TILE, fill=INK, j=WHITE,
                     exp_opacity=1)
        glyphs, (left, top, right, bottom) = wordmark(font, INK, INK)
    else:
        parts = tile(font, "mid", x=x, size=TILE, edge=dark)
        glyphs, (left, top, right, bottom) = wordmark(
            font, WHITE if dark else PRIMARY)
    dx = x + TILE + GAP - left
    dy = TILE / 2 - (top + bottom) / 2
    parts += font.paths(glyphs, dx, dy)
    return TILE + GAP + (right - left), TILE, parts


def tagline(font, colour, size):
    """The tagline's glyphs on a baseline at y = 0, their ink bounds, and
    the left and right ink edges of the words that are underlined."""
    head = TAGLINE[:-len(UNDERLINED)]
    glyphs, x = font.set([(head, 400, colour, 1.0)], size)
    words, _ = font.set([(UNDERLINED, 400, colour, 1.0)], size, x=x)
    left, _, right, _ = font.bounds(words)
    return glyphs + words, font.bounds(glyphs + words), (left, right)


def banner(font, layout="strip", dark=False):
    """The lockup with the tagline: after a rule on the same line
    (``"strip"``) or centred under the lockup (``"centered"``). Returns
    (width, height, elements) in px."""
    spec = BANNERS[layout]
    size, gap, (rule_w, rule_h) = spec["tag"], spec["gap"], spec["rule"]
    colour = WHITE if dark else PRIMARY
    glyphs, (left, top, right, bottom), (u_left, u_right) = tagline(
        font, colour, size)
    lock_w, lock_h, _ = lockup(font, dark)
    drop, line = UNDER_DROP * size, UNDER_LINE * size
    if layout == "strip":
        lock_x = 0.0
        rule_x, rule_y = lock_w + gap, (lock_h - rule_h) / 2
        dx = rule_x + rule_w + gap - left
        dy = lock_h / 2 - (top + bottom) / 2    # ink centred on the tile
        width, height = dx + right, lock_h
    else:
        width = max(lock_w, right - left)
        lock_x = (width - lock_w) / 2
        rule_x, rule_y = (width - rule_w) / 2, lock_h + gap
        dx = (width - (right - left)) / 2 - left
        dy = rule_y + rule_h + gap - top
        height = dy + drop + line
    _, _, parts = lockup(font, dark, x=lock_x)
    parts.append(
        f'<rect x="{_num(rule_x)}" y="{_num(rule_y)}" width="{_num(rule_w)}" '
        f'height="{_num(rule_h)}" fill="{colour}" '
        f'fill-opacity="{0.4 if dark else 0.3}"/>'
    )
    parts += font.paths(glyphs, dx, dy)
    parts.append(
        f'<rect x="{_num(dx + u_left)}" y="{_num(dy + drop)}" '
        f'width="{_num(u_right - u_left)}" height="{_num(line)}" '
        f'fill="{ACCENT}"/>'
    )
    return width, height, parts


def svg(width, height, parts, scale=1.0, label="kiloJoule"):
    """An SVG document; ``scale`` sets its display size."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {_num(width)} {_num(height)}" '
        f'width="{_num(width * scale)}" height="{_num(height * scale)}" '
        f'role="img" aria-label="{label}">\n'
        f"<title>{label}</title>\n" + "\n".join(parts) + "\n</svg>\n"
    )


def png(svg_text, height):
    return Image.open(io.BytesIO(bytes(
        resvg_py.svg_to_bytes(svg_string=svg_text, height=height))))


def build(font, out):
    out.mkdir(parents=True, exist_ok=True)

    def write(name, data):
        path = out / name
        if isinstance(data, str):
            path.write_text(data, encoding="utf-8", newline="\n")
        elif isinstance(data, Image.Image):
            data.save(path, optimize=True)
        log.info("wrote %s", path)

    # Lockups: shown at half their drawn size (about 260 px wide), which
    # fits the docs sidebar; the PNGs are for the README, at 3x that.
    for name, kw in [("kilojoule-logo", {}), ("kilojoule-logo-dark", {"dark": True}),
                     ("kilojoule-logo-mono", {"mono": True})]:
        w, h, parts = lockup(font, **kw)
        text = svg(w, h, parts, scale=0.5)
        write(name + ".svg", text)
        if name != "kilojoule-logo-mono":
            write(name + ".png", png(text, 168))

    # Banners: the strip is shown at 0.6 of its drawn size (about 700 px
    # wide) and the centred one at 0.75 (about 380 px); the PNGs are twice
    # that, for the README.
    label = "kiloJoule: " + TAGLINE[0].lower() + TAGLINE[1:]
    for layout, stem, scale in [("strip", "kilojoule-banner", 0.6),
                                ("centered", "kilojoule-banner-centered", 0.75)]:
        for dark in (False, True):
            w, h, parts = banner(font, layout, dark)
            text = svg(w, h, parts, scale=scale, label=label)
            name = stem + ("-dark" if dark else "")
            write(name + ".svg", text)
            write(name + ".png", png(text, round(2 * scale * h)))

    icon = svg(100, 100, tile(font, "full"), scale=1.28)
    write("kilojoule-icon.svg", icon)
    write("kilojoule-icon-512.png", png(icon, 512))

    # Favicon: each size drawn for itself, not scaled from one.
    frames = {s: png(svg(100, 100, tile(font, d)), s)
              for s, d in [(16, "tiny"), (32, "small"), (48, "mid")]}
    path = out / "favicon.ico"
    frames[48].save(path, format="ICO", sizes=[(16, 16), (32, 32), (48, 48)],
                    append_images=[frames[16], frames[32]])
    log.info("wrote %s", path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--font", type=Path,
                        help="Space Grotesk variable font (downloaded if omitted)")
    parser.add_argument("--out", type=Path, default=OUT,
                        help=f"output folder (default {OUT})")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.font:
        build(Font(args.font), args.out)
        return
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "SpaceGrotesk.ttf"
        log.info("downloading %s", FONT_URL)
        urllib.request.urlretrieve(FONT_URL, path)
        build(Font(path), args.out)


if __name__ == "__main__":
    main()
