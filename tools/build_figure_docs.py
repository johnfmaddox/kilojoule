"""Draw the pictures in docs/figures.md: the style card, and what the
page's own examples give (they're run as written). And a schematic that
another guide shows and no formula does: the cooling coil of
docs/exchangers.md.

    python tools/build_figure_docs.py
"""
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
import numpy as np

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "kilojoule"

from kilojoule import Quantity, figures as fs  # noqa: E402

OUT = ROOT / "docs" / "_static" / "figures"


def style_card():
    fig, ax = fs.canvas(13, 9)

    def heading(y, text):
        ax.text(0.2, y, text, fontsize=fs.FONT["size"], fontweight="bold", va="center")

    def caption(x, y, text, **kw):
        fs.label(ax, (x, y), text=text, size="small", **kw)

    heading(8.6, "Arrows")
    fs.heat_arrow(ax, (0.4, 7.9), (2.6, 7.9))
    caption(1.5, 7.35, "heat")
    fs.flow_arrow(ax, (3.4, 7.9), (5.6, 7.9))
    caption(4.5, 7.35, "fluid motion")
    fs.radiation_arrow(ax, (6.4, 7.9), (8.6, 7.9))
    caption(7.5, 7.35, "radiation")
    fs.dimension(ax, (9.4, 7.75), (12.6, 7.75), 0.25, "L", Quantity(0.1, "m"), gap=0, extend=0.1, label_pad=0.28)
    caption(11, 7.35, "dimension")

    heading(6.6, "Materials (cut solids)")
    for n, kind in enumerate(fs.MATERIALS):
        fs.material(ax, 0.4 + 2.1 * n, 5, 1.5, 1.2, kind)
        caption(1.15 + 2.1 * n, 4.65, kind)

    heading(3.9, "Fluids and labels")
    for n, kind in enumerate(fs.FLUID):
        fs.fluid(ax, 0.4 + 1.25 * n, 2.5, 1.05, 1, kind)
        caption(0.925 + 1.25 * n, 2.2, kind)
        if kind == "air":
            caption(0.925 + 1.25 * n, 3, "(empty)")
    fs.label(ax, (7, 3.2), r"T_\infty", Quantity(25, "degC"), ha="left")
    caption(7, 2.55, "given", ha="left")
    fs.label(ax, (9, 3.2), "q''", role="unknown", ha="left")
    caption(9, 2.55, "unknown", ha="left")
    fs.tube(ax, (11.6, 3), 1)
    fs.center_mark(ax, (11.6, 3), 0.5)
    caption(11.6, 2.2, "tube")

    heading(1.5, "Plot colors (in order)")
    for n, color in enumerate(fs.SERIES):
        ax.plot([0.4 + 1.5 * n, 1.3 + 1.5 * n], [0.75, 0.75], color=color, lw=1.5 * fs.LW["data"])
        caption(0.85 + 1.5 * n, 0.35, str(n + 1))
    return fig


def cooling_coil():
    """A cooling coil in a duct: air crosses finned tubes whose coolant goes row by row against it, and
    water condenses on the part of the surface that is below the air's dew point"""
    from matplotlib.patches import Circle

    fig, ax = fs.canvas(11.4, 5.6)

    def line(*points, lw="outline", color=None, ls="-", zorder=3):
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=color or fs.INK, lw=fs.LW[lw], ls=ls, zorder=zorder, solid_capstyle="round")

    def caption(x, y, text, **kw):
        fs.label(ax, (x, y), text=text, size="small", **kw)

    left, right, floor, roof = 3.7, 7.5, 1.5, 4.1
    # the duct, its floor open to a pan under the coil
    line((0.7, roof), (10.7, roof))
    line((0.7, floor), (left, floor), (left, 1.0), (right, 1.0), (right, floor), (10.7, floor))
    fs.fluid(ax, left, 1.0, right - left, 0.22, "water")
    line((right, 1.1), (8.5, 1.1), lw="thin", color=fs.INK2)
    caption(8.6, 1.1, "condensate", ha="left")
    # the fins, and the tubes cut across
    for x in np.arange(left, right + 0.01, 0.2):
        line((x, floor), (x, roof), lw="thin", color=fs.INK2, zorder=1.5)
    columns = np.linspace(left + 0.45, right - 0.45, 4)
    for n, x in enumerate(columns):
        for y in np.arange(floor + 0.45 + (0.3 if n % 2 else 0), roof - 0.2, 0.62):
            ax.add_patch(Circle((x, y), 0.17, facecolor=fs.FLUID["water"], edgecolor=fs.INK, lw=fs.LW["outline"],
                                zorder=3))
    # the coolant: in at the row the air leaves by, out at the row it enters by
    fs.flow_arrow(ax, (columns[-1], 5.1), (columns[-1], roof + 0.08))
    caption(columns[-1] + 0.2, 4.8, "coolant in", ha="left")
    fs.flow_arrow(ax, (columns[0], roof + 0.08), (columns[0], 5.1))
    caption(columns[0] - 0.2, 4.8, "coolant out", ha="right")
    # the air
    fs.flow_arrow(ax, (1.0, 2.8), (3.2, 2.8))
    caption(2.1, 3.25, "warm, humid air")
    fs.flow_arrow(ax, (8.0, 2.8), (10.2, 2.8))
    caption(9.1, 3.25, "cooler, drier air")
    # where the surface reaches the dew point
    edge = (columns[0] + columns[1])/2
    line((edge, 0.35), (edge, roof), lw="thin", color=fs.INK2, ls=(0, (4, 3)), zorder=4)
    caption((left + edge)/2, 0.6, "dry")
    caption((edge + right)/2, 0.6, "wet")
    for x in columns[1:]:
        for dx in (-0.25, 0.1):
            line((x + dx, floor - 0.05), (x + dx, 1.27), lw="thin", color=fs.ROLE["flow"], ls=(0, (1, 2)), zorder=4)
    return fig


def main():
    page = (ROOT / "docs" / "figures.md").read_text(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    fs.use_style()
    with tempfile.TemporaryDirectory() as folder:
        fs.save(style_card(), "style-card", folder)
        fs.save(cooling_coil(), "cooling-coil", folder)
        here = os.getcwd()
        os.chdir(folder)
        try:
            exec("\n".join(re.findall(r"```python\n(.*?)```", page, re.S)), {})
        finally:
            os.chdir(here)
        for svg in Path(folder).rglob("*.svg"):
            text = re.sub(r"\s*<dc:date>.*?</dc:date>", "", svg.read_text(encoding="utf-8"))
            text = re.sub(r"[ \t]+\n", "\n", text)
            (OUT / svg.name).write_text(text, encoding="utf-8", newline="\n")
            print(OUT / svg.name)


if __name__ == "__main__":
    main()
