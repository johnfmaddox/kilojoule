"""Draw the picture of each of the gallery's parts (kilojoule/gallery/)

    python tools/build_gallery.py [ID ...]
"""

import io
import sys
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import schemdraw  # noqa: E402

from kilojoule import figures, gallery  # noqa: E402
from kilojoule.snippets._syntax import text_of  # noqa: E402

DPI = 160  # twice what the view shows it at


def draw(part):
    """The figure a part's cell draws"""
    space = {}
    exec("import kilojoule as kj\nfrom kilojoule.symbols import *", space)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # a drawing opens a window when it's done; there's none here
        warnings.filterwarnings("ignore", "FigureCanvasAgg is non-interactive")
        exec(text_of(part.whole()), space)
    if isinstance(space.get("d"), schemdraw.Drawing):
        return figures._drawing_figure(space["d"])
    return space["fig"]


def picture(part):
    """Its PNG, with few enough colors to be small"""
    from PIL import Image

    drawn = io.BytesIO()
    fig = draw(part)
    # as a notebook shows a plot, with room for its labels
    tight = {"bbox_inches": "tight"} if fig.axes[0].axison else {}
    fig.savefig(drawn, format="png", dpi=DPI, facecolor="white", transparent=False, **tight)
    plt.close("all")
    small = io.BytesIO()
    Image.open(drawn).convert("RGB").quantize(48).save(small, "PNG", optimize=True)
    return small.getvalue()


def main():
    folder = gallery._PICTURES
    folder.mkdir(exist_ok=True)
    parts = [gallery.get(id) for id in sys.argv[1:]] or gallery.load()
    if not sys.argv[1:]:
        for old in {p.name for p in folder.iterdir()} - {p.picture.name for p in parts}:
            (folder / old).unlink()
    for part in parts:
        part.picture.write_bytes(picture(part))
        print(f"{part.id}: {part.picture.stat().st_size}")


if __name__ == "__main__":
    sys.exit(main())
