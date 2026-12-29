"""Build docs/_static/walkthrough-themes.webp: a small walkthrough in each of
the themes that come with tools/build_walkthrough.py, side by side

    python tools/build_theme_picture.py [--browser PATH]

Run it after a theme is added or changed. It needs Edge or Chrome, and the
internet for MathJax.
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import build_walkthrough as builder  # noqa: E402
from build_front_page import browser  # noqa: E402

PICTURE = builder.ROOT / "docs" / "_static" / "walkthrough-themes.webp"
ACROSS, WIDE, TALL, GAP = 4, 960, 412, 18
#: a still has no buttons; here they're part of what a theme colors
BUTTONS = "<style>.still .kj-move { display: inline-block; }</style></head>"
SAMPLE = """---
cell: "%%kilojoule"
---
# {}

{}.

## Start with the area

```python
A = pi*D**2/4
V = Vdot/A
```

## Use a wider pipe

What a step adds has one color, and what changes with it has another.

```python replace A =
A = pi*(2*D)**2/4  # twice as wide
```
"""


def shows(area, speed):
    """What the sample's cell shows, as kiloJoule writes it with each line's part marked"""
    import nbformat

    lines = [r"A &= " + area + r"\\ &= " + ("0.0019635" if speed == "2.5465" else "0.007854") + r"\ \mathrm{m^2}",
             r"V &= \frac{\dot{V}}{A}\\ &= " + speed + r"\ \mathrm{\frac{m}{s}}"]
    text = "".join(f"<!--kilojoule-line{{{n}}}-->\n\n\\begin{{align}}\n{line}\n\\end{{align}}\n\n<!--/kilojoule-line-->\n\n"
                   for n, line in enumerate(lines, 2))
    return [nbformat.v4.new_output("display_data", data={"text/markdown": text})]


def main():
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--browser", help="Edge, Chrome or Chromium")
    program = browser(parser.parse_args().browser)
    if not program:
        raise SystemExit("No Edge or Chrome found (--browser PATH names one).")
    outputs = [shows(r"\frac{\pi \cdot D^{2}}{4}", "2.5465"), shows(r"\frac{\pi \cdot (2 \cdot D)^{2}}{4}", "0.63662")]

    themes = [("kilojoule", "The default"), *builder.themes().items()]
    rows = -(-len(themes) // ACROSS)
    size = ACROSS * (WIDE + GAP) + GAP, rows * (TALL + GAP) + GAP
    with tempfile.TemporaryDirectory() as folder:
        # every theme's page in a frame of one sheet, so one browser draws them all
        frames = ""
        for name, words in themes:
            made = builder.page(builder.parse(SAMPLE.format(name, words), name), outputs, name, look=builder.Look(name))
            (Path(folder) / f"{name}.html").write_text(made.replace("</head>", BUTTONS, 1), encoding="utf-8")
            frames += f'<iframe src="{name}.html?still#2" width="{WIDE}" height="{TALL}"></iframe>'
        sheet, shot = Path(folder) / "sheet.html", Path(folder) / "shot.png"
        sheet.write_text(f"<!doctype html><style>body {{ margin: 0; padding: {GAP}px 0 0 {GAP}px; background: #c9ced5; "
                         f"width: {size[0] - GAP}px; }} iframe {{ border: 0; background: #fff; float: left; "
                         f"margin: 0 {GAP}px {GAP}px 0; }}</style>{frames}", encoding="utf-8")
        # a taller window than the picture, as the window's own edges take some of it
        subprocess.run([program, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={folder}/profile",
                        f"--window-size={size[0]},{size[1] + 200}", "--virtual-time-budget=20000",
                        f"--screenshot={shot}", sheet.as_uri()], check=True, capture_output=True, timeout=250)
        picture = Image.open(shot).convert("RGB").crop((0, 0, *size))
    # in full color: a palette of a few hundred turns some of the themes into each other
    picture.resize((size[0] // 2, size[1] // 2), Image.Resampling.LANCZOS).save(PICTURE, quality=88, method=6)
    print(f"{PICTURE}  ({PICTURE.stat().st_size / 1024:.0f} kB)")


if __name__ == "__main__":
    main()
