"""Run the front page's examples and keep what they give, so the docs' first
page and the README show what kiloJoule shows, not a copy typed by hand

    python tools/build_front_page.py [NAME ...] [--no-pictures] [--browser PATH]

Each ``docs/front/NAME.py`` is a small notebook: its cells start at ``# %%``
lines. A ``# %% hide`` cell runs and isn't shown. A ``# %% show: LABEL`` cell
is the code a page shows (``literalinclude`` from that line to the next
``# %%``, so no label may start with another), and what it gives is written to

- ``docs/front/out/LABEL.md``, which the docs' pages include (``docs/index.md``,
  ``tour.md``, ``instructors.md``), and
- ``docs/_static/front/LABEL.png``, a picture of it for the README, which
  GitHub and PyPI show without MathJax (taken with Edge or Chrome).

An example that raises, or warns, stops the build. kiloJoule's version in
an output is written as the release's (``CITATION.cff``), not the working
copy's. Afterward the pages are checked (``--check`` does only this, and so
does ``tests/test_front_page.py``): the numbers they state against the
library ("137 fluids" must be exact, "more than 300 formulas" must be true),
the cells and outputs the docs' pages name, the walkthroughs the pages show
(``tools/build_walkthrough.py`` builds them), the notebook a link to the browser
site opens (``tools/build_lite.py`` makes it), and the README's code against
the examples.
"""

import argparse
import base64
import html
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent
FRONT = ROOT / "docs" / "front"
OUT = FRONT / "out"
STATIC = ROOT / "docs" / "_static" / "front"
# The pages that show the examples or state the library's size: the front
# page and the pages it leads to, and the README
DOCS = [ROOT / "docs" / name for name in ("index.md", "tour.md", "start.md", "instructors.md")]
PAGES = DOCS + [ROOT / "README.md"]

CELL = re.compile(r"^# %% (hide|show: ([\w-]+))\s*$")
DATA_IMAGE = re.compile(r"data:image/png;base64,([A-Za-z0-9+/=]+)")
MATHJAX = "https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js"
BROWSERS = [
    "msedge", "chrome", "chromium", "google-chrome",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
]
PAGE = """<!doctype html>
<html><head><meta charset="utf-8">
<script>MathJax = {{tex: {{inlineMath: [['\\\\(', '\\\\)']]}}}};</script>
<script src="{mathjax}"></script>
<style>
html, body {{ margin: 0; background: #fff; }}
body {{ padding: 20px; display: inline-block; min-width: 320px; max-width: {width}px;
       font: 15px/1.5 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; color: #1f2328; }}
p, ul {{ margin: 0.5em 0; }}
mjx-container[display="true"] {{ margin: 0.55em 0 !important; }}
table {{ border-collapse: collapse; font-size: 13px; margin: 0.4em 0; }}
th, td {{ border: 1px solid #d0d7de; padding: 4px 8px; text-align: right; }}
th {{ background: #f6f8fa; }}
caption {{ display: none; }}
img {{ max-width: 100%; }}
figure {{ margin: 0.6em 0; }}
figcaption {{ display: none; }}
code {{ font: 13px ui-monospace, Consolas, monospace; background: #f6f8fa; padding: 1px 4px; border-radius: 4px; }}
a {{ color: #0969da; text-decoration: none; }}
</style></head>
<body>
{body}
</body></html>
"""


def cells(path):
    """The cells of an example: (label or None, source), in order"""
    found, label, lines = [], None, None
    for line in path.read_text(encoding="utf-8").splitlines():
        match = CELL.match(line)
        if match:
            if lines is not None:
                found.append((label, "\n".join(lines).strip("\n")))
            label, lines = match.group(2), []
        elif lines is None:
            raise SystemExit(f"{path.name}: starts outside a cell; begin with '# %% hide' or '# %% show: LABEL'")
        elif line.startswith("# %%"):
            raise SystemExit(f"{path.name}: {line!r} is neither '# %% hide' nor '# %% show: LABEL'")
        else:
            lines.append(line)
    if lines is not None:
        found.append((label, "\n".join(lines).strip("\n")))
    labels = [label for label, _ in found if label]
    for one in labels:
        for other in labels:
            if one != other and other.startswith(one):
                # a page finds a cell by the text of its line, so "solve" would find "solve-ode" too
                raise SystemExit(f"{path.name}: the label {other!r} starts with {one!r}; rename one")
    return found


def run(path):
    """Run an example in a kernel of its own; gives {label: outputs} and the kernel's kiloJoule version"""
    import nbformat
    from nbclient import NotebookClient

    probe = "import kilojoule as _kj\nprint(_kj.__file__)\nprint(_kj.__version__)"
    sources = [probe, *(source for _, source in cells(path))]
    notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(s) for s in sources])
    os.environ["PYTHONPATH"] = str(ROOT)  # the kernel's kiloJoule is this checkout's
    with tempfile.TemporaryDirectory() as folder:
        NotebookClient(notebook, timeout=300, kernel_name="python3",
                       resources={"metadata": {"path": folder}}).execute()
    where, version = notebook.cells[0].outputs[0].text.split()
    if Path(where).resolve().parent.parent != ROOT:
        raise SystemExit(f"{path.name}: ran with the kiloJoule in {where}, not this checkout's")
    shown = {}
    for (label, _), cell in zip(cells(path), notebook.cells[1:]):
        noise = "".join(o.get("text", "") for o in cell.outputs if o.output_type == "stream" and o.name == "stderr")
        if noise.strip():
            raise SystemExit(f"{path.name}, {label or 'a hidden cell'}: {noise.strip()[:600]}")
        if label:
            shown[label] = cell.outputs
    return shown, version


def release():
    """The version CITATION.cff gives the next release"""
    return re.search(r'^version: "?([^"\n]+)', (ROOT / "CITATION.cff").read_text(encoding="utf-8"), re.M).group(1)


def texts(label, outputs, version):
    """An output as (kind, text) pieces, kind 'markdown', 'html' or 'text', its pictures written to files"""
    count = 0

    def picture(data):
        nonlocal count
        count += 1
        name = f"{label}-{count}.png"
        (STATIC / name).write_bytes(base64.b64decode(data))
        return f"_static/front/{name}"

    pieces = []
    for output in outputs:
        if output.output_type == "stream":
            pieces.append(("text", output.text.rstrip()))
            continue
        data = output.data
        if "text/markdown" in data:
            text = re.sub(r"^#{1,6} +(.*)$", r"**\1**", data["text/markdown"], flags=re.M)
            pieces.append(("markdown", DATA_IMAGE.sub(lambda m: picture(m.group(1)), text).strip()))
        elif "text/html" in data:
            text = re.sub(r"\$([^$\n]+)\$", r"\\(\1\\)", data["text/html"])  # MathJax's own delimiters
            pieces.append(("html", DATA_IMAGE.sub(lambda m: picture(m.group(1)), text).strip()))
        elif "image/png" in data:
            pieces.append(("html", f'<img src="{picture(data["image/png"])}" alt="">'))
        elif data.get("text/plain", "").strip():
            pieces.append(("text", data["text/plain"].rstrip()))
    return [(kind, text.replace(version, release())) for kind, text in pieces]


def fragment(pieces):
    """What docs/index.md includes: Markdown for MyST"""
    parts = []
    for kind, text in pieces:
        if kind == "markdown":
            # the docs' MathJax numbers every align and gather environment, which a notebook doesn't
            text = re.sub(r"[ \t]*\\notag(?![A-Za-z])", "", text)
            parts.append(re.sub(r"\\(begin|end)\{(align|gather)\}", r"\\\1{\2*}", text))
        elif kind == "html":
            parts.append(f'<div class="kj-html tex2jax_process">\n{text}\n</div>')
        else:
            parts.append(f"```text\n{text}\n```")
    return "\n\n".join(parts) + "\n"


def page(pieces, width):
    """A page of its own for the picture"""
    from markdown_it import MarkdownIt
    from mdit_py_plugins.amsmath import amsmath_plugin
    from mdit_py_plugins.dollarmath import dollarmath_plugin

    def dollars(content, options):
        if options.get("display_mode"):
            return f"\\[{html.escape(content)}\\]"
        return f"\\({html.escape(content)}\\)"

    markdown = MarkdownIt("commonmark", {"html": True}).enable("table")
    markdown.use(dollarmath_plugin, renderer=dollars).use(amsmath_plugin, renderer=html.escape)
    body = []
    for kind, text in pieces:
        if kind == "markdown":
            body.append(markdown.render(text))
        elif kind == "html":
            body.append(text)
        else:
            body.append(f"<pre>{html.escape(text)}</pre>")
    body = "\n".join(body).replace('src="_static/front/', f'src="{STATIC.as_uri()}/')
    return PAGE.format(mathjax=MATHJAX, width=width, body=body)


def browser(given=None):
    for name in [given] if given else BROWSERS:
        found = shutil.which(name) or (name if Path(name).is_file() else None)
        if found:
            return found
    return None


def photograph(text, path, program, scale=2):
    """Draw a page in a headless browser and trim the picture to what's on it"""
    from PIL import Image, ImageChops, ImageOps

    with tempfile.TemporaryDirectory() as folder:
        source, shot = Path(folder) / "page.html", Path(folder) / "page.png"
        source.write_text(text, encoding="utf-8")
        subprocess.run(
            [program, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={folder}/profile",
             f"--force-device-scale-factor={scale}", "--window-size=1400,5000", "--virtual-time-budget=15000",
             "--edge-skip-compat-layer-relaunch",  # or Edge starts itself again, and ends before the picture is there
             f"--screenshot={shot}", source.as_uri()],
            check=True, capture_output=True, timeout=180)
        image = Image.open(shot).convert("RGB")
    box = ImageChops.difference(image, Image.new("RGB", image.size, "white")).getbbox()
    if box is None:
        raise SystemExit(f"{path.name}: the picture is empty")
    pad = 14 * scale
    image = image.crop((max(box[0] - pad, 0), max(box[1] - pad, 0),
                        min(box[2] + pad, image.width), min(box[3] + pad, image.height)))
    image = ImageOps.expand(image, border=scale, fill="#d0d7de")
    buffer = io.BytesIO()
    image.quantize(colors=128, dither=Image.Dither.NONE).save(buffer, "PNG", optimize=True)
    path.write_bytes(buffer.getvalue())


def facts():
    """What the pages say about the library's size: (count, phrase with {n})"""
    sys.path.insert(0, str(ROOT))
    import kilojoule as kj
    from kilojoule import diffusion, snippets, solid

    return [
        (len(list(kj.formulas.search())), "{n} formulas"),
        (len(solid.materials()), "{n} solids"),
        (len(solid.surfaces()), "{n} surfaces"),
        (len(kj.realfluid.fluids()), "{n} fluids"),
        (len(diffusion.pairs()), "{n} pairs of gases"),
        (len([s for s in snippets.load() if s.path.parent.name == "library"]), "{n} snippets"),
    ]


def check():
    """Problems in the pages: a count that's no longer true, an example that isn't there,
    README code that isn't an example's"""
    problems = []
    pages = {path: path.read_text(encoding="utf-8") for path in PAGES if path.exists()}
    for count, phrase in facts():
        noun = phrase.format(n="").strip()
        for path, text in pages.items():
            for more, stated in re.findall(rf"(more than )?\b(\d[\d,]*) {re.escape(noun)}", text, re.I):
                number = int(stated.replace(",", ""))
                if number >= count if more else number != count:
                    problems.append(f"{path.name} says {more}{stated} {noun}; the library has {count:,}")
    shown = {label: source for path in sorted(FRONT.glob("*.py")) for label, source in cells(path) if label}
    for path in DOCS:
        text = pages.get(path, "")
        for label in re.findall(r'^:(?:start-after|end-before): "# %% show: ([\w-]+)"', text, re.M):
            if label not in shown:
                problems.append(f"{path.name} shows the cell {label!r}, which no example in docs/front has")
        for name in re.findall(r"^```\{include\} front/out/([\w-]+\.md)", text, re.M):
            if not (OUT / name).exists():
                problems.append(f"{path.name} includes front/out/{name}, which isn't built")
    for path, text in pages.items():
        for name in sorted(set(re.findall(r"_static/walkthroughs/([\w-]+\.(?:html|gif|pdf))", text))):
            if not (ROOT / "docs" / "_static" / "walkthroughs" / name).exists():
                problems.append(f"{path.name} shows the walkthrough {name}, which isn't built "
                                "(tools/build_walkthrough.py)")
    site = (ROOT / "tools" / "build_lite.py").read_text(encoding="utf-8")
    for path, text in pages.items():
        for name in re.findall(r"github\.io/kilojoule/lab/index\.html\?path=([^)\s\"]+)", text):
            if f'("{unquote(name)}"' not in site:
                problems.append(f"{path.name} links to the browser site's {unquote(name)!r}, "
                                "which tools/build_lite.py doesn't make")
    for block in re.findall(r"```python\n(.*?)```", pages.get(ROOT / "README.md", ""), re.S):
        if block.strip("\n") not in shown.values():
            problems.append(f"README.md has code that isn't a shown cell of docs/front: {block.strip()[:60]!r}…")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("names", nargs="*", help="examples to run (default: all)")
    parser.add_argument("--no-pictures", action="store_true", help="skip the README's pictures")
    parser.add_argument("--browser", help="Edge, Chrome or Chromium, for the pictures")
    parser.add_argument("--check", action="store_true", help="only check the pages")
    args = parser.parse_args()

    if not args.check:
        OUT.mkdir(parents=True, exist_ok=True)
        STATIC.mkdir(parents=True, exist_ok=True)
        program = None if args.no_pictures else browser(args.browser)
        if not program and not args.no_pictures:
            print("No Edge or Chrome found: the pictures aren't made (--browser PATH names one).")
        for path in sorted(FRONT.glob("*.py")):
            if args.names and path.stem not in args.names:
                continue
            shown, version = run(path)
            for label, outputs in shown.items():
                for old in STATIC.glob(f"{label}-[0-9]*.png"):
                    old.unlink()
                pieces = texts(label, outputs, version)
                if not pieces:
                    continue
                (OUT / f"{label}.md").write_text(fragment(pieces), encoding="utf-8", newline="\n")
                if program:
                    photograph(page(pieces, 860), STATIC / f"{label}.png", program)
                print(f"{path.stem}: {label}")
    problems = check()
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
