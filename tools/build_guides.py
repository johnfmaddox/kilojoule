"""Run the examples in the guides and write what they give into the pages, so
a guide shows what kiloJoule shows, not a copy typed by hand

    python tools/build_guides.py [PAGE ...] [--theory] [--check]

A guide is one Markdown file in ``docs/`` that reads as it is in Obsidian, on
GitHub and in the built docs: the tool writes each output into the page
itself, between two comments. A page takes part when it has such comments.
With no page named, every page that has them is built.

The formula sets' theory pages (``kilojoule/formulas/SET/theory/*.md`` and
``kilojoule/formulas/concepts/*.md``) are built the same way: name one by
its path, or give ``--theory`` for every one that has outputs. A plot of
theirs goes into the ``figures`` folder beside the page.

In a page:

- every ```` ```python ```` block is a cell. The cells run in order, in one
  kernel for the page, as a notebook run from the top;
- ``<!-- kj:output -->`` and ``<!-- kj:end -->``, after a cell, hold what
  that cell gives. The tool replaces what's between them. A cell without
  them runs and isn't shown;
- ``<!-- kj:setup`` ... ``-->`` is a cell the page doesn't show: the lines
  inside the comment are run. With ``<!-- kj:output plain -->`` after it,
  the Markdown it displays goes into the page as it is, with no callout: a
  table made from the library, such as the list of settings;
- ``<!-- kj:skip -->`` before a block leaves it out: a fragment, or code that
  needs something a build doesn't have;
- ``<!-- kj:raises -->`` before a block says its error is the point. What's
  shown is the error as the cell shows it, or for a plain cell the end of
  its traceback. Without it, a cell that raises stops the
  build, and so does one that warns, unless ``<!-- kj:warns -->`` is before
  it, which shows the warning.

What a cell gives is written as an ``> [!example] Output`` callout, with an
empty line after its title:

- an equation block (``\\begin{align}``) as ``$$`` math, which every reader
  of Markdown draws;
- a table (the states table, a summary) as a Markdown table;
- a plot as a picture in ``docs/_static/guides``, named for the page;
- anything printed as a ``text`` block.

kiloJoule's version in an output is written as the release's
(``CITATION.cff``), not the working copy's. ``--check`` writes nothing and
fails if a page isn't what a build would make it.
"""

import argparse
import base64
import os
import re
import sys
import tempfile
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
STATIC = DOCS / "_static" / "guides"
FORMULAS = ROOT / "kilojoule" / "formulas"


def pictures_of(path):
    """Where a page's plots are kept, and how the page links them: ``(folder, start of the link)``"""
    if path.resolve().parent == DOCS:
        return STATIC, "_static/guides/"
    return path.resolve().parent / "figures", "figures/"

OUTPUT, PLAIN, END = "<!-- kj:output -->", "<!-- kj:output plain -->", "<!-- kj:end -->"
SETUP = "<!-- kj:setup"
MARKS = {"<!-- kj:skip -->": "skip", "<!-- kj:raises -->": "raises", "<!-- kj:warns -->": "warns"}
FENCE = re.compile(r"^(```+)\s*python\s*$")
DATA_IMAGE = re.compile(r"!\[([^\]]*)\]\(data:image/png;base64,([A-Za-z0-9+/=]+)\)|"
                        r"<img[^>]*src=\"data:image/png;base64,([A-Za-z0-9+/=]+)\"[^>]*>")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
#: a plot shown with its caption (PropertyPlot.show, kj.figures): the picture, then the caption's text
FIGURE = re.compile(r"<figure[^>]*>\s*<img[^>]*src=\"data:image/png;base64,([A-Za-z0-9+/=]+)\"[^>]*>\s*"
                    r"(?:<figcaption[^>]*>(.*?)</figcaption>)?\s*</figure>", re.S)


class Cell:
    """A cell of a page: its code, how it's marked, and the lines its output goes between"""

    def __init__(self, source, mark=None, shown=True):
        self.source = source
        self.mark = mark
        self.shown = shown
        self.output = None  # (first, last): the page's lines between its two comments
        self.plain = False  # its output goes in as it is, with no callout


def read(text):
    """A page's lines and its cells, in order"""
    lines = text.split("\n")
    cells, mark, i = [], None, 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith(SETUP):
            end = next((j for j in range(i, len(lines)) if lines[j].strip().endswith("-->")), None)
            if end is None:
                raise SystemExit(f"line {i + 1}: a `{SETUP}` comment with no `-->`")
            first = lines[i].strip()[len(SETUP):]
            body = ([first] if first.strip() and end != i else []) + lines[i + 1:end]
            cells.append(Cell("\n".join(body).strip("\n"), shown=False))
            i = end + 1
            continue
        if line in MARKS:
            mark = MARKS[line]
        elif FENCE.match(line):
            fence = FENCE.match(line).group(1)
            end = next((j for j in range(i + 1, len(lines)) if lines[j].strip() == fence), None)
            if end is None:
                raise SystemExit(f"line {i + 1}: a code block that doesn't end")
            if mark != "skip":
                cells.append(Cell("\n".join(lines[i + 1:end]), mark=mark))
            mark, i = None, end + 1
            continue
        elif line in (OUTPUT, PLAIN):
            end = next((j for j in range(i + 1, len(lines)) if lines[j].strip() == END), None)
            if end is None:
                raise SystemExit(f"line {i + 1}: `{line}` with no `{END}`")
            if not cells or cells[-1].output is not None:
                raise SystemExit(f"line {i + 1}: `{line}` doesn't follow a cell of its own")
            cells[-1].output, cells[-1].plain = (i, end), line == PLAIN
            i = end
        elif line:
            mark = None if not line.startswith("<!--") else mark
        i += 1
    return lines, cells


def joined(outputs):
    """A cell's outputs, with printed text the kernel happened to send in pieces as one"""
    whole = []
    for output in outputs:
        if whole and output.output_type == whole[-1].output_type == "stream" and output.name == whole[-1].name:
            whole[-1].text += output.text
        else:
            whole.append(output)
    return whole


def run(name, cells):
    """Run a page's cells in a kernel of its own: each cell's outputs, and the kernel's kiloJoule version"""
    import nbformat
    from nbclient import NotebookClient

    probe = ("import kilojoule as _kj\nprint(_kj.__file__)\nprint(_kj.__version__)\n"
             "%config InlineBackend.figure_formats = ['png']")
    notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(s) for s in [probe, *(c.source for c in cells)]])
    os.environ["PYTHONPATH"] = str(ROOT)  # the kernel's kiloJoule is this checkout's
    # on Windows the kernel can still hold the folder for a moment after it's done: leaving the
    # folder behind then is no reason to lose the run
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        NotebookClient(notebook, timeout=300, kernel_name="python3", allow_errors=True,
                       resources={"metadata": {"path": folder}}).execute()
    where, version = notebook.cells[0].outputs[0].text.split()[:2]
    if Path(where).resolve().parent.parent != ROOT:
        raise SystemExit(f"{name}: ran with the kiloJoule in {where}, not this checkout's")
    results = []
    for number, (cell, ran) in enumerate(zip(cells, notebook.cells[1:]), start=1):
        what = f"{name}, cell {number} ({cell.source.strip().splitlines()[0][:50] if cell.source.strip() else 'empty'})"
        errors = [o for o in ran.outputs if o.output_type == "error"]
        noise = "".join(o.get("text", "") for o in ran.outputs if o.output_type == "stream" and o.name == "stderr")
        if errors and cell.mark != "raises":
            raise SystemExit(f"{what} raised {errors[0].ename}: {errors[0].evalue[:800]}")
        if cell.mark == "raises" and not errors:
            raise SystemExit(f"{what} is marked `raises` and didn't")
        if noise.strip() and cell.mark != "warns" and not errors:
            raise SystemExit(f"{what} warned: {noise.strip()[:800]}")
        if cell.mark == "warns" and not noise.strip():
            raise SystemExit(f"{what} is marked `warns` and didn't")
        results.append(joined(ran.outputs))
    return results, version


def release():
    """The version CITATION.cff gives the next release"""
    return re.search(r'^version: "?([^"\n]+)', (ROOT / "CITATION.cff").read_text(encoding="utf-8"), re.M).group(1)


class _Table(HTMLParser):
    """The rows of an HTML table, and its caption"""

    def __init__(self):
        super().__init__()
        self.rows, self.caption, self._cell, self._into = [], "", None, None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            self._cell, self._into = [], "cell"
        elif tag == "caption":
            self._cell, self._into = [], "caption"
        elif tag == "br" and self._cell is not None:
            self._cell.append(" ")

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._into == "cell":
            self.rows[-1].append(" ".join("".join(self._cell).split()))
            self._cell = self._into = None
        elif tag == "caption" and self._into == "caption":
            self.caption = " ".join("".join(self._cell).split())
            self._cell = self._into = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def table(text):
    """An HTML table as a Markdown one; ``None`` if `text` isn't one plain table"""
    if text.count("<table") != 1 or "rowspan" in text or "colspan" in text:
        return None
    parser = _Table()
    parser.feed(text)
    rows = [row for row in parser.rows if row]
    if len(rows) < 2 or len({len(row) for row in rows}) != 1:
        return None

    def cell(value):
        return value.replace("|", "\\|") or " "

    lines = ["| " + " | ".join(cell(v) for v in rows[0]) + " |", "|" + " --- |" * len(rows[0])]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows[1:]]
    return (f"**{parser.caption}**\n\n" if parser.caption else "") + "\n".join(lines)


#: LaTeX's commands spelled with punctuation, and the same ones spelled with letters
_IN_LETTERS = {r"\,": r"\thinspace ", r"\!": r"\negthinspace ", r"\{": r"\lbrace ", r"\}": r"\rbrace ", r"\|": r"\Vert ",
               r"\%": r"\verb!%!"}
_CODE = r"<!--.*?-->|^(?P<quote>(?:> ?)*) *(?P<fence>`{3,}|~{3,}).*?^(?P=quote) *(?P=fence)[^\n]*$|(?P<ticks>`+)(?!`).*?(?<!`)(?P=ticks)(?!`)"
_MATH = r"\$\$.*?\$\$|(?<![\\$])\$(?=[^\s$])(?:[^$\n]*[^\s$\\])?\$(?![$\d])"


def github_math(text):
    r"""Markdown with its math written so that GitHub draws it too, and the same in Obsidian and the docs

    GitHub reads the Markdown in an equation before the equation. It takes the backslash off
    punctuation, so ``\,`` becomes a comma and ``\%`` starts a comment that swallows the rest of the
    line; it can take the underscores in a line of text for italics; and it doesn't see math that
    touches a word or a bracket. ``\%`` is written ``\verb!%!``, the one form that all three draw as a
    percent sign. Math in a line of text can't hold a ``\begin``: write that as ``$$`` math.
    """
    # a unit with a subscript, as a table's heading has it: [kg$_\mathrm{w}$/kg$_\mathrm{a}$]
    text = re.sub(r"\[((?:\w+\$_\\mathrm\{\w+\}\$/?)+)\]",
                  lambda m: "[ $" + re.sub(r"(\w+)\$_(\\mathrm\{\w+\})\$", r"\\mathrm{\1}_{\2}", m.group(1)) + "$ ]", text)

    def math(match):
        found = match.group()
        if not found.startswith("$"):
            return found
        found = found.replace(r"\mathrm{\%}", r"\%")
        # a name with an underscore in it
        found = re.sub(r"\\mathrm\{(\w+(?:\\_\w+)+)\}|(?<![\\\w])\w+(?:\\_\w+)+",
                       lambda m: r"\verb!" + (m.group(1) or m.group()).replace(r"\_", "_") + "!", found)
        if found.startswith("$$"):
            # a row that ends in the middle of a line: its backslashes stay whole only at the end of one
            quote = re.match(r"[> ]*", text[text.rfind("\n", 0, match.start()) + 1:]).group()
            found = re.sub(r"\\\\[ \t]*(?=[^\s\[\\]|\\\w)", lambda m: "\\\\\n" + quote, found)
        found = re.sub(r"\\\\|\\[^\w\s]", lambda m: _IN_LETTERS.get(m.group(), m.group()), found)
        found = re.sub(r"(\\(?:thinspace|negthinspace|lbrace|rbrace|Vert)) +",
                       lambda m: m.group(1) + ("" if found[m.end():m.end() + 1] in tuple("\\$}") else " "), found)
        if not found.startswith("$$"):
            found = re.sub(r"(?<=[^\w\s\\])_(?=\S)", "_ ", found)
        return found

    return re.sub(f"{_CODE}|{_MATH}", math, text, flags=re.S | re.M)


def equations(text):
    """Markdown with each ``align`` or ``gather`` block as ``$$`` math, which Obsidian, GitHub and the docs all draw,
    and a heading as bold text (a heading inside an output would join the page's own)"""

    def block(match):
        environment, body = match.groups()
        # a labeled equation's number, written where it goes: `aligned` takes no \\tag, and neither
        # does the `split` the docs put around an equation of several lines
        body = re.sub(r"\s*\\tag\{([^}]*)\}", lambda m: f" \\qquad ({m.group(1)})", body)
        body = re.sub(r"[ \t]*\\notag(?![A-Za-z])", "", body)
        # (a comment ends with its line, so its row's \\ can be on the next)
        body = re.sub(r"[ \t]*%kilojoule-(?:label|note)\{[^}]*\}(\n\s*(?=\\\\))?", lambda m: " " if m.group(1) else "", body)
        body = re.sub(r"[ \t]{2,}(?=\\\\(?:\[[^\]]*\])?\n)", " ", body)
        body = re.sub(r"%kilojoule-eqref\{[^}]*\}\n\s*", "", body)  # before a reference in the solver's steps
        return f"$$\n\\begin{{{environment}ed}}{body}\\end{{{environment}ed}}\n$$"

    text = re.sub(r"\\begin\{(align|gather)\*?\}(.*?)\\end\{\1\*?\}", block, text, flags=re.S)
    # the comments kiloJoule puts around a reference's number, for its own later runs
    text = re.sub(r"<!--/?kilojoule-eqref(?:\{[^}]*\})?-->", "", text)
    text = re.sub(r' data-kilojoule-note(?:s|="\d+")', "", text)  # and the attributes of a footnote's mark
    text = re.sub(r"^#{1,6} +(.*)$", r"**\1**", text, flags=re.M)
    return github_math(re.sub(r"\n{3,}", "\n\n", text).strip())


def error(output):
    """An error as a %%kilojoule cell shows it: how to see the full traceback, the line that raised it, and
    its name and message with the notes added to it. For a plain cell, whose traceback is long, only the
    name, the message and the notes"""
    lines = ANSI.sub("", "\n".join(output.traceback)).split("\n")
    if lines[0].startswith("Traceback, your own code only"):
        return "\n".join(line.rstrip() for line in lines).rstrip()
    start = max((i for i, line in enumerate(lines) if line.startswith(f"{output.ename}:")), default=None)
    if start is None:
        return f"{output.ename}: {ANSI.sub('', output.evalue).rstrip()}"
    return "\n".join(line.rstrip() for line in lines[start:]).rstrip()


def written(page, number, outputs, version, pictures, plain=False, linked="_static/guides/"):
    """A cell's outputs as the Markdown that goes in the page: a callout, or with `plain` as they are"""
    count = 0

    def saved(data):
        nonlocal count
        count += 1
        name = f"{page}-{number}{'-' + str(count) if count > 1 else ''}.png"
        pictures[name] = base64.b64decode(data)
        return f"{linked}{name}"

    def picture(match):
        return f"![{match.group(1) or 'What the cell draws'}]({saved(match.group(2) or match.group(3))})"

    def figure(match):
        caption = " ".join(re.sub(r"<[^>]+>", "", match.group(2) or "").split())
        return f"![{caption or 'What the cell draws'}]({saved(match.group(1))})" + (f"\n\n*{caption}*" if caption else "")

    parts = []
    for output in outputs:
        if output.output_type == "stream":
            parts.append(f"```text\n{ANSI.sub('', output.text).rstrip()}\n```")
        elif output.output_type == "error":
            parts.append(f"```text\n{error(output)}\n```")
        else:
            data = output.data
            if "text/markdown" in data:
                parts.append(equations(DATA_IMAGE.sub(picture, data["text/markdown"])))
            elif "text/latex" in data:  # kj.Summary() in a plain cell: an align block with nothing around it
                parts.append(equations(data["text/latex"]))
            elif "text/html" in data:
                parts.append(github_math(table(data["text/html"]) or "")
                             or DATA_IMAGE.sub(picture, FIGURE.sub(figure, data["text/html"])).strip())
            elif "image/png" in data:
                parts.append(f"![What the cell draws]({saved(data['image/png'])})")
            elif data.get("text/plain", "").strip():
                parts.append(f"```text\n{data['text/plain'].rstrip()}\n```")
    body = "\n\n".join(part for part in parts if part).replace(version, release())
    if not body:
        raise SystemExit(f"{page}, output {number}: the cell gives nothing to show")
    if plain:
        return body.split("\n")
    # the empty line keeps the title a paragraph of its own where a callout is only a quote (GitHub),
    # or it runs into the output and the math after it isn't read as math
    return ["> [!example] Output", ">"] + [(">" if not line.strip() else f"> {line}") for line in body.split("\n")]


def build(path):
    """A page with its outputs written in: (text, pictures), pictures as {file name: bytes}"""
    text = path.read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in text else "\n"
    lines, cells = read(text.replace("\r\n", "\n"))
    results, version = run(path.name, cells)
    pictures, number = {}, 0
    for cell, outputs in reversed(list(zip(cells, results))):
        if cell.output is None:
            continue
        first, last = cell.output
        lines[first + 1:last] = [None]  # filled below, once the outputs are numbered from the top
    number = 0
    placed = iter([(cell, outputs) for cell, outputs in zip(cells, results) if cell.output is not None])
    out = []
    for line in lines:
        if line is None:
            cell, outputs = next(placed)
            number += 1
            out += written(path.stem, number, outputs, version, pictures, plain=cell.plain,
                           linked=pictures_of(path)[1])
        else:
            out.append(line)
    return newline.join(out), pictures


def theory_pages():
    """The formula sets' theory pages that have outputs"""
    found = [*FORMULAS.glob("*/theory/*.md"), *FORMULAS.glob("concepts/*.md")]
    return sorted(p for p in found if "<!-- kj:output" in p.read_text(encoding="utf-8"))


def pages(names, theory=False):
    if names:
        found = [Path(name) if Path(name).is_file() else DOCS / (name if name.endswith(".md") else name + ".md")
                 for name in names]
        missing = [p.name for p in found if not p.is_file()]
        if missing:
            raise SystemExit(f"no such page in docs/, and no such file: {', '.join(missing)}")
        return found
    if theory:
        return theory_pages()
    return sorted(p for p in DOCS.glob("*.md") if "<!-- kj:output" in p.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("pages", nargs="*", help="pages in docs/, by name, or files by their paths "
                                                 "(default: every page in docs/ with outputs)")
    parser.add_argument("--theory", action="store_true", help="the formula sets' theory pages, not the pages in docs/")
    parser.add_argument("--check", action="store_true", help="write nothing; fail if a page would change")
    args = parser.parse_args()
    stale = []
    for path in pages(args.pages, args.theory):
        text, pictures = build(path)
        static = pictures_of(path)[0]
        old = sorted(static.glob(f"{path.stem}-[0-9]*.png")) if static.is_dir() else []
        same = (text == path.read_bytes().decode("utf-8") and {p.name for p in old} == set(pictures)
                and all((static / name).read_bytes() == data for name, data in pictures.items()))
        if args.check:
            if not same:
                stale.append(path.name)
            print(f"{path.name}: {'up to date' if same else 'would change'}")
            continue
        for picture in old:
            if picture.name not in pictures:
                picture.unlink()
        if pictures:
            static.mkdir(parents=True, exist_ok=True)
        for name, data in pictures.items():
            if not (static / name).is_file() or (static / name).read_bytes() != data:
                (static / name).write_bytes(data)
        if text != path.read_bytes().decode("utf-8"):
            path.write_bytes(text.encode("utf-8"))
        print(f"{path.name}: {'unchanged' if same else 'written'}, {len(pictures)} picture(s)")
    if stale:
        raise SystemExit(f"not up to date: {', '.join(stale)}. Run python tools/build_guides.py")


if __name__ == "__main__":
    main()
