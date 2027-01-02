"""A notebook as Markdown

``build`` writes each of a problem's notebooks as Markdown beside it, in
``Student/``, ``Solution/`` and ``Instructor/``, to read without Jupyter:
in Obsidian, VS Code or on GitHub. :func:`notebook_markdown` makes it:

- front matter with the title and the notebook it came from;
- Markdown cells as they are, their pasted images saved as files; raw
  cells (LaTeX for the worksheet and PDF) left out;
- code cells in ``python`` fences, and their outputs below them:
  Markdown as it is and LaTeX as display math, an ``align`` environment
  as ``aligned`` inside ``$$``, images saved in ``<name>_files/``, HTML as
  it is, text in plain fences.

A walkthrough's markers, and the text that is its script, are left out
(:mod:`kilojoule.walkthrough`).

Links in Markdown cells that point to a file beside the notebook are
rewritten to reach it from where the Markdown goes.
"""

from __future__ import annotations

import base64
import json
import shutil
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import quote, unquote
from collections.abc import Collection

from ..walkthrough._marks import strip_cell

GENERATED_BY = "kilojoule.assignments.markdown"

_ALIGN_RE = re.compile(r"\\(begin|end)\{(align|align\*|equation\*?|gather\*?)\}")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_LINK_RE = re.compile(r"(!?\[[^\]]*\]\(\s*<?)([^)\s>]+)(>?(?:\s+\"[^\"]*\")?\s*\))")
_SRC_RE = re.compile(r"""(\b(?:src|href)\s*=\s*["'])([^"']+)(["'])""", re.I)
_IMAGE_SUFFIX = {"image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "image/svg+xml": ".svg"}


#: the images' folder beside each Markdown file a problem folder's build writes
MARKDOWN_FILES = "Markdown_files"

@dataclass
class MarkdownExport:
    """What :func:`export_markdown` wrote

    :ivar path: the Markdown file
    :ivar files: the images it saved beside it
    """

    path: Path
    files: List[Path] = field(default_factory=list)


def _text(value) -> str:
    return "".join(value) if isinstance(value, list) else (value or "")


def _fence(text: str, info: str = "") -> str:
    """`text` in a code fence longer than any backtick run in it"""
    longest = max((len(m) for m in re.findall(r"`{3,}", text)), default=2)
    ticks = "`" * (longest + 1)
    return f"{ticks}{info}\n{text.rstrip()}\n{ticks}"


def _math(latex: str) -> str:
    """LaTeX output as display math Obsidian, VS Code and GitHub show:
    ``align`` environments become ``aligned`` inside ``$$``"""
    text = latex.strip()
    if text.startswith("$"):
        return text
    def inner(m):
        env = m.group(2)
        if env.startswith("equation"):
            return ""  # $$ is the equation
        return "\\" + m.group(1) + "{" + ("aligned" if env.startswith("align") else "gathered") + "}"

    # (what $$ holds has no equation numbers, and ``aligned`` takes no \\notag)
    text = re.sub(r"[ \t]*\\(?:notag|nonumber)(?![A-Za-z])", "", _ALIGN_RE.sub(inner, text))
    return f"$$\n{text.strip()}\n$$"


_WRAPPED_RE = re.compile(r"\$\$\s*(\\begin\{(align\*?|equation\*?|gather\*?)\}.*?\\end\{\2\})\s*\$\$", re.S)
_BARE_RE = re.compile(r"\\begin\{(align\*?|equation\*?|gather\*?)\}.*?\\end\{\1\}", re.S)


def _display_math(text: str) -> str:
    """Markdown whose ``\\begin{align}`` blocks (``%%kilojoule``'s, bare
    or in ``$$``) are display math Obsidian, VS Code and GitHub show"""
    text = _WRAPPED_RE.sub(lambda m: _math(m.group(1)), text)
    return _BARE_RE.sub(lambda m: _math(m.group(0)), text)


def relink(text: str, source_dir: Path, out_dir: Path, keep: Collection[str] = ()) -> str:
    """Markdown `text` written relative to `source_dir`, with each
    relative link rewritten to reach the same place from `out_dir`, except
    those to the files `keep` names (copied there, at the same relative
    paths) or that are there already"""
    source_dir, out_dir = Path(source_dir), Path(out_dir)
    if source_dir.resolve() == out_dir.resolve():
        return text
    kept = {Path(k).as_posix() for k in keep}

    def fix(m):
        target = m.group(2)
        plain = unquote(target.split("#")[0].split("?")[0])
        if (not plain or re.match(r"^[a-z][a-z0-9+.-]*:", plain, re.I) or plain.startswith(("/", "#"))
                or Path(plain).as_posix() in kept or _exists(out_dir / plain)):
            return m.group(0)
        rel = Path(os.path.relpath(source_dir / plain, out_dir)).as_posix()
        rest = target[len(target.split("#")[0].split("?")[0]):]  # an anchor or a query
        return m.group(1) + quote(rel) + rest + m.group(3)

    return _SRC_RE.sub(fix, _LINK_RE.sub(fix, text))


def _exists(path: Path) -> bool:
    try:
        return path.exists()
    except (OSError, ValueError):
        return False


def _title(nb: dict, fallback: str) -> str:
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "markdown":
            for line in _text(cell.get("source")).split("\n"):
                m = re.match(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$", line)
                if m:
                    return re.sub(r"<!--.*?-->", "", m.group(1)).strip() or fallback
    return fallback


def notebook_markdown(nb: dict, name: str, files_dir: Optional[str] = None, source_dir: Optional[Path] = None,
                      out_dir: Optional[Path] = None) -> tuple[str, dict[str, bytes]]:
    """A notebook's JSON as Markdown

    :param nb: the notebook
    :param name: the notebook's file name, for the front matter
    :param files_dir: the folder, relative to the Markdown, images go in
        (default: ``<stem>_files``)
    :param source_dir: the notebook's folder, for rewriting links
    :param out_dir: the Markdown's folder, for rewriting links
    :returns: ``(text, {relative path: bytes})`` -- the Markdown and the
        images to save beside it
    """
    stem = Path(name).stem
    files_dir = files_dir or f"{stem}_files"
    images: Dict[str, bytes] = {}

    def image(data: str, mime: str, label: str) -> str:
        suffix = _IMAGE_SUFFIX[mime]
        raw = data.encode("utf-8") if mime == "image/svg+xml" else base64.b64decode(data)
        rel = f"{files_dir}/{label}{suffix}"
        images[rel] = raw
        return f"![{label}]({quote(rel)})"

    title = _title(nb, stem)
    blocks = ["---", f"title: {json.dumps(title, ensure_ascii=False)}", f"source: {json.dumps(name)}",
              f"generated_by: {GENERATED_BY}", "---"]
    out = ["\n".join(blocks)]
    for index, cell in enumerate(nb.get("cells", [])):
        kind = cell.get("cell_type")
        written = _text(cell.get("source"))
        text = strip_cell(kind, written)
        if kind == "code" and written.strip() and not text.strip():
            continue  # it was all for the walkthrough, and so is what it shows
        if kind == "markdown":
            if source_dir is not None and out_dir is not None:
                text = relink(text, Path(source_dir), Path(out_dir))  # before the attachments' links are made
            for key, bundle in (cell.get("attachments") or {}).items():
                for mime, data in bundle.items():
                    if mime in _IMAGE_SUFFIX and f"attachment:{key}" in text:
                        label = f"cell{index}-{Path(key).stem}"
                        link = image(_text(data), mime, label)
                        text = text.replace(f"attachment:{key}", link[len(f"![{label}]("):-1])
            if text.strip():
                out.append(text.strip("\n"))
        elif kind == "code":
            if text.strip():
                out.append(_fence(text, "python"))
            for k, output in enumerate(cell.get("outputs", []), start=1):
                block = _output(output, lambda data, mime, k=k: image(data, mime, f"cell{index}-output{k}"))
                if block:
                    out.append(block)
    return "\n\n".join(out) + "\n", images


def _output(output: dict, image) -> Optional[str]:
    """One output as Markdown, or ``None``"""
    kind = output.get("output_type")
    if kind == "stream":
        text = _ANSI_RE.sub("", _text(output.get("text")))
        return _fence(text, "text") if text.strip() else None
    if kind == "error":
        trace = "\n".join(_ANSI_RE.sub("", line) for line in output.get("traceback", []))
        return _fence(trace or f"{output.get('ename')}: {output.get('evalue')}", "text")
    data = output.get("data") or {}
    if "text/markdown" in data:
        return _display_math(_text(data["text/markdown"])).strip("\n") or None
    if "text/latex" in data:
        return _math(_text(data["text/latex"]))
    for mime in _IMAGE_SUFFIX:
        if mime in data:
            return image(_text(data[mime]), mime)
    if "text/html" in data:
        return _text(data["text/html"]).strip() or None
    if "text/plain" in data:
        text = _text(data["text/plain"])
        if re.fullmatch(r"<[\w.]+ object(?: at 0x[0-9a-f]+)?>", text.strip()):
            return None  # an object's repr with nothing to show
        return _fence(text, "text") if text.strip() else None
    return None


def export_markdown(notebook: str | Path, output: str | Path | None = None, source_dir: Path | None = None,
                    files: str | None = None) -> MarkdownExport:
    """Write a notebook as Markdown

    :param notebook: the notebook
    :param output: the Markdown's path (default: beside the notebook,
        ``<name>.md``)
    :param source_dir: the folder the notebook's links are relative to
        (default: the notebook's)
    :param files: the folder beside it for its images (default:
        ``<name>_files``); a problem folder's build gives each of its
        folders' Markdown :data:`MARKDOWN_FILES`, so a long title doesn't
        make the images' paths twice as long
    :returns: a :class:`MarkdownExport`
    """
    notebook = Path(notebook).resolve()
    path = Path(output).resolve() if output else notebook.with_suffix(".md")
    nb = json.loads(notebook.read_bytes().decode("utf-8"))
    files = files or f"{path.stem}_files"
    if files != f"{path.stem}_files":
        shutil.rmtree(path.parent / f"{path.stem}_files", ignore_errors=True)  # one written with the default folder
    text, images = notebook_markdown(nb, notebook.name, files_dir=files,
                                     source_dir=Path(source_dir or notebook.parent), out_dir=path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    written = []
    old = path.parent / files
    if old.is_dir():  # images of an earlier export
        for stale in old.iterdir():
            if stale.is_file() and f"{old.name}/{stale.name}" not in images:
                stale.unlink()
    for rel, raw in images.items():
        dest = path.parent / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
        written.append(dest)
    return MarkdownExport(path, written)
