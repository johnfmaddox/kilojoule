r"""
    export._style
    ~~~~~~~~~~~~~
    How an export looks, where that's not how the notebook does: the
    ``style`` of :func:`~kilojoule.export.export_html` and
    :func:`~kilojoule.export.export_pdf`, and the ``display.export_style``
    setting.

    An export is made from the notebook as it was saved, so a style
    changes what's in the outputs, not how they're made: it takes the
    colors out of their LaTeX and their tables, and writes a ± set small
    at the size of its value. The digits shown stay the ones shown.
"""

from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Any, Callable

#: what a style can change
CHANGES = {
    "black": "all text and math in black, and a value's uncertain digits like the others; pictures and plots keep "
             "their colors",
    "full-size": "the ± of an uncertainty at the size of its value",
    "unboxed": "no boxes, double underlines or shading around results",
}
#: export style: the changes it makes to what the notebook shows
EXPORT_STYLES = {
    "current": (),
    "report": ("black", "full-size"),
    "publication": ("black", "full-size", "unboxed"),
}


def export_style(text: str) -> str:
    """`text`, if it's an export style: one of :data:`EXPORT_STYLES`, or
    any of them and of :data:`CHANGES`, separated by commas
    (``"black,unboxed"``)

    :raises ValueError: if it isn't
    """
    if not isinstance(text, str):
        raise ValueError(f"must be an export style, such as 'report', not {text!r}")
    words = [word.strip().lower() for word in text.split(",")]
    choices = [*EXPORT_STYLES, *CHANGES]
    for word in words:
        if word not in choices:
            close = difflib.get_close_matches(word, choices, n=1)
            raise ValueError(f"{word!r} isn't an export style: use {', '.join(map(repr, EXPORT_STYLES))}, or any of "
                             f"{', '.join(map(repr, CHANGES))} separated by commas."
                             + (f" Did you mean {close[0]!r}?" if close else ""))
    return ",".join(dict.fromkeys(words))


def changes(style: str) -> frozenset:
    """The :data:`CHANGES` an export style makes"""
    return frozenset(change for word in export_style(style).split(",") for change in EXPORT_STYLES.get(word, (word,)))


def chosen(nb: dict[str, Any], style: str | None, here: bool) -> str:
    """The style to export `nb` in

    :param style: the one asked for, or ``None``
    :param here: whether `nb` is the notebook this runs in, whose setting
        is then the one now; for another it's the one it was run with,
        kept in its outputs, or else the setting here
    """
    from .._params import params

    if style is not None:
        return export_style(style)
    if not here:
        for cell in nb.get("cells", []):
            for out in cell.get("outputs", []) or []:
                kept = ((out.get("metadata") or {}).get("kilojoule") or {}).get("export_style")
                if kept is not None:
                    return export_style(kept)
    return params["display.export_style"]


# ------------------------------------------------------------------ the text

_COLORED_DIGITS_RE = re.compile(r"\{\\color(?:\[\w+\])?\{[^{}]*\}\{([\d.]+)\}\}")
_UNDERLINED_DIGITS_RE = re.compile(r"\\underline\{([\d.]+)\}")
_COLOR_RE = re.compile(r"\\(?:text)?color(?:\[\w+\])?\{[^{}]*\}[ \t]*")
_SHADE_RE = re.compile(r"\\colorbox(?:\[\w+\])?\{[^{}]*\}")
#: a color in an HTML tag's ``style``, not a ``background-color``
_CSS_COLOR_RE = re.compile(r"""(<[A-Za-z][^<>]*\bstyle=(["'])(?:(?!\2)[^<>])*?)(?<![\w-])color\s*:\s*(?:(?!\2)[^;<>])*;?\s*""")
_EMPTY_STYLE_RE = re.compile(r"""<span style=(["'])\s*\1>((?:(?!</?span\b).)*)</span>""", re.S)
#: in a table: a value's uncertain digits, and what's before the size of a ± set small
_DIGITS_SPAN_RE = re.compile(r'<span style="[^"<>]*">([\d.]+)</span>')
#: or of an interval's ends, (0.028 to 0.046)
_PM_SIZE_RE = re.compile(r'(<span style="[^"<>]*?)(?:;\s*)?font-size: \d+%(?=[^"<>]*">(?:±|\([-\d.]+\s+to\s))')
_SMALL = re.compile(r"\\script(?:script)?style (?=\\pm|\([-\d.]+\\ \\mathrm\{to\})")
#: a ± in a group of its own, and the spaces written around it, which a group or a smaller size needs
_PM_GROUP = re.compile(r"(?P<before>\\,|\\:|\\ |)(?P<open>\{+)\\pm(?:\\,|\\:|\s)")
_COLOR_AT_END_RE = re.compile(r"\\color(?:\[\w+\])?\{[^{}]*\}\Z")
_MATH_RE = re.compile(r"\$\$.*?\$\$|(?<![\\$])\$[^$\n]+?(?<!\\)\$|\\\[.*?\\\]|\\begin\{(\w+\*?)\}.*?\\end\{\1\}", re.S)


def _group_end(text: str, start: int) -> int:
    """Where the group that `start` is just inside of ends: the place of
    its ``}``, or -1 if it has none"""
    depth, i = 0, start
    while i < len(text):
        c = text[i]
        if c == "\\":
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            if not depth:
                return i
            depth -= 1
        i += 1
    return -1


def _unwrapped(text: str, before: str, after: str = "}") -> str:
    """`text` with each group that starts with `before` and ends with
    `after` replaced by what's in it"""
    at = 0
    while (start := text.find(before, at)) >= 0:
        inside = start + len(before)
        end = _group_end(text, inside)
        if end < 0 or not text.startswith(after, end):
            at = inside
            continue
        text = f"{text[:start]}{text[inside:end]}{text[end + len(after):]}"
        at = start
    return text


def _unshaded(text: str) -> str:
    """`text` with each shaded symbol as the symbol: a shade is four boxes,
    one for each size of math, and the first holds it"""
    at = 0
    while (start := text.find(r"\mathchoice{\colorbox", at)) >= 0:
        ends, i = [], start + len(r"\mathchoice")
        while len(ends) < 4 and text.startswith("{", i) and (end := _group_end(text, i + 1)) >= 0:
            ends.append((i + 1, end))
            i = end + 1
        found = len(ends) == 4 and re.fullmatch(
            r"\\colorbox\{[^{}]*\}\{\\\(\\displaystyle\s*(?:\\color\{[^{}]*\})?\s*(.*)\\\)\}",
            text[slice(*ends[0])], re.S)
        if not found:
            at = start + 1
            continue
        text = f"{text[:start]}{{{found.group(1)}}}{text[i:]}"
        at = start
    return text


def _full_size(text: str) -> str:
    """`text` with each ± set small, or in a color, as an ordinary one"""
    text = _SMALL.sub("", text)
    at = 0
    while (found := _PM_GROUP.search(text, at)) is not None:
        opened = len(found["open"])
        if _COLOR_AT_END_RE.search(text, 0, found.start()):
            at = found.end()  # in a color that stays: its group has to
            continue
        inside, end = found.end(), _group_end(text, found.end())
        if end < 0 or text[end:end + opened] != "}" * opened:
            at = found.end()
            continue
        # after units the ± is a percentage's, with a space in front of it
        lead = r"\ \pm " if found["before"] == r"\ " else r" \pm "
        text = f"{text[:found.start()]}{lead}{text[inside:end]}{text[end + opened:]}"
        at = found.start() + len(lead)
    return text


def _no_color(found: re.Match) -> str:
    """What a color command leaves: nothing, or a space where a letter
    after it would join the command before it"""
    text = found.string
    joins = text[found.end():found.end() + 1].isalpha() and re.search(r"\\[A-Za-z]+\Z", text[:found.start()][-40:])
    return " " if joins else ""


def _black_tags(text: str) -> str:
    """`text` with the colors of its HTML tags' text taken out"""
    while (new := _CSS_COLOR_RE.sub(r"\1", text)) != text:
        text = new
    return _EMPTY_STYLE_RE.sub(r"\2", text)


def restyled(text: str, made: frozenset) -> str:
    """`text`, LaTeX or Markdown or HTML with LaTeX in it, with the
    :data:`CHANGES` in `made`"""
    if "unboxed" in made:
        text = _unshaded(text)
        text = _unwrapped(_unwrapped(text, r"\boxed{"), r"\underline{\underline{", "}}")
    if "black" in made:
        text = _UNDERLINED_DIGITS_RE.sub(r"\1", _COLORED_DIGITS_RE.sub(r"\1", text))
        text = _SHADE_RE.sub(lambda m: r"\colorbox{lightgray}", _COLOR_RE.sub(_no_color, text))
        text = _black_tags(_DIGITS_SPAN_RE.sub(r"\1", text))
    if "full-size" in made:
        text = _EMPTY_STYLE_RE.sub(r"\2", _PM_SIZE_RE.sub(r"\1", _full_size(text)))
    return text


def _in_place(holder: dict, key: str, change: Callable[[str], str]) -> int:
    """Change the text `holder` has at `key`, which a notebook keeps as
    one string or as a list of lines; how many texts changed, 0 or 1"""
    kept = holder.get(key)
    if not isinstance(kept, (str, list)):
        return 0
    text = kept if isinstance(kept, str) else "".join(kept)
    new = change(text)
    if new == text:
        return 0
    holder[key] = new if isinstance(kept, str) else new.splitlines(keepends=True)
    return 1


def restyle_notebook(nb: dict[str, Any], style: str) -> int:
    """Give a notebook's saved outputs the look of an export style, in
    place. In the Markdown cells, which the author wrote, only the colors
    change.

    :returns: how many texts changed
    """
    made = changes(style)
    if not made:
        return 0
    count = 0
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "markdown" and "black" in made:
            def black(text):
                text = _MATH_RE.sub(lambda m: restyled(m.group(0), frozenset({"black"})), text)
                return _black_tags(text)

            count += _in_place(cell, "source", black)
        for out in cell.get("outputs", []) or []:
            data = out.get("data") or {}
            for kind in ("text/markdown", "text/latex", "text/html"):
                count += _in_place(data, kind, lambda text: restyled(text, made))
    return count


# ------------------------------------------------------------- the document

#: for a web page's head: links, and code if it's shown, in the text's color, and warnings on no color
_BLACK_CSS = ("<style>.jp-Notebook a, .jp-Notebook .highlight * "
              "{ color: inherit !important; }\n"
              '.jp-Notebook .jp-RenderedText[data-mime-type="application/vnd.jupyter.stderr"] '
              "{ background: none !important; }</style>\n")


def patch_html(path: str | Path, style: str) -> None:
    """Take the colors nbconvert's own template gives a page, of links and
    code and behind warnings, out of one exported in `style`"""
    path = Path(path)
    if "black" not in changes(style) or not path.is_file():
        return
    page = path.read_text(encoding="utf-8")
    path.write_text(page.replace("</head>", _BLACK_CSS + "</head>", 1), encoding="utf-8")


def patch_latex(path: str | Path, style: str) -> None:
    """Have LaTeX print in grays what its template gives a color, links
    and code, in a document exported in `style`"""
    path = Path(path)
    if "black" not in changes(style):
        return
    text = path.read_text(encoding="utf-8")
    path.write_text("\\PassOptionsToPackage{gray}{xcolor}\n" + text, encoding="utf-8")
