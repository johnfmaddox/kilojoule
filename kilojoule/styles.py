"""
    styles
    ~~~~~~
    How ``%%kilojoule`` output highlights a symbol or a line, by its role
    (roadmap feature 2, "Styles by role").

    Each role has a :class:`Style`, a mark under the symbol, a color, a
    decoration, or any of them together, set in one place,
    :data:`kilojoule.params`::

        from kilojoule import params, Style

        params["styles.unknown"] = Style(mark="circle")
        setup("thermo", styles={"emphasis": {"color": "blue", "decoration": "boxed"}})

    or in your own ``kilojoule.toml``, which applies to every notebook::

        [styles]
        unknown = { mark = "?", color = "red" }

    The roles (:data:`ROLES`):

    - ``unknown``: a name or table entry with no value yet (a ``?``
      under it)
    - ``design``: a design variable, ``Design(...)``, that the optimizer
      picks but hasn't yet (an open diamond under it), so "the optimizer
      picks this" reads differently from "this is missing"
    - ``known``: a name or table entry with a value, in a calculation's
      symbolic form (no style)
    - ``solved``: a name or table entry whose value the solver found
      (roadmap feature 4), in the solver's report and where later lines
      use it (no style; a check mark with ``styles.mark_resolved``)
    - ``optimized``: a design variable the optimizer has picked a value
      for (roadmap feature 14), in its report and where later lines use
      it (no style; a filled diamond with ``styles.mark_resolved``)
    - ``result``: a calculation's result, the ``r`` stage (no style)
    - ``emphasis``: a line marked ``#[emph]``, or ``Equation(...,
      emph=True)``: what ``#[box]`` would box (double underlined)

    The defaults are black marks and rules (D213): they read the same in
    a grayscale print and on a dark theme, and they leave the equations
    looking like the rest of the page. A value that has been found, by
    the solver or the optimizer, is an ordinary value, so by default it
    looks like one; ``params["styles.mark_resolved"] = True`` marks both
    (:data:`RESOLVED`, D214).

    A style is expanded into plain LaTeX (``\\underset``, ``\\color``,
    ``\\underline``, ``\\boxed``, ``\\boldsymbol``, ``\\colorbox``). LaTeX,
    MathJax 2 and 3, and KaTeX all draw every one but the last, so the
    notebook and the PDF match; MathJax 2 as nbconvert's HTML export
    loads it has no ``\\colorbox``, so ``shaded`` shows there as an error
    in red. The colors are the names all of them know (:data:`COLORS`),
    and the marks are the ones all of them draw (:data:`MARKS`). Printed
    in grayscale, or read by someone who can't tell the colors apart, a
    color alone is lost, so pair a color with a mark or a decoration.
    Bold is offered, but isn't a default: a bold symbol usually means a
    vector.
"""

import difflib
from dataclasses import dataclass
from typing import Optional

__all__ = ["Style", "ROLES", "COLORS", "SHADES", "DECORATIONS", "MARKS", "RESOLVED", "style", "apply", "applied",
           "row"]

#: the roles a style can be set for, and what each highlights
ROLES = {
    "unknown": "a name or table entry with no value yet, in %%kilojoule output",
    "design": "a design variable (Design(...)) the optimizer hasn't picked yet, in %%kilojoule output",
    "known": "a name or table entry with a value, in a calculation's symbolic form",
    "solved": "a name or table entry whose value the solver found, in %%kilojoule output",
    "optimized": "a design variable the optimizer has picked a value for, in %%kilojoule output",
    "result": "a calculation's result (the r stage)",
    "emphasis": "a line marked #[emph] (or Equation(..., emph=True)): what #[box] would box",
}

#: the color names LaTeX's xcolor (without options), MathJax and KaTeX
#: all know
COLORS = (
    "red", "green", "blue", "cyan", "magenta", "yellow", "black", "gray", "white",
    "darkgray", "lightgray", "brown", "lime", "olive", "orange", "pink", "purple",
    "teal", "violet",
)

#: the colors a ``shaded`` style can have: light enough for the black
#: symbol on them to read, in a light or a dark theme
SHADES = ("lightgray", "yellow", "pink", "cyan", "lime", "orange")

#: decoration: (LaTeX before, LaTeX after); ``shaded`` is built in
#: :meth:`Style._parts`, since its color is the background's
_DECORATIONS = {
    "underline": ("\\underline{", "}"),
    "double underline": ("\\underline{\\underline{", "}}"),
    "boxed": ("\\boxed{", "}"),
    "bold": ("\\boldsymbol{", "}"),
    "shaded": None,
}
#: the decorations a style can have
DECORATIONS = tuple(_DECORATIONS)

#: mark: its LaTeX, drawn under the symbol. These are the ones pdfLaTeX,
#: XeLaTeX and LuaLaTeX (with ``amssymb``), MathJax 2 and 3, and KaTeX
#: all draw (checked 2026-12-26); a filled star or a filled triangle has
#: no glyph in Latin Modern Math, which nbconvert's PDFs use
MARKS = {
    "?": "?",
    "check": "\\checkmark",
    "circle": "\\circ",
    "filled circle": "\\bullet",
    "diamond": "\\diamond",
    "filled diamond": "\\blacklozenge",
    "square": "\\square",
    "filled square": "\\blacksquare",
    "triangle": "\\triangle",
    "star": "\\star",
}


def _not_one_of(what, value, choices):
    close = difflib.get_close_matches(str(value), choices, n=1)
    hint = f" Did you mean {close[0]!r}?" if close else ""
    return f"{value!r} isn't a {what} kiloJoule knows; use one of {', '.join(map(repr, choices))}.{hint}"


@dataclass(frozen=True)
class Style:
    """How a role is highlighted: a mark under the symbol, a color, a
    decoration, any of them together, or none (no highlight)

    :param color: a color name from :data:`COLORS`, or ``None``; it
        colors the symbol and its mark. With ``shaded``, the shade's
        color, from :data:`SHADES` (light gray if ``None``), with the
        symbol on it in black
    :param decoration: ``"underline"``, ``"double underline"``,
        ``"boxed"``, ``"bold"``, ``"shaded"`` (a highlighter's background),
        or ``None``
    :param mark: a small mark under the symbol, from :data:`MARKS`:
        ``"?"``, ``"check"``, ``"circle"``, ``"filled circle"``,
        ``"diamond"``, ``"filled diamond"``, ``"square"``, ``"filled
        square"``, ``"triangle"``, ``"star"``; or ``None``
    :raises ValueError: for a color, decoration or mark that isn't one of
        these, or a shade too dark for a black symbol on it to read
    """

    color: Optional[str] = None
    decoration: Optional[str] = None
    mark: Optional[str] = None

    def __post_init__(self):
        if self.color is not None and self.color not in COLORS:
            raise ValueError(_not_one_of("color", self.color, COLORS))
        if self.decoration is not None and self.decoration not in _DECORATIONS:
            raise ValueError(_not_one_of("decoration", self.decoration, DECORATIONS))
        if self.mark is not None and self.mark not in MARKS:
            raise ValueError(_not_one_of("mark", self.mark, tuple(MARKS)))
        if self.decoration == "shaded" and self.color is not None and self.color not in SHADES:
            raise ValueError(
                f"{self.color!r} is too dark to shade with: the symbol on a shade is black, so "
                f"use one of {', '.join(map(repr, SHADES))}")

    @classmethod
    def of(cls, value) -> "Style":
        """`value` as a style: a :class:`Style`; a dict with ``color``,
        ``decoration`` and ``mark`` (any can be left out, as in a TOML
        file); or ``None``, no highlight

        :raises ValueError: for anything else
        """
        if isinstance(value, cls):
            return value
        if value is None:
            return cls()
        if isinstance(value, dict):
            extra = set(value) - {"color", "decoration", "mark"}
            if extra:
                raise ValueError(
                    f"a style has a color, a decoration and a mark, not {', '.join(sorted(map(repr, extra)))}")
            return cls(**value)
        raise ValueError(
            f"must be a style, such as Style(mark='?'), Style(color='red', decoration='underline') or "
            f"{{'mark': '?'}}, or None for none; not {value!r}")

    def __bool__(self):
        return self.color is not None or self.decoration is not None or self.mark is not None

    def _marked(self) -> tuple:
        """(LaTeX before, LaTeX after) what the mark goes under. The
        outer group makes the symbol and its mark one ordinary symbol:
        an exponent goes on the pair, and the spacing around it is a
        symbol's, in every renderer"""
        if self.mark is None:
            return "", ""
        return f"{{\\underset{{{MARKS[self.mark]}}}{{", "}}"

    def _parts(self) -> tuple:
        """(LaTeX before, LaTeX after) the styled text, for every
        decoration but ``shaded``"""
        before, after = _DECORATIONS.get(self.decoration) or ("", "")
        under, done = self._marked()
        before, after = under + before, after + done
        if self.color is not None:
            # the styled text is \color's own group, {\color{red}{...}}:
            # MathJax 2 reads that group as \color's second argument, and
            # MathJax 3, KaTeX and LaTeX as a group after the switch, so
            # all four draw it ({\color{red}\underline{x}} fails in MathJax 2)
            before, after = f"{{\\color{{{self.color}}}{{{before}", f"{after}}}}}"
        return before, after

    def _shaded(self, latex: str) -> str:
        """`latex` on a shade. ``\\colorbox`` holds text, so the symbol goes
        back into math with ``\\( \\)`` (a ``$`` would end the ``$...$`` it's
        in, in Markdown), in black (a dark theme's light text wouldn't read
        on a light shade). A text box keeps its size in an exponent, so
        ``\\mathchoice`` gives one box for each math style: display (a
        fraction keeps its size), text, and the two script sizes."""
        shade = self.color or "lightgray"
        return "\\mathchoice" + "".join(
            f"{{\\colorbox{{{shade}}}{{\\({size} \\color{{black}} {latex}\\)}}}}"
            for size in ("\\displaystyle", "\\textstyle", "\\scriptstyle", "\\scriptscriptstyle"))

    def apply(self, latex: str) -> str:
        """`latex` in this style (nothing, left as it is)"""
        if not self or not latex.strip():
            return latex
        if self.decoration == "shaded":
            before, after = self._marked()
            return f"{before}{self._shaded(latex)}{after}"
        before, after = self._parts()
        return f"{before}{latex}{after}"

    def applied(self, latex: str) -> str:
        """`latex` in this style, unless it already is"""
        if not self or not latex.strip():
            return latex
        if self.decoration == "shaded":
            # the first box's start, and the last box's end
            empty = self._shaded("")
            under, done = self._marked()
            before, after = under + empty[:empty.index("\\)")], "\\)}}" + done
        else:
            before, after = self._parts()
        if latex.startswith(before) and latex.endswith(after):
            return latex
        return self.apply(latex)


#: each role's style unless :data:`kilojoule.params` says otherwise
DEFAULTS = {
    "unknown": Style(mark="?"),
    "design": Style(mark="diamond"),
    "known": Style(),
    "solved": Style(),
    "optimized": Style(),
    "result": Style(),
    "emphasis": Style(decoration="double underline"),
}

#: what ``params["styles.mark_resolved"]`` gives a value that was found,
#: where its role has no style of its own: a check for what the solver
#: found, and the design variable's diamond filled in for what the
#: optimizer picked
RESOLVED = {
    "solved": Style(mark="check"),
    "optimized": Style(mark="filled diamond"),
}


def style(role: str) -> Style:
    """The style of `role` now: ``params["styles.<role>"]``, or for a
    value that was found and has no style there, its mark in
    :data:`RESOLVED` when ``params["styles.mark_resolved"]`` is on"""
    from ._params import params

    found = params[f"styles.{role}"]
    if not found and role in RESOLVED and params["styles.mark_resolved"]:
        return RESOLVED[role]
    return found


def apply(role: str, latex: str) -> str:
    """`latex` in the style of `role`"""
    return style(role).apply(latex)


def applied(role: str, latex: str) -> str:
    """`latex` in the style of `role`, unless it already is"""
    return style(role).applied(latex)


def row(role: str, text: str) -> str:
    """An ``align`` row `text` in the style of `role`, from its alignment
    point: the ``&`` stays outside, since a style's braces can't hold it"""
    if "&" in text:
        return f"& {apply(role, text.replace('&', '', 1).strip())}"
    return apply(role, text.strip())
