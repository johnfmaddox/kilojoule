"""
    styles
    ~~~~~~
    How ``%%showcalc`` output highlights a symbol or a line, by its role
    (roadmap feature 2, "Styles by role").

    Each role has a :class:`Style`, a color and a decoration, set in one
    place, :data:`kilojoule.params`::

        from kilojoule import params, Style

        params["styles.unknown"] = Style(color="blue", decoration="boxed")
        setup("thermo", styles={"emphasis": {"color": "purple", "decoration": "boxed"}})

    or in your own ``kilojoule.toml``, which applies to every notebook::

        [styles]
        unknown = { color = "orange", decoration = "underline" }

    The roles (:data:`ROLES`):

    - ``unknown``: a name or table entry with no value yet (red and
      underlined)
    - ``design``: a design variable, ``Design(...)``, that the optimizer
      picks but hasn't yet (purple and boxed), so "the optimizer picks
      this" reads differently from "this is missing"
    - ``known``: a name or table entry with a value, in a calculation's
      symbolic form (no style)
    - ``solved``: a name or table entry whose value the solver found
      (roadmap feature 4), in the solver's report and where later lines
      use it (shaded lime, like a highlighter)
    - ``result``: a calculation's result, the ``r`` stage (no style)
    - ``emphasis``: a line marked ``#[emph]``, or ``Equation(...,
      emph=True)``: what ``#[box]`` would box (blue and double
      underlined)

    A style is expanded into plain LaTeX (``\\color``, ``\\underline``,
    ``\\boxed``, ``\\boldsymbol``, ``\\colorbox``), which LaTeX, MathJax and KaTeX all
    draw, so the notebook and the PDF match. The colors are the names all
    three know (:data:`COLORS`). Printed in grayscale, or read by someone
    who can't tell the colors apart, a color alone is lost, so each
    default pairs its color with a decoration, and no two defaults share
    one. Bold is offered, but isn't a default: a bold symbol usually means
    a vector.
"""

import difflib
from dataclasses import dataclass
from typing import Optional

__all__ = ["Style", "ROLES", "COLORS", "SHADES", "DECORATIONS", "style", "apply", "applied", "row"]

#: the roles a style can be set for, and what each highlights
ROLES = {
    "unknown": "a name or table entry with no value yet, in %%showcalc output",
    "design": "a design variable (Design(...)) the optimizer hasn't picked yet, in %%showcalc output",
    "known": "a name or table entry with a value, in a calculation's symbolic form",
    "solved": "a name or table entry whose value the solver found, in %%showcalc output",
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


def _not_one_of(what, value, choices):
    close = difflib.get_close_matches(str(value), choices, n=1)
    hint = f" Did you mean {close[0]!r}?" if close else ""
    return f"{value!r} isn't a {what} kiloJoule knows; use one of {', '.join(map(repr, choices))}.{hint}"


@dataclass(frozen=True)
class Style:
    """How a role is highlighted: a color, a decoration, both, or
    neither (no highlight)

    :param color: a color name from :data:`COLORS`, or ``None``. With
        ``shaded``, the shade's color, from :data:`SHADES` (light gray if
        ``None``), with the symbol on it in black
    :param decoration: ``"underline"``, ``"double underline"``,
        ``"boxed"``, ``"bold"``, ``"shaded"`` (a highlighter's background),
        or ``None``
    :raises ValueError: for a color or decoration that isn't one of these,
        or a shade too dark for a black symbol on it to read
    """

    color: Optional[str] = None
    decoration: Optional[str] = None

    def __post_init__(self):
        if self.color is not None and self.color not in COLORS:
            raise ValueError(_not_one_of("color", self.color, COLORS))
        if self.decoration is not None and self.decoration not in _DECORATIONS:
            raise ValueError(_not_one_of("decoration", self.decoration, DECORATIONS))
        if self.decoration == "shaded" and self.color is not None and self.color not in SHADES:
            raise ValueError(
                f"{self.color!r} is too dark to shade with: the symbol on a shade is black, so "
                f"use one of {', '.join(map(repr, SHADES))}")

    @classmethod
    def of(cls, value) -> "Style":
        """`value` as a style: a :class:`Style`; a dict with ``color``
        and ``decoration`` (either can be left out, as in a TOML file);
        or ``None``, no highlight

        :raises ValueError: for anything else
        """
        if isinstance(value, cls):
            return value
        if value is None:
            return cls()
        if isinstance(value, dict):
            extra = set(value) - {"color", "decoration"}
            if extra:
                raise ValueError(
                    f"a style has a color and a decoration, not {', '.join(sorted(map(repr, extra)))}")
            return cls(**value)
        raise ValueError(
            f"must be a style, such as Style(color='red', decoration='underline') or "
            f"{{'color': 'red', 'decoration': 'underline'}}, or None for none; not {value!r}")

    def __bool__(self):
        return self.color is not None or self.decoration is not None

    def _parts(self) -> tuple:
        """(LaTeX before, LaTeX after) the styled text, for every
        decoration but ``shaded``"""
        before, after = _DECORATIONS.get(self.decoration) or ("", "")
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
            return self._shaded(latex)
        before, after = self._parts()
        return f"{before}{latex}{after}"

    def applied(self, latex: str) -> str:
        """`latex` in this style, unless it already is"""
        if not self or not latex.strip():
            return latex
        if self.decoration == "shaded":
            # the first box's start, and the last box's end
            empty = self._shaded("")
            before, after = empty[:empty.index("\\)")], "\\)}}"
        else:
            before, after = self._parts()
        if latex.startswith(before) and latex.endswith(after):
            return latex
        return self.apply(latex)


#: each role's style unless :data:`kilojoule.params` says otherwise
DEFAULTS = {
    "unknown": Style(color="red", decoration="underline"),
    "design": Style(color="purple", decoration="boxed"),
    "known": Style(),
    "solved": Style(color="lime", decoration="shaded"),
    "result": Style(),
    "emphasis": Style(color="blue", decoration="double underline"),
}


def style(role: str) -> Style:
    """The style of `role` now (``params["styles.<role>"]``)"""
    from ._params import params

    return params[f"styles.{role}"]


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
