"""
    styles
    ~~~~~~
    How ``%%kilojoule`` output highlights a symbol or a line, by its role
    ("Styles by role").

    Each role has a :class:`Style`, a mark ahead of the symbol or under
    it, a color, a decoration, or any of them together, set in one place,
    :data:`kilojoule.params`::

        from kilojoule import params, Style

        params["styles.unknown"] = Style(mark="circle")
        setup("thermo", styles={"emphasis": {"color": "blue", "decoration": "boxed"}})

    or in your own ``kilojoule.toml``, which applies to every notebook::

        [styles]
        unknown = { mark = "?", mark_position = "below", color = "red" }

    The roles (:data:`ROLES`):

    - ``unknown``: a name or table entry with no value yet (gray, with
      a raised orange dot ahead of it)
    - ``design``: a design variable, ``Design(...)``, that the optimizer
      picks but hasn't yet (gray, with a small raised blue diamond ahead
      of it), so "the optimizer picks this" reads differently from "this
      is missing"
    - ``known``: a name or table entry with a value, in a calculation's
      symbolic form (no style)
    - ``solved``: a name or table entry whose value the solver found, in the
      solver's report and where later lines use it (no style; a check mark
      with ``styles.mark_resolved``)
    - ``optimized``: a design variable the optimizer has picked a value
      for, in its report and where later lines use
      it (no style; a filled diamond with ``styles.mark_resolved``)
    - ``result``: a calculation's result, the ``r`` stage (no style)
    - ``emphasis``: a line marked ``#[emph]``, or ``Equation(...,
      emph=True)``: what ``#[box]`` would box (double underlined)
    - ``uncertainty``: the ± and what follows it, where a value is shown
      with its uncertainty
    - ``correlation_uncertainty``: the same for a correlation's own
      uncertainty, where it's a second ±
    - ``uncertain_digits``: a value's digits from the first one its
      uncertainty reaches, ``.61`` of 109.61 ± 0.22
    - ``correlation_digits``: the digits ahead of those that only a
      correlation's own uncertainty reaches, the ``09`` of
      109.61 ± 0.22 ± 27

    These last four are styled together, by the digit style
    (:data:`DIGIT_STYLES`) that ``params["display.digit_style"]`` names:
    as kiloJoule comes, ``"matched"``, each ± and the digits it reaches in
    one color, gray for the inputs' and orange for a correlation's. A
    cell's ``--digit-style`` and a line's ``#[digit_style=...]`` say
    otherwise for that cell or line. ``styles.uncertainty`` and the other
    three are ``"auto"``, as the digit style has them; a style given to one
    of them is used in place of the digit style's, for that role alone.

    What has no value yet is gray, with a small mark raised ahead of
    it, where an exponent would sit on the other side: a line
    with one is no taller than a line without, and its parentheses keep
    their size, which a mark under the symbol doesn't manage (it adds
    60 to 100% to the line spacing where the symbol is in parentheses).
    The marks are the logo's orange (:data:`ORANGE`) and a lighter tint
    of its blue (:data:`BLUE`), which both read on a light and on a dark
    theme; printed in grayscale, the dot and the diamond still differ by
    shape. A value that has been found, by the solver or the optimizer,
    is an ordinary value, so by default it looks like one;
    ``params["styles.mark_resolved"] = True`` marks both
    (:data:`RESOLVED`). ``emphasis`` is a black rule.

    A style is expanded into plain LaTeX (``{}^{...}``, ``\\underset``,
    ``\\color``, ``\\underline``, ``\\boxed``, ``\\boldsymbol``,
    ``\\colorbox``). LaTeX, MathJax 2 and 3, and KaTeX all draw every one
    but the last, so the notebook and the PDF match; MathJax 2 as
    nbconvert's HTML export loads it has no ``\\colorbox``, so ``shaded``
    shows there as an error in red. A color is one of the names all of
    them know (:data:`COLORS`), or any color as ``"#RRGGBB"``. The
    notebook's engines read that as it is; LaTeX can't (a ``#`` there is
    a macro's parameter), so kiloJoule's own PDF routes
    (:func:`kilojoule.export.export_pdf`, worksheets, keys, rubrics)
    rewrite it as ``\\color[HTML]{RRGGBB}`` with :func:`for_latex` before
    they compile. Plain ``jupyter nbconvert --to pdf`` doesn't, and stops
    on it: use ``export_pdf``, or a named color. The marks are the ones
    all of them draw (:data:`MARKS`). Printed in grayscale, or read by
    someone who can't tell the colors apart, a color alone is lost, so
    pair a color with a mark or a decoration, or turn colors off:
    ``params["display.no_color"] = True`` has every style in black and
    grays, and what only a color told apart underlined.
    Bold is offered, but isn't a default: a bold symbol usually means a
    vector.
"""

from __future__ import annotations

import contextlib
import contextvars
import difflib
import re
from dataclasses import dataclass, replace
from typing import Callable, Iterator, Optional

__all__ = ["Style", "ROLES", "COLORS", "ORANGE", "BLUE", "SHADES", "DECORATIONS", "MARKS", "MARK_POSITIONS", "SIZES",
           "RESOLVED", "DIGIT_STYLES", "style", "apply", "applied", "row", "for_latex"]

#: the roles a style can be set for, and what each highlights
ROLES = {
    "unknown": "a name or table entry with no value yet, in %%kilojoule output",
    "design": "a design variable (Design(...)) the optimizer hasn't picked yet, in %%kilojoule output",
    "known": "a name or table entry with a value, in a calculation's symbolic form",
    "solved": "a name or table entry whose value the solver found, in %%kilojoule output",
    "optimized": "a design variable the optimizer has picked a value for, in %%kilojoule output",
    "result": "a calculation's result (the r stage)",
    "emphasis": "a line marked #[emph] (or Equation(..., emph=True)): what #[box] would box",
    "uncertainty": "the ± and the uncertainty after a value shown with one",
    "correlation_uncertainty": "a correlation's own ±, where it's written apart",
    "uncertain_digits": "the part of a value from the first digit its uncertainty reaches",
    "correlation_digits": "the part of a value that only a correlation's own uncertainty reaches",
}

#: the color names LaTeX's xcolor (without options), MathJax and KaTeX
#: all know
COLORS = (
    "red", "green", "blue", "cyan", "magenta", "yellow", "black", "gray", "white",
    "darkgray", "lightgray", "brown", "lime", "olive", "orange", "pink", "purple",
    "teal", "violet",
)

#: the logo's orange, the default mark of an unknown
ORANGE = "#E07A2F"
#: a lighter tint of the logo's blue (#1F4E79, which is lost on a dark
#: theme), the default mark of a design variable
BLUE = "#3B82C4"

_HEX = re.compile(r"#[0-9A-Fa-f]{6}")
#: what a color given as ``"#RRGGBB"`` matches, for the settings' schema
HEX_PATTERN = "^#[0-9A-Fa-f]{6}$"


def _is_color(value) -> bool:
    return value in COLORS or (isinstance(value, str) and _HEX.fullmatch(value) is not None)


def for_latex(text: str) -> str:
    """`text` with each ``\\color{#RRGGBB}`` as ``\\color[HTML]{RRGGBB}``,
    which is how LaTeX (xcolor) spells what MathJax and KaTeX read as a
    ``#`` color; what a LaTeX document made from kiloJoule output has to
    go through before it's compiled"""
    return re.sub(r"\\color\{#([0-9A-Fa-f]{6})\}", lambda m: f"\\color[HTML]{{{m.group(1).upper()}}}", text)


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

#: mark: its LaTeX, drawn ahead of the symbol or under it. These are the ones pdfLaTeX,
#: XeLaTeX and LuaLaTeX (with ``amssymb``), MathJax 2 and 3, and KaTeX
#: all draw; a filled star or a filled triangle has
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


#: size: its LaTeX, the sizes every renderer has: an exponent's, and an
#: exponent's exponent's
SIZES = {
    "small": "\\scriptstyle ",
    "smaller": "\\scriptscriptstyle ",
}

#: where a mark goes: raised ahead of the symbol, which keeps the line's
#: height, or under it
MARK_POSITIONS = ("ahead", "below")

#: mark: (its size, the space after it) when it's ahead of the symbol,
#: where they aren't :data:`_AHEAD_DEFAULT`: the dot needs a little room
#: before an ``h``, and the diamond is heavy at an exponent's size
_AHEAD = {
    "filled circle": ("", "-1mu"),
    "filled diamond": ("\\scriptscriptstyle ", "-2mu"),
    "diamond": ("", "-2mu"),
}
_AHEAD_DEFAULT = ("", "-3mu")


#: the setting ``display.no_color``: nothing kiloJoule draws has a hue
no_color = False
_GRAYS = ("black", "gray", "white", "darkgray", "lightgray")


def _is_gray(color) -> bool:
    """Whether `color` is black, white or a gray (or ``None``)"""
    return color is None or color in _GRAYS or (color[0] == "#" and color[1:3].lower() == color[3:5].lower()
                                                == color[5:7].lower())


def _not_one_of(what, value, choices):
    close = difflib.get_close_matches(str(value), choices, n=1)
    hint = f" Did you mean {close[0]!r}?" if close else ""
    return f"{value!r} isn't a {what} kiloJoule knows; use one of {', '.join(map(repr, choices))}.{hint}"


@dataclass(frozen=True)
class Style:
    """How a role is highlighted: a mark ahead of the symbol or under
    it, a color, a decoration, any of them together, or none (no
    highlight)::

        kj.params["styles.unknown"] = kj.Style(mark="?", color="red")   # a red ? under each unknown
        kj.params["styles.result"] = kj.Style(decoration="boxed")       # each result in a box
        kj.params["styles.emphasis"] = kj.Style("yellow", "shaded")     # #[emph] lines highlighted
        kj.setup("thermo", styles={"unknown": {"mark": "circle"}})      # a style as a dict, in setup

    :param color: a color name from :data:`COLORS`, any color as
        ``"#RRGGBB"``, or ``None``; it colors the symbol, and its mark
        unless `mark_color` says otherwise. With ``shaded``, the shade's
        color, from :data:`SHADES` (light gray if ``None``), with the
        symbol on it in black
    :param decoration: ``"underline"``, ``"double underline"``,
        ``"boxed"``, ``"bold"``, ``"shaded"`` (a highlighter's background),
        or ``None``
    :param mark: a small mark by the symbol, from :data:`MARKS`:
        ``"?"``, ``"check"``, ``"circle"``, ``"filled circle"``,
        ``"diamond"``, ``"filled diamond"``, ``"square"``, ``"filled
        square"``, ``"triangle"``, ``"star"``; or ``None``
    :param mark_color: the mark's own color, as `color` is given, or
        ``None`` for the symbol's
    :param mark_position: ``"below"``, under the symbol (the line and
        any parentheses around it get taller), or ``"ahead"``, raised
        in front of it (they don't)
    :param size: ``"small"`` (an exponent's size), ``"smaller"``, or
        ``None`` for the size of what's around it
    :raises ValueError: for a color, decoration, mark, position or size
        that isn't one of these, a mark color or position with no mark,
        or a shade too dark for a black symbol on it to read
    """

    color: Optional[str] = None
    decoration: Optional[str] = None
    mark: Optional[str] = None
    mark_color: Optional[str] = None
    mark_position: str = "below"
    size: Optional[str] = None

    def __post_init__(self):
        for what, value in (("color", self.color), ("mark color", self.mark_color)):
            if value is not None and not _is_color(value):
                raise ValueError(_not_one_of(what, value, COLORS) + " Or give any color as '#RRGGBB'.")
        if self.mark_position not in MARK_POSITIONS:
            raise ValueError(_not_one_of("mark position", self.mark_position, MARK_POSITIONS))
        if self.mark is None and (self.mark_color is not None or self.mark_position != "below"):
            raise ValueError("a mark color or a mark position needs a mark, such as mark='filled circle'")
        if self.decoration is not None and self.decoration not in _DECORATIONS:
            raise ValueError(_not_one_of("decoration", self.decoration, DECORATIONS))
        if self.mark is not None and self.mark not in MARKS:
            raise ValueError(_not_one_of("mark", self.mark, tuple(MARKS)))
        if self.size is not None and self.size not in SIZES:
            raise ValueError(_not_one_of("size", self.size, tuple(SIZES)))
        if self.decoration == "shaded" and self.color is not None and self.color not in SHADES:
            raise ValueError(
                f"{self.color!r} is too dark to shade with: the symbol on a shade is black, so "
                f"use one of {', '.join(map(repr, SHADES))}")

    @classmethod
    def of(cls, value: dict[str, str] | Style | None) -> "Style":
        """`value` as a style: a :class:`Style`; a dict with ``color``,
        ``decoration``, ``mark``, ``mark_color``, ``mark_position`` and
        ``size`` (any can be left out, as in a TOML file); or ``None``,
        no highlight

        :raises ValueError: for anything else
        """
        if isinstance(value, cls):
            return value
        if value is None:
            return cls()
        if isinstance(value, dict):
            extra = set(value) - {"color", "decoration", "mark", "mark_color", "mark_position", "size"}
            if extra:
                raise ValueError(
                    f"a style has a color, a decoration, a mark, a mark_color, a mark_position and a size, "
                    f"not {', '.join(sorted(map(repr, extra)))}")
            return cls(**value)
        raise ValueError(
            f"must be a style, such as Style(mark='?'), Style(color='red', decoration='underline') or "
            f"{{'mark': '?'}}, or None for none; not {value!r}")

    def __bool__(self):
        return (self.color is not None or self.decoration is not None or self.mark is not None
                or self.size is not None)

    def without_color(self) -> "Style":
        """This style in black and grays: its marks, decoration, size and
        grays as they are, and a symbol that only a color told apart
        underlined"""
        color, mark_color, decoration = self.color, self.mark_color, self.decoration
        if not _is_gray(color):
            color = None
            if decoration is None and self.mark is None:
                decoration = "underline"
        if not _is_gray(mark_color):
            mark_color = None
        return replace(self, color=color, mark_color=mark_color, decoration=decoration)

    def _marked(self) -> tuple:
        """(LaTeX before, LaTeX after) what the mark goes with. The
        outer group makes the symbol and its mark one ordinary symbol:
        an exponent goes on the pair, and the spacing around it is a
        symbol's, in every renderer"""
        if self.mark is None:
            return "", ""
        mark = MARKS[self.mark]
        if self.mark_position == "ahead":
            size, space = _AHEAD.get(self.mark, _AHEAD_DEFAULT)
            mark = size + mark
        if self.mark_color is not None:
            mark = f"{{\\color{{{self.mark_color}}}{{{mark}}}}}"
        if self.mark_position == "ahead":
            # an empty symbol's exponent: raised, at an exponent's size,
            # and no taller than one
            return f"{{{{}}^{{{mark}}}\\mkern{space} ", "}"
        return f"{{\\underset{{{mark}}}{{", "}}"

    def _parts(self) -> tuple:
        """(LaTeX before, LaTeX after) the styled text, for every
        decoration but ``shaded``"""
        before, after = _DECORATIONS.get(self.decoration) or ("", "")
        under, done = self._marked()
        before, after = under + before, after + done
        if self.size is not None:
            before, after = f"{before}{{{SIZES[self.size]}", f"}}{after}"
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
    "unknown": Style(color="gray", mark="filled circle", mark_color=ORANGE, mark_position="ahead"),
    "design": Style(color="gray", mark="filled diamond", mark_color=BLUE, mark_position="ahead"),
    "known": Style(),
    "solved": Style(),
    "optimized": Style(),
    "result": Style(),
    "emphasis": Style(decoration="double underline"),
    "uncertainty": "auto",
    "correlation_uncertainty": "auto",
    "uncertain_digits": "auto",
    "correlation_digits": "auto",
}

#: the orange of a correlation's digits and ±, darker than the marks'
#: :data:`ORANGE` so that small text in it reads on white
DEEP_ORANGE = "#CC5F14"
#: the roles a digit style styles
DIGIT_ROLES = ("uncertainty", "correlation_uncertainty", "uncertain_digits", "correlation_digits")
#: digit style: what it does, for ``display.digit_style``,
#: ``--digit-style`` and ``#[digit_style=...]``
DIGIT_STYLES = {
    "matched": "each ± and the digits it reaches in one color",
    "correlation": "a correlation's ± and the digits only it reaches in color, and the inputs' ± gray",
    "plus-minus": "each ± in its color, and the digits plain",
    "fade": "the digits lighter the less certain they are, and each ± gray",
    "underline": "the digits only a correlation's ± reaches underlined, and each ± gray",
    "plain": "the digits plain, and each ± gray",
}
#: digit style: (its color for the inputs' part, for a correlation's),
#: where it isn't gray for both
_DIGIT_COLORS = {
    "matched": ("gray", DEEP_ORANGE),
    "correlation": ("gray", DEEP_ORANGE),
    "plus-minus": ("gray", DEEP_ORANGE),
    "fade": ("#A6A6A6", "#6E6E6E"),
}
_digit_style = contextvars.ContextVar("kilojoule_digit_style", default=None)


def digit_style(text: str) -> str:
    """`text`, if it's a digit style as ``display.digit_style`` takes it:
    one of :data:`DIGIT_STYLES`, or one and its colors after commas, the
    inputs' then a correlation's (``"matched,blue,#CC5F14"``)

    :raises ValueError: if it isn't
    """
    if not isinstance(text, str):
        raise ValueError(f"must be a digit style, such as 'matched' or 'matched,gray,orange', not {text!r}")
    name, *colors = (word.strip() for word in text.split(","))
    name = name.lower()
    if name not in DIGIT_STYLES:
        raise ValueError(_not_one_of("digit style", name, tuple(DIGIT_STYLES)))
    if len(colors) > 2:
        raise ValueError(f"{text!r} has more than two colors: a digit style takes the inputs', then a correlation's, "
                         "as in 'matched,gray,orange'")
    for color in colors:
        if not _is_color(color):
            raise ValueError(_not_one_of("color", color, COLORS) + " Or give any color as '#RRGGBB'.")
    return ",".join((name, *colors))


def _digit_role(text, role):
    """The style of `role` in the digit style `text`"""
    name, *given = text.split(",")
    inputs, correlation = (*given, *_DIGIT_COLORS.get(name, ("gray", "gray"))[len(given):])
    color = correlation if role.startswith("correlation") else inputs
    if role in ("uncertainty", "correlation_uncertainty"):
        return Style(color="gray" if name == "fade" else color, size="small")
    if name in ("matched", "fade") or (name == "correlation" and role == "correlation_digits"):
        return Style(color=color)
    if name == "underline" and role == "correlation_digits":
        return Style(decoration="underline")
    return Style()


@contextlib.contextmanager
def digits_as(text: str | None) -> Iterator[None]:
    """Style the digits and the ± of the values written inside a ``with``
    as a cell's ``--digit-style`` or a line's ``#[digit_style=...]`` says,
    whatever the settings

    :param text: a digit style (:func:`digit_style`), or ``None`` to leave
        things as they are
    """
    if text is None:
        yield
        return
    token = _digit_style.set(digit_style(text))
    try:
        yield
    finally:
        _digit_style.reset(token)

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
    :data:`RESOLVED` when ``params["styles.mark_resolved"]`` is on. A role
    of an uncertain value's (:data:`DIGIT_ROLES`) is as the line's or the
    cell's digit style has it, else as its own setting does, else as
    ``params["display.digit_style"]`` does. With
    ``params["display.no_color"]``, it's that style without its colors"""
    found = _style_set(role)
    if not no_color:
        return found
    if role in DIGIT_ROLES and role != "correlation_digits" and not _is_gray(found.color):
        # the digits only a correlation reaches are the ones underlined, and a ± is told by its sign
        return replace(found, color="gray").without_color()
    return found.without_color()


def _style_set(role):
    """The style the settings give `role`, in its colors"""
    from ._params import params

    if role in DIGIT_ROLES and (asked := _digit_style.get()) is not None:
        return _digit_role(asked, role)
    found = params[f"styles.{role}"]
    if found == "auto":
        return _digit_role(params["display.digit_style"], role)
    if not found and role in RESOLVED and params["styles.mark_resolved"]:
        return RESOLVED[role]
    return found


#: decoration: its CSS, for text in a table
_CSS_DECORATIONS = {
    "underline": "text-decoration: underline",
    "double underline": "text-decoration: underline double",
    "boxed": "border: 1px solid",
    "bold": "font-weight: bold",
}
#: size: its CSS, about what LaTeX's sizes are to the text around them
_CSS_SIZES = {"small": "font-size: 75%", "smaller": "font-size: 60%"}


def css(style: Style) -> str:
    """A style as CSS, for part of an entry in a table, which is HTML and
    not math; ``""`` for no highlight. A mark isn't drawn there."""
    if style.decoration == "shaded":
        found = [f"background-color: {style.color or 'lightgray'}", "color: black"]
    else:
        found = [f"color: {style.color}" if style.color else "", _CSS_DECORATIONS.get(style.decoration, "")]
    return "; ".join(filter(None, [*found, _CSS_SIZES.get(style.size, "")]))


def apply(role: str, latex: str) -> str:
    """`latex` in the style of `role`"""
    return style(role).apply(latex)


def applied(role: str, latex: str) -> str:
    """`latex` in the style of `role`, unless it already is"""
    return style(role).applied(latex)


def restyled(role: str, text: str, change: Callable[[str], str | None]) -> str:
    """`text` with each symbol in it that's in the style of `role` given
    another

    :param change: called with a symbol's LaTeX, without its style;
        returns what to write in place of the styled symbol, or ``None``
        to leave it
    """
    before, _, after = apply(role, "\0").partition("\0")
    if not before or not after:
        return text  # no style to tell it by
    parts, at = [], 0
    while (start := text.find(before, at)) >= 0:
        # up to the end of the style, outside any braces of the symbol's own
        i, depth = start + len(before), 0
        while i < len(text) and not (depth == 0 and text.startswith(after, i)):
            depth += {"{": 1, "}": -1}.get(text[i], 0) if text[i - 1] != "\\" else 0
            if depth < 0:
                i = len(text)
            i += 1
        if i >= len(text):
            parts.append(text[at:start + len(before)])
            at = start + len(before)
            continue
        new = change(text[start + len(before):i])
        parts += [text[at:start], text[start:i + len(after)] if new is None else new]
        at = i + len(after)
    return "".join(parts) + text[at:]


def row(role: str, text: str) -> str:
    """An ``align`` row `text` in the style of `role`, from its alignment
    point: the ``&`` stays outside, since a style's braces can't hold it"""
    if "&" in text:
        return f"& {apply(role, text.replace('&', '', 1).strip())}"
    return apply(role, text.strip())
