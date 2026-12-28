"""Readable plain text from the LaTeX in rubric items, for places that can't
render it, such as a spreadsheet: ``{T}_{ 1 } = 308.13\\ \\mathrm{K}`` ->
``T₁ = 308.13 K``, ``\\dot{m}_{\\mathrm{fuel}}`` -> ``ṁ_fuel``"""

from __future__ import annotations

import re
import unicodedata

_GREEK = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε",
    "zeta": "ζ", "eta": "η", "theta": "θ", "vartheta": "ϑ", "iota": "ι", "kappa": "κ",
    "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ",
    "tau": "τ", "upsilon": "υ", "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω",
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π", "Sigma": "Σ",
    "Upsilon": "Υ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
}
_SYMBOLS = {
    "cdot": "·", "times": "×", "div": "÷", "pm": "±", "mp": "∓", "to": "→", "rightarrow": "→",
    "longrightarrow": "→", "leftarrow": "←", "Rightarrow": "⇒", "leftrightarrow": "↔",
    "rightleftharpoons": "⇌", "approx": "≈", "sim": "~", "le": "≤", "leq": "≤", "ge": "≥",
    "geq": "≥", "ne": "≠", "neq": "≠", "infty": "∞", "partial": "∂", "nabla": "∇", "circ": "∘",
    "degree": "°", "prime": "′", "ldots": "…", "cdots": "…", "dots": "…", "sum": "Σ",
    "int": "∫", "propto": "∝", "ell": "ℓ", "%": "%", "lVert": "‖", "rVert": "‖",
}
_SPACES = {"quad", "qquad", "enspace", "thinspace"}
_IGNORE = {
    "left", "right", "big", "Big", "bigg", "Bigg", "bigl", "bigr", "Bigl", "Bigr",
    "displaystyle", "textstyle", "limits", "nolimits", "nonumber", "notag",
}
_KEEP_ARG = {
    "mathrm", "text", "textrm", "mathit", "mathbf", "mathsf", "mathtt", "mathcal", "textit",
    "textbf", "boldsymbol", "operatorname", "mbox", "hbox", "ce", "cancel", "bcancel", "xcancel",
}
_DROP_ARG = {"color", "hspace", "vspace", "phantom", "hphantom", "vphantom", "label"}
_SECOND_ARG = {"underset", "overset", "stackrel", "cancelto", "textcolor"}
_FRACTIONS = {"frac", "dfrac", "tfrac"}
_ACCENTS = {
    "dot": "̇", "ddot": "̈", "bar": "̄", "overline": "̅", "hat": "̂",
    "widehat": "̂", "tilde": "̃", "widetilde": "̃", "vec": "⃗",
}
_ESCAPES = {" ": " ", ",": " ", ";": " ", ":": " ", "!": "", "\\": "; ", "{": "{", "}": "}",
            "%": "%", "$": "$", "_": "_", "&": "&", "#": "#"}
_SUB = dict(zip("0123456789+-=()aehijklmnoprstuvx", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ"))
_SUP = dict(zip("0123456789+-=()niT", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱᵀ"))
_NAME_RE = re.compile(r"[A-Za-z]+")
_MATH_RE = re.compile(r"\$([^$]+)\$")


class _Reader:
    def __init__(self, text):
        self.s, self.i = text, 0

    def peek(self):
        return self.s[self.i] if self.i < len(self.s) else ""

    def skip_spaces(self):
        while self.peek().isspace():
            self.i += 1

    def skip_optional(self):
        """Skip a ``[...]`` optional argument"""
        self.skip_spaces()
        if self.peek() == "[":
            end = self.s.find("]", self.i)
            self.i = len(self.s) if end < 0 else end + 1


def _wrap(text):
    """Parenthesize a multi-term numerator, denominator, or root"""
    return f"({text})" if len(text) > 1 and re.search(r"[-+−·×/ ]", text) else text


def _subscript(text):
    text = text.strip()
    if not text:
        return ""
    # state numbers like 1, 10 or 2s as Unicode subscripts; letters as _a,
    # _fuel (Unicode has subscripts for only some letters: kg_w/kgₐ)
    if re.fullmatch(r"\d+[a-z]?", text) and all(c in _SUB for c in text):
        return "".join(_SUB[c] for c in text)
    return "_" + text


def _superscript(text):
    text = text.strip()
    if text in ("∘", "\\circ"):
        return "°"
    if text and all(c in _SUP for c in text):
        return "".join(_SUP[c] for c in text)
    return "^" + _wrap(text)


def _group(r):
    """Render up to the ``}`` closing the group the reader is in"""
    out = []
    while r.i < len(r.s):
        c = r.s[r.i]
        if c == "}":
            r.i += 1
            break
        out.append(_token(r))
    return "".join(out)


def _arg(r):
    """Render the next argument: a ``{...}`` group, a command, or one character"""
    r.skip_spaces()
    c = r.peek()
    if c == "{":
        r.i += 1
        return _group(r)
    if c == "\\":
        return _command(r)
    if c:
        r.i += 1
        return c
    return ""


def _command(r):
    r.i += 1  # the backslash
    m = _NAME_RE.match(r.s, r.i)
    if not m:
        c = r.s[r.i:r.i + 1]
        r.i += 1
        if c == "\\":
            r.skip_optional()  # \\[4pt], a row's spacing
        return _ESCAPES.get(c, c)
    name = m.group()
    r.i = m.end()
    if name in _GREEK:
        return _GREEK[name]
    if name in _SYMBOLS:
        return _SYMBOLS[name]
    if name in _SPACES:
        return " "
    if name in _IGNORE:
        if name in ("left", "right") and r.peek() == ".":
            r.i += 1  # \left. is an invisible delimiter
        return ""
    if name in _KEEP_ARG:
        return _arg(r)
    if name in _DROP_ARG:
        _arg(r)
        return ""
    if name in _SECOND_ARG:
        _arg(r)
        return _arg(r)
    if name in _FRACTIONS:
        num, den = _arg(r), _arg(r)
        return f"{_wrap(num)}/{_wrap(den)}"
    if name == "sqrt":
        r.skip_optional()
        return "√" + _wrap(_arg(r))
    if name in _ACCENTS:
        base = _arg(r)
        return base[:1] + _ACCENTS[name] + base[1:] if base else ""
    if name in ("begin", "end"):
        environment = _arg(r)
        if name == "begin":
            r.skip_optional()
        if environment == "pmatrix":  # (1 2; 3 4)
            return "(" if name == "begin" else ")"
        return ""
    return name  # unknown command: its name is the best guess


def _token(r):
    c = r.s[r.i]
    if c == "{":
        r.i += 1
        return _group(r)
    if c == "\\":
        return _command(r)
    r.i += 1
    if c == "_":
        return _subscript(_arg(r))
    if c == "^":
        return _superscript(_arg(r))
    if c in "&~":
        return " "
    if c.isspace() or c == "}":
        return ""  # spaces don't count in math; a stray } is dropped
    return c


#: a style's mark raised ahead of a symbol (kilojoule.styles): not part of
#: the symbol's name
_MARK_AHEAD = re.compile(r"\{\}\^\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}\\mkern-?\d+mu ?")


def latex_to_text(latex: str) -> str:
    """Plain text for a LaTeX math expression"""
    latex = _MARK_AHEAD.sub("", latex)
    r = _Reader(latex)
    out = []
    while r.i < len(r.s):
        out.append(_token(r))
    text = "".join(out)
    text = re.sub(r"\s*([=→⇌≈≤≥≠])\s*", r" \1 ", text)
    # one character for m + a combining dot where Unicode has one (ṁ),
    # which spreadsheet fonts draw better
    return unicodedata.normalize("NFC", " ".join(text.split()))


def text_with_math(text: str) -> str:
    """`text` with each ``$...$`` replaced by :func:`latex_to_text`"""
    return " ".join(_MATH_RE.sub(lambda m: latex_to_text(m.group(1)), text).split())
