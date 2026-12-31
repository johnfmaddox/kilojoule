"""The math in a formula's words: its description, notes and instructions
are plain text, ``"Properties at the film temperature, T_f = (T_s + T_inf)/2"``,
which reads well in a comment, a tooltip or a terminal. Where they're shown
as Markdown, :func:`markdown` sets the variables, the expressions and the
units in them as LaTeX.

An expression is found by reading it: from each word that can be a symbol,
as much as makes sense as mathematics is taken, with a space as a product
(``rho V D/mu``), and the words around it are left alone. It's set as it's
written, a slash as a slash and each parenthesis where it is, so it can't
come to mean something else.

What can be a symbol: the formula's own, though one named as a word is,
``ratio``, only in an expression; a name with a subscript (``T_f``), unless
it's another formula's ID, which is set as code; a Greek letter's name; a
dimensionless group (``Re``); and a single letter, but for the article "a"
and a unit after its number (``5 K``).

An author has the last word: what's between dollar signs is LaTeX already,
and what's in backticks is code.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable

__all__ = ["escaped", "markdown", "name_latex", "units_latex"]

_GREEK = frozenset(
    "alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu nu xi pi rho sigma tau "
    "upsilon phi varphi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega".split())

#: functions with a LaTeX command of their own. The rest go by their names
_COMMANDS = frozenset("sin cos tan cot sec csc sinh cosh tanh coth exp ln log max min".split())
_NAMED = {"log10": "\\log_{10}", "log2": "\\log_{2}"}

#: the units a text gives values in. Those that are as often a symbol (h, k, L) aren't here
_UNITS = frozenset(
    "m mm cm km nm um s ms min hr kg mg N kN Pa kPa MPa GPa bar atm J kJ MJ kWh W mW kW MW K degC degF degR mol kmol Hz "
    "kHz rad deg V ohm T ft inch lb lbf lbm psi Btu BTU rpm gal acfm cfm".split())
#: units after others, where they aren't symbols: ``Btu/W h``
_LATER_UNITS = _UNITS | {"h", "g", "L", "A"}
_UNIT_LATEX = {"degC": "^{\\circ}C", "degF": "^{\\circ}F", "degR": "^{\\circ}R", "um": "\\mu{}m", "ohm": "\\Omega",
               "deg": "^{\\circ}"}

_RELATIONS = {"<=": "\\le", ">=": "\\ge", "≤": "\\le", "≥": "\\ge", "==": "=", "=": "=", "<": "<", ">": ">",
              "≈": "\\approx", ">>": "\\gg", "<<": "\\ll", "->": "\\to"}

_TOKEN = re.compile(
    r"""(?P<set>\$[^$]*\$|`[^`]*`)                                   # LaTeX or code already
      | (?P<code>\b[a-z][a-z_]*\ =\ "[^"]*"                          # surface = "constant flux", an argument
          | \b[A-Za-z_]\w*=(?=[\s.,:;)])                             # named with D=
          | \.?\b[A-Za-z_][\w.]*\((?:"[^"]*",\ )?\.\.\.\)              # evaluate("NTU", ...)
            (?:\.\w+\(\.\.\.\))*)
      | (?P<quoted>"[^"]*")
      | (?P<degrees>(?:°|\bdeg\ )[CFR]\b)
      | (?P<number>\d{1,3}(?:\ \d{3})+(?![\d.])|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?![\d]))
      | (?P<name>[^\W\d_][^\W_]*
          (?:_[A-Za-z0-9]+(?:,(?![A-Za-z]+_)[A-Za-z0-9]{1,3}\b)?)*  # Re_D, u_m,v
          (?:_(?![A-Za-z0-9]))?                                     # lambda_
          (?:(?:'{2,3}|'(?=_)|(?<=\b[A-Za-z])'(?![A-Za-z]))          # q'', h'_fg, F'
            (?:_[A-Za-z0-9]+(?:,[A-Za-z0-9]+)?)*)?)
      | (?P<operator>\*\*|<=|>=|==|->|<<|>>|[-+*/^=<>≤≥≈(),|])
      | (?P<space>\ +)
      | (?P<other>.)""", re.X | re.S)

#: words that a symbol can be equal to
_WORDS = {"inf": "\\infty", "infinity": "\\infty", "constant": "\\text{constant}"}

#: what follows "a", "A" or "I" where it's a symbol, not a word: "A is the area", "a and b"
_AFTER_SYMBOL = frozenset("is are and or to for from in at with when where the its as if by goes has".split())

#: the dimensionless groups that are set as symbols wherever they are. The
#: others can be words, "We" and "Co", so they're symbols only in a formula
#: that has them, or in an expression
_GROUPS = frozenset("Re Pr Nu Bi Fo Ra Gr Sh Sc Pe Le Gz Ja St Ste Fr Kn NTU UA".split())
#: every group, for its upright letters
_UPRIGHT = _GROUPS | set("Ar Bo Br Ca Co Da Dn Ec Eu Fa Hg Ka La Le Ma Oh Po Su We Wo".split())


def escaped(text: str) -> str:
    """`text` for Markdown with nothing set as math: underscores and
    asterisks outside ``$…$`` and code escaped, so ``T_s and T_inf`` isn't
    set in italics. Put ``**bold**`` around the result, not in `text`.

    :param text: the text
    :returns: the Markdown
    """
    parts = re.split(r"(\$[^$]*\$|`[^`]*`)", text)
    return "".join(p if p[:1] in ("$", "`") else re.sub(r"([_*])", r"\\\1", p) for p in parts)


def units_latex(units: str) -> str:
    """Units as they're written, ``W/m^2/K``, in upright LaTeX

    :param units: the units
    :returns: the LaTeX, without dollar signs
    """
    text = re.sub(r"\*\*|\^", "^", units)
    text = re.sub(r"\^\(?(-?\d+(?:[./]\d+)?)\)?", r"^{\1}", text)
    text = re.sub(r"[A-Za-z]+", lambda name: _UNIT_LATEX.get(name.group(), name.group()), text)
    text = re.sub(r"\s*\*\s*", " \\\\cdot ", text)
    return "\\mathrm{" + re.sub(r"(?<!\\cdot) (?!\\cdot)", r"\\,", text.replace("%", "\\%")) + "}"


def markdown(text: str, symbols: Iterable[str] = (), latex: Callable[[str], str] | None = None,
             formulas: Iterable[str] = ()) -> str:
    """`text` as Markdown, with the math in it set as LaTeX

    :param text: a description, a note, a caption
    :param symbols: the formula's own names, symbols whatever they look
        like
    :param latex: gives a name's LaTeX (default: as an equation shows it)
    :param formulas: other formulas' IDs, set as code
    :returns: the Markdown
    """
    if not text:
        return ""
    return _Reader(text, frozenset(symbols), latex or name_latex, frozenset(formulas)).markdown()


def name_latex(name: str) -> str:
    """A variable's LaTeX, as an equation shows it

    :param name: the variable
    :returns: the LaTeX, without dollar signs
    """
    from ..display import name_to_latex

    return " ".join(name_to_latex(name).split())


class _Expression:
    """Part of a text read as math

    :ivar latex: it as LaTeX
    :ivar end: where the text goes on, as a token's number
    :ivar names: the symbols in it
    :ivar joined: whether anything is done with them: it isn't one symbol
        by itself, or a number
    """

    def __init__(self, latex, end, names=(), joined=False):
        self.latex, self.end, self.names, self.joined = latex, end, tuple(names), joined


class _Reader:
    """Reads one text, a token at a time

    Each of the methods that read a part of an expression takes the number
    of the token it would start at, and gives an :class:`_Expression`, or
    ``None`` if there isn't one there.
    """

    def __init__(self, text, symbols, latex, formulas):
        self.tokens = [(match.lastgroup, match.group()) for match in _TOKEN.finditer(text)]
        self.symbols = symbols
        self.words = {name for name in symbols if re.fullmatch("[a-z]{4,}", name) and name not in _GREEK
                      and not _is_marked(name)}
        self.latex = latex
        self.formulas = formulas

    def markdown(self):
        out, at = [], 0
        while at < len(self.tokens):
            kind, text = self.tokens[at]
            if (units := self.units(at)) is not None:
                out.append(f"${units.latex}$")
                at = units.end
            elif self.is_degrees(at):
                out.append(f"${{}}^{{\\circ}}\\mathrm{{{text[-1]}}}$")
                at += 1
            elif self.is_formula(at):
                out.append(f"`{text}`")
                at += 1
            elif self.can_start(at) and (found := self.relation(at)) is not None and self.is_math(at, found):
                out.append(f"${found.latex}$")
                at = found.end
            else:
                out.append(f"`{text}`" if kind == "code" else text if kind == "set" else escaped(text))
                at += 1
        return "".join(out)

    # ------------------------------------------------------------ tokens

    def kind(self, at):
        return self.tokens[at][0] if 0 <= at < len(self.tokens) else "end"

    def text(self, at):
        return self.tokens[at][1] if 0 <= at < len(self.tokens) else ""

    def past_space(self, at):
        return at + 1 if self.kind(at) == "space" else at

    # ------------------------------------------------- what a word can be

    def is_symbol(self, name):
        """Whether `name` can be a symbol, wherever it is"""
        if name in self.words:
            return False
        if name in self.symbols or name in _GREEK or "'" in name:
            return True
        if name in self.formulas or name in _COMMANDS or not name.isascii():
            return False
        if name.partition("_")[2]:
            return not self.looks_like_an_id(name)
        # a and A are words more often, and A and B the names of two gases or two solids
        return len(name) == 1 and name not in "aABI" or name in _GROUPS or _is_marked(name)

    def looks_like_an_id(self, name):
        """Whether a name with underscores is a formula's ID, words joined
        by them (``fin_efficiency``), not a symbol with its subscript"""
        first = name.partition("_")[0]
        return first.islower() and len(first) > 2 and first not in _GREEK and not _is_marked(first)

    def is_formula(self, at):
        """Whether the word is another formula's ID"""
        kind, name = self.tokens[at]
        if kind != "name" or name in self.symbols or _function_latex(name) and self.text(at + 1) == "(":
            return False
        if "_" in name.strip("_"):
            return name in self.formulas or not self.is_symbol(name)
        # a word that is an ID too, "ergun", only by itself in parentheses or in a list of them
        listed = any(self.kind(i) == "name" and "_" in self.text(i) and self.is_formula(i) for i in (at - 3, at + 4))
        return name in self.formulas and (listed or self.text(at - 1) == "(" and self.text(at + 1) in (")", ","))

    # ------------------------------------------------------------- units

    def after_number(self, at):
        return self.kind(at - 1) == "space" and self.kind(at - 2) == "number"

    def is_degrees(self, at):
        """Whether it's a temperature's unit, ``°C``, or the C of ``20 C``"""
        return self.kind(at) == "degrees" or self.text(at) == "C" and self.after_number(at) and (
            self.text(self.past_space(at + 1)) not in ("*", "/", "^", "**", "="))

    def units(self, at):
        """Units with a power or a slash, ``kg/m^2/s``: after a number, or
        where they can't be symbols"""
        if self.kind(at) != "name" or self.text(at) not in _UNITS:
            return None
        names, parts, end, compound = [self.text(at)], [self.text(at)], at + 1, False
        while True:
            if self.text(end) in ("^", "**"):
                sign = self.text(end + 1) == "-"
                if self.kind(end + 1 + sign) != "number":
                    break
                parts += ["^", "-"*sign + self.text(end + 1 + sign)]
                end, compound = end + 2 + sign, True
                continue
            between = self.text(end)
            if between not in ("/", "*", " ") or self.text(end + 1) not in _LATER_UNITS or between == " " and (
                    not compound or self.text(end + 1) in self.symbols):
                break
            compound = compound or between != " "
            names.append(self.text(end + 1))
            parts += [between, self.text(end + 1)]
            end += 2
        if not compound or self.text(end) in ("_", "^", "/", "*", "**"):
            return None
        if (all if self.after_number(at) else any)(name in self.symbols for name in names):
            return None
        if len(names) == 1 and not self.after_number(at) and self.kind(end) == "space" and self.is_symbol(self.text(end + 1)):
            return None  # m^2 theta
        return _Expression(units_latex("".join(parts)), end)

    def value(self, at):
        """A number, with its units if it has any: ``300 K``"""
        number = self.text(at).replace(" ", "\\,")
        if "e" in number or "E" in number:
            digits, power = re.split("[eE]", number)
            number = ("" if digits == "1" else f"{digits} \\times ") + f"10^{{{int(power)}}}"
        if self.kind(at + 1) == "space":
            units = self.units(at + 2)
            if units is not None:
                return _Expression(f"{number}\\ {units.latex}", units.end)
            end, found = at + 1, []
            while self.kind(end) == "space" and self.text(end + 1) in _UNITS and self.text(end + 1) not in self.symbols:
                found.append(self.text(end + 1))
                end += 2
            if found and self.text(end) not in ("/", "*", "^", "**"):
                return _Expression(f"{number}\\ {units_latex(' '.join(found))}", end)
        return _Expression(number, at + 1)

    # ------------------------------------------------------- expressions

    def can_start(self, at):
        kind, text = self.tokens[at]
        if kind == "name":
            if self.text(at - 1) in ("'", "’") and self.kind(at - 2) not in ("space", "end"):
                return False  # the s of Newton's
            if self.text(at - 1) == "-" and self.kind(at - 2) == "number":
                return False  # 2-D
            if self.after_number(at) and text in _UNITS:
                return text in self.symbols
            return True
        if kind == "operator":
            # a minus sign, not a hyphen or a dash
            if text == "(" and (units := self.units(at + 1)) is not None:
                return self.text(units.end) != ")"  # (m/s)
            return text in ("(", "|") or text == "-" and self.kind(at - 1) in ("space", "end", "operator")
        return kind == "number" and self.kind(at - 1) not in ("name", "other") or kind == "number" and (
            self.text(at - 1) in "[;:")

    def is_math(self, at, found):
        """Whether what was read from `at` on is an expression, not a word
        or a number of the sentence"""
        if not found.names:  # only a quotient worked out: 48/11 = 4.36
            return re.fullmatch(r"[\d.]+/[\d.]+ = [\d.]+", found.latex) is not None
        if found.joined:
            return True
        name, after = found.names[0], self.text(found.end)
        following = self.text(found.end + 1) if self.kind(found.end) == "space" else ""
        if after == "-" and self.kind(found.end + 1) == "name":  # x-direction, but a U-tube
            return "_" in name or name in "rxyz" or name in _GREEK or len(self.text(found.end + 1)) == 1  # p-v-T
        if name in ("a", "A", "I"):
            return not self.is_article(at)
        if name in _GROUPS and name not in self.symbols and following[:1].isupper():
            return False  # Le Fevre
        if name in _UNITS and (self.after_number(at) or self.kind(at) == "number"):
            return False
        if name not in self.symbols and len(name) == 1:
            # U.S., and a TEMA E shell
            initials = self.text(at - 1) == "." or after == "." and self.kind(found.end + 1) == "name"
            return not initials and self.text(at - 2) != "TEMA" and not (name.isupper() and following == "shell")
        return True

    def is_article(self, at):
        """Whether the "a", "A" or "I" is a word: one with another word
        after it, for an "A" where a sentence starts"""
        name, after = self.text(at), self.text(at + 2)
        if self.kind(at + 1) != "space" or self.kind(at + 2) != "name" or after in _AFTER_SYMBOL:
            return False
        if name != "a" and self.kind(self.before(at - 1)) == "name":
            return name not in self.symbols and not self.is_symbol(after)
        return not (self.is_symbol(after) and (len(after) > 1 or self.text(at + 3) in ("/", "*", "^", "**")))

    def relation(self, at):
        """``0.6 <= Pr <= 160``, or a sum by itself"""
        left = self.sum(at)
        if left is None:
            return None
        while True:
            sign = self.past_space(left.end)
            if self.text(sign) not in _RELATIONS:
                return left
            start = self.past_space(sign + 1)
            right = self.sum(start, values=True)
            if right is None and left.names and self.text(start) in _WORDS:
                right = _Expression(_WORDS[self.text(start)], start + 1)
            if right is None:
                return left
            left = _Expression(f"{left.latex} {_RELATIONS[self.text(sign)]} {right.latex}", right.end,
                               left.names + right.names, True)

    def sum(self, at, values=False):
        """Terms with plus and minus signs between them, each with a space
        on both sides, or on neither within parentheses

        :param values: whether a number can have units, as on the right of
            a relation
        """
        left = self.product(at, values)
        while left is not None:
            sign = self.past_space(left.end)
            if self.text(sign) not in ("+", "-") or (sign > left.end) != (self.kind(sign + 1) == "space"):
                break
            if sign == left.end and not self.within_parentheses(sign):
                break
            right = self.product(self.past_space(sign + 1), values)
            if right is None:
                break
            left = _Expression(f"{left.latex} {self.text(sign)} {right.latex}", right.end, left.names + right.names, True)
        return left

    def within_parentheses(self, at):
        return sum((self.text(i) == "(") - (self.text(i) == ")") for i in range(at)) > 0

    def product(self, at, values=False):
        """Factors with a sign or only a space between them"""
        left = self.factor(at, values)
        while left is not None:
            sign = self.past_space(left.end)
            if self.text(sign) in ("*", "/"):
                right = self.factor(self.past_space(sign + 1))
                if right is None:
                    break
                if self.text(sign) == "/" and not right.joined:
                    right.latex = _grouped(right.latex)
                between = "/" if self.text(sign) == "/" else "\\,"
                if between != "/" and not left.names and not right.names:
                    between = " \\times "
            elif self.multiplies(left, sign):
                right = self.factor(sign)
                if right is None or not right.names or self.kind(sign) == "operator" and not right.joined:
                    break  # D (the diameter)
                between = " " if left.latex in ("\\Delta", "\\mathrm{d}") else "" if sign == left.end else "\\,"
            else:
                break
            left = _Expression(f"{left.latex}{between}{right.latex}", right.end, left.names + right.names, True)
        return left

    def multiplies(self, left, at):
        """Whether what's at `at`, after `left` and at most a space, can be
        a factor that multiplies it"""
        if self.kind(at) == "name":
            name = self.text(at)
            if left.names and left.names[-1] in ("a", "A") and not left.joined and at > left.end:
                if self.kind(self.before(at - 3)) != "operator":
                    return False  # a V of 2 m/s
            if name in ("a", "A", "I"):
                return at == left.end or bool(left.names) and not self.is_article(at)  # 2a, or h A
            if name == "C" and self.after_number(at):
                return False  # 20 C
            if left.names and re.fullmatch("d[A-Zp-z]", name):
                return True  # v dp
            if not left.names and at > left.end and name in _UNITS and name not in self.symbols:
                return False  # 5 K
            return self.is_symbol(name) or name in _COMMANDS or self.is_call(at)
        return self.text(at) in ("(", "|")

    def before(self, at):
        """The token before `at`, past a space"""
        return at - 1 if self.kind(at) == "space" else at

    def is_call(self, at):
        """Whether a function's name is there: ``exp(``, or a symbol's
        with what it depends on, ``T_s(x)``"""
        name = self.text(at)
        return self.kind(at) == "name" and self.text(at + 1) == "(" and (
            _function_latex(name) is not None or self.is_symbol(name))

    def factor(self, at, values=False):
        """One symbol, number, call or sum in parentheses, to a power"""
        if self.text(at) in ("-", "+") and self.kind(at + 1) != "space":
            of = self.factor(at + 1, values)
            return of and _Expression(f"{self.text(at)}{of.latex}", of.end, of.names, of.joined or bool(of.names))
        base = self.base(at, values)
        while base is not None and self.text(base.end) in ("^", "**"):
            power = self.power(base.end + 1)
            if power is None:
                break
            base = _Expression(f"{_raisable(base.latex)}^{{{power.latex}}}", power.end, base.names + power.names, True)
        return base

    def power(self, at):
        if self.text(at) == "(":  # the braces do for its parentheses
            inside = self.sum(at + 1)
            return inside and self.text(inside.end) == ")" and _Expression(inside.latex, inside.end + 1, inside.names) or None
        if self.text(at) == "-":
            of = self.base(at + 1)
            return of and _Expression(f"-{of.latex}", of.end, of.names)
        return self.base(at)

    def base(self, at, values=False):
        kind, text = self.kind(at), self.text(at)
        if kind == "number":
            return self.value(at) if values else _Expression(self.value(at).latex if "e" in text.lower()
                                                             else text.replace(" ", "\\,"), at + 1)
        if text == "|":
            inside = self.sum(at + 1)
            if inside is None or self.text(inside.end) != "|":
                return None
            return _Expression(f"\\lvert {inside.latex} \\rvert", inside.end + 1, inside.names, True)
        if text == "(":
            inside = self.sum(at + 1)
            if inside is None or self.text(inside.end) != ")":
                return None
            return self.with_subscript(_Expression(f"({inside.latex})", inside.end + 1, inside.names, inside.joined))
        if kind != "name":
            return None
        if self.is_call(at) and (called := self.call(at)) is not None:
            return called
        if (derivative := self.derivative(at)) is not None:
            return derivative
        if not self.is_symbol(text):
            together = self.run_together(at)
            if text in self.words and self.has_sign(at):
                return self.with_subscript(self.symbol(at))
            if together or not self.is_operand(at) or not re.fullmatch("[aAI]|[A-Za-z]*[A-Z][A-Za-z]*", text) or (
                    len(text) > 3):
                return together
        return self.with_subscript(self.symbol(at))

    def symbol(self, at):
        """One symbol, with what's written after it: ``q''``, ``A*``, ``s°``"""
        text, end = self.text(at), at + 1
        group = re.match("[A-Z][a-z]*(?![^\\W_])", text)
        if "'" in text:
            name, primes, rest = re.fullmatch(r"(\w+?)('+)(?:_(.*))?", text).groups()
            latex = self.latex(name)
            if primes not in latex:  # its own LaTeX can have them
                latex = f"{_raisable(latex)}{primes}{self.subscript(rest) if rest else ''}"
        elif "," in text:
            name, _, rest = text.partition("_")
            latex = self.latex(name) + self.subscript(rest)
        else:
            latex = self.latex(text) if text in self.symbols or not text.endswith("_hat") else (
                f"\\hat{{{self.latex(text.removesuffix('_hat'))}}}")
        if text not in self.symbols and group and group.group() in _UPRIGHT and latex.startswith(group.group()):
            latex = f"\\mathrm{{{group.group()}}}{latex[group.end():]}"
        if self.text(end) == "*" and self.kind(end + 1) not in ("name", "number") and self.text(end + 1) != "(":
            # not a product, which has something after its sign
            latex, end = latex if "^*" in latex else f"{_raisable(latex)}^*", end + 1
        elif self.text(end) == "°":
            latex, end = latex if "\\circ" in latex else f"{_raisable(latex)}^{{\\circ}}", end + 1
        return _Expression(latex, end, (text,))

    def subscript(self, text):
        """``fg`` as a symbol's subscript"""
        parts = [self.latex(f"x_{part}").partition("_")[2] for part in text.split(",")]
        return "_{" + ",".join(part[1:-1] if part.startswith("{") and part.endswith("}") else part for part in parts) + "}"

    def with_subscript(self, found):
        """What was read, with a subscript of its own after it: ``(h A)_c``"""
        if self.text(found.end) != "_" or self.kind(found.end + 1) != "name":
            return found
        return _Expression(found.latex + self.subscript(self.text(found.end + 1)), found.end + 2, found.names, found.joined)

    def derivative(self, at):
        """``dp/dx``, ``d2T/dx2``, or the ``dp`` of ``v dp``"""
        text = self.text(at)
        above = re.fullmatch(r"d(2?)([A-Za-z]|[a-z]{2,}|[A-Za-z]+_\w+)", text)
        if above is None or text in self.symbols or not self.is_symbol(above.group(2)):
            return None
        below = re.fullmatch(rf"d([A-Za-z]){above.group(1)}", self.text(at + 2))
        power = "^2" if above.group(1) else ""
        top = f"\\mathrm{{d}}{power} {self.latex(above.group(2))}"
        if self.text(at + 1) == "/" and below:
            return _Expression(f"{top}/\\mathrm{{d}} {self.latex(below.group(1))}{power}", at + 3,
                               (above.group(2), below.group(1)), True)
        after_symbol = self.kind(at - 1) == "space" and self.kind(at - 2) == "name" and self.is_symbol(self.text(at - 2))
        return _Expression(top, at + 1, (above.group(2),), True) if after_symbol and not power else None

    def run_together(self, at):
        """The formula's symbols written as one word, ``kt`` for ``k t``,
        where a sign or a parenthesis shows that it isn't one"""
        text = self.text(at)
        if text[0] not in self.symbols or text[1:] not in self.symbols:
            return None
        if "_" not in text and not self.has_sign(at) and not (
                self.text(at + 1) == ")" and self.text(at - 1) == "(" and self.text(at - 2) in ("/", "*")):
            return None
        return _Expression(f"{self.latex(text[0])}\\,{self.latex(text[1:])}", at + 1, (text[0], text[1:]), True)

    def is_operand(self, at):
        """Whether a sign beside a word has it in an expression (``b/a``),
        or a symbol before it (``h A``) or a number (``2a``)"""
        if self.kind(at - 1) == "number":
            return True
        if self.kind(at - 1) == "space" and self.kind(at - 2) == "name" and self.is_symbol(self.text(at - 2)):
            return not self.is_article(at)
        in_call = self.text(at - 1) == "(" and self.text(at + 1) == ")" and _function_latex(self.text(at - 2)) is not None
        return in_call or self.has_sign(at)

    def has_sign(self, at):
        return any(self.text(beside) in ("/", "*", "^", "**") for beside in (at - 1, at + 1)) or any(
            self.text(beside) in _RELATIONS or self.text(beside) == "+" for beside in (at - 2, at + 2))

    def call(self, at):
        """A function of one or more arguments, ``exp(-NTU)``"""
        name, end, arguments = self.text(at), at + 2, []
        while (argument := self.sum(end)) is not None:
            arguments.append(argument)
            end = argument.end
            if self.text(end) != ",":
                break
            end = self.past_space(end + 1)
        if not arguments or self.text(end) != ")":
            return None
        names = [name for argument in arguments for name in argument.names]
        inside = ", ".join(argument.latex for argument in arguments)
        if name == "sqrt":
            latex = f"\\sqrt{{{inside}}}"
        elif name == "abs":
            latex = f"\\lvert {inside} \\rvert"
        else:
            latex = f"{_function_latex(name) or self.symbol(at).latex}({inside})"
        return _Expression(latex, end + 1, names or (name,), True)


def _grouped(latex):
    """A symbol's LaTeX in parentheses if it's an expression, ``Q/Q_o``"""
    outside = latex
    while (without := re.sub(r"\{[^{}]*\}|\([^()]*\)", "", outside)) != outside:
        outside = without  # from the innermost out
    return f"({latex})" if re.search(r"[-+/=]", outside) else latex


def _raisable(latex):
    """`latex` that can have a power or a mark put on it: in parentheses if
    it's an expression, in braces if it has one already"""
    if (grouped := _grouped(latex)) != latex:
        return grouped
    return f"{{{latex}}}" if re.search(r"['^]", latex) else latex


def _is_marked(name):
    """Whether `name` is a letter with a mark over it, ``hbar``, ``mdot``"""
    letter = re.fullmatch(r"([A-Za-z]|[A-Z][a-z]|[A-Za-z]{2,})(?:bar|dot)", name)
    return bool(letter) and (len(letter.group(1)) == 1 or letter.group(1) in _GROUPS or letter.group(1) in _GREEK)


def _function_latex(name):
    """A function's name as LaTeX, or ``None`` if `name` isn't a
    function's"""
    from .._showcalc.render import _INVERSE_FUNCTIONS, _SPECIAL_FUNCTIONS
    from .. import display
    from ._formula import FUNCTIONS

    if name in _COMMANDS:
        return f"\\{name}"
    if name in _INVERSE_FUNCTIONS:
        of = _INVERSE_FUNCTIONS[name]
        if display.inverse_functions == "power":
            return f"\\{of}^{{-1}}"
        return f"\\operatorname{{arc{of}}}" if of.endswith("h") else f"\\arc{of}"
    if name in _NAMED or name in _SPECIAL_FUNCTIONS:
        return _NAMED.get(name) or _SPECIAL_FUNCTIONS[name]
    return f"\\operatorname{{{name}}}" if name in FUNCTIONS else None
