"""
    _text
    ~~~~~
    A value with its uncertainty written as text:
    ``"2.5 ± 0.1 m"``, ``"2.5 +/- 0.1 m"``, ``"(2.5 ± 0.1) m"``,
    ``"2.5 m ± 2 %"`` and ``"2.50(5) m"``.

    The number after a ± is what the ± is. The digits in parentheses are
    a standard uncertainty, in units of the value's last digit: that's
    what the GUM (JCGM 100:2008, 7.2.2) has them mean, and how CODATA and
    NIST publish theirs.

    pint reads the first three as its own Measurement, whose number is one
    of the uncertainties package's, and reads ``2.50(5)`` as 2.5 ± 0.5.
    kiloJoule reads them itself: the value stays a plain number.
"""

from __future__ import annotations

import re
from typing import NamedTuple

_N = r"[+-]?(?:\d[\d_]*\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
_PM = r"(?:±|\+/?-)"

# (2.5 ± 0.1) m   and   2.5 ± 0.1 m
_BOTH = re.compile(rf"\s*\(?\s*(?P<value>{_N})\s*{_PM}\s*(?P<size>{_N})\s*\)?\s*(?P<units>.*)\Z", re.DOTALL)
# 2.5 m ± 2 %   and   2.5 m ± 0.1 m
_AFTER = re.compile(rf"\s*(?P<value>{_N})\s*(?P<units>[^±]*?)\s*{_PM}\s*(?P<size>{_N})\s*(?P<its>.*)\Z", re.DOTALL)
# 2.50(5) m
_SHORT = re.compile(r"\s*(?P<value>[+-]?\d*\.?\d*)\((?P<digits>\d+)\)(?P<exponent>[eE][+-]?\d+)?\s*(?P<units>.*)\Z",
                    re.DOTALL)
_PLAIN = re.compile(rf"\s*(?P<value>{_N})(?![\d.])\s*(?P<units>[^\d+\-*/(].*)?\Z", re.DOTALL)


class Written(NamedTuple):
    """A value and its uncertainty, as text gives them"""

    value: str  #: the number as it's written
    size: float | str  #: the uncertainty, in the value's units, or as text with units of its own (``"1 mm"``)
    units: str  #: as they're written
    relative: bool = False  #: whether `size` is a fraction of the value
    standard: bool = False  #: whether it's a standard uncertainty, and not a ±


def parse(text: str) -> Written | None:
    """A value and its uncertainty read from `text`, or ``None`` if it
    gives no uncertainty"""
    if "±" not in text and "+-" not in text and "+/-" not in text and "(" not in text:
        return None
    match = _SHORT.match(text)
    if match and match["value"] and any(c.isdigit() for c in match["value"]):
        value, digits = match["value"], match["digits"]
        decimals = len(value.partition(".")[2]) if "." in value else 0
        exponent = match["exponent"] or ""
        size = float(f"{int(digits)}e{-decimals}") * (float(f"1{exponent}") if exponent else 1.0)
        return Written(value + exponent, size, match["units"].strip(), standard=True)
    match = _BOTH.match(text)
    if match:
        units = match["units"].strip()
        if units.startswith("%"):  # 2.5 ± 2 %: of the value
            return Written(match["value"], float(match["size"]) / 100.0, units[1:].strip(), relative=True)
        return Written(match["value"], float(match["size"]), units)
    match = _AFTER.match(text)
    if match:
        its = match["its"].strip()
        if its == "%":
            return Written(match["value"], float(match["size"]) / 100.0, match["units"].strip(), relative=True)
        if its:
            return Written(match["value"], f"{match['size']} {its}", match["units"].strip())
        return Written(match["value"], float(match["size"]), match["units"].strip())
    return None


def leading_number(text: str) -> str | None:
    """The number `text` starts with, as written, when the rest is its
    units: ``"2.50"`` for ``"2.50 m/s"``; ``None`` for an expression"""
    match = _PLAIN.match(text)
    return match["value"] if match else None
