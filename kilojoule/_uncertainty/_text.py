"""
    _text
    ~~~~~
    A value with its uncertainty written as text (roadmap feature 28):
    ``"2.5 ± 0.1 m"``, ``"2.5 +/- 0.1 m"``, ``"(2.5 ± 0.1) m"``,
    ``"2.50(5) m"`` and ``"2.5 m ± 2 %"``.

    pint reads the first three as its own Measurement, whose number is one
    of the uncertainties package's, and reads ``2.50(5)`` as 2.5 ± 0.5.
    kiloJoule reads them itself: the value stays a plain number.
"""

from __future__ import annotations

import re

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


def parse(text: str) -> tuple[str, float | str, bool, str] | None:
    """A value and its uncertainty read from `text`

    :returns: ``(value, size, relative, units)``: the number as written,
        its uncertainty (a number in the value's units; a fraction of the
        value if `relative`; text with units of its own, ``"1 mm"``), and
        the units as written. ``None`` if `text` gives no uncertainty.
    """
    if "±" not in text and "+-" not in text and "+/-" not in text and "(" not in text:
        return None
    match = _SHORT.match(text)
    if match and match["value"] and any(c.isdigit() for c in match["value"]):
        value, digits = match["value"], match["digits"]
        decimals = len(value.partition(".")[2]) if "." in value else 0
        exponent = match["exponent"] or ""
        size = float(f"{int(digits)}e{-decimals}") * (float(f"1{exponent}") if exponent else 1.0)
        return value + exponent, size, False, match["units"].strip()
    match = _BOTH.match(text)
    if match:
        units = match["units"].strip()
        if units.startswith("%"):  # 2.5 ± 2 %: of the value
            return match["value"], float(match["size"]) / 100.0, True, units[1:].strip()
        return match["value"], float(match["size"]), False, units
    match = _AFTER.match(text)
    if match:
        its = match["its"].strip()
        if its == "%":
            return match["value"], float(match["size"]) / 100.0, True, match["units"].strip()
        if its:
            return match["value"], f"{match['size']} {its}", False, match["units"].strip()
        return match["value"], float(match["size"]), False, match["units"].strip()
    return None


def leading_number(text: str) -> str | None:
    """The number `text` starts with, as written, when the rest is its
    units: ``"2.50"`` for ``"2.50 m/s"``; ``None`` for an expression"""
    match = _PLAIN.match(text)
    return match["value"] if match else None
