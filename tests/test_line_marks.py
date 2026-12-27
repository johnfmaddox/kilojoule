"""A cell's output can say which of the cell's lines each part of it came
from (``kilojoule.display._calculations._line_marks``), for a tool that
shows the output beside the source: tools/build_walkthrough.py"""

import re

import pytest

from kilojoule import Unknown, params
from kilojoule._showcalc import unknowns
from kilojoule.display import Calculations, _calculations
from kilojoule.units import Quantity

MARK = re.compile(r"<!--kilojoule-line\{([\d-]+)\}-->(.*?)<!--/kilojoule-line-->", re.S)
SOURCE = "h = Unknown('W/m^2/K')\nq == h*(T_s -\n        T_inf)\nx = q/2\n"


@pytest.fixture(autouse=True)
def _fresh():
    params.reset(user_file=False)
    unknowns.reset()
    yield
    unknowns.reset()
    params.reset(user_file=False)


def _shown(source=SOURCE, **values):
    namespace = {"Quantity": Quantity, "Unknown": Unknown, "T_s": Quantity(80, "degC"),
                 "T_inf": Quantity(20, "degC"), "q": Quantity(600, "W/m^2"), **values}
    return Calculations(namespace=namespace, input_string=source, solve=True).cell_output


def test_an_output_has_no_marks_unless_a_tool_asks():
    assert _calculations._line_marks is False
    assert "kilojoule-line" not in _shown()


def test_each_statements_part_is_between_marks_that_give_its_lines(monkeypatch):
    plain = _shown()
    monkeypatch.setattr(_calculations, "_line_marks", True)
    marked = _shown()
    found = dict(MARK.findall(marked))
    # the %%kilojoule line is line 1; the equation is on two lines
    assert list(found) == ["2", "3-4", "5"]
    assert "{?}" in found["2"] and "T_{\\infty}" in found["3-4"] and "x &=" in found["5"]
    # a line the solver's value completes is drawn again where it was: inside its marks
    assert "300" in found["5"]
    # what the solver says is no line's
    outside = MARK.sub("", marked)
    assert "**Solved** line 3" in outside and "\\begin{align}" in outside
    # and without the marks, the output is what it was
    squeezed = lambda text: re.sub(r"\n{2,}", "\n\n", text).strip()  # noqa: E731
    assert squeezed(MARK.sub(lambda mark: mark.group(2), marked)) == squeezed(plain)


def test_a_statement_that_shows_nothing_has_no_marks(monkeypatch):
    monkeypatch.setattr(_calculations, "_line_marks", True)
    marked = _shown("import math\ny = Quantity(2, 'm')\n")
    assert [lines for lines, _ in MARK.findall(marked)] == ["3"]


def test_an_equation_line_that_is_only_shown_has_its_marks_too(monkeypatch):
    monkeypatch.setattr(_calculations, "_line_marks", True)
    marked = _shown("y = Quantity(2, 'm')\n#= q = h*(T_s - T_inf)\n")
    found = dict(MARK.findall(marked))
    assert list(found) == ["2", "3"] and "T_{\\infty}" in found["3"]
