# -*- coding: utf-8 -*-
"""Tests for kilojoule.display's FormatCalculation -- specifically the
double-escaping regression fixed this session: calling a method whose name
has an underscore on an attribute (e.g. `air.c_v(T)`) rendered as `c\\_v`
in kilojoule.display._process_node's Attribute branch (a real LaTeX
underscore escape), which the Call branch then escaped a *second* time
into `c\\\\_v` -- a literal backslash-underscore in the compiled PDF
instead of a subscript, since the Call branch didn't know the Attribute
branch had already done it.
"""

import ast

from kilojoule.display import FormatCalculation


class _Dummy:
    def c_v(self, T):
        return 5.0


def _format(src, namespace):
    tree = ast.parse(src)
    node = tree.body[0]
    fc = FormatCalculation(
        input_node=node, namespace=namespace, progression=True,
        source_code=src, input_lines=src.split("\n"),
    )
    return fc.output_string


def test_method_call_on_attribute_escapes_underscore_exactly_once():
    output = _format("result = obj.c_v(1)", {"obj": _Dummy()})
    assert r"c\_v" in output
    assert r"c\\_v" not in output  # the double-escaping bug this guards against


def test_plain_function_call_with_underscore_still_escapes():
    """The fix only skips escaping for the ast.Attribute case (already
    escaped by that branch); a plain top-level function call must still
    escape its own underscore -- it goes through no other branch that
    would have done so already."""

    def my_func(x):
        return x

    output = _format("result = my_func(1)", {"my_func": my_func})
    assert r"my\_func" in output


def test_to_numeric_finds_names_when_called_inside_a_function():
    """Regression: on Python 3.13+ a function's frame locals are a
    FrameLocalsProxy, which eval() rejects, so every lookup in the
    caller's namespace came back as "??"."""
    from kilojoule.display import to_numeric
    from kilojoule.units import Quantity

    def calc():
        L_pipe = Quantity(2.5, "m")
        return to_numeric("L_pipe")

    assert "2.5" in calc()


def test_get_caller_namespace_at_module_level_is_the_real_globals():
    """A notebook cell's top level must get the live namespace, not a
    copy, or the names a calculation assigns would be lost."""
    from kilojoule.common import get_caller_namespace

    ns = {"get_caller_namespace": get_caller_namespace}
    exec("def probe():\n    return get_caller_namespace()\nresult = probe()", ns)
    assert ns["result"] is ns


def test_to_numeric_undefined_multi_subscript_name_is_latex_safe():
    """An undefined name falls back to its raw code; with two or more
    underscores that raw code is a LaTeX "Double subscript" error, so it
    must come back as escaped literal code instead."""
    from kilojoule.display import to_numeric

    assert to_numeric("eta_II_DL", namespace={}) == r"\mathtt{eta\_II\_DL}"
    # single-subscript fallback is valid LaTeX and stays as it was
    assert to_numeric("T_1", namespace={}) == "T_1"


import pytest


@pytest.mark.parametrize(
    "name, latex",
    [
        ("rel_hum", r"\phi"),
        ("rel_hum[9]", r"{ \phi }_{ 9 }"),
        ("rel_hum_9", r"\phi_{9}"),
        ("rel_hum_in", r"\phi_{\mathrm{in}}"),
        ("rel_humidity", r"\mathrm{rel}_{\mathrm{humidity}}"),  # a different name
    ],
)
def test_relative_humidity_displays_as_phi(name, latex):
    from kilojoule.display import to_latex

    assert to_latex(name, namespace={}) == latex


def test_relative_humidity_in_a_calculation_displays_as_phi():
    out = _format("x = rel_hum[10]*2", {"rel_hum": {10: 0.5}})
    assert r"{\phi}_{ {10} }" in out and "rel" not in out
