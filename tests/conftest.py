# -*- coding: utf-8 -*-
"""Shared test set-up for kilojoule."""

import os
import tempfile

# Keep the tests away from the user's own kilojoule.toml: its display
# settings would otherwise apply when kilojoule is imported. Set before
# any test module imports kilojoule.
os.environ["KILOJOULE_CONFIG_DIR"] = tempfile.mkdtemp(prefix="kilojoule-config-")

import pytest

# The formula library as last read with nothing of a test's in it: its
# sets and their formulas, kept so they can be told from ones read since.
_library_as_read = None


def _same_library(library):
    if _library_as_read is None or library._session:
        return False
    sets, contents = _library_as_read
    if library._sets is not sets or len(sets) != len(contents):
        return False
    for (name, formula_set), (was_name, was_set, was_formulas) in zip(sets.items(), contents):
        formulas = list(formula_set.formulas.values())
        if name != was_name or formula_set is not was_set or len(formulas) != len(was_formulas):
            return False
        if any(a is not b for a, b in zip(formulas, was_formulas)):
            return False
    return True


def _restore_formula_library():
    global _library_as_read
    from kilojoule.formulas._sets import library

    if _same_library(library):
        return
    _library_as_read = None
    sets = library.reload()
    _library_as_read = (sets, [(name, s, list(s.formulas.values())) for name, s in sets.items()])


@pytest.fixture
def setup_undone():
    """For a test that calls kj.setup(): kiloJoule's settings and the states
    and processes tables as they were, after it. The tables' units aren't
    among the settings, and a test file run later would have its
    temperatures in °C."""
    import kilojoule
    from kilojoule import params

    saved = params._snapshot()
    yield
    params._restore(saved)
    kilojoule._setup.configure_states(kilojoule.states, "thermo", "kSI", "K")
    kilojoule._setup.configure_processes(kilojoule.processes, "thermo", "kSI", "K")


@pytest.fixture
def plain_digits():
    """Values written with their digits in one color, so a test of
    something else reads the number as it's written. It has to run after a
    fixture that resets the settings: name it in the file's
    ``pytestmark``."""
    from kilojoule import params

    before = params["display.digit_style"]
    params["display.digit_style"] = "plain"
    yield
    params["display.digit_style"] = before


@pytest.fixture
def whole_last_digit():
    """A number typed 2.5 is ±0.1, one of its last digit, so a test of
    something else has round numbers to compare with. Like `plain_digits`,
    it has to run after a fixture that resets the settings."""
    from kilojoule import params

    before = params["uncertainty.typed"]
    params["uncertainty.typed"] = "last digit"
    yield
    params["uncertainty.typed"] = before


@pytest.fixture
def no_plus_minus():
    """Results shown without their uncertainty, so a test of something
    else reads the number as it's written. Like `plain_digits`, it has to
    run after a fixture that resets the settings."""
    from kilojoule import params

    before = params["display.show"]
    params["display.uncertainty"] = "hide"
    yield
    params["display.show"] = before


@pytest.fixture
def every_line_numbered():
    """Equations written without the ``\\notag`` that leaves a line with no
    number, so a test of something else reads a line as it's written. Like
    `plain_digits`, it has to run after a fixture that resets the settings."""
    from kilojoule import params

    before = params["display.equation_numbers"]
    params["display.equation_numbers"] = "line"
    yield
    params["display.equation_numbers"] = before


@pytest.fixture
def restore_formula_library():
    """A function that puts the formula library back as the built-in
    files give it, for a fixture to call once it has undone a test's
    changes of folder and settings. Reading the library takes seconds, so
    it's read again only when a test left something in it: a formula
    added, a set read from another folder (``formulas.reload()``), or one
    replaced. A test that changes a built-in formula in place has to call
    ``library.reload()`` itself. The library is also checked before the
    test, for what a test in another file left behind."""
    _restore_formula_library()
    return _restore_formula_library
