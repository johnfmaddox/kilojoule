"""Tests for kilojoule's debugging output (kilojoule._logging): debug
messages go through logging, and verbose=True, %%kilojoule -v or a
debug_logging() block show them; nothing is printed otherwise."""

import logging

import matplotlib

matplotlib.use("Agg")  # headless

import pytest

from kilojoule import debug_logging
from kilojoule._logging import verbose_logging
from kilojoule.units import Quantity

# verbose=True shows the messages of the decorated function's own module
log = logging.getLogger(__name__)
# a logger under "kilojoule", which debug_logging() shows by default
package_log = logging.getLogger("kilojoule.tests_logging")


@verbose_logging
def _traced(x, verbose=False):
    log.debug("traced %s", x)
    logging.getLogger("kilojoule.elsewhere").debug("another module")
    return x


class _Traced:
    def __init__(self, verbose=False):
        self.verbose = verbose

    @verbose_logging
    def method(self):
        log.debug("method ran")


def test_verbose_shows_the_modules_debug_messages_for_that_call(capsys):
    _traced(1)
    assert capsys.readouterr().out == ""
    _traced(2, verbose=True)
    assert capsys.readouterr().out == f"{__name__}: traced 2\n"  # not "another module"
    _traced(3, True)  # positionally
    assert "traced 3" in capsys.readouterr().out
    assert not log.isEnabledFor(logging.DEBUG)


def test_an_instance_created_verbose_shows_its_methods_messages(capsys):
    _Traced().method()
    assert capsys.readouterr().out == ""
    _Traced(verbose=True).method()
    assert "method ran" in capsys.readouterr().out


def test_only_the_instances_own_attribute_counts():
    class Table:  # like a DataFrame, whose getattr finds columns
        def __getattr__(self, name):
            raise AssertionError(f"looked up {name}")

        @verbose_logging
        def method(self):
            return "ran"

    assert Table().method() == "ran"


@pytest.mark.parametrize(
    "outer, inner",
    [("kilojoule", "kilojoule.tests_logging"), ("kilojoule.tests_logging", "kilojoule")],
)
def test_nested_blocks_write_each_message_once(capsys, outer, inner):
    with debug_logging(name=outer), debug_logging(name=inner):
        package_log.debug("once")
    assert capsys.readouterr().out.count("once") == 1
    assert not package_log.isEnabledFor(logging.DEBUG)


def test_nothing_is_printed_without_asking(capsys):
    from kilojoule.idealgas import Properties

    air = Properties("Air")
    air.T(p=Quantity(100, "kPa"), v=Quantity(0.86, "m^3/kg"))  # takes a fallback
    air.R
    assert capsys.readouterr().out == ""


def test_idealgas_verbose_logs_the_lookup(capsys):
    from kilojoule.idealgas import Properties

    p, v = Quantity(100, "kPa"), Quantity(0.86, "m^3/kg")
    Properties("Air").T(p=p, v=v, verbose=True)
    out = capsys.readouterr().out
    assert "kilojoule.idealgas: Air: state from {" in out
    assert "'v': 0.86" in out  # what the backend was given, in its units
    assert "T = " in out
    Properties("Air", verbose=True).T(p=p, v=v)
    assert "Air: state from {" in capsys.readouterr().out


def test_idealgas_rejects_an_argument_it_cannot_identify():
    from kilojoule.idealgas import Properties

    with pytest.raises(ValueError, match="Unable to determine property type"):
        Properties("Air").h(Quantity(3, "m"))


@pytest.mark.parametrize("arg", [Quantity(3, "m"), Quantity(1.5, ""), 1.5])
def test_humidair_rejects_an_argument_it_cannot_identify(arg):
    from kilojoule.humidair import Properties

    with pytest.raises(ValueError, match="Unable to determine property type"):
        Properties().h(Quantity(25, "degC"), arg)


def test_humidair_reads_a_dimensionless_value_as_relative_humidity():
    from kilojoule.humidair import Properties

    humid_air = Properties()
    T = Quantity(25, "degC")
    assert humid_air.h(T, Quantity(0.5, "")) == humid_air.h(T=T, rel_hum=0.5)


def test_plot_iso_line_rejects_a_range_without_two_values():
    from kilojoule.idealgas import Properties

    diagram = Properties("Air").property_diagram(x="s", y="T")
    T = Quantity(300, "K")
    with pytest.raises(ValueError, match="x_range must have two values, not 3"):
        diagram.plot_iso_line("p", Quantity(100, "kPa"), x_range=[T, T, T])


def test_showcalc_verbose_shows_the_other_modules_messages_too(capsys):
    from kilojoule.display import Calculations, to_latex

    Calculations(
        namespace={"to_latex": to_latex},
        input_string="x = to_latex('q_1', namespace={})\n",
        verbose=True,
    )
    assert "kilojoule.display: to_latex('q_1')" in capsys.readouterr().out


def test_decorated_functions_still_find_the_callers_variables(tmp_path, monkeypatch, capsys):
    """get_caller_namespace() skips verbose_logging's wrapper, so
    store_solution/check_solution without namespace= read the caller's
    variables (a course notebook's check marks went missing without it)."""
    import kilojoule.solution_hash as sh

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sh, "display", lambda obj: None)
    L_pipe = Quantity(5.00, "m")  # noqa: F841 (read through the frame)
    sh.store_solution("L_pipe", filename=".hashes", sigfigs=3)
    _, kind = sh.check_solution("L_pipe", filename=".hashes", single_check=False)
    assert kind == "correct"
    _, kind = sh.check_solution(
        "L_pipe", filename=".hashes", single_check=False, verbose=True
    )
    assert kind == "correct"
    assert "kilojoule.solution_hash: hash:" in capsys.readouterr().out
