"""A call that builds up a tool takes effect once in a ``%%kilojoule``
cell, however often the cell evaluates its line to show it
(:mod:`kilojoule._once`)"""

import pytest

pytest.importorskip("IPython")
from IPython.core.interactiveshell import InteractiveShell  # noqa: E402
from IPython.utils.capture import capture_output  # noqa: E402

import kilojoule as kj  # noqa: E402
from kilojoule import Quantity, _once  # noqa: E402
from kilojoule._showcalc import unknowns  # noqa: E402
from kilojoule.magics import KilojouleMagics  # noqa: E402

GRID = """\
g = kj.conduction.Grid(width=Quantity(20, 'cm'), height=Quantity(10, 'cm'), dx=Quantity(1, 'cm'), k=Quantity(1.5, 'W/m/K'))
"""
BEAM = "b = kj.beams.Beam(Quantity(4, 'm')).pin(Quantity(0, 'm')).roller(Quantity(4, 'm'))\n"
W, F = "Quantity(3, 'kN/m')", "Quantity(8, 'kN')"


@pytest.fixture
def shell():
    shell = InteractiveShell.instance()
    shell.register_magics(KilojouleMagics)
    shell.user_ns.update(kj=kj, Quantity=Quantity)
    yield shell
    unknowns.reset()
    InteractiveShell.clear_instance()


def run(shell, cell):
    with capture_output():
        shell.run_cell(cell).raise_error()
    return shell.user_ns


@pytest.mark.parametrize("setup, cell, result", [
    (BEAM, f"b.load({W})", "b.reactions"),
    (BEAM, f"b.load({W}).force({F}, Quantity(2, 'm'))", "b.reactions"),
    (BEAM, f"b.load({W}).force({F}, Quantity(2, 'm')).moment(Quantity(4, 'kN*m'), Quantity(1, 'm'))", "b.reactions"),
    (BEAM, f"b = b.load({W})", "b.reactions"),
    (BEAM, f"R = b.load({W}).reactions[0]", "(R, b.reactions)"),
    (BEAM, f"b.load({W}).load({W})", "b.reactions"),
    (BEAM, f"b.load({W})\nb.load({W})", "b.reactions"),
    (BEAM, f"both = [b.load({W}), b.load({W})]", "b.reactions"),
    (BEAM, f"n = len([b.force({F}, Quantity(x, 'm')) for x in (1, 2, 3)])", "b.reactions"),
    (BEAM, f"for x in (1, 2, 3):\n    b.force({F}, Quantity(x, 'm')).load({W})", "b.reactions"),
    (BEAM + "def add(w):\n    return b.load(w).load(w)\n", f"c = add({W})\nadd({W})", "b.reactions"),
    ("b = kj.beams.Beam(Quantity(4, 'm'))", f"b.pin(Quantity(0, 'm')).roller(Quantity(4, 'm')).load({W})", "b.reactions"),
    ("", f"b = kj.beams.cantilever(Quantity(2, 'm')).load({W})\nc = kj.beams.cantilever(Quantity(2, 'm')).load({W})",
     "(b.M_max, c.M_max)"),
    (GRID + "g.fix(Quantity(100, 'degC'), 'left')",
     "air = g.convection(Quantity(25, 'W/m^2/K'), Quantity(20, 'degC'), 'right')\ng.solve()", "air.heat_rate"),
    (GRID + "g.fix(Quantity(20, 'degC'), 'right')", "q = g.heat_flux(Quantity(600, 'W/m^2'), 'left')\ng.solve()", "g.T[5, 0]"),
    ("n = kj.pipes.Network(rho=Quantity(998, 'kg/m^3'), mu=Quantity(1, 'mPa*s'))",
     "n = n.reservoir('A', head=Quantity(60, 'm')).junction('B', demand=Quantity(20, 'L/s'))"
     ".pipe('A', 'B', L=Quantity(600, 'm'), D=Quantity(25, 'cm'))\nn.solve()", "n.heads['B']"),
])
def test_a_cell_gives_what_python_gives(shell, setup, cell, result):
    found = []
    for magic in ("", "%%kilojoule\n"):
        run(shell, setup)
        found.append(str(eval(result, dict(run(shell, magic + cell)))))
    assert found[0] == found[1]


def test_a_beam_is_built_line_by_line(shell):
    lines = ["b = kj.beams.Beam(Quantity(4, 'm'))", "b.pin(Quantity(0, 'm'))", "b.roller(Quantity(4, 'm'))", f"b.load({W})"]
    found = [str(run(shell, magic + "\n".join(lines))["b"].reactions) for magic in ("", "%%kilojoule\n")]
    assert found[0] == found[1]


def test_an_uncertain_load_keeps_its_uncertainty(shell):
    found = []
    for magic in ("", "%%kilojoule\n"):
        run(shell, BEAM)
        found.append(run(shell, magic + "R = b.load(Quantity(3, 'kN/m', uncertainty=0.3)).reactions[0]")["R"])
    assert found[0].magnitude == found[1].magnitude == pytest.approx(6)
    assert str(found[0].uncertainty) == str(found[1].uncertainty)


def test_outside_a_line_it_is_an_ordinary_method():
    class Pile:
        def __init__(self):
            self.found = []

        @_once.builds
        def add(self, what: str) -> "Pile":
            """Adds it"""
            self.found.append(what)
            return self

    pile = Pile()
    pile.add("a").add("b")
    assert pile.found == ["a", "b"] and Pile.add.__doc__ == "Adds it"
    with _once.line():
        for _ in range(3):
            _once.again()
            assert pile.add("c") is pile
    assert pile.found == ["a", "b", "c"]


def test_an_error_is_raised_each_time():
    class Full:
        tried = 0

        @_once.builds
        def add(self):
            self.tried += 1
            raise ValueError("full")

    full = Full()
    with _once.line():
        for _ in range(2):
            _once.again()
            with pytest.raises(ValueError, match="full"):
                full.add()
    assert full.tried == 2
