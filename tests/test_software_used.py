# -*- coding: utf-8 -*-
"""Tests for the software kj.Sources() lists: the libraries that worked
something out for the solution, not those that are only loaded
"""

import textwrap

import matplotlib
import numpy as np
import pytest

import kilojoule as kj
from kilojoule import Quantity
from kilojoule.display import Calculations
from kilojoule.references import _libraries, _sources

matplotlib.use("Agg")

K = Quantity(1, "K")


@pytest.fixture(autouse=True)
def fresh():
    _sources.clear()
    yield
    _sources.clear()


@pytest.fixture
def notebook():
    from kilojoule._showcalc import unknowns

    unknowns.reset()
    namespace = {}
    exec("import kilojoule as kj\nfrom kilojoule.symbols import *", namespace)
    yield namespace
    unknowns.reset()


def _solve(source, namespace, solve=True):
    return Calculations(namespace=namespace, input_string=textwrap.dedent(source), solve=solve).cell_output


def _listed():
    """What's listed besides kiloJoule: ``{name: [what for]}``"""
    return {s.name: s.used for s in kj.Sources().software if s.name != "kiloJoule"}


def _recorded():
    """What's recorded so far, without this file's own code, which counts
    as a notebook's when it calls ``kj.Sources()``"""
    return {name: list(subjects) for name, subjects in _sources._SOFTWARE.items()}


# ---------------------------------------------------- the notebook's own code


@pytest.fixture
def shell():
    """A notebook, run cell by cell"""
    from IPython.core.interactiveshell import InteractiveShell

    InteractiveShell.clear_instance()
    shell = InteractiveShell.instance()
    _libraries.watch(shell)  # as the import does in a notebook

    def run(*cells):
        for cell in cells:
            shell.run_cell(textwrap.dedent(cell), store_history=True)
        return _recorded()

    yield run
    InteractiveShell.clear_instance()


def test_an_import_alone_isnt_listed(shell):
    found = shell("import kilojoule as kj\nfrom kilojoule.symbols import *",
                  "import numpy as np, scipy.optimize, sympy, pandas as pd\nimport matplotlib.pyplot as plt\n"
                  "from scipy.integrate import quad")
    assert found == {}


def test_a_library_the_notebook_calls_is_listed(shell):
    assert shell("import numpy as np\nx = np.linspace(0, 1, 5)")["NumPy"] == ["the notebook's own code", "arrays"]
    assert shell("A = np.array([[2.0, 1.0], [1.0, 3.0]])\ny = np.linalg.solve(A, x[:2])")["NumPy"][-1] == "linear algebra"
    assert "SciPy" not in _recorded()
    assert shell("from scipy.special import erf\nz = erf(0.5)")["SciPy"] == ["special functions"]


def test_a_function_counts_when_its_called(shell):
    assert "SciPy" not in shell("import scipy.optimize as opt\ndef root(a):\n    return opt.brentq(lambda t: t - a, 0, 5)")
    assert shell("r = root(2)")["SciPy"] == ["the notebook's own code"]


def test_a_file_of_the_users_own_is_looked_through(shell, tmp_path, monkeypatch):
    (tmp_path / "my_helpers.py").write_text("import scipy.optimize as opt\n\ndef root(a):\n"
                                            "    return opt.brentq(lambda t: t - a, 0, 5)\n\n"
                                            "class Pump:\n    def head(self):\n        return 3.0\n")
    monkeypatch.syspath_prepend(tmp_path)
    assert shell("import my_helpers\nfrom my_helpers import Pump\nh = Pump().head()") == {}
    assert shell("r = my_helpers.root(2)") == {"SciPy": ["the notebook's own code"]}


def test_a_function_solved_in_an_earlier_cell_is_recorded_when_its_used_again():
    r, r_o = kj.Variable("m"), Quantity(0.1, "m", uncertainty=0.01)
    T = kj.Integral(np.exp(-(r/r_o)**2), r)  # its closed form has erf in it
    _sources.clear()
    found = T(Quantity(0.05, "m"))
    assert _recorded()["SciPy"] == ["special functions"]
    assert found.uncertainty.magnitude > 0  # looking for special functions leaves its uncertainty alone


def test_a_cell_that_failed_isnt_listed(shell, capsys):
    assert shell("import scipy.optimize as opt\nopt.brentq(1)") == {}


def test_the_running_cell_counts_as_far_as_it_has_run(shell):
    shell("import kilojoule as kj\nimport numpy as np\nx = np.exp(2)\nS = kj.Sources()\nimport scipy.special as sp\n"
          "w = sp.erf(1)")
    from IPython import get_ipython

    names = [s.name for s in get_ipython().user_ns["S"].software]
    assert "NumPy" in names and "SciPy" not in names


def test_a_statement_of_a_kilojoule_cell(notebook):
    _solve("V = sqrt(2*Quantity(300, 'K')*Quantity(1, 'kJ/kg/K')).to('m/s')\nJ = I_0(0.5)\n", notebook)
    assert _recorded() == {"Pint": ["units"], "NumPy": ["math functions"], "SciPy": ["special functions"]}


def test_another_library_is_listed_from_its_package(shell):
    shell("import nbformat\nv = nbformat.v4.new_notebook()")
    [entry] = [s for s in kj.Sources().software if s.name == "nbformat"]
    assert entry.version and entry.used == ["the notebook's own code"]
    assert "nbformat" in str(kj.Sources())


# ---------------------------------------------------------------- the solver


def test_sympy_isnt_listed_when_the_solver_falls_back_on_a_numeric_solution(notebook):
    out = _solve("x_2 = Unknown()\nx_2*exp(x_2) + sin(x_2) == 3\n", notebook)
    assert "numeric" in out
    assert _recorded() == {"NumPy": ["math functions"], "SciPy": ["solving equations"]}


def test_a_symbolic_solution_is_sympys(notebook):
    _solve("x_1 = Unknown(guess=1)\nx_1**2 - 4 == 0\n", notebook)
    assert notebook["x_1"] == pytest.approx(2)
    assert _recorded() == {"SymPy": ["solving equations"]}


def test_nothing_is_listed_for_equations_that_arent_solved(notebook):
    _solve("x_3 = Unknown()\nx_3**2 + exp(x_3) == -3\n", notebook)
    assert "SymPy" not in _recorded() and "SciPy" not in _recorded()


def test_simultaneous_linear_equations(notebook):
    _solve("a_1 = Unknown()\na_2 = Unknown()\na_1 + a_2 == 3\na_1 - a_2 == 1\n", notebook)
    assert _recorded() == {"SymPy": ["solving equations"]}


COOLING = """\
t = kj.Variable('s')
T_o = Unknown('K', of=t)
kj.d(T_o)/kj.d(t) == -(T_o - T_inf)/tau  {marker}
T_o(t=0*tau) == T_0
T_5 = T_o(t=tau)
"""


@pytest.mark.parametrize("marker, expected", [
    ("", {"SymPy": ["solving differential equations"]}),
    ("#[solve=numeric]", {"SymPy": ["rearranging differential equations"],
                          "SciPy": ["solving equations", "solving differential equations"]})],
    ids=["symbolic", "numeric"])
def test_a_differential_equation(notebook, marker, expected):
    notebook.update(T_inf=300*K, T_0=400*K, tau=Quantity(10, "s"))
    _solve(COOLING.format(marker=marker), notebook)
    assert notebook["T_5"].to("K").magnitude == pytest.approx(300 + 100/np.e, rel=1e-5)
    found = _recorded()
    assert {name: found.get(name) for name in ("SymPy", "SciPy") if name in found} == expected


def test_unknowns_fitted_to_measurements(notebook):
    lines = "".join(f"a*{x} + b == {y}  #[fit]\n" for x, y in ((0, 1.1), (1, 2.9), (2, 5.2), (3, 6.9)))
    _solve("a = Unknown()\nb = Unknown()\n" + lines, notebook)
    assert notebook["a"] == pytest.approx(1.97, abs=0.02)
    found = _recorded()
    assert found["SciPy"] == ["fitting"] and "SymPy" not in found


def test_a_formula_solved_in_a_cell_keeps_its_own_libraries(notebook):
    _solve("water = kj.realfluid.Properties('water')\nT_s = Unknown('K')\n"
           "water.h(T=T_s, x=0) == Quantity(500, 'kJ/kg')\n", notebook)
    found = _recorded()
    assert found["CoolProp"] == ["water"] and found["SciPy"] == ["solving equations"] and "SymPy" not in found


@pytest.mark.parametrize("integrand, listed", [("(x_v/L)**2", "SymPy"), ("exp(-(x_v/L)**2)/(1 + (x_v/L)**3)", "SciPy")])
def test_an_integral(notebook, integrand, listed):
    notebook.update(L=Quantity(1, "m"))
    _solve(f"x_v = kj.Variable('m')\nI_n = kj.Integral({integrand}, (x_v, 0*L, L))\n", notebook)
    assert "integrals" in _recorded()[listed]


# ------------------------------------------------------------- the optimizer


@pytest.mark.parametrize("cost, listed, other", [
    ("(D - 2)**2 + 3", "SymPy", "SciPy"), ("(D - 2)**2 + abs(sin(3*D))*exp(-D) + D**0.37", "SciPy", "SymPy")],
    ids=["symbolic", "numeric"])
def test_an_optimum(notebook, cost, listed, other):
    _solve(f"D = kj.Design(bounds=(0.5, 5))\nC = {cost}\nkj.minimize(C)\n", notebook)
    found = _recorded()
    assert "optimizing" in found[listed] and "optimizing" not in found.get(other, [])


# ------------------------------------------------------------------ the tools


def test_formulas():
    kj.formulas.dittus_boelter(Re_D=1e4, Pr=0.7, process="heating")
    assert _recorded() == {}  # powers and products: Python's own
    kj.formulas.petukhov_friction_factor(Re_D=1e4)
    assert _recorded() == {"NumPy": ["math functions"]}
    kj.formulas.petukhov_friction_factor.evaluate("Re_D", f=0.03)
    assert _recorded()["SciPy"] == ["solving equations"]
    kj.formulas.dittus_boelter.solved_for("Re_D")
    assert _recorded()["SymPy"] == ["rearranging formulas"]


def test_looking_a_formula_up_uses_nothing():
    kj.formulas.search("Nusselt")
    kj.formulas.petukhov_friction_factor._repr_markdown_()
    assert _recorded() == {}


def test_a_formula_with_no_solution_lists_nothing():
    with pytest.raises(ValueError):
        kj.formulas.petukhov_friction_factor.evaluate("Re_D", f=0.03, bounds=(1e7, 2e7))
    assert _recorded() == {}


@pytest.mark.parametrize("call, expected", [
    (lambda: kj.idealgas.Properties("air").c_p(T=300*K), {"NumPy": ["property fits"]}),
    (lambda: kj.realfluid.Properties("mercury").k(T=300*K), {"NumPy": ["property fits"]}),
    (lambda: kj.solid.Properties("copper").k(T=300*K), {"NumPy": ["property fits"]}),
    (lambda: kj.solid.Properties("copper").rho(), {}),
    (lambda: kj.diffusion.Properties("water", "air").D_AB(T=300*K, p=Quantity(1, "atm")), {"NumPy": ["property fits"]}),
    (lambda: kj.realfluid.Properties("water").h(T=300*K, p=Quantity(1, "atm")), {"CoolProp": ["water"]}),
    (lambda: kj.inv(np.eye(2)), {"NumPy": ["linear algebra"]}),
    (lambda: kj.Calibration.fit("linear", [1, 2, 3, 4], [1.1, 2, 3.2, 4]), {"SciPy": ["fitting"]}),
    (lambda: kj.reactions.Reaction("CO + 1/2 O2 -> CO2").T(ln_Kp=5),
     {"NumPy": ["property fits"], "SciPy": ["solving equations"]}),
], ids=["ideal gas", "liquid", "solid", "density", "diffusion", "CoolProp", "matrix", "calibration", "reaction"])
def test_what_kilojoule_uses(call, expected):
    call()
    assert _recorded() == expected


def test_an_exchanger_and_its_plot():
    hx = kj.exchangers.HeatExchanger("counterflow")
    hx.stream("hot", C=Quantity(1000, "W/K"), T_in=400*K)
    hx.stream("cold", C=Quantity(2000, "W/K"), T_in=300*K)
    hx.solve(UA=Quantity(1500, "W/K"))
    assert "solving equations" in _recorded()["SciPy"] and "Matplotlib" not in _recorded()
    hx.plot()
    assert _recorded()["Matplotlib"] == ["plots"]


def test_monte_carlo_trials():
    x = Quantity(2.0, "m", uncertainty=0.1)
    (x**2).uncertainty
    assert _recorded() == {}
    with kj.params.context(uncertainty={"monte_carlo": True}):
        (x**3).uncertainty
    assert _recorded() == {"NumPy": ["Monte Carlo trials"]}


# ----------------------------------------------------------- the states table


def test_the_states_table_counts_once_it_shows_something(notebook):
    exec("kj.setup('thermo', quiet=True)\nkj.Summary()\nstr(kj.states)\nkj.states._repr_html_()", notebook)
    assert _recorded() == {}  # it's made by the import, and empty
    exec("T[1] = Quantity(300, 'K')", notebook)
    assert "pandas" not in _recorded()  # it's kept without pandas
    exec("kj.states.display(show=False)", notebook)
    assert _recorded()["pandas"] == ["tables"]
    kj.setup("thermo", quiet=True)


# ------------------------------------------------------------------ the list


def test_the_choices():
    kj.realfluid.Properties("water").h(T=300*K, x=0)
    _sources.record_software("SymPy", "integrals")
    used = [s.name for s in kj.Sources().software]
    assert used[:2] == ["kiloJoule", "CoolProp"] and "SymPy" in used and "Matplotlib" not in used
    assert [s.name for s in kj.Sources(software="data").software] == ["kiloJoule", "CoolProp"]
    everything = [s.name for s in kj.Sources(software="all").software]
    assert set(everything) > set(used) and "Matplotlib" in everything
    assert kj.Sources(software=None).software == []


def test_an_attempt_that_is_given_up():
    with pytest.raises(ValueError), _sources.attempt():
        _sources.record_software("SymPy", "solving equations")
        raise ValueError
    assert _recorded() == {}
    with _sources.attempt():
        _sources.record_software("SymPy", "solving equations")
    assert _recorded() == {"SymPy": ["solving equations"]}
