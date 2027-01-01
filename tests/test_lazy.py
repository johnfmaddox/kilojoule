# -*- coding: utf-8 -*-
"""Tests for kilojoule._lazy (deferred imports) and for keeping
``import kilojoule`` free of its heavy dependencies"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from kilojoule._lazy import LazyModule, call_after_import

HEAVY = ["CoolProp", "sympy", "pandas", "matplotlib", "scipy.special"]


@pytest.fixture
def fake_module(tmp_path, monkeypatch):
    """A throwaway importable module, so each test sees a fresh first import"""
    name = f"kj_fake_{os.getpid()}_{len(list(tmp_path.iterdir()))}"
    (tmp_path / f"{name}.py").write_text("VALUE = 42\nimported = True\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    yield name
    sys.modules.pop(name, None)


def test_lazy_module_imports_on_first_attribute_access(fake_module):
    lazy = LazyModule(fake_module)
    assert fake_module not in sys.modules
    assert "loads on first use" in repr(lazy)
    assert lazy.VALUE == 42
    assert fake_module in sys.modules
    assert repr(lazy) == repr(sys.modules[fake_module])


def test_lazy_module_setattr_and_dir_reach_the_real_module(fake_module):
    lazy = LazyModule(fake_module)
    lazy.extra = "x"
    assert sys.modules[fake_module].extra == "x"
    assert "VALUE" in dir(lazy)


def test_call_after_import_runs_when_module_is_first_imported(fake_module):
    seen = []
    call_after_import(fake_module, lambda m: seen.append(m.VALUE))
    assert seen == []
    __import__(fake_module)
    assert seen == [42]


def test_call_after_import_runs_immediately_if_already_imported(fake_module):
    __import__(fake_module)
    seen = []
    call_after_import(fake_module, lambda m: seen.append(m.VALUE))
    assert seen == [42]


def test_failing_callback_warns_instead_of_breaking_the_import(fake_module):
    def broken(module):
        raise RuntimeError("boom")

    call_after_import(fake_module, broken)
    with pytest.warns(UserWarning, match="boom"):
        module = __import__(fake_module)
    assert module.imported


def _run_fresh(code):
    """Run `code` in a new interpreter (this test session has already
    imported the heavy packages) and return its stdout"""
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONWARNINGS="ignore")
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True, text=True, env=env, timeout=300,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_import_kilojoule_loads_none_of_the_heavy_packages():
    out = _run_fresh(
        f"""
        import sys
        import kilojoule as kj
        from kilojoule.symbols import *
        print([m for m in {HEAVY!r} if m in sys.modules])
        """
    )
    assert out == "[]"


def test_names_that_load_on_first_use_are_listed_before_they_load():
    # dir(kj) is what `kj.` + Tab offers: kj.conduction is there from the start
    out = _run_fresh(
        """
        import sys
        import kilojoule as kj
        lazy = ["channels", "compressible", "conduction", "devices", "dimensional", "dynamics", "equilibrium", "exchangers", "figures", "flow", "pipes", "problems", "radiation", "reactions", "rheology", "wall"]
        print([name for name in lazy if name not in dir(kj)],
              [name for name in lazy if name in vars(kj)],
              [name for name in lazy if f"kilojoule.{name}" in sys.modules])
        print(kj.equilibrium is kj.reactions.equilibrium, "equilibrium" in vars(kj),
              kj.conduction.__name__, "kilojoule.figures" in sys.modules)
        """
    )
    assert out.splitlines() == ["[] [] []", "True True kilojoule.conduction False"]


def test_rendering_names_does_not_load_sympy():
    out = _run_fresh(
        """
        import sys
        from kilojoule.display import name_to_latex
        for name in ("c_p_air", "Delta_T", "s['2s']", "A[0, 1]", "W_over_m"):
            name_to_latex(name)
        print("sympy" in sys.modules)
        """
    )
    assert out == "False"


def test_matplotlib_gets_kilojoule_defaults_when_user_imports_it():
    out = _run_fresh(
        """
        import kilojoule
        import matplotlib.pyplot as plt
        import matplotlib.units
        pint_registered = any(
            "pint" in type(c).__module__ for c in matplotlib.units.registry.values()
        )
        print(plt.rcParams["font.size"], list(plt.rcParams["figure.figsize"]), pint_registered)
        """
    )
    assert out == "14.0 [12.0, 8.0] True"


def test_a_property_diagram_as_the_first_plot_sets_up_matplotlib_quietly():
    """PropertyPlot loads matplotlib before it calls ureg.setup_matplotlib().
    The other way round, pint would import matplotlib, whose after-import
    set-up in kilojoule calls setup_matplotlib() again in the middle of that,
    and a notebook would show 'setting up matplotlib after import failed'."""
    out = _run_fresh(
        """
        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            import kilojoule as kj
            from kilojoule.symbols import *
            Ts = kj.idealgas.Properties("Air").Ts_diagram()
        import matplotlib, matplotlib.units
        pint_registered = any(
            "pint" in type(c).__module__ for c in matplotlib.units.registry.values()
        )
        ours = [str(w.message) for w in caught if "kilojoule" in str(w.message)]
        print(ours, matplotlib.rcParams["font.size"], pint_registered)
        """
    )
    assert out == "[] 14.0 True"
