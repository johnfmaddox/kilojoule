# -*- coding: utf-8 -*-
"""Tests for tools/build_theory_figures.py, which draws the figures of the
formula sets' theory pages: each one it draws is a file a page shows, a
chart's curves are the library's own formulas, and a file is the same each
time it's built."""

import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pytest

import kilojoule as kj
from kilojoule import Quantity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
_spec = importlib.util.spec_from_file_location("build_theory_figures", ROOT / "tools" / "build_theory_figures.py")
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

NAMES = sorted(tool.FIGURES)


def file_of(name):
    return tool.folder_of(tool.FIGURES[name][0]) / f"{name}.svg"


def pages():
    """Every theory page's text, by its path"""
    found = [*tool.FORMULAS.glob("concepts/*.md"), *tool.FORMULAS.glob("*/theory/*.md")]
    return {path: path.read_text(encoding="utf-8") for path in found}


def number(value):
    """A formula's result as a plain number"""
    value = getattr(value, "magnitude", value)
    return float(getattr(value, "nominal_value", value))


def test_there_are_figures():
    assert len(NAMES) >= 14 and {"moody_chart", "effectiveness_ntu_chart", "saturation_dome"} <= set(NAMES)
    assert all(tool.FIGURES[name][3].__doc__ for name in NAMES)  # each says what it shows


@pytest.mark.parametrize("name", NAMES)
def test_each_figure_is_a_file_that_a_theory_page_shows(name):
    file = file_of(name)
    assert file.is_file(), f"run python tools/build_theory_figures.py {name}"
    shown = []
    for path, text in pages().items():
        for alt, target in re.findall(r"^!\[([^\]]*)\]\(([^)\s]+)\)\s*$", text, re.M):
            if (path.parent / target).resolve() == file.resolve():
                shown.append((path.name, alt))
    assert shown, f"no theory page shows {name}"
    assert all(len(alt.split()) >= 6 for _, alt in shown), f"{name}: a page's text for it should say what it shows"


def test_no_file_is_left_that_the_tool_doesnt_draw():
    drawn = {file_of(name).resolve() for name in NAMES}
    folders = [tool.FORMULAS / "concepts" / "figures", *tool.FORMULAS.glob("*/theory/figures")]
    extra = [path.name for folder in folders for path in folder.glob("*.svg") if path.resolve() not in drawn]
    assert extra == []


@pytest.mark.parametrize("name", ["moody_chart", "carnot_cycle", "boundary_layers_three"])
def test_building_twice_gives_the_same_file_with_ids_of_its_own(name, tmp_path):
    tool.build([name], folder=tmp_path / "a")
    tool.build([name], folder=tmp_path / "b")
    first = (tmp_path / "a" / f"{name}.svg").read_text(encoding="utf-8")
    assert first == (tmp_path / "b" / f"{name}.svg").read_text(encoding="utf-8")
    assert first == file_of(name).read_text(encoding="utf-8"), f"run python tools/build_theory_figures.py {name}"
    ids = re.findall(r' id="([^"]+)"', first)
    assert ids and all(one.startswith(f"kj-{name}-") for one in ids)


# ------------------------------------------------------------- the curves are the formulas'


def test_the_moody_charts_curves_are_the_librarys_friction_factor():
    for Re, roughness in ((1e4, 0.0), (1e5, 0.001), (3e6, 0.0002), (1e7, 0.02)):
        library = number(kj.formulas.moody_friction_factor(Re_D=Re, epsilon=Quantity(roughness, "m"), D=Quantity(1, "m")))
        assert float(tool.colebrook(Re, roughness)) == pytest.approx(library, rel=1e-6)
    assert number(kj.formulas.moody_friction_factor(Re_D=1500)) == pytest.approx(64/1500)  # the laminar line


def test_the_effectiveness_charts_curves_are_the_librarys_relations():
    for NTU, C_r in ((0.5, 0.0), (2.0, 0.5), (3.0, 1.0), (5.0, 0.75)):
        assert float(tool.counterflow(NTU, C_r)) == pytest.approx(
            number(kj.formulas.counterflow_effectiveness(NTU=NTU, C_r=C_r)), rel=1e-9)
        assert float(tool.parallel_flow(NTU, C_r)) == pytest.approx(
            number(kj.formulas.parallel_flow_effectiveness(NTU=NTU, C_r=C_r)), rel=1e-9)


def test_the_shocks_curves_are_the_librarys_normal_shock_relations():
    drawn = dict(zip(("Mach number behind", "pressure", "temperature", "density", "stagnation pressure"), tool.shock(2.5)))
    for what, value in drawn.items():
        library = number(kj.formulas.normal_shock(Ma_1=2.5, gamma=1.4, property=what))
        assert float(value) == pytest.approx(library, rel=1e-9), what


def test_the_nozzles_curve_chokes_at_the_librarys_critical_ratio():
    critical = number(kj.formulas.critical_pressure_ratio(gamma=1.4))
    flow = tool.nozzle_flow(np.array([1.0, 0.9, critical + 0.02, critical, 0.3, 0.0]))
    assert flow[0] == 0 and 0 < flow[1] < flow[2] < 1
    assert flow[3:] == pytest.approx([1.0, 1.0, 1.0])  # below the critical ratio nothing more passes


def test_the_walls_profiles_are_the_librarys_exact_series():
    from kilojoule.formulas._transient import plane_wall_theta

    assert float(tool.wall_theta(1.0, 0.5, 0.0)) == pytest.approx(float(plane_wall_theta(1.0, 0.5, 0.0)))
    center, face = tool.wall_theta(0.1, 2.0, np.array([0.0, 1.0]))
    assert 0.95 < face/center < 1  # a small Biot number: the wall is at nearly one temperature


def test_a_bubbles_superheat_is_the_young_laplace_pressure_along_the_saturation_curve():
    # for a large bubble, the pressure it holds over the slope of the saturation curve
    from CoolProp.CoolProp import PropsSI

    p, r = 101325.0, 1e-4
    liquid, vapor = ({name: PropsSI(name, "P", p, "Q", quality, "Water") for name in "TIHD"} for quality in (0, 1))
    pressure = number(kj.formulas.young_laplace(sigma=Quantity(liquid["I"], "N/m"), R=Quantity(r, "m")).to("Pa"))
    assert pressure == pytest.approx(2*liquid["I"]/r)
    slope = (vapor["H"] - liquid["H"])/(liquid["T"]*(1/vapor["D"] - 1/liquid["D"]))
    assert tool.cavity_superheat_of_water(r) == pytest.approx(pressure/slope, rel=0.01)
    # a small one needs less than in proportion, since the curve steepens, and the page quotes these
    assert tool.cavity_superheat_of_water(1e-5) == pytest.approx(3.1, abs=0.05)
    assert tool.cavity_superheat_of_water(1e-6) == pytest.approx(21.9, abs=0.1)


def test_the_active_cavities_are_where_the_liquid_is_as_hot_as_a_bubble_needs():
    superheat, layer = tool.ACTIVE["superheat"], tool.ACTIVE["layer"]
    for r in tool.active_cavities(superheat, layer):
        assert superheat*(1 - r/layer) == pytest.approx(tool.cavity_superheat_of_water(r), rel=0.07)
    assert [round(1e6*r) for r in tool.active_cavities(superheat, layer)] == [8, 42]  # as the page says


def test_the_boiling_tubes_curves_agree_with_one_another():
    at = dict(tool.REGIONS)
    heights = np.linspace(at["liquid"], at["end"], 200)
    fluid, wall, h = np.array([tool.boiling_tube_curves(z) for z in heights]).T
    assert h*(wall - fluid) == pytest.approx(np.ones(200))  # one heat flux all along
    film = (heights >= at["film"]) & (heights < at["drops"])
    assert np.all(np.diff(h[film]) > 0) and np.all(np.diff(wall[heights < at["subcooled"]]) > 0)
    before, after = (tool.boiling_tube_curves(at["drops"] + step) for step in (-1e-9, 0))
    assert after[2] < 0.2*before[2] and after[1] > before[1] + 1  # the wall jumps at dryout
