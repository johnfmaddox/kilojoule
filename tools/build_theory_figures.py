"""
    build_theory_figures
    ~~~~~~~~~~~~~~~~~~~~
    Draw the figures of the formula sets' theory pages: the ones a concept
    or a topic's introduction needs that no formula has, each in
    kiloJoule's figure style (:mod:`kilojoule.figures`)::

        python tools/build_theory_figures.py                   # all of them
        python tools/build_theory_figures.py moody_chart       # some
        python tools/build_theory_figures.py --png DIR ...     # PNG previews too
        python tools/build_theory_figures.py --list

    A concept's figure goes to ``kilojoule/formulas/concepts/figures`` and a
    topic's to ``kilojoule/formulas/<set>/theory/figures``, where the page
    links it: ``![what it shows](figures/<name>.svg)``. The SVG files are
    committed: run this after changing a drawing here.

    A figure is one function, and its docstring says what it shows. A
    curve is computed here from the equation it plots, and
    ``tests/test_theory_figures.py`` compares those with the library's
    formulas, so a chart can't drift from the formula beside it. The
    drawing helpers are those of ``tools/build_formula_figures.py``, which
    draws the formulas' own figures.
"""

import argparse
import io
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_formula_figures as base  # noqa: E402
from build_formula_figures import arc, box, dash, dim, disk, flow, line, note, point, poly, solid, sym, thin, vector  # noqa: E402,F401

from kilojoule import figures as fs  # noqa: E402

FORMULAS = ROOT / "kilojoule" / "formulas"

#: name -> (where, width, height, function); a plot has width "plot"
FIGURES = {}

DASHED = (0, (4, 3))
DOTTED = (0, (1, 2))


def folder_of(where):
    """Where a figure's file goes: the concepts' figures, or a set's theory figures"""
    return FORMULAS / "concepts" / "figures" if where == "concepts" else FORMULAS / where / "theory" / "figures"


def figure(where, width, height):
    """Register a schematic drawn on a ``width`` by ``height`` canvas, in
    drawing units: `where` is ``"concepts"`` or a set's name"""
    def register(function):
        FIGURES[function.__name__] = (where, width, height, function)
        return function
    return register


def plot(where, width=4.4, height=3.0, panels=1):
    """Register a plot: the function gets axes ``width`` by ``height``
    inches, or a list of ``panels`` axes side by side"""
    def register(function):
        FIGURES[function.__name__] = (where, "plot", (width, height, panels), function)
        return function
    return register


def small(ax, x, y, text, color=None, **kw):
    """Small lettering at a point of a plot, in data coordinates"""
    return ax.text(x, y, text, fontsize=fs.FONT["small"], color=color or fs.INK2, **kw)


def axes_labels(ax, x, y):
    ax.set_xlabel(x, fontsize=fs.FONT["small"])
    ax.set_ylabel(y, fontsize=fs.FONT["small"])


def bare(ax, x, y):
    """A qualitative diagram: labelled axes with no numbers"""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    axes_labels(ax, x, y)


# ------------------------------------------------------------------ what the curves are

def colebrook(Re, roughness):
    """The Darcy friction factor of turbulent flow, from the Colebrook
    equation (``fluids.moody_friction_factor`` above its critical Reynolds
    number): `roughness` is the relative roughness"""
    Re = np.asarray(Re, dtype=float)
    f = np.full_like(Re, 0.02)
    for _ in range(60):
        f = (-2.0*np.log10(roughness/3.7 + 2.51/(Re*np.sqrt(f))))**-2
    return f


def counterflow(NTU, C_r):
    """``heat_transfer.counterflow_effectiveness``"""
    NTU = np.asarray(NTU, dtype=float)
    if C_r == 1:
        return NTU/(1 + NTU)
    return (1 - np.exp(-NTU*(1 - C_r)))/(1 - C_r*np.exp(-NTU*(1 - C_r)))


def parallel_flow(NTU, C_r):
    """``heat_transfer.parallel_flow_effectiveness``"""
    NTU = np.asarray(NTU, dtype=float)
    return (1 - np.exp(-NTU*(1 + C_r)))/(1 + C_r)


def wall_theta(Bi, Fo, x):
    """(T - T_inf)/(T_i - T_inf) across a plane wall, by the library's exact series"""
    from kilojoule.formulas._transient import plane_wall_theta

    return np.asarray(plane_wall_theta(Bi, Fo, np.asarray(x, dtype=float)), dtype=float)


def shock(Ma, gamma=1.4):
    """Across a normal shock at the Mach number `Ma`: ``(Ma_2, p_2/p_1,
    T_2/T_1, rho_2/rho_1, p_02/p_01)``, the library's normal-shock formulas"""
    Ma = np.asarray(Ma, dtype=float)
    p = 1 + 2*gamma/(gamma + 1)*(Ma**2 - 1)
    rho = (gamma + 1)*Ma**2/((gamma - 1)*Ma**2 + 2)
    T = p/rho
    Ma2 = np.sqrt(((gamma - 1)*Ma**2 + 2)/(2*gamma*Ma**2 - (gamma - 1)))
    p0 = rho**(gamma/(gamma - 1))*p**(-1/(gamma - 1))
    return Ma2, p, T, rho, p0


def nozzle_flow(ratio, gamma=1.4):
    """Mass flow of a converging nozzle over its choked value, at the back
    pressure over the stagnation pressure `ratio`"""
    ratio = np.asarray(ratio, dtype=float)
    critical = (2/(gamma + 1))**(gamma/(gamma - 1))
    r = np.maximum(ratio, critical)           # below the critical ratio the throat stays at it
    Ma = np.sqrt(2/(gamma - 1)*(r**(-(gamma - 1)/gamma) - 1))

    def flux(M):  # mass flow for a unit of area, of p_0 and sqrt(gamma/(R T_0))
        return M*(1 + (gamma - 1)/2*M**2)**(-(gamma + 1)/(2*(gamma - 1)))

    return flux(Ma)/flux(1.0)


# ------------------------------------------------------------------ fluid flow

@plot("concepts", 5.6, 3.9)
def moody_chart(ax):
    """The Moody chart: the Darcy friction factor against the Reynolds number, the laminar line and a curve of the Colebrook equation for each relative roughness"""
    laminar = np.logspace(np.log10(600), np.log10(2300), 40)
    ax.loglog(laminar, 64/laminar, color=fs.SERIES[1], lw=fs.LW["data"])
    beyond = np.logspace(np.log10(2300), np.log10(4000), 12)
    ax.loglog(beyond, 64/beyond, color=fs.SERIES[1], lw=fs.LW["thin"], ls=DASHED)
    ax.axvspan(2300, 4000, color=fs.RULE, alpha=0.35, lw=0)
    Re = np.logspace(np.log10(4000), 8, 200)
    for roughness, name in ((0.05, "0.05"), (0.02, "0.02"), (0.01, "0.01"), (0.004, "0.004"), (0.001, "0.001"),
                            (0.0002, "0.0002"), (0.00005, "0.00005"), (0.0, "smooth")):
        f = colebrook(Re, roughness)
        ax.loglog(Re, f, color=fs.INK2 if roughness == 0 else fs.SERIES[0], lw=fs.LW["data"])
        if roughness:
            ax.text(1.25e8, f[-1], name, fontsize=fs.FONT["small"], color=fs.INK2, va="center", ha="left")
    ax.text(1.25e8, 0.088, r"$\varepsilon/D$", fontsize=fs.FONT["small"], color=fs.INK2, va="center", ha="left")
    ax.text(2.2e6, 0.0092, "smooth", fontsize=fs.FONT["small"], color=fs.INK2, ha="right", va="top")
    ax.text(640, 0.0265, "laminar,\n$64/\\mathrm{Re}_D$", fontsize=fs.FONT["small"], color=fs.SERIES[1], ha="left", va="top")
    ax.text(3030, 0.0088, "transition", fontsize=fs.FONT["small"], color=fs.INK2, ha="center", va="bottom", rotation=90)
    ax.set_xlim(600, 1e8)
    ax.set_ylim(0.008, 0.1)
    ax.set_yticks([0.008, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1])
    ax.set_yticklabels(["0.008", "0.01", "0.015", "0.02", "0.03", "0.04", "0.05", "0.06", "0.08", "0.1"])
    ax.minorticks_off()
    ax.set_xticks([1e3, 1e4, 1e5, 1e6, 1e7, 1e8])
    axes_labels(ax, r"Reynolds number, $\mathrm{Re}_D$", "Darcy friction factor, $f$")


@plot("concepts", 4.4, 3.0)
def choked_nozzle_flow(ax):
    """The mass flow rate through a converging nozzle as the back pressure is lowered: it rises until the throat is sonic, and then stays"""
    ratio = np.linspace(1.0, 0.0, 300)
    ax.plot(ratio, nozzle_flow(ratio), color=fs.SERIES[0], lw=fs.LW["data"])
    critical = (2/2.4)**3.5
    ax.plot([critical, critical], [0, 1], color=fs.INK2, lw=fs.LW["thin"], ls=DASHED)
    small(ax, critical - 0.02, 0.08, "$p^*/p_0 = 0.528$", ha="left", va="bottom")
    small(ax, 0.26, 1.03, "choked", ha="center", va="bottom", color=fs.INK)
    small(ax, 0.79, 0.72, "subsonic", ha="center", va="top", color=fs.INK)
    ax.set_xlim(1, 0)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.5, 1.0])
    axes_labels(ax, "back pressure over stagnation pressure, $p_b/p_0$", r"$\dot{m}/\dot{m}_{max}$")


@plot("concepts", 4.4, 3.0)
def shock_ratios(ax):
    """What a normal shock in air does, against the Mach number ahead of it: the pressure, density and temperature rise, and the stagnation pressure falls"""
    Ma = np.linspace(1, 4, 200)
    Ma2, p, T, rho, p0 = shock(Ma)
    for values, color, name, at in ((p, fs.SERIES[0], "$p_2/p_1$", (2.62, 9.2)), (rho, fs.SERIES[2], r"$\rho_2/\rho_1$", (3.5, 4.75)),
                                    (T, fs.SERIES[1], "$T_2/T_1$", (3.62, 2.35)), (p0, fs.INK2, "$p_{02}/p_{01}$", (3.5, 0.75)),
                                    (Ma2, fs.SERIES[3], r"$\mathrm{Ma}_2$", (1.55, 0.25))):
        ax.plot(Ma, values, color=color, lw=fs.LW["data"], ls=DASHED if color == fs.INK2 else "-")
        ax.text(*at, name, fontsize=fs.FONT["small"], color=color, ha="center", va="bottom")
    ax.set_xlim(1, 4)
    ax.set_ylim(0, 10)
    axes_labels(ax, r"Mach number ahead of the shock, $\mathrm{Ma}_1$", "ratio across the shock")


# ------------------------------------------------------------------ conduction

@plot("concepts", 4.4, 3.0)
def biot_profiles(ax):
    """The temperature across a wall that is cooling from both faces, at one moment, for three Biot numbers: a small one leaves the wall at nearly one temperature"""
    x = np.linspace(-1, 1, 161)
    for Bi, Fo, color, name, at, lift in ((0.1, 2.0, fs.SERIES[0], r"$\mathrm{Bi} = 0.1$", -0.55, 0.03),
                                          (1.0, 0.5, fs.SERIES[1], r"$\mathrm{Bi} = 1$", 0.62, 0.04),
                                          (10.0, 0.2, fs.SERIES[2], r"$\mathrm{Bi} = 10$", 0.38, -0.17)):
        theta = wall_theta(Bi, Fo, np.abs(x))
        ax.plot(x, theta, color=color, lw=fs.LW["data"])
        ax.text(at, theta[int(np.argmin(np.abs(x - at)))] + lift, name, fontsize=fs.FONT["small"], color=color,
                ha="center", va="bottom")
    ax.set_xlim(-1, 1)
    ax.set_ylim(0, 1.05)
    ax.set_xticks([-1, 0, 1])
    ax.set_xticklabels(["$-L$", "0", "$L$"])
    ax.set_yticks([0, 0.5, 1])
    small(ax, -0.97, 0.03, r"fluid at $T_\infty$ on both faces", ha="left", va="bottom")
    axes_labels(ax, "position across the wall, $x$", r"$(T - T_\infty)/(T_i - T_\infty)$")


@plot("concepts", 4.4, 3.0)
def fourier_profiles(ax):
    """The temperature across a wall whose faces are suddenly cooled, at five Fourier numbers: the change works inward from the faces, and then the whole profile sinks"""
    x = np.linspace(-1, 1, 201)
    for Fo, at in ((0.01, 0.80), (0.05, 0.66), (0.2, 0.0), (0.5, 0.0), (1.0, 0.0)):
        theta = wall_theta(20.0, Fo, np.abs(x))
        ax.plot(x, theta, color=fs.SERIES[0], lw=fs.LW["data"])
        k = int(np.argmin(np.abs(x - at)))
        if at:  # beside the profile, inside it, where it falls to the face
            ax.text(at - 0.04, theta[k], f"{Fo:g}", fontsize=fs.FONT["small"], color=fs.INK2, ha="right", va="center")
        else:
            ax.text(at, theta[k] + 0.025, f"{Fo:g}", fontsize=fs.FONT["small"], color=fs.INK2, ha="center", va="bottom")
    small(ax, 0.0, 1.07, r"$\mathrm{Fo} = \alpha t/L^2$", ha="center", va="bottom")
    ax.set_xlim(-1, 1)
    ax.set_ylim(0, 1.18)
    ax.set_xticks([-1, 0, 1])
    ax.set_xticklabels(["$-L$", "0", "$L$"])
    ax.set_yticks([0, 0.5, 1])
    axes_labels(ax, "position across the wall, $x$", r"$(T - T_\infty)/(T_i - T_\infty)$")


@plot("concepts", 4.4, 3.0)
def wall_profiles(ax):
    """The temperature through a plane, a cylindrical and a spherical wall between the same two surface temperatures: a straight line only in the plane wall"""
    r = np.linspace(1, 3, 200)
    s = (r - 1)/2
    plane = 1 - s
    cylinder = 1 - np.log(r)/np.log(3)
    sphere = 1 - (1 - 1/r)/(1 - 1/3)
    for values, color, name, k in ((plane, fs.SERIES[0], "plane", 120), (cylinder, fs.SERIES[1], "cylinder", 95), (sphere, fs.SERIES[2], "sphere", 62)):
        ax.plot(s, values, color=color, lw=fs.LW["data"])
    small(ax, 0.62, 0.45, "plane wall", color=fs.SERIES[0], ha="left", va="bottom")
    small(ax, 0.30, 0.42, "cylinder", color=fs.SERIES[1], ha="right", va="top")
    small(ax, 0.16, 0.30, "sphere", color=fs.SERIES[2], ha="right", va="top")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["inner surface, $r_1$", "outer surface, $r_2 = 3 r_1$"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["$T_{s,2}$", "$T_{s,1}$"])
    axes_labels(ax, "", "temperature")


# ------------------------------------------------------------------ convection, exchangers

@plot("concepts", 6.4, 2.9, panels=2)
def tube_temperatures(axes):
    """The surface and the mean temperature along a heated tube: under a uniform heat flux the two rise together, and under a uniform surface temperature the fluid closes on the wall"""
    x = np.linspace(0, 1, 200)
    flux, wall = axes
    mean = 0.12 + 0.55*x
    surface = mean + 0.26*(1 - 0.75*np.exp(-x/0.08))
    flux.plot(x, mean, color=fs.SERIES[0], lw=fs.LW["data"])
    flux.plot(x, surface, color=fs.ROLE["heat"], lw=fs.LW["data"])
    small(flux, 0.62, 0.40, "$T_m$", color=fs.SERIES[0], ha="left", va="top")
    small(flux, 0.50, 0.70, "$T_s$", color=fs.ROLE["heat"], ha="right", va="bottom")
    small(flux, 0.03, 0.98, "entry", ha="left", va="top")
    flux.set_title("uniform heat flux", fontsize=fs.FONT["small"], color=fs.INK)
    mean = 0.9 - 0.78*np.exp(-x/0.32)
    wall.plot(x, mean, color=fs.SERIES[0], lw=fs.LW["data"])
    wall.plot(x, np.full_like(x, 0.9), color=fs.ROLE["heat"], lw=fs.LW["data"])
    small(wall, 0.45, 0.93, "$T_s$", color=fs.ROLE["heat"], ha="center", va="bottom")
    small(wall, 0.45, 0.62, "$T_m$", color=fs.SERIES[0], ha="left", va="top")
    wall.set_title("uniform surface temperature", fontsize=fs.FONT["small"], color=fs.INK)
    for ax in axes:
        bare(ax, "distance along the tube, $x$", "temperature")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)


@plot("concepts", 6.4, 2.9, panels=2)
def effectiveness_ntu_chart(axes):
    """The effectiveness of a counterflow and of a parallel-flow heat exchanger against its number of transfer units, a curve for each ratio of the heat capacity rates"""
    NTU = np.linspace(0, 5, 200)
    for ax, relation, title in ((axes[0], counterflow, "counterflow"), (axes[1], parallel_flow, "parallel flow")):
        at = 0.0  # each curve's label at its end, no nearer the one below than a line of lettering
        for C_r, color in ((1.0, fs.SERIES[1]), (0.75, fs.SERIES[3]), (0.5, fs.SERIES[2]), (0.25, fs.SERIES[0]), (0.0, fs.INK2)):
            eps = relation(NTU, C_r)
            ax.plot(NTU, eps, color=color, lw=fs.LW["data"])
            at = max(eps[-1], at + 0.085)
            ax.text(5.08, at, f"{C_r:g}", fontsize=fs.FONT["small"], color=color, va="center", ha="left")
        ax.text(5.08, at + 0.11, "$C_r$", fontsize=fs.FONT["small"], color=fs.INK2, va="center", ha="left")
        ax.set_title(title, fontsize=fs.FONT["small"], color=fs.INK)
        ax.set_xlim(0, 5)
        ax.set_ylim(0, 1.32)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        axes_labels(ax, r"number of transfer units, $\mathrm{NTU}$", r"effectiveness, $\varepsilon$" if ax is axes[0] else "")
    # with equal heat capacity rates, counterflow goes on gaining and parallel flow stops at one half
    axes[1].plot([0, 5], [0.5, 0.5], color=fs.INK2, lw=fs.LW["thin"], ls=DOTTED)


@plot("concepts", 4.6, 3.1)
def boundary_layers_three(ax):
    """The velocity, thermal and concentration boundary layers on one plate: a fluid with a Prandtl number above 1 has the thinner thermal layer, and a Schmidt number below 1 the thicker concentration layer"""
    x = np.linspace(0, 1, 200)
    delta = 0.62*np.sqrt(x)
    ax.fill_between(x, -0.05, 0, color=base.SOLID, lw=0)
    ax.plot([0, 1], [0, 0], color=fs.INK, lw=fs.LW["outline"])
    for scale, color, name, y in ((1.0, fs.SERIES[0], r"velocity, $\delta$", None), (3.0**(-1/3), fs.ROLE["heat"], r"thermal, $\delta_t$", None),
                                  (0.6**(-1/3), fs.SERIES[2], r"concentration, $\delta_c$", None)):
        ax.plot(x, scale*delta, color=color, lw=fs.LW["data"])
        ax.text(1.02, scale*delta[-1], name, fontsize=fs.FONT["small"], color=color, va="center", ha="left")
    for y in (0.25, 0.45, 0.65):
        ax.annotate("", (-0.02, y), (-0.16, y), arrowprops=dict(arrowstyle="->", color=fs.ROLE["flow"], lw=fs.LW["flow"]))
    small(ax, 0.5, 0.86, r"$\mathrm{Pr} = 3,\ \mathrm{Sc} = 0.6$", ha="center", va="bottom")
    ax.set_xlim(-0.18, 1.5)
    ax.set_ylim(-0.05, 0.95)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    small(ax, 0.5, -0.08, "plate", ha="center", va="top")


# ------------------------------------------------------------------ phase change and thermodynamics

def _water(output, a, x, b, y):
    from CoolProp.CoolProp import PropsSI

    return PropsSI(output, a, x, b, y, "Water")


@plot("concepts", 4.4, 3.0)
def heating_water(ax):
    """The temperature of a kilogram of water at 1 atm as heat is added: it rises in the liquid, stays at 100 °C while the liquid boils, and rises again in the vapor"""
    p = 101325.0
    sat = _water("T", "P", p, "Q", 0)
    h0 = _water("H", "T", 293.15, "P", p)
    liquid = np.linspace(293.15, sat - 0.01, 40)
    vapor = np.linspace(sat + 0.01, 473.15, 40)
    h_f, h_g = _water("H", "P", p, "Q", 0), _water("H", "P", p, "Q", 1)
    heat = np.concatenate([[_water("H", "T", T, "P", p) for T in liquid], [h_f, h_g], [_water("H", "T", T, "P", p) for T in vapor]])
    temperature = np.concatenate([liquid, [sat, sat], vapor]) - 273.15
    ax.plot((heat - h0)/1000, temperature, color=fs.SERIES[0], lw=fs.LW["data"])
    a, b = (h_f - h0)/1000, (h_g - h0)/1000
    ax.annotate("", (b, 84), (a, 84), arrowprops=dict(arrowstyle="<->", color=fs.INK2, lw=fs.LW["thin"], shrinkA=0, shrinkB=0))
    small(ax, (a + b)/2, 80, f"latent heat, $h_{{fg}}$ = {(h_g - h_f)/1000:.0f} kJ/kg", ha="center", va="top")
    small(ax, a*0.45, 35, "liquid", ha="left", va="center", color=fs.INK)
    small(ax, (a + b)/2, 106, "liquid and vapor together", ha="center", va="bottom", color=fs.INK)
    small(ax, b + 60, 170, "vapor", ha="right", va="bottom", color=fs.INK)
    ax.set_xlim(0, 2900)
    ax.set_ylim(0, 215)
    axes_labels(ax, "heat added, kJ/kg", "temperature, °C")


@plot("concepts", 4.6, 3.2)
def saturation_dome(ax):
    """Water on temperature and specific volume axes: the saturation dome, a line of constant pressure through the liquid, the mixture and the vapor, and a state in the mixture placed by its quality"""
    T = np.concatenate([np.linspace(283.15, 640.0, 120), np.linspace(640.0, 647.09, 60)])
    v_f = np.array([1/_water("D", "T", t, "Q", 0) for t in T])
    v_g = np.array([1/_water("D", "T", t, "Q", 1) for t in T])
    ax.semilogx(v_f, T - 273.15, color=fs.INK, lw=fs.LW["data"])
    ax.semilogx(v_g, T - 273.15, color=fs.INK, lw=fs.LW["data"])
    p = 1.0e6
    sat = _water("T", "P", p, "Q", 0)
    f, g = 1/_water("D", "P", p, "Q", 0), 1/_water("D", "P", p, "Q", 1)
    cold = np.linspace(283.15, sat - 0.01, 30)
    hot = np.linspace(sat + 0.01, 673.15, 40)
    v = np.concatenate([[1/_water("D", "T", t, "P", p) for t in cold], [f, g], [1/_water("D", "T", t, "P", p) for t in hot]])
    t = np.concatenate([cold, [sat, sat], hot]) - 273.15
    ax.semilogx(v, t, color=fs.SERIES[0], lw=fs.LW["data"])
    x = 0.4
    state = f*(g/f)**0.55          # where the point is drawn; the lever below is what its quality measures
    ax.plot([state], [sat - 273.15], "o", color=fs.INK, ms=4, zorder=6)
    ax.plot([f, g], [sat - 273.15]*2, "o", color=fs.SERIES[0], ms=3, zorder=5)
    small(ax, f*1.25, sat - 273.15 + 8, "$v_f$", ha="left", va="bottom", color=fs.INK)
    small(ax, g*0.62, sat - 273.15 + 8, "$v_g$", ha="right", va="bottom", color=fs.INK)
    small(ax, state, sat - 273.15 - 12, "$x = (v - v_f)/(v_g - v_f)$", ha="center", va="top", color=fs.INK)
    small(ax, 0.00135, 60, "compressed\nliquid", ha="left", va="center")
    small(ax, 2.0, 330, "superheated\nvapor", ha="center", va="center")
    small(ax, 0.02, 90, "saturated mixture", ha="center", va="center")
    small(ax, 0.006, 380, "critical point", ha="left", va="bottom")
    ax.plot([1/_water("D", "T", 647.09, "Q", 0)], [373.94], "o", color=fs.INK, ms=3, zorder=6)
    small(ax, 1.2, t[-1] - 8, "1 MPa", ha="left", va="top", color=fs.SERIES[0])
    ax.set_xlim(8e-4, 50)
    ax.set_ylim(0, 420)
    axes_labels(ax, "specific volume, m³/kg", "temperature, °C")


@plot("concepts", 4.2, 3.0)
def carnot_cycle(ax):
    """The Carnot cycle on temperature and entropy axes: a rectangle, whose area is the net work, over the heat rejected"""
    s1, s2, T_L, T_H = 0.28, 0.82, 0.3, 0.82
    ax.fill_between([s1, s2], T_L, T_H, color=fs.FLUID["hot"], lw=0)
    ax.fill_between([s1, s2], 0, T_L, color=fs.FLUID["cold"], lw=0)
    ax.plot([s1, s2, s2, s1, s1], [T_H, T_H, T_L, T_L, T_H], color=fs.INK, lw=fs.LW["outline"])
    for (xa, ya), (xb, yb) in (((s1, T_H), (s2, T_H)), ((s2, T_H), (s2, T_L)), ((s2, T_L), (s1, T_L)), ((s1, T_L), (s1, T_H))):
        ax.annotate("", ((xa + xb)/2 + 0.03*np.sign(xb - xa), (ya + yb)/2 + 0.03*np.sign(yb - ya)), ((xa + xb)/2, (ya + yb)/2),
                    arrowprops=dict(arrowstyle="-|>", color=fs.INK, lw=fs.LW["outline"], mutation_scale=9))
    small(ax, (s1 + s2)/2, (T_L + T_H)/2, "$w_{net}$", ha="center", va="center", color=fs.INK)
    small(ax, (s1 + s2)/2, T_L/2, "$q_{out}$", ha="center", va="center", color=fs.INK)
    small(ax, (s1 + s2)/2, T_H + 0.03, "heat in at $T_H$", ha="center", va="bottom")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.0)
    bare(ax, "entropy, $s$", "temperature, $T$")
    ax.set_yticks([T_L, T_H])
    ax.set_yticklabels(["$T_L$", "$T_H$"])


@plot("concepts", 4.4, 3.0)
def exergy_bars(ax):
    """Energy and exergy of the steam through a turbine, for each kilogram: the energy that goes in all comes out, while part of the exergy is destroyed"""
    p1, T1, p2, x2, T0, p0 = 4.0e6, 723.15, 50.0e3, 0.95, 298.15, 100.0e3
    h1, s1 = _water("H", "T", T1, "P", p1), _water("S", "T", T1, "P", p1)
    h2, s2 = _water("H", "P", p2, "Q", x2), _water("S", "P", p2, "Q", x2)
    h0, s0 = _water("H", "T", T0, "P", p0), _water("S", "T", T0, "P", p0)
    work = (h1 - h2)/1000
    psi1, psi2 = ((h1 - h0) - T0*(s1 - s0))/1000, ((h2 - h0) - T0*(s2 - s0))/1000
    destroyed = psi1 - psi2 - work
    columns = (("energy in", [(h1 - h0)/1000], [fs.RULE]), ("energy out", [work, (h2 - h0)/1000], [fs.SERIES[0], fs.RULE]),
               ("exergy in", [psi1], [fs.RULE]), ("exergy out", [work, psi2, destroyed], [fs.SERIES[0], fs.RULE, fs.ROLE["heat"]]))
    for n, (name, parts, colors) in enumerate(columns):
        at = n + (0.5 if n >= 2 else 0)
        bottom = 0.0
        for value, color in zip(parts, colors):
            ax.bar(at, value, 0.62, bottom=bottom, color=color, edgecolor=fs.INK, linewidth=fs.LW["thin"])
            bottom += value
    small(ax, 1.0, work/2, "work", ha="center", va="center", color="white")
    small(ax, 1.0, work + (h2 - h0)/2000, "leaves with\nthe steam", ha="center", va="center", color=fs.INK)
    small(ax, 3.5, work/2, "work", ha="center", va="center", color="white")
    small(ax, 3.5, work + psi2/2, "leaves", ha="center", va="center", color=fs.INK)
    small(ax, 3.93, work + psi2 + destroyed/2, "destroyed", ha="left", va="center", color=fs.ROLE["heat"])
    ax.set_xticks([0, 1, 2.5, 3.5])
    ax.set_xticklabels(["energy\nin", "energy\nout", "exergy\nin", "exergy\nout"])
    ax.set_xlim(-0.6, 4.9)
    ax.grid(False)
    axes_labels(ax, "", "kJ for each kg of steam")


# ------------------------------------------------------------------ foundations

@plot("concepts", 4.4, 3.0)
def correlation_and_data(ax):
    """A correlation is a curve through scattered measurements: it holds over the range that was measured, within the scatter, and beyond that range nothing stands behind it"""
    generator = np.random.default_rng(7)
    x = np.logspace(3.2, 5.0, 46)
    curve = 0.03*x**0.8
    points = curve*np.exp(generator.normal(0, 0.11, x.size))
    ax.loglog(x, points, "o", color=fs.INK2, ms=3, mfc="white", mew=0.8, zorder=3)
    inside = np.logspace(3.2, 5.0, 50)
    ax.fill_between(inside, 0.03*inside**0.8/1.25, 0.03*inside**0.8*1.25, color=fs.SERIES[0], alpha=0.15, lw=0)
    ax.loglog(inside, 0.03*inside**0.8, color=fs.SERIES[0], lw=fs.LW["data"], zorder=4)
    for beyond in (np.logspace(2.6, 3.2, 10), np.logspace(5.0, 5.7, 10)):
        ax.loglog(beyond, 0.03*beyond**0.8, color=fs.SERIES[0], lw=fs.LW["data"], ls=DASHED)
    for edge in (10**3.2, 10**5.0):
        ax.axvline(edge, color=fs.INK2, lw=fs.LW["thin"], ls=DOTTED)
    small(ax, 10**4.1, 3.2, "range of the measurements", ha="center", va="bottom")
    small(ax, 10**5.35, 0.03*(10**5.35)**0.8*0.55, "beyond it,\na guess", ha="center", va="top")
    small(ax, 10**3.55, 0.03*(10**3.55)**0.8*2.1, "the fit, with\nits scatter", ha="center", va="bottom", color=fs.SERIES[0])
    ax.set_xlim(10**2.6, 10**5.7)
    ax.set_ylim(2.5, 600)
    ax.minorticks_off()
    bare(ax, "Reynolds number", "Nusselt number")


# ------------------------------------------------------------------ schematics: fluid flow

# ------------------------------------------------------------------ velocity profiles

def _velocity_profile(ax, x, y0, y1, speed, at):
    """Velocity arrows across a gap from y0 to y1, and the curve through
    their heads: `speed` gives an arrow's length from how far across the gap
    it is (0 to 1), and `at` is how far across each arrow is"""
    s = np.linspace(0, 1, 161)
    ax.plot(x + speed(s), y0 + (y1 - y0)*s, color=fs.ROLE["flow"], lw=fs.LW["thin"], zorder=4)
    thin(ax, (x, y0), (x, y1))
    for s in at:
        length, y = float(speed(s)), y0 + (y1 - y0)*s
        if length > 0.08:
            fs.flow_arrow(ax, (x, y), (x + length, y), head=min(0.15, 0.5*length))


def _tube_profile(V, delta=1.0):
    """The velocity across a round tube whose boundary layer is `delta` of
    the radius thick, at the mean velocity `V`: a parabola in the layer and
    a uniform core, which is the parabola of fully developed laminar flow
    when the layer fills the tube (1), and uniform when there is none (0)"""
    core = V/(1 - 2*delta/3 + delta**2/6)        # what carries the same flow through the round section

    def speed(s):
        s = np.asarray(s, dtype=float)
        if not delta:
            return V + 0*s
        eta = np.minimum((1 - np.abs(2*s - 1))/delta, 1)
        return core*(2*eta - eta**2)
    return speed


def _tube(ax, x0, x1, yc, R, t=0.16):
    """A tube cut along its axis, with the fluid in it"""
    box(ax, x0, yc - R, x1 - x0, 2*R, fc=fs.FLUID["neutral"])
    solid(ax, x0, yc + R, x1 - x0, t)
    solid(ax, x0, yc - R - t, x1 - x0, t)


EIGHTHS = np.arange(1, 8)/8


@figure("concepts", 10.8, 4.2)
def tube_entry_region(ax):
    """Flow enters a tube with a uniform velocity, a boundary layer grows from each wall, and where the two meet on the centerline, a distance x_fd,h from the inlet, the entry region ends: from there the flow is fully developed, with the parabolic velocity profile of laminar flow"""
    x0, x1, yc, R, t = 1.5, 10.4, 2.25, 1.0, 0.16
    L, V = 6.0, 0.62                              # the entry length, and the arrow of the mean velocity
    xfd = x0 + L
    _tube(ax, x0, x1, yc, R, t)
    base.centerline(ax, (x0 - 1.25, yc), (x1 + 0.25, yc))
    # the boundary layers, which meet on the centerline
    x = np.linspace(0, L, 120)
    for side in (1, -1):
        ax.plot(x0 + x, yc + side*R*(1 - np.sqrt(x/L)), color=fs.INK2, lw=fs.LW["thin"], zorder=3)
    dash(ax, (xfd, yc - R), (xfd, yc + R))
    dash(ax, (xfd, yc + R + t + 0.1), (xfd, yc + R + t + 0.62))
    # the profiles: uniform as the flow comes in, part of the way along, and fully developed
    _velocity_profile(ax, x0 - 0.95, yc - R, yc + R, _tube_profile(V, 0), np.arange(0, 9)/8)
    xm = x0 + 1.9
    _velocity_profile(ax, xm, yc - R, yc + R, _tube_profile(V, math.sqrt((xm - x0)/L)), EIGHTHS)
    _velocity_profile(ax, xfd + 0.75, yc - R, yc + R, _tube_profile(V), EIGHTHS)
    xd = x0 + 4.3
    dim(ax, (xd, yc - R), (xd, yc - R + R*math.sqrt((xd - x0)/L)), 0, r"\delta", label_pad=0.2)
    note(ax, (x0 + 4.25, yc + R - 0.32), "boundary layer")
    note(ax, ((x0 + xfd)/2, yc + R + t + 0.38), "entry region")
    note(ax, ((xfd + x1)/2, yc + R + t + 0.38), "fully developed")
    dim(ax, (x0, yc - R - t), (xfd, yc - R - t), -0.45, "x_{fd,h}")


@figure("concepts", 9.4, 4.3)
def no_slip_profile(ax):
    """The velocity above a wall in a real fluid, zero at the wall and rising to the stream's speed, beside that in a fluid with no viscosity, which slips along the wall at the stream's speed"""
    yw, H, U, w, delta = 1.2, 2.4, 1.8, 4.0, 2.1

    def sticks(s):                                 # a boundary layer's profile, zero at the wall
        eta = np.minimum(np.asarray(s, dtype=float)*H/delta, 1)
        return U*(2*eta - 2*eta**3 + eta**4)

    def slips(s):
        return U + 0*np.asarray(s, dtype=float)

    for x0, real, title in ((0.4, True, "a real fluid"), (5.0, False, "a fluid with no viscosity")):
        solid(ax, x0, yw - 0.22, w, 0.22)
        x = x0 + 1.55
        at = np.arange(1, 9)/8
        if real:
            _velocity_profile(ax, x, yw, yw + H, sticks, at)
            point(ax, (x, yw), 0.055)
            sym(ax, (x - 0.22, yw + 0.26), "u = 0", ha="right")
        else:
            low = 0.09/H                                                   # the lowest arrow lies on the wall
            _velocity_profile(ax, x, yw, yw + H, slips, low + (1 - low)*np.arange(0, 9)/8)
            sym(ax, (x - 0.22, yw + 0.26), r"u = u_\infty", ha="right")
        sym(ax, (x + U/2, yw + H + 0.33), r"u_\infty")
        note(ax, (x0 + w/2, 0.42), title)


@figure("concepts", 9.6, 3.9)
def mean_velocity(ax):
    """The velocity profile of laminar flow in a pipe, a parabola that is fastest at the center, beside the uniform profile at the mean velocity V, half the speed at the center, which carries the same flow rate"""
    yc, R, w, V = 2.3, 1.0, 4.0, 1.05
    for x0, real, title in ((0.4, True, "laminar flow: the real profile"), (5.2, False, "the same flow rate at the mean velocity")):
        _tube(ax, x0, x0 + w, yc, R)
        x = x0 + 0.8
        _velocity_profile(ax, x, yc - R, yc + R, _tube_profile(V, 1 if real else 0), EIGHTHS)
        sym(ax, (x + (2*V if real else V) + 0.18, yc), "2V" if real else "V", ha="left")
        note(ax, (x0 + w/2, 0.42), title)


# ------------------------------------------------------------------ bodies in a stream

def _joukowski(thickness, psi=0.0, n=4000):
    """A streamline of the flow along a symmetric Joukowski airfoil, as
    ``(x, y)`` from upstream to downstream in lengths of the mapping's own:
    the one that is `psi` from the axis far upstream, or the airfoil's upper
    surface for 0. `thickness` is how far the mapped circle's center is
    moved, which sets how thick the airfoil is"""
    center, R = -thickness, 1 + thickness
    theta = np.linspace(np.pi, 0, n) if not psi else np.linspace(np.pi - 0.02, 0.02, n)
    p = psi/np.sin(theta) if psi else 0.0
    r = (p + np.sqrt(p**2 + 4*R**2))/2            # where the stream function of the flow past the circle is psi
    zeta = center + r*np.exp(1j*theta)
    z = zeta + 1/zeta
    return z.real, z.imag


def _half_body(x, y0, k):
    """The height of a streamline of a uniform flow past a source, at the
    distances `x` downstream of the source: the one that is `y0` from the axis
    far upstream. The flow is that past a blunt body of height ``2 pi k`` far
    downstream and half that at the source"""
    low, high = np.full_like(x, y0), np.full_like(x, y0 + k*np.pi)
    for _ in range(50):
        mid = (low + high)/2
        under = mid - y0 - k*(np.pi - np.arctan2(mid, x)) < 0
        low, high = np.where(under, mid, low), np.where(under, high, mid)
    return (low + high)/2


def _streamline(ax, xs, ys):
    """A streamline through the points, with an arrowhead where it ends"""
    k = int(np.searchsorted(xs, xs[-1] - 0.45))
    ax.plot(xs[:k + 1], ys[:k + 1], color=fs.ROLE["flow"], lw=fs.LW["flow"], zorder=4, solid_capstyle="round")
    return flow(ax, (xs[k], ys[k]), (xs[-1], ys[-1]))


def _wake(ax, xs, half, yc):
    """A wake: a lightly shaded region about the axis at `yc`, `half` to each side of it at the places `xs`"""
    poly(ax, [*zip(xs, yc + half), *zip(xs[::-1], yc - half[::-1])], fc=fs.FLUID["neutral"], z=1)
    for side in (1, -1):
        ax.plot(xs, yc + side*half, color=fs.INK2, lw=fs.LW["thin"], zorder=2)


@figure("concepts", 12.0, 4.7)
def wakes(ax):
    """A streamlined body and a flat plate across the stream, of the same height: the flow stays attached to the streamlined body and leaves a thin wake, but separates at the plate's edges and leaves a wide wake with eddies in it"""
    yc, h = 2.6, 0.9
    lines = (0.3, 0.8)                             # how far from the axis the streamlines drawn are, upstream
    # the streamlined body: a Joukowski airfoil, and the streamlines of the flow along it
    xa, xe, nose, shape = 0.4, 5.7, 1.45, 0.3
    bx, by = _joukowski(shape)
    scale, front = h/2/by.max(), bx[0]
    bx, by = nose + scale*(bx - front), scale*by
    poly(ax, [*zip(bx, yc + by), *zip(bx[::-1], yc - by[::-1])], fc=base.SOLID, ec=fs.INK, z=3)
    xs = np.linspace(xa, xe, 300)
    for y0 in lines:
        sx, sy = _joukowski(shape, y0/scale)
        for side in (1, -1):
            _streamline(ax, xs, yc + side*np.interp(xs, nose + scale*(sx - front), scale*sy))
    flow(ax, (xa, yc), (nose - 0.15, yc))
    tail = np.linspace(bx[-1], xe - 0.15, 40)
    _wake(ax, tail, 0.09*np.sqrt((tail - tail[0])/(tail[-1] - tail[0])), yc)
    sym(ax, (xa + 0.35, yc + lines[-1] + 0.33), "V")
    note(ax, ((xa + xe)/2, 0.38), "streamlined: friction drag")
    # the plate across the stream: the streamlines of a flow past a source, which is as wide as the plate where the source is
    xa, xe, xp = 6.5, 11.7, 7.9
    k = h/np.pi
    xs = np.linspace(xa, xe, 300)
    for y0 in lines:
        for side in (1, -1):
            _streamline(ax, xs, yc + side*_half_body(xs - xp, y0, k))
    theta = np.linspace(np.pi/2, 0.03, 400)
    behind = np.linspace(0, xe - 0.15 - xp, 120)
    _wake(ax, xp + behind, np.interp(behind, k*(np.pi - theta)/np.tan(theta), k*(np.pi - theta)), yc)   # inside the streamline that leaves the plate's edges
    box(ax, xp - 0.06, yc - h/2, 0.12, h, fc=base.SOLID, ec=fs.INK, z=5)
    base.swirl(ax, (xp + 0.8, yc + 0.34), 0.42, 0.21, clockwise=True)
    base.swirl(ax, (xp + 0.8, yc - 0.34), 0.42, 0.21, clockwise=False)
    flow(ax, (xa, yc), (xp - 0.45, yc))
    note(ax, (xp + 2.4, yc), "wake")
    sym(ax, (xa + 0.35, yc + lines[-1] + 0.33), "V")
    note(ax, ((xa + xe)/2, 0.38), "blunt: pressure drag")


# ------------------------------------------------------------------ schematics: heat, energy and entropy

def _boundary(ax, x, y, w, h, fc=None):
    """The boundary of a system: a dashed line around a plain region"""
    return ax.add_patch(base.Rectangle((x, y), w, h, facecolor=fs.FLUID["neutral"] if fc is None else fc, edgecolor=fs.INK2,
                                       lw=fs.LW["outline"], ls=(0, (4, 3)), zorder=1))


@figure("concepts", 10.4, 6.3)
def composite_wall(ax):
    """A wall of two layers, A and B, between a hot fluid and a cold one, with the temperature drawn across it, a drop in each fluid's film and a straight line of its own slope through each layer, and under it the circuit: four resistances in series from one fluid's temperature to the other's, with the heat rate q through them all"""
    y0, h = 2.6, 2.85
    x0, xa, xb, xc, x1 = 0.8, 3.6, 5.0, 6.8, 9.6     # the hot fluid, layer A, layer B, the cold fluid
    box(ax, x0, y0, xa - x0, h, fc=fs.FLUID["hot"])
    box(ax, xc, y0, x1 - xc, h, fc=fs.FLUID["cold"])
    solid(ax, xa, y0, xb - xa, h)
    solid(ax, xb, y0, xc - xb, h, kind="masonry")
    # the temperature, on a scale of its own: flat in each fluid away from the wall
    T1, Ts1, T2, Ts2, T3 = y0 + 2.45, y0 + 1.95, y0 + 1.68, y0 + 0.85, y0 + 0.45
    film = 0.28
    s = np.linspace(0, xa - x0, 60)
    hot = [(xa - d, Ts1 + (T1 - Ts1)*(1 - math.exp(-d/film))) for d in s[::-1]]
    cold = [(xc + d, Ts2 - (Ts2 - T3)*(1 - math.exp(-d/film))) for d in s]
    line(ax, *hot, (xb, T2), *cold, color=fs.ROLE["heat"], lw=fs.LW["data"], z=4)
    for x, y in ((xa, Ts1), (xb, T2), (xc, Ts2)):
        point(ax, (x, y), r=0.055)
    sym(ax, (1.9, T1 - 0.42), r"T_{\infty,1},\ h_1")
    sym(ax, (8.5, T3 + 0.42), r"T_{\infty,2},\ h_2")
    sym(ax, (xa - 0.15, Ts1 - 0.3), "T_{s,1}", ha="right", size="small")
    sym(ax, (xb + 0.15, T2 + 0.3), "T_2", ha="left", size="small")
    sym(ax, (xc + 0.15, Ts2 + 0.32), "T_{s,2}", ha="left", size="small")
    sym(ax, ((xa + xb)/2, y0 + 0.4), "k_A", size="small")
    sym(ax, ((xb + xc)/2, y0 + 0.4), "k_B", size="small")
    note(ax, ((xa + xb)/2, y0 + h - 0.3), "layer A")
    note(ax, ((xb + xc)/2, y0 + h - 0.3), "layer B")
    dim(ax, (xa, y0 + h), (xb, y0 + h), 0.3, "L_A")
    dim(ax, (xb, y0 + h), (xc, y0 + h), 0.3, "L_B")
    # the circuit, each surface's node under the surface
    xs, y = [1.6, xa, xb, xc, 8.8], 1.45
    for a, b in zip(xs[:-1], xs[1:]):
        base.resistor(ax, a, b, y)
    for x, name in zip([(a + b)/2 for a, b in zip(xs[:-1], xs[1:])],
                       (r"\dfrac{1}{h_1 A}", r"\dfrac{L_A}{k_A A}", r"\dfrac{L_B}{k_B A}", r"\dfrac{1}{h_2 A}")):
        sym(ax, (x, y - 0.8), name, size="small")
    for x, name in zip(xs, (r"T_{\infty,1}", "T_{s,1}", "T_2", "T_{s,2}", r"T_{\infty,2}")):
        sym(ax, (x, y + 0.4), name, size="small")
    for x in (xa, xb, xc):
        fs.guide(ax, (x, y0), (x, y + 0.65))
    base.heat(ax, (0.3, y), (1.2, y))
    sym(ax, (0.75, y + 0.38), "q")
    base.heat(ax, (9.2, y), (10.1, y))
    sym(ax, (9.65, y + 0.38), "q")


@figure("concepts", 11.6, 4.5)
def energy_balance(ax):
    """Two energy balances: a control volume, a dashed boundary around a region that energy enters and leaves and in which energy is generated and stored, and a surface, a thin dashed box around a piece of a solid's face, where what arrives on one side is what leaves on the other"""
    y = 2.45
    _boundary(ax, 2.2, y - 1.1, 3.4, 2.2)
    vector(ax, (0.6, y), (2.1, y))
    sym(ax, (1.3, y + 0.42), r"\dot{E}_{in}")
    vector(ax, (5.7, y), (7.2, y))
    sym(ax, (6.5, y + 0.42), r"\dot{E}_{out}")
    sym(ax, (3.1, y + 0.22), r"\dot{E}_g")
    note(ax, (3.1, y - 0.3), "generated")
    sym(ax, (4.7, y + 0.22), r"\dot{E}_{st}")
    note(ax, (4.7, y - 0.3), "stored")
    note(ax, (3.9, y + 1.42), "control volume")
    sym(ax, (3.9, 0.6), r"\dot{E}_{in} - \dot{E}_{out} + \dot{E}_g = \dot{E}_{st}", size="small")
    # a surface: the face of a solid, with a control volume that has no thickness
    xs = 9.7
    solid(ax, xs - 1.4, y - 1.1, 1.4, 2.2)
    ax.add_patch(base.Rectangle((xs - 0.14, y - 0.75), 0.28, 1.5, facecolor="none", edgecolor=fs.INK2, lw=fs.LW["thin"],
                                ls=(0, (4, 3)), zorder=6))
    vector(ax, (xs - 1.25, y), (xs - 0.2, y))
    sym(ax, (xs - 0.75, y + 0.42), r"\dot{E}_{in}")
    vector(ax, (xs + 0.2, y), (xs + 1.25, y))
    sym(ax, (xs + 0.8, y + 0.42), r"\dot{E}_{out}")
    note(ax, (xs, y + 1.42), "a surface stores nothing")
    sym(ax, (xs, 0.6), r"\dot{E}_{in} = \dot{E}_{out}", size="small")


@figure("concepts", 8.8, 5.2)
def entropy_balance(ax):
    """The entropy that crosses a system's boundary, drawn as a dashed line: heat Q that enters where the boundary is at T_b carries Q/T_b, the mass that flows in and out carries its own, and work carries none, while inside the system the entropy generated is never negative"""
    x, y, w, h = 2.6, 1.5, 3.6, 2.2
    _boundary(ax, x, y, w, h)
    yc = y + h/2
    flow(ax, (x - 2.0, yc), (x - 0.1, yc))
    sym(ax, (x - 1.05, yc + 0.4), "m_i s_i")
    flow(ax, (x + w + 0.1, yc), (x + w + 2.0, yc))
    sym(ax, (x + w + 1.05, yc + 0.4), "m_e s_e")
    # heat, where the boundary is at T_b
    xq = x + 0.9
    base.edge(ax, (xq - 0.45, y + h), (xq + 0.45, y + h))
    base.heat(ax, (xq, y + h + 1.25), (xq, y + h + 0.1))
    sym(ax, (xq + 0.3, y + h + 0.75), "Q", ha="left")
    note(ax, (xq + 0.8, y + h + 0.75), "carries", ha="left")
    sym(ax, (xq + 1.75, y + h + 0.75), r"\dfrac{Q}{T_b}", ha="left")
    sym(ax, (xq - 0.55, y + h + 0.25), "T_b", ha="right", size="small")
    sym(ax, (x + w/2, yc + 0.2), r"S_{gen} \geq 0")
    note(ax, (x + w/2, yc - 0.45), "generated by what\nis irreversible")
    xw = x + 2.7
    vector(ax, (xw, y - 0.1), (xw, y - 1.05))
    sym(ax, (xw + 0.3, y - 0.55), "W", ha="left")
    note(ax, (xw + 0.8, y - 0.55), "carries none", ha="left")


@figure("concepts", 9.6, 4.8)
def pipe_wall_flux(ax):
    """A quarter of a pipe's wall, cut across the pipe's axis, with heat flowing outward through it: the arrows are close together where they cross the inner surface at r_1 and spread apart at the outer one at r_2, the same heat rate over a larger area"""
    cx, cy, r1, r2 = 1.3, 1.0, 1.5, 3.2

    def at(r, degrees):
        return cx + r*math.cos(math.radians(degrees)), cy + r*math.sin(math.radians(degrees))

    angles = np.linspace(0, 90, 61)
    poly(ax, [at(r2, a) for a in angles] + [at(r1, a) for a in angles[::-1]], fc=fs.MATERIALS["metal"]["fill"], ec=fs.INK, z=2)
    base.centerline(ax, (cx, cy), at(r1, 0))
    base.centerline(ax, (cx, cy), at(r1, 90))
    point(ax, (cx, cy), r=0.04)
    for a in np.arange(7.5, 90, 15):
        base.heat(ax, at(r1 - 0.22, a), at(r2 + 0.4, a), width=0.065)
    dim(ax, (cx, cy), at(r1, 0), -0.35, "r_1")
    dim(ax, (cx, cy), at(r2, 90), 0.35, "r_2")
    sym(ax, at(0.62, 45), "q''_1")
    sym(ax, at(r2 + 0.85, 45), "q''_2")
    sym(ax, (7.5, 3.0), r"q = q''_1 A_1 = q''_2 A_2")
    sym(ax, (7.5, 2.3), r"q''_1 > q''_2")
    note(ax, (7.5, 1.5), "$A = 2\\pi r L$ for a length $L$ of pipe")


# ------------------------------------------------------------------ schematics: phase change, two phases, sound

def _bubble(ax, c, r, fc="white", z=1.6):
    """A bubble of vapor in a liquid: empty, with a thin outline. With the
    liquid's tint as `fc` it is a drop in a gas"""
    return disk(ax, c, r, fc=fc, ec=fs.INK2, lw=fs.LW["thin"], z=z)


def _smooth(points, n=240):
    """A smooth open curve through the points: its x and y"""
    from scipy.interpolate import splev, splprep

    spline, _ = splprep(list(zip(*points)), s=0)
    xs, ys = splev(np.linspace(0, 1, n), spline)
    return np.asarray(xs), np.asarray(ys)


def _rising(ax, y, x0, x1, text, at, clear):
    """A thin arrow from x0 to x1 that says what grows from one panel to the
    next, broken for its caption: `text` is centered at `at` and the line
    stays `clear` away from that center"""
    note(ax, (at, y), text)
    thin(ax, (x0, y), (at - clear, y))
    vector(ax, (at + clear, y), (x1, y), color=fs.INK2, lw=fs.LW["thin"])


@figure("concepts", 12.0, 4.7)
def boiling_regimes(ax):
    """Four panels of a heated surface under a pool of liquid as it gets hotter: free convection, with plumes of warm liquid and no bubbles; nucleate boiling, with separate bubbles and columns of vapor leaving the surface; transition boiling, with patches of a vapor blanket and liquid touching the surface between them; and film boiling, with an unbroken wavy film of vapor that sheds large bubbles from its crests"""
    W, gap, yp, t, deep = 2.55, 0.4, 1.4, 0.32, 2.3
    y0 = yp + t                                   # the heated surface
    lefts = [0.3 + k*(W + gap) for k in range(4)]
    for x, name in zip(lefts, ("free convection", "nucleate boiling", "transition boiling", "film boiling")):
        box(ax, x, y0, W, deep)
        solid(ax, x, yp, W, t)
        base.heat(ax, (x + W/2, yp - 0.6), (x + W/2, yp - 0.06), width=0.11)
        note(ax, (x + W/2, y0 + deep + 0.3), name)

    # free convection: warm liquid rises from the surface in plumes
    x = lefts[0]
    s = np.linspace(0, 1, 80)
    for dx, phase in ((0.5, 0.0), (1.275, 2.1), (2.05, 4.2)):
        xs = x + dx + 0.065*np.sin(2*np.pi*1.25*s + phase)*np.minimum(1, 3*(1 - s))**2
        ys = y0 + 0.2 + 1.05*s
        ax.plot(xs, ys, color=fs.ROLE["flow"], lw=fs.LW["flow"], zorder=4, solid_capstyle="round")
        flow(ax, (xs[-1], ys[-1] - 0.02), (xs[-1], ys[-1] + 0.42))
    note(ax, (x + W/2, y0 + 2.0), "liquid")

    # nucleate boiling: bubbles leave their sites one by one, and at a higher flux in columns
    x = lefts[1]
    for cx, cy, r in ((0.32, 0.05, 0.07), (0.36, 0.42, 0.085), (0.28, 0.88, 0.1), (0.38, 1.42, 0.115), (0.3, 1.98, 0.12),
                      (0.88, 0.07, 0.095), (0.84, 0.66, 0.1), (0.92, 1.22, 0.115), (0.85, 1.82, 0.12)):
        _bubble(ax, (x + cx, y0 + cy), r)
    base._vapor_jet(ax, x + 1.55, y0 + 0.03, 1.2, z=1.6)
    base._vapor_jet(ax, x + 2.1, y0 + 0.03, 1.5, z=1.6)
    _bubble(ax, (x + 1.55, y0 + 1.62), 0.15)
    _bubble(ax, (x + 2.12, y0 + 1.95), 0.16)

    # transition boiling: a blanket of vapor forms in patches and breaks up again, and the liquid touches between them
    x = lefts[2]
    patches = (((0.1, 0), (0.12, 0.11), (0.27, 0.21), (0.46, 0.24), (0.57, 0.34), (0.52, 0.5), (0.4, 0.72), (0.44, 0.99),
                (0.66, 1.13), (0.88, 0.99), (0.92, 0.72), (0.8, 0.5), (0.75, 0.34), (0.86, 0.24), (1.05, 0.21), (1.2, 0.11),
                (1.22, 0)),
               ((1.58, 0), (1.6, 0.11), (1.75, 0.22), (1.97, 0.2), (2.18, 0.26), (2.35, 0.2), (2.44, 0.1), (2.46, 0)))
    for outline in patches:
        xs, ys = _smooth(outline)
        poly(ax, list(zip(x + xs, y0 + ys)), fc="white", z=1.5)
        ax.plot(x + xs, y0 + ys, color=fs.INK2, lw=fs.LW["thin"], zorder=3)
    _bubble(ax, (x + 0.62, y0 + 1.85), 0.24)
    _bubble(ax, (x + 2.02, y0 + 0.98), 0.31)
    for cx, cy, r in ((1.4, 0.05, 0.065), (1.44, 0.45, 0.08), (1.36, 1.62, 0.1)):
        _bubble(ax, (x + cx, y0 + cy), r)

    # film boiling: the vapor covers the surface, and leaves it as large bubbles from the crests of its waves
    x = lefts[3]
    xs = np.linspace(x, x + W, 300)
    crests = (x + 0.66, x + 1.9)
    ys = y0 + 0.17 + 0.025*np.sin(2*np.pi*(xs - x)/0.41) + 0.42*sum(np.exp(-((xs - c)/0.2)**2) for c in crests)
    poly(ax, [(x, y0)] + list(zip(xs, ys)) + [(x + W, y0)], fc="white", z=1.5)
    ax.plot(xs, ys, color=fs.INK2, lw=fs.LW["thin"], zorder=3)
    _bubble(ax, (crests[0], y0 + 1.72), 0.38)
    _bubble(ax, (crests[1], y0 + 1.1), 0.31)
    note(ax, (crests[0], y0 + 1.72), "vapor")

    _rising(ax, 0.3, lefts[0], lefts[3] + W, r"rising excess temperature, $\Delta T_e = T_s - T_{sat}$", 6.0, 2.6)


def _bullet(xc, y, length, r, nose=0.62, corner=0.09):
    """The outline of a bullet-shaped bubble in a vertical tube: a round nose
    at the top, straight sides and a flat tail at `y`"""
    a = np.linspace(0, np.pi/2, 12)
    top = y + length - nose
    right = [(xc + r - corner + corner*math.sin(v), y + corner - corner*math.cos(v)) for v in a]
    dome = [(xc + r*math.cos(v), top + nose*math.sin(v)) for v in np.linspace(0, np.pi, 40)]
    left = [(xc - r + corner - corner*math.cos(v), y + corner - corner*math.sin(v)) for v in a]
    return right + dome + left


def _scatter(generator, count, x0, x1, y0, y1, sizes, apart=0.06):
    """Places for `count` circles of the given sizes in a box, none nearer
    another than `apart`: a list of (x, y, r)"""
    placed = []
    while len(placed) < count:
        r = float(generator.choice(sizes))
        x, y = float(generator.uniform(x0 + r, x1 - r)), float(generator.uniform(y0 + r, y1 - r))
        if all(math.hypot(x - p, y - q) > r + s + apart for p, q, s in placed):
            placed.append((x, y, r))
    return placed


@figure("concepts", 9.6, 5.2)
def flow_patterns(ax):
    """Four lengths of a vertical tube in which gas and liquid flow upward together, as the share of gas grows: bubbly flow, with small bubbles spread through the liquid; slug flow, with bullet-shaped bubbles nearly as wide as the tube and liquid between them; annular flow, with a film of liquid on the wall around a core of gas; and mist flow, with drops carried by the gas past a dry wall"""
    D, y0, y1 = 1.0, 1.5, 4.5
    centers = [1.3 + 2.2*k for k in range(4)]
    generator = np.random.default_rng(5)
    for xc, name in zip(centers, ("bubbly", "slug", "annular", "mist")):
        for side in (-1, 1):
            line(ax, (xc + side*D/2, y0), (xc + side*D/2, y1))
        flow(ax, (xc, y0 - 0.65), (xc, y0 - 0.12))
        note(ax, (xc, y1 + 0.3), name)

    # bubbly: the liquid fills the tube and carries small bubbles
    xc = centers[0]
    box(ax, xc - D/2, y0, D, y1 - y0)
    for x, y, r in _scatter(generator, 24, xc - D/2 + 0.04, xc + D/2 - 0.04, y0 + 0.04, y1 - 0.04, (0.045, 0.06, 0.075, 0.09)):
        _bubble(ax, (x, y), r)

    # slug: the bubbles have joined into bullets that nearly fill the tube
    xc = centers[1]
    box(ax, xc - D/2, y0, D, y1 - y0)
    for y in (y0 + 0.17, y0 + 1.72):
        outline = _bullet(xc, y, 1.22, 0.39)
        poly(ax, outline, fc="white", ec=fs.INK2, lw=fs.LW["thin"], z=1.6)
    for x, y, r in ((-0.2, 1.61, 0.05), (0.1, 1.55, 0.055), (0.3, 1.62, 0.04), (-0.05, 1.45, 0.035), (0.24, 1.46, 0.03),
                    (-0.27, 0.08, 0.035), (0.18, 0.07, 0.045)):
        _bubble(ax, (xc + x, y0 + y), r)

    # annular: the liquid is a film on the wall, with waves on it
    xc = centers[2]
    ys = np.linspace(y0, y1, 200)
    for side, phase in ((-1, 0.0), (1, 2.2)):
        film = 0.17 + 0.035*np.sin(2*np.pi*(ys - y0)/0.62 + phase) + 0.02*np.sin(2*np.pi*(ys - y0)/0.27 + 2*phase)
        xs = xc + side*(D/2 - film)
        poly(ax, [(xc + side*D/2, y0)] + list(zip(xs, ys)) + [(xc + side*D/2, y1)], z=1)
        ax.plot(xs, ys, color=fs.INK2, lw=fs.LW["thin"], zorder=3)
    note(ax, (xc, (y0 + y1)/2), "gas")
    thin(ax, (xc + D/2 - 0.08, y0 + 0.8), (xc + D/2 + 0.3, y0 + 0.8))
    note(ax, (xc + D/2 + 0.38, y0 + 0.8), "liquid", ha="left")

    # mist: the gas carries the liquid as drops
    xc = centers[3]
    for x, y, r in _scatter(generator, 30, xc - D/2 + 0.06, xc + D/2 - 0.06, y0 + 0.04, y1 - 0.04, (0.03, 0.04, 0.05), apart=0.1):
        _bubble(ax, (x, y), r, fc=base.LIQUID)

    _rising(ax, 0.3, centers[0] - D/2, centers[3] + D/2, "growing share of gas", (centers[0] + centers[3])/2, 1.35)
    vector(ax, (centers[3] + D/2 + 0.6, y1 - 0.5), (centers[3] + D/2 + 0.6, y1 - 1.6))
    sym(ax, (centers[3] + D/2 + 0.83, y1 - 1.05), "g", ha="left", size="small")


@figure("concepts", 7.8, 5.0)
def subsonic_source(ax):
    """A source of sound that moves slower than sound, at a Mach number of 0.5: the circular waves it sent out earlier, each centered where the source was then, lie one inside the next, crowded together ahead of the source and spread apart behind it, so the sound gets ahead of the source"""
    now, mach, step = np.array([3.9, 2.78]), 0.5, 0.24
    for k in (1, 2, 3, 4):
        back = k*step
        disk(ax, (now[0] - back, now[1]), back/mach, fc="none", ec=fs.INK2, lw=fs.LW["thin"], z=2)
        point(ax, (now[0] - back, now[1]), r=0.04)
    dash(ax, (0.4, now[1]), tuple(now))
    point(ax, tuple(now))
    vector(ax, tuple(now), (now[0] + 1.5, now[1]))
    sym(ax, (now[0] + 1.3, now[1] + 0.3), "V", size="small")
    back = 4*step
    center = np.array([now[0] - back, now[1]])
    toward = math.radians(122)
    touch = center + back/mach*np.array([math.cos(toward), math.sin(toward)])
    thin(ax, tuple(center), tuple(touch))
    sym(ax, tuple(center + 0.83*(touch - center) + np.array([0.27, 0.12])), "c\\,t", size="small")
    dim(ax, tuple(center), tuple(now), -(back/mach + 0.22), text="$V\\,t$")
    note(ax, (6.45, 4.2), "the sound gets ahead\nof the source")
    sym(ax, (6.45, 3.55), r"\mathrm{Ma} = V/c = 0.5", size="small")


@figure("concepts", 9.4, 4.8)
def condensation_modes(ax):
    """A cold vertical wall with vapor beside it, twice: in film condensation a film of liquid covers the wall and thickens downward, and the temperature rises across it from T_s at the wall to T_sat at its face; in dropwise condensation separate drops of several sizes sit on the wall with bare wall between them, and a large one runs down"""
    y0, L, t = 1.0, 3.4, 0.45
    # a film
    x = 1.2
    solid(ax, x - t, y0, t, L)
    s = np.linspace(0, 1, 80)
    ys, delta = y0 + L*(1 - s**4), 1.05*s
    poly(ax, [(x, y0 + L)] + list(zip(x + delta, ys)) + [(x, y0)], z=1)
    ax.plot(x + delta, ys, color=fs.INK2, lw=fs.LW["thin"], zorder=3)
    flow(ax, (x + 0.45, y0 + 0.62), (x + 0.45, y0 + 0.08))
    thin(ax, (x + 0.82, y0 + 0.5), (x + 1.55, y0 + 0.5))
    note(ax, (x + 1.63, y0 + 0.5), "liquid film", ha="left")
    # the temperature across the film, where it is 0.9 of its final thickness
    yt, rise, d = y0 + L*(1 - 0.9**4), 0.62, 1.05*0.9
    dash(ax, (x, yt), (x + d + 1.0, yt))
    ax.plot([x, x + d, x + d + 1.0], [yt, yt + rise, yt + rise], color=fs.SERIES[1], lw=fs.LW["data"], zorder=5,
            solid_joinstyle="round")
    sym(ax, (x - t/2, yt), "T_s", size="small")
    sym(ax, (x + d + 1.12, yt + rise), r"T_{sat}", ha="left", size="small")
    note(ax, (x + 2.3, y0 + L - 0.5), "vapor")
    note(ax, (x + 1.25, 0.4), "film condensation")
    # drops
    x = 6.3
    solid(ax, x - t, y0, t, L)
    lean = math.radians(20)                         # how far a drop's center is off the wall: a contact angle of 110 degrees
    angles = np.linspace(-math.pi/2 - lean, math.pi/2 + lean, 40)
    for y, r in ((3.24, 0.08), (2.9, 0.17), (2.52, 0.07), (2.12, 0.26), (0.5, 0.06), (0.22, 0.15)):
        points = [(x + r*math.sin(lean) + r*math.cos(a), y0 + y + r*math.sin(a)) for a in angles]
        poly(ax, points, z=1)
        ax.plot(*zip(*points), color=fs.INK2, lw=fs.LW["thin"], zorder=3)
    # one that has grown too heavy to stay: it runs down and sweeps the wall bare behind it
    top = y0 + 1.62
    xs, ys = _smooth(((0, 0), (0.12, -0.08), (0.27, -0.22), (0.38, -0.4), (0.43, -0.58), (0.4, -0.76), (0.27, -0.88),
                      (0.08, -0.9), (0, -0.85)))
    poly(ax, list(zip(x + xs, top + ys)), z=1)
    ax.plot(x + xs, top + ys, color=fs.INK2, lw=fs.LW["thin"], zorder=3)
    flow(ax, (x + 0.8, top - 0.3), (x + 0.8, top - 1.0))
    thin(ax, (x + 0.06, top + 0.14), (x + 0.8, top + 0.14))
    note(ax, (x + 0.88, top + 0.14), "bare wall", ha="left")
    sym(ax, (x - t/2, yt), "T_s", size="small")
    sym(ax, (x + 2.1, y0 + L - 0.5), r"T_{sat}", size="small")
    note(ax, (x + 2.1, y0 + L - 0.95), "vapor")
    note(ax, (x + 1.0, 0.4), "dropwise condensation")
    vector(ax, (4.75, 3.4), (4.75, 2.3))
    sym(ax, (5.0, 2.85), "g", ha="left", size="small")


# ------------------------------------------------------------------ nucleation, and boiling along a tube

METAL = fs.MATERIALS["metal"]["fill"]


def _wall(ax, outline, low):
    """A cut piece of metal whose top surface is the open line `outline`,
    from left to right; its sides and its bottom, at `low`, are where the
    picture ends"""
    (x0, _), (x1, _) = outline[0], outline[-1]
    poly(ax, [(x0, low), *outline, (x1, low)], fc=METAL, z=2)
    line(ax, *outline, z=4)


def _bow(a, b, angle, n=40):
    """The circular arc from `a` to `b` that leaves `a` at `angle` degrees
    from the straight line between them, to its left"""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if abs(angle) < 1e-9:
        return [tuple(a), tuple(b)]
    half, turn = np.linalg.norm(b - a)/2, math.radians(angle)
    along = (b - a)/(2*half)
    left = np.array([-along[1], along[0]])
    R = half/math.sin(turn)
    center = (a + b)/2 - left*R*math.cos(turn)
    return [tuple(center + R*(math.sin(v)*along + math.cos(v)*left)) for v in np.linspace(-turn, turn, n)]


@figure("concepts", 12.0, 4.7)
def vapor_in_cavities(ax):
    """Liquid flowing over three cavities in a surface, each full of vapor before it came. Over a steep conical cavity whose cone angle is smaller than the contact angle, the liquid's leaning front reaches the far lip before the bottom, and vapor is trapped below it. In a wide cone, a liquid with a small contact angle runs down the near wall and drives the vapor out. A reentrant cavity, a narrow neck that opens into a wider space, holds its vapor even where the liquid wets the surface"""
    W, ys, top, low = 3.4, 2.55, 3.95, 0.65
    lefts = [0.25 + 4.05*k for k in range(3)]
    for x, name in zip(lefts, ("steep cone: vapor trapped", "wide cone: flooded", "reentrant: vapor held")):
        note(ax, (x + W/2, top + 0.35), name)
    for x, phi, theta, down in ((lefts[0], 20, 80, None), (lefts[1], 42, 36, 0.5)):
        R, f = 0.62 if phi < 30 else 0.95, math.radians(phi)
        c, deep = x + 1.75, R/math.tan(f)
        lean = math.radians(90 + phi - theta)                # the front's direction from where it meets the near wall
        if down is None:                                     # how far down the near wall it is when it meets the far lip
            down = 2*R*math.tan(lean)/(math.cos(f) + math.sin(f)*math.tan(lean))
            end = (c + R, ys)
        else:
            end = None
        foot = (c - R + down*math.sin(f), ys - down*math.cos(f))
        if end:
            # past the far lip the front goes on over the flat surface, at its contact angle
            away = math.radians(180 - theta)
            front = [foot, end, (end[0] + (top - ys)/math.tan(away), top)]
        else:
            front = [foot, (foot[0] + (top - foot[1])/math.tan(lean), top)]
        poly(ax, [(x, ys), (c - R, ys), *front, (x, top)], z=3)
        line(ax, *front, color=fs.INK2, lw=fs.LW["thin"], z=5)
        _wall(ax, [(x, ys), (c - R, ys), (c, ys - deep), (c + R, ys), (x + W, ys)], low)
        poly(ax, [(c - R, ys), *([foot, end] if end else [foot, (c - R, ys)])], z=3)
        poly(ax, [(c - R, ys + 0.02), (foot[0], foot[1]), *([end] if end else [(foot[0], ys + 0.02)])], z=3)
        flow(ax, (x + 0.3, ys + 0.72), (x + 1.0, ys + 0.72))
        note(ax, (x + 0.62, ys + 1.08), "liquid")
        # the contact angle, through the liquid, and the cone's
        arc(ax, foot, 0.4, math.degrees(lean), 90 + phi, z=6)
        middle = math.radians((math.degrees(lean) + 90 + phi)/2)
        sym(ax, (foot[0] + 0.57*math.cos(middle), foot[1] + 0.57*math.sin(middle)), r"\theta", size="small")
        arc(ax, (c, ys - deep), 0.55 if phi < 30 else 0.3, 90 - phi, 90 + phi, z=6)
        sym(ax, (c, ys - deep + 0.72 if phi < 30 else ys - deep + 0.46), r"\beta", size="small")
        sym(ax, (x + W/2 + 0.05, 0.28), r"\theta > \beta" if end else r"\theta < \beta", size="small")
    thin(ax, (lefts[0] + 1.85, ys - 0.62), (lefts[0] + 2.55, ys - 0.62), z=6)
    note(ax, (lefts[0] + 2.62, ys - 0.62), "vapor", ha="left")
    # a narrow neck over a round chamber
    x = lefts[2]
    c, neck, R, lip = x + 1.7, 0.2, 0.62, 0.42
    spread = math.asin(neck/R)
    middle = ys - lip - R*math.cos(spread)
    chamber = [(c + R*math.sin(v), middle + R*math.cos(v)) for v in np.linspace(-spread, spread - 2*np.pi, 90)]
    box(ax, x, ys, W, top - ys)
    _wall(ax, [(x, ys), (c - neck, ys), *chamber, (c + neck, ys), (x + W, ys)], low)
    poly(ax, chamber, fc="white", z=3)
    sag = _bow((c - neck, ys - lip), (c + neck, ys - lip), -48)
    poly(ax, [(c - neck, ys + 0.02), *sag, (c + neck, ys + 0.02)], z=3)
    line(ax, *sag, color=fs.INK2, lw=fs.LW["thin"], z=5)
    note(ax, (x + 0.62, ys + 1.08), "liquid")
    note(ax, (c, middle - 0.1), "vapor")
    thin(ax, (c + neck + 0.02, ys - 0.2), (c + 1.0, ys + 0.5), z=6)
    note(ax, (c + 1.05, ys + 0.62), "neck")
    note(ax, (x + W/2, 0.28), r"holds at a small $\theta$ too")


@figure("concepts", 12.0, 4.4)
def bubble_leaving_a_cavity(ax):
    """A bubble growing out of a cavity whose mouth has radius r_c, in three steps: first a shallow cap with a radius larger than r_c, then half a sphere whose radius is r_c, the smallest it ever has, and then most of a larger sphere, which grows by itself"""
    W, ys, rc, low = 3.3, 1.85, 0.55, 0.6
    lefts = [0.3 + 4.05*k for k in range(3)]
    for x, edge, text in zip(lefts, (38, 90, 138), ("r > r_c", "r = r_c", "r > r_c")):
        c = x + W/2
        box(ax, x, ys, W, 2.35)
        _wall(ax, [(x, ys), (c - rc, ys), (c, ys - 1.0), (c + rc, ys), (x + W, ys)], low)
        cap = _bow((c - rc, ys), (c + rc, ys), edge)
        poly(ax, [(c, ys - 1.0), *cap], fc="white", z=3)
        line(ax, *cap, color=fs.INK2, lw=fs.LW["thin"], z=5)
        R = rc/math.sin(math.radians(edge))
        center = (c, ys - R*math.cos(math.radians(edge)))
        toward = math.radians({38: 112, 90: 40, 138: 35}[edge])
        tip = (center[0] + R*math.cos(toward), center[1] + R*math.sin(toward))
        point(ax, center, r=0.045)
        vector(ax, center, tip, color=fs.INK2, lw=fs.LW["thin"])
        sym(ax, (x + W/2, 0.28), text, size="small")
        sym(ax, {38: (c + 0.1, ys - 0.2), 90: (c + 0.05, ys + 0.3), 138: (c + 0.12, center[1] + 0.34)}[edge], "r", size="small")
    note(ax, (lefts[0] + 0.55, ys + 2.1), "liquid")
    c = lefts[0] + W/2
    dim(ax, (c, ys), (c + rc, ys), 0.75, "r_c")
    for k in (0, 1):
        vector(ax, (lefts[k] + W + 0.17, ys + 0.9), (lefts[k + 1] - 0.17, ys + 0.9), color=fs.INK2, lw=fs.LW["thin"])


def cavity_superheat_of_water(r, p=101325.0):
    """How far above its boiling point, in K, water under the pressure `p`
    (Pa) has to be for a bubble of radius `r` (m) to hold its own: the vapor
    in it is at the liquid's pressure and 2 sigma/r more, and saturated"""
    from CoolProp.CoolProp import PropsSI

    T_sat = PropsSI("T", "P", p, "Q", 0, "Water")
    T = T_sat
    for _ in range(60):
        T = PropsSI("T", "P", p + 2*PropsSI("I", "T", T, "Q", 0, "Water")/r, "Q", 1, "Water")
    return T - T_sat


@plot("concepts", 4.6, 3.1)
def cavity_superheat(ax):
    """The superheat that water needs to grow a bubble from a cavity, against the radius of the cavity's mouth, at 1 and at 10 atm: at 1 atm about 22 K for a mouth of 1 micrometer and 3 K for 10 micrometers, and far less at 10 atm"""
    r = np.geomspace(0.3, 100, 60)
    for p, name, color, at in ((1, "1 atm", fs.SERIES[0], (12, 4.1)), (10, "10 atm", fs.SERIES[1], (4.2, 1.25))):
        ax.plot(r, [cavity_superheat_of_water(x*1e-6, p*101325.0) for x in r], color=color, lw=fs.LW["data"])
        small(ax, *at, name, color=color)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.3, 100)
    ax.set_ylim(0.1, 100)
    ax.set_xticks([0.3, 1, 3, 10, 30, 100], ["0.3", "1", "3", "10", "30", "100"])
    ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.minorticks_off()
    axes_labels(ax, r"Radius of the cavity's mouth, $r_c$ ($\mu$m)", r"Superheat needed, $\Delta T$ (K)")


#: the example the chart of active cavities draws: a wall 5 K above water's boiling point, under warm liquid 50 μm thick
ACTIVE = {"superheat": 5.0, "layer": 50e-6}


def active_cavities(superheat, layer, p=101325.0):
    """The smallest and the largest radius (m) of the cavities that can
    grow a bubble, where the liquid's temperature falls in a straight line
    from the wall's to saturation across `layer` (m) and a bubble stands
    as high as its radius"""
    needed = cavity_superheat_of_water(1e-4, p)*1e-4          # superheat times radius, the same for every large bubble
    root = math.sqrt(1 - 4*needed/(superheat*layer))
    return layer*(1 - root)/2, layer*(1 + root)/2


@plot("concepts", 4.6, 3.1)
def active_cavity_sizes(ax):
    """Which cavities are active under a layer of warm water 50 micrometers thick on a wall 5 K above the boiling point: the liquid's superheat falls in a straight line away from the wall, the superheat a bubble needs falls with its radius, and between the two places where they cross, about 8 and 42 micrometers, the liquid at the bubble's top is warm enough"""
    superheat, layer = ACTIVE["superheat"], ACTIVE["layer"]*1e6
    low, high = (1e6*r for r in active_cavities(superheat, layer*1e-6))
    needed = cavity_superheat_of_water(1e-4)*100
    r = np.linspace(4, 60, 300)
    inside = np.linspace(low, high, 100)
    ax.fill_between(inside, needed/inside, superheat*(1 - inside/layer), color=fs.SERIES[0], alpha=0.14, lw=0)
    ax.plot([0, layer, 60], [superheat, 0, 0], color=fs.SERIES[1], lw=fs.LW["data"])
    ax.plot(r, needed/r, color=fs.SERIES[0], lw=fs.LW["data"])
    for x, side, aside in ((low, "left", 0.8), (high, "right", -0.8)):
        ax.plot([x, x], [0, needed/x], color=fs.INK2, lw=fs.LW["thin"], ls=DASHED)
        small(ax, x + aside, 0.13, f"{x:.0f} $\\mu$m", ha=side)
    small(ax, 23, 1.95, "active", ha="center")
    small(ax, 8.2, 4.75, "the liquid has", color=fs.SERIES[1])
    small(ax, 44, 1.02, "a bubble needs", color=fs.SERIES[0])
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 6)
    axes_labels(ax, r"Radius, and height above the wall ($\mu$m)", "Superheat (K)")


def _film(ax, xc, D, y0, y1, thick, waves=0.03, phase=0.0):
    """A liquid film on both walls of a vertical tube, `thick` a function of
    height, with waves that die out as it thins"""
    ys = np.linspace(y0, y1, 240)
    for side, start in ((-1, phase), (1, phase + 2.2)):
        t = np.array([thick(y) for y in ys])
        t = t*(1 + waves/0.17*np.sin(2*np.pi*(ys - y0)/0.62 + start))
        xs = xc + side*(D/2 - t)
        poly(ax, [(xc + side*D/2, y0)] + list(zip(xs, ys)) + [(xc + side*D/2, y1)], z=1)
        ax.plot(xs, ys, color=fs.INK2, lw=fs.LW["thin"], zorder=3)


#: where the regions of a boiling tube begin, as the figure draws them, from the inlet up
REGIONS = (("liquid", 1.0), ("subcooled", 1.95), ("saturated", 3.0), ("film", 4.95), ("drops", 7.0), ("vapor", 8.35), ("end", 9.1))


def boiling_tube_curves(z):
    """What the figure of a boiling tube plots at the height `z`, without
    units: the fluid's temperature, the wall's, and the coefficient. The
    wall's is the fluid's plus the flux over the coefficient."""
    at = dict(REGIONS)
    T_sat, flux = 1.5, 1.0
    boil = 3.2
    fluid = float(np.interp(z, [at["liquid"], at["saturated"], at["drops"], at["vapor"], at["end"]], [0, T_sat, T_sat, 2.25, 2.95]))
    if z < at["subcooled"]:
        h = 1.0
    elif z < at["saturated"]:          # the wall stays near one temperature while the liquid warms
        start = float(np.interp(at["subcooled"], [at["liquid"], at["saturated"]], [0, T_sat])) + flux
        wall = start + (T_sat + flux/boil - start)*(1 - (1 - (z - at["subcooled"])/(at["saturated"] - at["subcooled"]))**2)
        h = flux/(wall - fluid)
    elif z < at["film"]:
        h = boil
    elif z < at["drops"]:
        h = boil + 2.6*((z - at["film"])/(at["drops"] - at["film"]))**1.3
    else:
        h = float(np.interp(z, [at["drops"], at["vapor"], at["end"]], [0.45, 0.72, 0.72]))
    return fluid, fluid + flux/h, h


@figure("concepts", 12.0, 9.9)
def flow_boiling_regions(ax):
    """A vertical tube heated evenly along its length, which liquid enters at the bottom and vapor leaves at the top, with the wall's and the fluid's temperature and the heat transfer coefficient plotted beside it. From the bottom: liquid alone; subcooled boiling, with bubbles at the wall; saturated boiling in bubbly and then slug flow; annular flow, whose liquid film evaporates while the coefficient climbs; dryout, where the film ends, the coefficient falls and the wall's temperature jumps; drops in vapor; and vapor alone"""
    at = dict(REGIONS)
    xc, D, y0, y1 = 3.35, 1.0, at["liquid"], at["end"]
    for side in (-1, 1):
        line(ax, (xc + side*D/2, y0), (xc + side*D/2, y1))
    flow(ax, (xc, y0 - 0.68), (xc, y0 - 0.12))
    flow(ax, (xc, y1 + 0.1), (xc, y1 + 0.66))
    for y in np.arange(y0 + 0.55, y1, 1.0):
        base.heat(ax, (xc - D/2 - 0.55, y), (xc - D/2 - 0.06, y), width=0.1)
    # what fills it
    generator = np.random.default_rng(11)
    box(ax, xc - D/2, y0, D, at["film"] - y0)
    for y in (2.1, 2.32, 2.5, 2.68, 2.85):
        for side in (-1, 1):
            r = 0.035 + 0.03*(y - 2.1)
            _bubble(ax, (xc + side*(D/2 - r - 0.02), y + 0.06*side), r)
    for x, y, r in _scatter(generator, 11, xc - D/2 + 0.04, xc + D/2 - 0.04, 2.98, 3.8, (0.045, 0.06, 0.08)):
        _bubble(ax, (x, y), r)
    poly(ax, _bullet(xc, 3.83, 0.8, 0.37, nose=0.45), fc="white", ec=fs.INK2, lw=fs.LW["thin"], z=1.6)
    _film(ax, xc, D, at["film"], at["drops"], lambda y: 0.19*(1 - (y - at["film"])/(at["drops"] - at["film"]))**0.7)
    a = np.linspace(np.pi, 2*np.pi, 40)                     # the rounded tail of the vapor core
    left, right = xc - D/2 + 0.19, xc + D/2 - 0.19*(1 + 0.03/0.17*math.sin(2.2))
    tail = [((left + right)/2 + (right - left)/2*math.cos(v), at["film"] + 0.2*math.sin(v)) for v in a]
    poly(ax, tail, fc="white", z=1.5)
    line(ax, *tail, color=fs.INK2, lw=fs.LW["thin"])
    for x, y, r in _scatter(generator, 15, xc - D/2 + 0.07, xc + D/2 - 0.07, at["drops"] + 0.05, at["vapor"] - 0.15, (0.025, 0.035, 0.045), apart=0.1):
        _bubble(ax, (x, y), r, fc=base.LIQUID)
    # the regions' names
    for name, low, high in (("liquid", "liquid", "subcooled"), ("subcooled\nboiling", "subcooled", "saturated"),
                            ("saturated\nboiling", "saturated", "film"), ("film\nevaporation", "film", "drops"),
                            ("drops\nin vapor", "drops", "vapor"), ("vapor", "vapor", "end")):
        note(ax, (1.35, (at[low] + at[high])/2), name)
    for name, y in (("bubbly", 3.4), ("slug", 4.45), ("annular", 5.95), ("mist", 7.65)):
        note(ax, (xc + D/2 + 0.2, y), name, ha="left")
    note(ax, (1.35, y1 + 0.42), "heat transfer", color=fs.INK)
    note(ax, (xc + D/2 + 0.2, y1 + 0.42), "flow pattern", ha="left", color=fs.INK)
    # the curves, along the same height
    zs = np.unique(np.concatenate([np.linspace(y0, y1, 500), [at["drops"] - 1e-6, at["drops"]]]))
    values = np.array([boiling_tube_curves(z) for z in zs])
    (xT, wT), (xh, wh) = (5.75, 2.75), (9.05, 2.6)
    for x, w in ((xT, wT), (xh, wh)):
        fs.axis_arrow(ax, (x, y0), (x + w + 0.25, y0))
        line(ax, (x, y0), (x, y1), color=fs.INK2, lw=fs.LW["thin"])
    for key in ("subcooled", "saturated", "film", "drops", "vapor"):
        ax.plot([xc + D/2 + 0.1, xh + wh], [at[key]]*2, color=fs.RULE, lw=fs.LW["thin"], ls=DASHED, zorder=0)
    largest = values[:, 1].max()
    for column, color in ((0, fs.SERIES[0]), (1, fs.SERIES[1])):
        ax.plot(xT + 0.15 + (wT - 0.25)*values[:, column]/largest, zs, color=color, lw=fs.LW["data"], zorder=5, solid_joinstyle="round")
    ax.plot(xh + (wh - 0.2)*values[:, 2]/values[:, 2].max(), zs, color=fs.SERIES[2], lw=fs.LW["data"], zorder=5, solid_joinstyle="round")
    note(ax, (xT + wT/2, y0 - 0.38), "temperature")
    note(ax, (xh + wh/2, y0 - 0.38), "coefficient, $h$")
    place = lambda T: xT + 0.15 + (wT - 0.25)*T/largest
    sym(ax, (place(1.5) - 0.3, 4.0), r"T_{sat}", size="small")
    sym(ax, (place(1.5 + 1/3.2) + 0.32, 4.0), "T_s", size="small")
    thin(ax, (xh + 1.05, at["drops"] + 0.03), (xh + 1.45, at["drops"] + 0.42), z=6)
    note(ax, (xh + 1.5, at["drops"] + 0.52), "dryout", ha="left")
    sym(ax, (xT - 0.42, at["saturated"]), "X = 0", size="small")


@figure("concepts", 9.8, 5.5)
def boiling_crises(ax):
    """Two lengths of a heated vertical tube where the heat transfer fails: departure from nucleate boiling, where the core is still liquid and bubbles crowd together at the wall until a patch of vapor covers it, and dryout, where the core is already vapor and the liquid film on the wall thins until it ends, leaving drops in the vapor above"""
    D, y0, y1 = 1.5, 1.05, 4.55
    for xc, name in ((2.5, "departure from\nnucleate boiling"), (7.0, "dryout")):
        for side in (-1, 1):
            line(ax, (xc + side*D/2, y0), (xc + side*D/2, y1))
            for y in (1.5, 2.8, 4.1):
                base.heat(ax, (xc + side*(D/2 + 0.55), y), (xc + side*(D/2 + 0.06), y), width=0.1)
        flow(ax, (xc, y0 - 0.65), (xc, y0 - 0.12))
        note(ax, (xc, y1 + 0.5), name)
    # bubbles crowd at the wall, and join into a patch of vapor
    xc = 2.5
    box(ax, xc - D/2, y0, D, y1 - y0)
    generator = np.random.default_rng(4)
    for side in (-1, 1):
        inner, outer = xc + side*(D/2 - 0.3), xc + side*(D/2 - 0.02)
        for x, y, r in _scatter(generator, 15, min(inner, outer), max(inner, outer), y0 + 0.03, 2.75, (0.04, 0.05, 0.065), apart=0.015):
            _bubble(ax, (x, y), r)
        wall = xc + side*D/2
        xs, ys = _smooth(((0, 2.85), (0.17, 2.92), (0.22, 3.15), (0.17, 3.42), (0.24, 3.7), (0.2, 3.98), (0.08, 4.14), (0, 4.17)))
        poly(ax, list(zip(wall - side*xs, ys)), fc="white", z=1.5)
        ax.plot(wall - side*xs, ys, color=fs.INK2, lw=fs.LW["thin"], zorder=3)
    note(ax, (xc, 1.9), "liquid")
    thin(ax, (xc + D/2 - 0.1, 3.5), (xc + D/2 + 0.75, 3.5), z=6)
    note(ax, (xc + D/2 + 0.82, 3.5), "vapor", ha="left")
    # the film thins to nothing
    xc, end = 7.0, 3.25
    _film(ax, xc, D, y0, end, lambda y: 0.24*(1 - (y - y0)/(end - y0))**0.6)
    for x, y, r in _scatter(generator, 15, xc - D/2 + 0.08, xc + D/2 - 0.08, end - 0.1, y1 - 0.03, (0.03, 0.04, 0.05), apart=0.12):
        _bubble(ax, (x, y), r, fc=base.LIQUID)
    note(ax, (xc, 1.9), "vapor")
    thin(ax, (xc + D/2 - 0.1, 2.1), (xc + D/2 + 0.75, 2.1), z=6)
    note(ax, (xc + D/2 + 0.82, 2.1), "film", ha="left")
    thin(ax, (xc + D/2 - 0.03, 3.5), (xc + D/2 + 0.75, 3.5), z=6)
    note(ax, (xc + D/2 + 0.82, 3.5), "dry wall", ha="left")


@figure("concepts", 11.6, 3.5)
def horizontal_tube_boiling(ax):
    """Four cross-sections of a level tube in which a liquid boils: at a low mass flux the liquid lies along the bottom with a flat surface; faster, its surface is wavy and wets more of the wall; faster still, the liquid is a film all around the wall, thicker at the bottom; and where that film dries out, the top of the tube is dry first"""
    R, y = 0.95, 1.95
    for k, name in enumerate(("stratified", "wavy", "annular", "dry at the top")):
        c = 1.5 + 2.85*k
        if k < 2:
            # below a level or a wavy surface
            xs = np.linspace(-R, R, 300)
            level = np.full_like(xs, -0.42) if k == 0 else -0.22 + 0.055*np.cos(2*np.pi*xs/0.5) + 0.34*(xs/R)**2
            wall = np.sqrt(np.maximum(R**2 - xs**2, 0))
            inside = np.abs(level) < wall
            xs, level, wall = xs[inside], level[inside], wall[inside]
            poly(ax, [*zip(c + xs, y + level), *zip(c + xs[::-1], y - wall[::-1])], z=1)
            ax.plot(c + xs, y + level, color=fs.INK2, lw=fs.LW["thin"], zorder=3)
        else:
            # a film all around, or one that ends before the top
            t = np.linspace(-np.pi/2 - np.pi, -np.pi/2 + np.pi, 361)
            from_bottom = t + np.pi/2
            circle = np.column_stack([c + R*np.cos(t), y + R*np.sin(t)])
            thick = 0.2 - 0.12*np.sin(t) if k == 2 else 0.24*np.clip(1 - (from_bottom/(0.7*np.pi))**2, 0, None)**0.8
            inner = np.column_stack([c + (R - thick)*np.cos(t), y + (R - thick)*np.sin(t)])
            wet = thick > 1e-9
            if k == 2:
                poly(ax, circle, z=1)
                poly(ax, inner, fc="white", z=1.2)
                ax.plot(*inner.T, color=fs.INK2, lw=fs.LW["thin"], zorder=3)
            else:
                poly(ax, [*circle[wet], *inner[wet][::-1]], z=1)
                ax.plot(*inner[wet].T, color=fs.INK2, lw=fs.LW["thin"], zorder=3)
        disk(ax, (c, y), R, fc="none", z=4)
        note(ax, (c, 0.55), name)
    note(ax, (1.5, y + 0.3), "vapor")
    note(ax, (1.5, y - 0.66), "liquid")
    vector(ax, (10.0 + 1.45, 2.5), (10.0 + 1.45, 1.5))
    sym(ax, (10.0 + 1.25, 2.0), "g", size="small")


# ------------------------------------------------------------------ drawing them

def build(names, png=None, folder=None):
    """Draw the figures named, each to its folder (or all to `folder`), with
    PNG previews in `png` if given"""
    fs.use_style()
    for name in names:
        where, width, height, function = FIGURES[name]
        if width == "plot":
            fig, ax = base.plot_axes(*height)
            function(ax)
            fig.tight_layout(pad=0.5)
        else:
            fig, ax = fs.canvas(width, height)
            function(ax)
        fs._finish_text(fig)
        text = io.StringIO()
        with plt.rc_context({"svg.hashsalt": name}):     # the same file each time
            fig.savefig(text, format="svg", facecolor="white", transparent=False,
                        metadata={"Date": None, "Creator": "kiloJoule, tools/build_theory_figures.py"})
        out = Path(folder) if folder else folder_of(where)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{name}.svg").write_text(base.own_ids(text.getvalue(), name), encoding="utf-8", newline="\n")
        if png:
            Path(png).mkdir(parents=True, exist_ok=True)
            fig.savefig(Path(png) / f"{name}.png", format="png", facecolor="white", transparent=False, dpi=110)
        plt.close(fig)
        if not folder:
            print((folder_of(where) / f"{name}.svg").relative_to(ROOT).as_posix())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="figures to draw (default: all)")
    parser.add_argument("--png", metavar="DIR", help="write PNG previews there too")
    parser.add_argument("--list", action="store_true", help="list the figures and stop")
    args = parser.parse_args(argv)
    for name in args.names:
        if name not in FIGURES:
            parser.error(f"no figure {name!r}; figures: {', '.join(sorted(FIGURES))}")
    chosen = args.names or sorted(FIGURES)
    if args.list:
        print("\n".join(f"{FIGURES[name][0]}/{name}" for name in chosen))
        return 0
    build(chosen, args.png)
    return 0


if __name__ == "__main__":
    sys.exit(main())
