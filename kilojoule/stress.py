"""Stress and strain at a point: ``kj.stress``

A :class:`State` is the stress at a point of a loaded part: from the
stresses on an element it finds the principal stresses and their
directions, the largest shear stress, the stresses on an element turned
to any angle, and the von Mises and Tresca stresses that say how near
the material is to yielding. ::

    state = kj.stress.State(sigma_x=Quantity(80, "MPa"), sigma_y=Quantity(-40, "MPa"), tau_xy=Quantity(25, "MPa"))
    state.sigma_1, state.sigma_3, state.theta_p, state.tau_abs, state.von_mises
    state.safety_factor(S_y=Quantity(250, "MPa"))
    state.plot()                                  # Mohr's circle, and the element turned to its principal directions

A :class:`Strain` does the same for the strains at a point of a surface,
from three values or from the readings of a strain rosette, and gives the
stresses that go with them.

Every relation used is a formula of :mod:`kilojoule.formulas` too, with
its figure and its source. A state names the ones it used
(``state.formulas``), in a ``%%kilojoule`` cell a line that ends in one
shows its steps, and a value given with an uncertainty is followed into
every result.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _mechanics, _tools
from ._mechanics import q as _q
from ._mechanics import result as _result
from .references import _sources
from .units import Quantity

if TYPE_CHECKING:
    from .display._steps import Steps

__all__ = ["State", "Strain"]

_STRESSES = {"sigma_x": "the normal stress along x", "sigma_y": "the normal stress along y", "tau_xy": "the shear stress between x and y",
             "sigma_z": "the normal stress along z", "tau_yz": "the shear stress between y and z",
             "tau_zx": "the shear stress between z and x"}
_STRAINS = {"epsilon_x": "the normal strain along x", "epsilon_y": "the normal strain along y",
            "gamma_xy": "the shear strain between x and y"}
_NOT_PLANE = ("with a shear stress between z and another axis, the x-y plane is not a principal plane: its results are "
              "those of the whole state, sigma_1, sigma_2 and sigma_3")
_CRITERIA = ("distortion energy", "maximum shear stress", "maximum normal stress", "Coulomb-Mohr")


def _in_plane(a: float, b: float, c: float) -> tuple:
    """The center and radius of Mohr's circle through (a, c) and (b, -c),
    and the angle in degrees from x to the direction of its larger end"""
    center, radius = (a + b)/2, math.hypot((a - b)/2, c)
    angle = 0.5*math.degrees(math.atan2(c, (a - b)/2)) if radius > 0 else 0.0
    return center, radius, angle


def _turn(a: float, b: float, c: float, degrees: float) -> tuple:
    """The values (a, b, c) of an element, as those of the element turned
    counterclockwise by an angle"""
    t = math.radians(degrees)
    mean, half = (a + b)/2, (a - b)/2
    return (mean + half*math.cos(2*t) + c*math.sin(2*t), mean - half*math.cos(2*t) - c*math.sin(2*t),
            -half*math.sin(2*t) + c*math.cos(2*t))


class State(_mechanics.Tool):
    """The stress at a point, from the stresses on an element there::

        state = kj.stress.State(sigma_x=Quantity(80, "MPa"), sigma_y=Quantity(-40, "MPa"), tau_xy=Quantity(25, "MPa"))
        state.sigma_1, state.sigma_2, state.sigma_3, state.theta_p, state.tau_max, state.tau_abs

    A stress left out is zero, so the three in the x-y plane alone are a
    state of plane stress, and all six a state in three dimensions. Tension
    is positive, and a shear stress is positive when it acts along the
    second axis on the face whose outward normal is along the first.

    :param sigma_x: the normal stress on the x face
    :param sigma_y: the normal stress on the y face
    :param tau_xy: the shear stress on the x face along y
    :param sigma_z: the normal stress on the z face
    :param tau_yz: the shear stress on the y face along z
    :param tau_zx: the shear stress on the z face along x
    """

    def __init__(self, sigma_x: Any = None, sigma_y: Any = None, tau_xy: Any = None, sigma_z: Any = None,
                 tau_yz: Any = None, tau_zx: Any = None) -> None:
        parts = {"sigma_x": sigma_x, "sigma_y": sigma_y, "tau_xy": tau_xy, "sigma_z": sigma_z, "tau_yz": tau_yz, "tau_zx": tau_zx}
        told = {name: _mechanics.given(value, "Pa", what) for (name, what), value in zip(_STRESSES.items(), parts.values())
                if value is not None}
        if not told:
            raise TypeError("give the stresses on the element: sigma_x=, sigma_y= and tau_xy= for plane stress, with "
                            "sigma_z=, tau_yz= and tau_zx= for a state in three dimensions")
        self._units = str(next(iter(told.values())).units)
        #: whether z is a principal direction, so that Mohr's circle for the x-y plane holds
        self.in_plane = "tau_yz" not in told and "tau_zx" not in told
        self._told = tuple(told)
        self._given = {name: told.get(name, Quantity(0.0, self._units)) for name in _STRESSES}
        self._solution = _tools.propagated(self._solve, self._given, what="the state of stress")
        names = ["solids.von_mises_stress", "solids.tresca_stress", "solids.absolute_maximum_shear_stress",
                 "solids.mean_normal_stress", "solids.octahedral_shear_stress"]
        if self.in_plane:
            names = ["solids.principal_stresses", "solids.principal_angle", "solids.maximum_in_plane_shear_stress",
                     "solids.plane_stress_normal", "solids.plane_stress_shear"] + names
        self._note(*names)

    def _solve(self, given: dict) -> dict:
        sx, sy, txy, sz, tyz, tzx = (_mechanics.number(given[name], "Pa") for name in _STRESSES)
        found = {}
        if self.in_plane:
            center, radius, angle = _in_plane(sx, sy, txy)
            principal = sorted((center + radius, center - radius, sz), reverse=True)
            found.update(sigma_avg=center, tau_max=radius, in_plane_max=center + radius, in_plane_min=center - radius)
            found["theta_p"], found["theta_s"] = angle, angle - 45.0
        else:
            matrix = np.array([[sx, txy, tzx], [txy, sy, tyz], [tzx, tyz, sz]])
            _sources.record_software("NumPy", "eigenvalues")
            values, vectors = np.linalg.eigh(matrix)
            principal = sorted(values.tolist(), reverse=True)
            found["directions"] = vectors[:, ::-1].T
        s1, s2, s3 = principal
        found.update(sigma_1=s1, sigma_2=s2, sigma_3=s3, tau_abs=(s1 - s3)/2, tresca=s1 - s3, mean=(sx + sy + sz)/3,
                     von_mises=math.sqrt(((s1 - s2)**2 + (s2 - s3)**2 + (s3 - s1)**2)/2),
                     octahedral=math.sqrt((s1 - s2)**2 + (s2 - s3)**2 + (s3 - s1)**2)/3)
        out, size = {}, max(abs(part) for part in (sx, sy, txy, sz, tyz, tzx))
        for name, value in found.items():
            if name in ("theta_p", "theta_s"):
                out[name] = _result(value, "deg")
            elif name == "directions":
                out[name] = Quantity(np.asarray(value, float), "")
            else:
                out[name] = _result(value, "Pa", self._units, size)
        return out

    def _plane(self, name: str) -> Any:
        if not self.in_plane:
            raise AttributeError(_NOT_PLANE)
        return self._solution[name]

    sigma_x = property(lambda self: self._given["sigma_x"], doc="The normal stress on the x face")
    sigma_y = property(lambda self: self._given["sigma_y"], doc="The normal stress on the y face")
    tau_xy = property(lambda self: self._given["tau_xy"], doc="The shear stress on the x face along y")
    sigma_z = property(lambda self: self._given["sigma_z"], doc="The normal stress on the z face")
    tau_yz = property(lambda self: self._given["tau_yz"], doc="The shear stress on the y face along z")
    tau_zx = property(lambda self: self._given["tau_zx"], doc="The shear stress on the z face along x")
    sigma_1 = property(lambda self: self._solution["sigma_1"], doc="The largest of the three principal stresses")
    sigma_2 = property(lambda self: self._solution["sigma_2"], doc="The middle one of the three principal stresses")
    sigma_3 = property(lambda self: self._solution["sigma_3"], doc="The smallest of the three principal stresses")
    sigma_avg = property(lambda self: self._plane("sigma_avg"),
                         doc="The average normal stress in the x-y plane, the center of its Mohr's circle")
    tau_max = property(lambda self: self._plane("tau_max"),
                       doc="The largest shear stress on planes turned in the x-y plane, the radius of its Mohr's circle")
    theta_p = property(lambda self: self._plane("theta_p"),
                       doc="The angle from the x axis, counterclockwise, to the direction of the larger principal stress "
                           "in the x-y plane")
    theta_s = property(lambda self: self._plane("theta_s"),
                       doc="The angle from the x axis to the normal of a plane of the largest in-plane shear stress, 45 "
                           "degrees from the principal directions")
    tau_abs = property(lambda self: self._solution["tau_abs"],
                       doc="The largest shear stress on any plane, half the difference of sigma_1 and sigma_3")
    von_mises = property(lambda self: self._solution["von_mises"],
                         doc="The von Mises stress, which reaches the yield strength when the material yields by the "
                             "distortion energy criterion")
    tresca = property(lambda self: self._solution["tresca"],
                      doc="The Tresca stress, sigma_1 - sigma_3, which reaches the yield strength when the material "
                          "yields by the maximum shear stress criterion")
    mean = property(lambda self: self._solution["mean"], doc="The mean normal stress, a third of the sum of the three")
    octahedral = property(lambda self: self._solution["octahedral"],
                          doc="The shear stress on the planes equally inclined to the principal directions")

    @property
    def principal(self) -> tuple:
        """The two principal stresses in the x-y plane, the larger first"""
        return self._plane("in_plane_max"), self._plane("in_plane_min")

    @property
    def directions(self) -> np.ndarray:
        """The directions of sigma_1, sigma_2 and sigma_3 as unit vectors,
        one to a row, each with its x, y and z parts"""
        if self.in_plane:
            t = math.radians(_tools.number(self.theta_p, "deg"))
            pairs = sorted(((_tools.number(self._solution["in_plane_max"], "Pa"), (math.cos(t), math.sin(t), 0.0)),
                            (_tools.number(self._solution["in_plane_min"], "Pa"), (-math.sin(t), math.cos(t), 0.0)),
                            (_tools.number(self._given["sigma_z"], "Pa"), (0.0, 0.0, 1.0))), key=lambda pair: -pair[0])
            return np.array([direction for _, direction in pairs])
        return np.asarray(self._solution["directions"].magnitude)

    def turned(self, theta: Any) -> State:
        """The same state on an element turned about z: its stresses on
        the faces whose normals are the turned x and y axes::

            state = kj.stress.State(sigma_x=Quantity(80, "MPa"), sigma_y=Quantity(-40, "MPa"), tau_xy=Quantity(25, "MPa"))
            weld = state.turned(Quantity(30, "deg"))      # on an element lined up with a weld at 30 degrees to x
            weld.sigma_x      # 71.651 MPa, the normal stress on the face turned 30 degrees
            weld.tau_xy       # -39.462 MPa, the shear stress on that face
            state.turned(state.theta_p).sigma_x      # 85 MPa: turned to the principal directions, it is sigma_1

        :param theta: the angle the element is turned by, counterclockwise
        :returns: the state there, whose ``sigma_x``, ``sigma_y`` and
            ``tau_xy`` are along the turned axes
        """
        if not self.in_plane:
            raise AttributeError(_NOT_PLANE)
        theta = _mechanics.given(theta, "deg", "the angle")

        def turn(given, angle):
            values = _turn(*(_mechanics.number(given[name], "Pa") for name in ("sigma_x", "sigma_y", "tau_xy")),
                           _mechanics.number(angle, "deg"))
            size = max(abs(value) for value in values)
            return {name: _result(value, "Pa", self._units, size) for name, value in zip(("sigma_x", "sigma_y", "tau_xy"), values)}

        new = _tools.propagated(turn, self._given, theta, what="the turned state")
        return State(**new, **({"sigma_z": self._given["sigma_z"]} if "sigma_z" in self._told else {}))

    def safety_factor(self, S_y: Any = None, *, S_ut: Any = None, S_uc: Any = None, criterion: str | None = None) -> Any:
        """The factor of safety of this state by a failure criterion::

            state = kj.stress.State(sigma_x=Quantity(80, "MPa"), sigma_y=Quantity(-40, "MPa"), tau_xy=Quantity(25, "MPa"))
            state.safety_factor(S_y=Quantity(250, "MPa"))      # 2.1863, for a steel that yields at 250 MPa
            state.safety_factor(S_y=Quantity(250, "MPa"), criterion="maximum shear stress")      # 1.9231, on the safe side
            state.safety_factor(S_ut=Quantity(200, "MPa"), S_uc=Quantity(700, "MPa"))      # 2.0438, for a cast iron

        :param S_y: the yield strength, for a ductile material
        :param S_ut: the ultimate strength in tension, for a brittle one
        :param S_uc: the ultimate strength in compression, as a positive
            value
        :param criterion: ``"distortion energy"`` (the default with a
            yield strength), ``"maximum shear stress"``, ``"Coulomb-Mohr"``
            (the default with both ultimate strengths) or ``"maximum
            normal stress"``
        :returns: the factor: the loads can grow by it before the material
            yields or breaks
        """
        if criterion is None:
            criterion = "distortion energy" if S_y is not None else "Coulomb-Mohr" if S_uc is not None else "maximum normal stress"
        if criterion not in _CRITERIA:
            raise ValueError(f"the criterion is one of {', '.join(repr(name) for name in _CRITERIA)}; not {criterion!r}")
        ductile = criterion in ("distortion energy", "maximum shear stress")
        if ductile and S_y is None:
            raise TypeError(f"the {criterion} criterion needs the yield strength, S_y=")
        if not ductile and S_ut is None:
            raise TypeError(f"the {criterion} criterion needs the ultimate strength in tension, S_ut=")
        if criterion == "Coulomb-Mohr" and S_uc is None:
            raise TypeError("the Coulomb-Mohr criterion needs the ultimate strength in compression too, S_uc=")
        strengths = {name: _mechanics.given(value, "Pa", what) for name, value, what in (
            ("S_y", S_y, "the yield strength"), ("S_ut", S_ut, "the ultimate strength in tension"),
            ("S_uc", S_uc, "the ultimate strength in compression")) if value is not None}

        def factor(solution, strength):
            s1, s3 = (_mechanics.number(solution[name], "Pa") for name in ("sigma_1", "sigma_3"))
            S = {name: _mechanics.number(value, "Pa") for name, value in strength.items()}
            if criterion == "distortion energy":
                von_mises = _mechanics.number(solution["von_mises"], "Pa")
                return _q(S["S_y"]/von_mises if von_mises else math.inf, "")
            if criterion == "maximum shear stress":
                return _q(S["S_y"]/(s1 - s3) if s1 > s3 else math.inf, "")
            compressive = S.get("S_uc", S["S_ut"])
            if criterion == "maximum normal stress":
                return _q(min(S["S_ut"]/s1 if s1 > 0 else math.inf, compressive/-s3 if s3 < 0 else math.inf), "")
            if s3 >= 0:
                return _q(S["S_ut"]/s1, "")
            if s1 <= 0:
                return _q(compressive/-s3, "")
            return _q(1/(s1/S["S_ut"] - s3/compressive), "")

        _tools.used({"distortion energy": "solids.von_mises_stress", "maximum shear stress": "solids.tresca_stress",
                     "Coulomb-Mohr": "solids.brittle_coulomb_mohr"}.get(criterion, "solids.factor_of_safety"),
                    "solids.factor_of_safety")
        return _tools.propagated(factor, self._solution, strengths, what="the factor of safety")

    def strain(self, E: Any, nu: Any) -> Strain:
        """The strains this state causes in an isotropic linear elastic
        material, by the generalized Hooke's law::

            state = kj.stress.State(sigma_x=Quantity(80, "MPa"), sigma_y=Quantity(-40, "MPa"), tau_xy=Quantity(25, "MPa"))
            strain = state.strain(E=Quantity(200, "GPa"), nu=0.3)      # in steel
            strain.epsilon_x, strain.epsilon_y      # 0.00046 and -0.00032
            strain.gamma_xy                         # 0.000325
            strain.epsilon_z                        # -6×10⁻⁵: the part gets thinner, though no stress acts along z

        :param E: the modulus of elasticity
        :param nu: Poisson's ratio
        :returns: the strains in the x-y plane; its ``epsilon_z`` is the
            strain along z
        """
        if not self.in_plane:
            raise AttributeError(_NOT_PLANE)
        E, nu = _mechanics.given(E, "Pa", "the modulus of elasticity"), _mechanics.plain(nu, "Poisson's ratio")

        def hooke(given, modulus, ratio):
            sx, sy, txy, sz = (_mechanics.number(given[name], "Pa") for name in ("sigma_x", "sigma_y", "tau_xy", "sigma_z"))
            e, v = _mechanics.number(modulus, "Pa"), _mechanics.number(ratio, "")
            size = max(abs(part) for part in (sx, sy, txy, sz))/e
            return {"epsilon_x": _result((sx - v*(sy + sz))/e, size=size), "epsilon_y": _result((sy - v*(sx + sz))/e, size=size),
                    "gamma_xy": _result(txy*2*(1 + v)/e, size=size), "epsilon_z": _result((sz - v*(sx + sy))/e, size=size)}

        found = _tools.propagated(hooke, self._given, E, nu, what="the strains")
        _tools.used("solids.generalized_hookes_law", "solids.hookes_law_shear", "solids.shear_modulus")
        strain = Strain(found["epsilon_x"], found["epsilon_y"], found["gamma_xy"])
        strain.epsilon_z = found["epsilon_z"]
        return strain

    def plot(self, ax: Any = None) -> Any:
        """Draw Mohr's circle for the state, with the element turned to
        its principal directions beside it::

            state = kj.stress.State(sigma_x=Quantity(80, "MPa"), sigma_y=Quantity(-40, "MPa"), tau_xy=Quantity(25, "MPa"))
            state.plot()      # the circle, with its center at 20 MPa and a radius of 65 MPa, from -45 MPa to 85 MPa;
                              # beside it the element, and the element turned 11.3 deg to its principal directions

        :param ax: two Matplotlib axes to draw on, for the elements and
            for the circle (default: a new figure)
        :returns: the two axes
        """
        from . import _stress_plot

        _sources.record_software("Matplotlib", "plots")
        return _stress_plot.mohr(self, ax)

    def steps(self) -> Steps:
        """How the results are reached, as the lines of a ``%%kilojoule``
        cell that find them by hand::

            state = kj.stress.State(sigma_x=Quantity(80, "MPa"), sigma_y=Quantity(-40, "MPa"), tau_xy=Quantity(25, "MPa"))
            print(state.steps().source)     # the lines themselves, to copy
            state.steps()                   # at the end of a cell: the circle's center, 20 MPa, and its radius, 65 MPa,
                                            # the principal stresses, 85 MPa and -45 MPa, and their direction, then the
                                            # von Mises stress, 114.35 MPa, and the Tresca stress, 130 MPa

        :returns: the steps; ``.source`` has the lines, to copy
        """
        from .display._steps import Steps

        given = {name: self._given[name] for name in (("sigma_x", "sigma_y", "tau_xy") if self.in_plane else _STRESSES)}
        plane = "sigma_x=sigma_x, sigma_y=sigma_y, tau_xy=tau_xy"
        to = f".to('{self._units}')"
        if self.in_plane:
            sx, sy = (_tools.number(self._given[name], "Pa") for name in ("sigma_x", "sigma_y"))
            lines = ['"**Stress at a point.** On planes turned about z, the normal and the shear stress trace Mohr\'s '
                     'circle. Its center is the average normal stress, and its radius the largest in-plane shear stress:"',
                     "sigma_avg = (sigma_x + sigma_y)/2",
                     f"tau_max = kj.formulas.maximum_in_plane_shear_stress({plane}){to}",
                     '"The principal stresses are the ends of the circle on the axis of normal stress, on planes that '
                     'carry no shear stress:"',
                     f"sigma_p1 = kj.formulas.principal_stresses({plane}, which='maximum'){to}",
                     f"sigma_p2 = kj.formulas.principal_stresses({plane}, which='minimum'){to}"]
            if sx == sy:
                lines += ['"The two normal stresses are equal, so the principal directions are at 45 degrees to the axes:"',
                          _tools.results([("direction of the larger principal stress, from x", self.theta_p)])]
            else:
                lines += ['"One of the two principal directions, from the x axis:"',
                          f"theta_p = kj.formulas.principal_angle({plane})"]
                if sx < sy:
                    lines += ['"Since the stress along y is the larger one, this direction is the smaller principal '
                              'stress\'s, and the larger one\'s is at right angles to it:"',
                              _tools.results([("direction of the larger principal stress, from x", self.theta_p)])]
                else:
                    lines.append('"Since the stress along x is the larger one, this is the direction of the larger '
                                 'principal stress."')
            if "sigma_z" in self._told:
                given["sigma_z"] = self._given["sigma_z"]
                lines.append('"The stress along z is the third principal stress. In order, the three are"')
            else:
                lines.append('"The stress normal to the plane is zero, which is the third principal stress. In order, '
                             'the three are"')
        else:
            lines = ['"**Stress at a point.** The principal stresses are the three roots of sigma**3 - I_1 sigma**2 + '
                     'I_2 sigma - I_3 = 0, whose coefficients are the same for any three axes at right angles:"',
                     "I_1 = sigma_x + sigma_y + sigma_z",
                     "I_2 = sigma_x*sigma_y + sigma_y*sigma_z + sigma_z*sigma_x - tau_xy**2 - tau_yz**2 - tau_zx**2",
                     "I_3 = sigma_x*sigma_y*sigma_z + 2*tau_xy*tau_yz*tau_zx - sigma_x*tau_yz**2 - sigma_y*tau_zx**2 "
                     "- sigma_z*tau_xy**2",
                     '"The roots, found as the eigenvalues of the matrix of the stresses, in order:"']
        given.update(sigma_1=self.sigma_1, sigma_2=self.sigma_2, sigma_3=self.sigma_3)
        lines += [_tools.results([("sigma_1", self.sigma_1), ("sigma_2", self.sigma_2), ("sigma_3", self.sigma_3)]),
                  '"The largest shear stress on any plane is half the difference of the largest and the smallest:"',
                  f"tau_abs = kj.formulas.absolute_maximum_shear_stress(sigma_1=sigma_1, sigma_3=sigma_3){to}",
                  '"The von Mises stress is the stress of a tension test that distorts the material as much, and the '
                  'Tresca stress the one with the same largest shear stress. A ductile material yields when they reach '
                  'its yield strength:"',
                  f"sigma_vm = kj.formulas.von_mises_stress(sigma_1=sigma_1, sigma_2=sigma_2, sigma_3=sigma_3, state='principal'){to}",
                  f"sigma_T = kj.formulas.tresca_stress(sigma_1=sigma_1, sigma_3=sigma_3){to}"]
        return Steps("\n".join(lines), given)

    def _rows(self) -> list:
        rows = [(f"sigma_{k}", _tools.shown(self._solution[f"sigma_{k}"])) for k in (1, 2, 3)]
        if self.in_plane:
            rows += [("direction of the larger in-plane principal stress, from x", _tools.shown(self.theta_p)),
                     ("largest in-plane shear stress", _tools.shown(self.tau_max))]
        return rows + [("absolute maximum shear stress", _tools.shown(self.tau_abs)), ("von Mises stress", _tools.shown(self.von_mises)),
                       ("Tresca stress", _tools.shown(self.tresca))]

    def __repr__(self) -> str:
        told = ", ".join(f"{name}={_tools.said(self._given[name])}" for name in self._told)
        return f"State({told})"


class Strain(_mechanics.Tool):
    """The strain at a point of a surface, from the strains along x and y
    and the shear strain between them::

        strain = kj.stress.Strain(epsilon_x=500e-6, epsilon_y=-300e-6, gamma_xy=200e-6)
        strain.epsilon_1, strain.epsilon_2, strain.theta_p, strain.gamma_max
        strain.stress(E=Quantity(200, "GPa"), nu=0.3)          # the state of plane stress that goes with it

    A strain has no units: a value is a plain number, or a quantity such
    as ``Quantity(500, "microstrain")`` hasn't any either.

    :param epsilon_x: the normal strain along x
    :param epsilon_y: the normal strain along y
    :param gamma_xy: the shear strain between x and y, the angle by which
        the right angle between them closes
    """

    #: the strain along z, when the strains came from a state of stress
    epsilon_z = None

    def __init__(self, epsilon_x: Any, epsilon_y: Any, gamma_xy: Any) -> None:
        self._given = {name: _mechanics.plain(value, what) for (name, what), value in zip(_STRAINS.items(), (epsilon_x, epsilon_y, gamma_xy))}
        self._rosette = None
        self._solution = _tools.propagated(self._solve, self._given, what="the strain")
        self._note("solids.principal_strains", "solids.maximum_in_plane_shear_strain", "solids.plane_strain_normal",
                   "solids.plane_strain_shear")

    @classmethod
    def from_rosette(cls, epsilon_a: Any, epsilon_b: Any, epsilon_c: Any, rosette: str = "rectangular") -> Strain:
        """The strain from the readings of a rosette of three strain
        gauges, gauge a along x and the others turned counterclockwise
        from it::

            gauges = kj.stress.Strain.from_rosette(60e-6, 135e-6, 264e-6)      # gauges at 0, 45 and 90 degrees
            gauges.epsilon_x, gauges.epsilon_y, gauges.gamma_xy      # 6×10⁻⁵, 0.000264 and -5.4×10⁻⁵
            gauges.epsilon_1, gauges.epsilon_2                       # 0.00026751 and 5.6487×10⁻⁵, the principal strains
            gauges.theta_p                                           # -82.587 deg, the direction of the larger one
            delta = kj.stress.Strain.from_rosette(60e-6, 135e-6, 264e-6, rosette="delta")      # at 0, 60 and 120 degrees
            delta.epsilon_1                                          # 0.00027215

        :param epsilon_a: the reading of gauge a, along x
        :param epsilon_b: the reading of gauge b, at 45 degrees
            (rectangular) or 60 degrees (delta)
        :param epsilon_c: the reading of gauge c, at 90 degrees
            (rectangular) or 120 degrees (delta)
        :param rosette: ``"rectangular"`` or ``"delta"``
        :returns: the strain at the point
        """
        if rosette not in ("rectangular", "delta"):
            raise ValueError(f"the rosette is 'rectangular' (0, 45 and 90 degrees) or 'delta' (0, 60 and 120); not {rosette!r}")
        readings = [_mechanics.plain(value, f"the reading of gauge {name}") for name, value in zip("abc", (epsilon_a, epsilon_b, epsilon_c))]

        def reduce(values):
            a, b, c = (_mechanics.number(value, "") for value in values)
            if rosette == "rectangular":
                found = (a, c, 2*b - a - c)
            else:
                found = (a, (2*b + 2*c - a)/3, 2*(b - c)/math.sqrt(3))
            return [_result(value, size=max(abs(a), abs(b), abs(c))) for value in found]

        strain = cls(*_tools.propagated(reduce, readings, what="the rosette"))
        strain._rosette = (rosette, readings)
        strain._formulas = _tools.used("solids.strain_rosette") + strain._formulas
        return strain

    def _solve(self, given: dict) -> dict:
        ex, ey, gxy = (_mechanics.number(given[name], "") for name in _STRAINS)
        center, radius, angle = _in_plane(ex, ey, gxy/2)
        size = max(abs(ex), abs(ey), abs(gxy))
        found = {"epsilon_1": center + radius, "epsilon_2": center - radius, "epsilon_avg": center, "gamma_max": 2*radius}
        return {**{name: _result(value, size=size) for name, value in found.items()}, "theta_p": _result(angle, "deg")}

    epsilon_x = property(lambda self: self._given["epsilon_x"], doc="The normal strain along x")
    epsilon_y = property(lambda self: self._given["epsilon_y"], doc="The normal strain along y")
    gamma_xy = property(lambda self: self._given["gamma_xy"], doc="The shear strain between x and y")
    epsilon_1 = property(lambda self: self._solution["epsilon_1"], doc="The larger principal strain in the x-y plane")
    epsilon_2 = property(lambda self: self._solution["epsilon_2"], doc="The smaller principal strain in the x-y plane")
    epsilon_avg = property(lambda self: self._solution["epsilon_avg"], doc="The average of the two normal strains")
    gamma_max = property(lambda self: self._solution["gamma_max"], doc="The largest shear strain in the x-y plane")
    theta_p = property(lambda self: self._solution["theta_p"],
                       doc="The angle from the x axis, counterclockwise, to the direction of the larger principal strain")

    def turned(self, theta: Any) -> Strain:
        """The same strain along axes turned about z::

            strain = kj.stress.Strain(epsilon_x=500e-6, epsilon_y=-300e-6, gamma_xy=200e-6)
            turned = strain.turned(Quantity(30, "deg"))      # what gauges along axes at 30 degrees to x and y read
            turned.epsilon_x, turned.epsilon_y               # 0.0003866 and -0.0001866
            turned.gamma_xy                                  # -0.00059282

        :param theta: the angle the axes are turned by, counterclockwise
        :returns: the strain there, whose ``epsilon_x``, ``epsilon_y``
            and ``gamma_xy`` are along the turned axes
        """
        theta = _mechanics.given(theta, "deg", "the angle")

        def turn(given, angle):
            ex, ey, gxy = (_mechanics.number(given[name], "") for name in _STRAINS)
            a, b, c = _turn(ex, ey, gxy/2, _mechanics.number(angle, "deg"))
            size = max(abs(a), abs(b), abs(c))
            return [_result(value, size=size) for value in (a, b, 2*c)]

        return Strain(*_tools.propagated(turn, self._given, theta, what="the turned strain"))

    def stress(self, E: Any, nu: Any) -> State:
        """The state of plane stress that causes this strain at a free
        surface of an isotropic linear elastic material::

            strain = kj.stress.Strain(epsilon_x=500e-6, epsilon_y=-300e-6, gamma_xy=200e-6)
            state = strain.stress(E=Quantity(200, "GPa"), nu=0.3)      # in steel
            state.sigma_x, state.sigma_y, state.tau_xy      # 90.11 MPa, -32.967 MPa and 15.385 MPa
            state.von_mises                                 # 113.52 MPa

        :param E: the modulus of elasticity
        :param nu: Poisson's ratio
        :returns: the state of stress, with no stress normal to the
            surface
        """
        E, nu = _mechanics.given(E, "Pa", "the modulus of elasticity"), _mechanics.plain(nu, "Poisson's ratio")
        units = str(E.units)

        def hooke(given, modulus, ratio):
            ex, ey, gxy = (_mechanics.number(given[name], "") for name in _STRAINS)
            e, v = _mechanics.number(modulus, "Pa"), _mechanics.number(ratio, "")
            found = (e/(1 - v**2)*(ex + v*ey), e/(1 - v**2)*(ey + v*ex), e/(2*(1 + v))*gxy)
            size = e*max(abs(ex), abs(ey), abs(gxy))
            return [_result(value, "Pa", units, size) for value in found]

        _tools.used("solids.plane_stress_from_strains", "solids.hookes_law_shear", "solids.shear_modulus")
        sigma_x, sigma_y, tau_xy = _tools.propagated(hooke, self._given, E, nu, what="the stresses")
        scale = max(abs(_tools.number(value, "MPa")) for value in (sigma_x, sigma_y, tau_xy))
        shown = "MPa" if 0.01 <= scale < 1e5 else units
        return State(sigma_x=sigma_x.to(shown), sigma_y=sigma_y.to(shown), tau_xy=tau_xy.to(shown))

    def plot(self, ax: Any = None) -> Any:
        """Draw Mohr's circle for the strain::

            strain = kj.stress.Strain(epsilon_x=500e-6, epsilon_y=-300e-6, gamma_xy=200e-6)
            strain.plot()      # the circle, on axes in millionths: its center at 100 and a radius of 412.3, from the
                               # principal strains -312.3 to 512.3

        :param ax: Matplotlib axes to draw on (default: a new figure)
        :returns: the axes
        """
        from . import _stress_plot

        _sources.record_software("Matplotlib", "plots")
        return _stress_plot.mohr_strain(self, ax)

    def steps(self) -> Steps:
        """How the results are reached, as the lines of a ``%%kilojoule``
        cell that find them by hand::

            strain = kj.stress.Strain(epsilon_x=500e-6, epsilon_y=-300e-6, gamma_xy=200e-6)
            print(strain.steps().source)     # the lines themselves, to copy
            strain.steps()                   # at the end of a cell: the principal strains, 0.00051231 and -0.00031231,
                                             # their direction, 7.0181 deg from x, and the largest shear strain, 0.00082462

        :returns: the steps; ``.source`` has the lines, to copy
        """
        from .display._steps import Steps

        given, lines = {}, []
        plane = "epsilon_x=epsilon_x, epsilon_y=epsilon_y, gamma_xy=gamma_xy"
        if self._rosette:
            kind, readings = self._rosette
            given.update(zip(("epsilon_a", "epsilon_b", "epsilon_c"), readings))
            gauges = "epsilon_a=epsilon_a, epsilon_b=epsilon_b, epsilon_c=epsilon_c"
            angles = "0, 45 and 90" if kind == "rectangular" else "0, 60 and 120"
            lines += [f'"**A {kind} rosette.** Each gauge reads the normal strain along its own direction, at {angles} '
                      'degrees from x. Three readings give the three strains of the point:"']
            lines += [f"{name} = kj.formulas.strain_rosette({gauges}, rosette='{kind}', component='{name}')"
                      for name in ("epsilon_x", "epsilon_y", "gamma_xy")]
        else:
            given.update(self._given)
            lines.append('"**Strain at a point.**"')
        lines += ['"The principal strains are the largest and the smallest normal strain in any direction in the plane, '
                  'along directions that stay at right angles:"',
                  f"epsilon_1 = kj.formulas.principal_strains({plane}, which='maximum')",
                  f"epsilon_2 = kj.formulas.principal_strains({plane}, which='minimum')",
                  '"The larger one\'s direction, from the x axis:"',
                  _tools.results([("direction of the larger principal strain, from x", self.theta_p)]),
                  '"The largest shear strain in the plane is their difference:"',
                  f"gamma_max = kj.formulas.maximum_in_plane_shear_strain({plane})"]
        return Steps("\n".join(lines), given)

    def _rows(self) -> list:
        return [("epsilon_1", _tools.shown(self.epsilon_1)), ("epsilon_2", _tools.shown(self.epsilon_2)),
                ("direction of the larger principal strain, from x", _tools.shown(self.theta_p)),
                ("largest in-plane shear strain", _tools.shown(self.gamma_max))]

    def __repr__(self) -> str:
        return "Strain(" + ", ".join(f"{name}={_tools.number(value, ''):.4g}" for name, value in self._given.items()) + ")"
