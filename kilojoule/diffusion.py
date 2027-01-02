"""
    diffusion
    ~~~~~~~~~
    How fast one gas diffuses through another: the binary diffusion
    coefficient (mass diffusivity) of pairs of gases, for mass-transfer
    problems::

        import kilojoule as kj

        vapor = kj.diffusion.Properties("H2O", "air")
        vapor.D_AB(T=T, p=p)     # also .mass_diffusivity(T=T, p=p)
        kj.diffusion.pairs()     # the pairs there are
        kj.diffusion.pairs("air")

    The gases are named as in :mod:`kilojoule.substances` (``"water"``,
    ``"H2O"``, ``"helium"``), in either order: the coefficient of A in B
    is that of B in A.

    The values are the recommended correlations of Marrero and Mason's
    review (J. Phys. Chem. Ref. Data 1, 3, 1972), each over its range of
    temperature; ``.source`` gives the range and the uncertainty. They are
    for gases at low density, where the coefficient varies as 1/p, and
    for an equimolar mixture: it changes with composition by a few
    percent at most for most pairs. For the Schmidt and Lewis numbers,
    see ``kj.formulas.schmidt_number`` and ``kj.formulas.lewis_number``.
"""

from __future__ import annotations

import csv
import math
from functools import lru_cache
from importlib import resources

import numpy as np

from . import substances
from ._setup import session_unit_system
from .aliases import PropertyNames, keywords
from .common import input_units_from_type, preferred_units_from_type
from .references import Correlation, Reference, get as _ref
from .units import Quantity

__all__ = ["Properties", "pairs"]


@lru_cache(maxsize=None)
def _data():
    """{the pair's substances: its rows of the table, by temperature}"""
    path = resources.files("kilojoule").joinpath("gas_data", "binary_diffusion.csv")
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    found = {}
    for row in rows:
        numbers = {k: float(v) if v else None for k, v in row.items()
                   if k not in ("gas_1", "gas_2", "table", "uncertainty")}
        key = frozenset(substances.get(row[k], warn=False).name for k in ("gas_1", "gas_2"))
        found.setdefault(key, []).append({**row, **numbers})
    return found


def pairs(gas: str | None = None) -> list[tuple[str, str]]:
    """The pairs of gases there are diffusion coefficients for::

        kj.diffusion.pairs()          # all 64: ('helium', 'neon'), ('helium', 'argon'), ...
        kj.diffusion.pairs("water")   # ('water', 'nitrogen'), ('water', 'oxygen'),
                                      # ('water', 'air'), ('water', 'carbon dioxide')
        vapor_in_air = kj.diffusion.Properties("water", "air")   # a pair opens its coefficient

    :param gas: the pairs with this gas only (default: every pair)
    :returns: the pairs, as two names each, which :class:`Properties`
        opens
    """
    name = None if gas is None else substances.get(gas).name
    found = []
    for rows in _data().values():
        pair = tuple(substances.get(rows[0][k], warn=False).name for k in ("gas_1", "gas_2"))
        if name is None or name in pair:
            found.append(pair if name is None or pair[0] == name else pair[::-1])
    return found


class Properties(PropertyNames):
    """The diffusion coefficient of one gas in another::

        vapor_in_air = kj.diffusion.Properties("water", "air")
        D_AB = vapor_in_air.D_AB(T=T_1, p=p_1)

    :param gas_A: one gas, such as ``"H2O"`` or ``"helium"``
    :param gas_B: the other gas
    :param unit_system: the unit system its values come in, and in which
        a plain number given for a temperature or a pressure is read, by
        name: ``"SI_K"``, ``"SI_C"``, ``"kSI_K"``, ``"kSI_C"``, ``"USCS_R"`` or ``"USCS_F"`` (default: the
        notebook's, from ``kj.setup()``; kSI in °C if that hasn't run)
    :param aliases: shortcuts for this object only
    :raises ValueError: for the same gas twice, or a pair there's no data
        for; the message lists the pairs there are
    """

    _label = "diffusion.Properties"

    def __init__(self, gas_A: str, gas_B: str = "air", unit_system: str | None = None,
                 aliases: dict[str, str | None] | None = None) -> None:
        self._set_aliases(aliases)
        a, b = substances.get(gas_A), substances.get(gas_B)
        if a.name == b.name:
            raise ValueError(f"give two different gases, not {a.name} twice")
        rows = _data().get(frozenset((a.name, b.name)))
        if rows is None:
            has = [f"{x} in {y}" for g in (a, b) for x, y in pairs(g.name)]
            raise ValueError(f"kilojoule.diffusion has no data for {a.name} in {b.name}."
                             + (f" It has {', '.join(has)}." if has else " kj.diffusion.pairs() lists what it has."))
        self._rows = rows
        self.gas_A, self.gas_B = a, b
        self.name = f"{a.name} in {b.name}"
        self.unit_system = session_unit_system("kSI_C") if unit_system is None else unit_system
        preferred_units_from_type("temperature", self.unit_system)  # an unknown system fails here

    def __repr__(self):
        return f"diffusion.Properties({self.gas_A.name!r}, {self.gas_B.name!r}, unit_system={self.unit_system!r})"

    @property
    def T_min(self) -> Quantity:
        """The lowest temperature the pair's coefficient is known at"""
        return self._shown(self._rows[0]["T_low"])

    @property
    def T_max(self) -> Quantity:
        """The highest temperature the pair's coefficient is known at"""
        return self._shown(self._rows[-1]["T_high"])

    def _shown(self, kelvin):
        return Quantity(kelvin, "K").to(preferred_units_from_type("temperature", self.unit_system))

    @property
    def correlations(self) -> dict[str, Correlation]:
        """How the coefficient is computed, and from which source

        :returns: its correlation, by ``"D_AB"``
        """
        rows = self._rows
        equation = "Eq. (4.3-1), Table 12" if rows[0]["table"] == "12" else "Eq. (4.3-2), Table 13"
        return {"D_AB": Correlation(
            "mass diffusivity", _ref("MarreroMason1972"), equation, T_min=rows[0]["T_low"],
            T_max=rows[-1]["T_high"], uncertainty=rows[0]["uncertainty"],
            note="for gases at low density, in an equimolar mixture")}

    @property
    def references(self) -> list[Reference]:
        """The source the coefficient comes from, in a list"""
        return [c.reference for c in self.correlations.values()]

    @property
    def source(self) -> str:
        """Where the coefficient comes from, with its range of temperature
        and its uncertainty, as text to print"""
        return f"{self.name}\nD_AB: {self.correlations['D_AB'].citation}"

    def _sources_for(self, name):
        """The correlations behind property `name`, for ``kj.Sources()``"""
        return [(self.correlations["D_AB"].reference, "D_AB")] if name == "mass_diffusivity" else []

    def _sources_software(self, name):
        return ("NumPy",)

    def mass_diffusivity(self, T: Quantity | float | None = None, p: Quantity | float | None = None,
                         **kwargs: Quantity | float) -> Quantity:
        """The binary diffusion coefficient at a temperature and a
        pressure; also ``D_AB``::

            vapor_in_air = kj.diffusion.Properties("water", "air")
            T_1 = Quantity(25, "degC")
            p_1 = Quantity(1, "atm")
            D_AB = vapor_in_air.mass_diffusivity(T=T_1, p=p_1)   # 2.51e-5 m^2/s
            D_AB = vapor_in_air.D_AB(T=T_1, p=p_1)               # the same, by its short name

        :param T: the temperature
        :param p: the total pressure
        :param **kwargs: the two by their full names, ``temperature=`` and
            ``pressure=``, in place of `T` and `p`
        :returns: the coefficient
        :raises ValueError: for a temperature outside the range the
            coefficient is known over
        """
        kwargs = keywords(kwargs)
        T, p = kwargs.pop("T", T), kwargs.pop("p", p)
        if kwargs:
            raise TypeError(f"{self.name}: give T and p only, not {', '.join(kwargs)}")
        if T is None or p is None:
            raise TypeError(f"{self.name}: give the temperature and the total pressure, .D_AB(T=T, p=p)")
        T, p = (x if isinstance(x, Quantity) else Quantity(x, input_units_from_type(kind, self.unit_system))
                for x, kind in ((T, "temperature"), (p, "pressure")))
        kelvin = np.asarray(T.to("K").magnitude, dtype=float)
        low, high = self._rows[0]["T_low"], self._rows[-1]["T_high"]
        outside = kelvin[(kelvin < low - 1e-9) | (kelvin > high + 1e-9)]
        if outside.size:
            raise ValueError(f"{self.name}: D_AB is known from {low:g} K to {high:g} K "
                             f"({_ref('MarreroMason1972').short}), not at {outside.flat[0]:g} K")
        value = _evaluate(self._rows, kelvin)
        units = "m^2/s" if preferred_units_from_type("density", self.unit_system) == "kg/m^3" else "ft^2/hr"
        return (Quantity(float(value) if value.ndim == 0 else value, "atm*cm^2/s") / p).to(units)


def _evaluate(rows, T):
    """p D in atm cm^2/s at `T`, an array in K"""
    def of(row):
        exponent = math.log(row["A"]) + row["s"] * np.log(T) - row["S"] / T - row["S2"] / T**2
        if row["phi0"]:
            exponent = exponent - 2 * np.log(np.log(row["phi0"] / T))
        return np.exp(exponent)

    value = of(rows[0])
    for row in rows[1:]:  # the next range up
        value = np.where(T > row["T_low"], of(row), value)
    return np.asarray(value)
