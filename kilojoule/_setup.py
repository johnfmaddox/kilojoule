"""
    setup
    ~~~~~
    ``kj.setup()``: one call at the top of a notebook, after its two
    import lines, that says what the notebook works with::

        import kilojoule as kj
        from kilojoule.symbols import *
        kj.setup("thermo", units="kSI", T="degC")

    It resets kiloJoule's settings (:data:`kilojoule.params`), empties
    the ``states`` and ``processes`` tables and gives them the preset's
    columns in the chosen units, forgets the notebook's unknowns and equation numbers
    (``%%kilojoule``), and prints one line saying what it set up.
    Property objects created afterwards answer in the same units, unless
    given ``unit_system=``. Re-running the cell starts clean.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TYPE_CHECKING

from ._params import DefinitionNotFound, ParameterError, find_definition, params

if TYPE_CHECKING:
    from .organization._processes import ProcessTable
    from .organization._states import QuantityTable

__all__ = ["setup", "PRESETS", "COLUMNS", "PRESET_ONLY_COLUMNS", "PROCESS_COLUMNS", "DIFFERENCE_COLUMNS",
           "CONSTANT_PROPERTIES", "SPECIES_COLUMNS", "UNSHOWN_COLUMNS", "UNEXPORTED_COLUMNS",
           "FLOW_COLUMNS", "EXTENSIVE_KINDS", "FULL_NAMES", "full_names", "bind_names"]

# ------------------------------------------------------------------ units

# units of each kind of quantity, per unit system
_UNITS = {
    "SI": {
        "pressure": "Pa",
        "specific volume": "m^3/kg",
        "specific energy": "J/kg",
        "specific entropy": "J/kg/K",
        "mass": "kg",
        "mass flow rate": "kg/s",
        "volume": "m^3",
        "volumetric flow rate": "m^3/s",
        "velocity": "m/s",
        "energy": "J",
        "power": "W",
        "heat transfer rate": "W",
        "molar mass": "kg/kmol",
        "amount": "mol",
        "density": "kg/m^3",
        "thermal conductivity": "W/m/K",
        # humid air: per kg of dry air or of water
        "mass, dry air": "kg_dry_air",
        "mass, water": "kg_water",
        "mass flow rate, dry air": "kg_dry_air/s",
        "mass flow rate, water": "kg_water/s",
        "humidity ratio": "kg_water/kg_dry_air",
        "molar specific energy": "J/mol",
        "molar specific entropy": "J/mol/K",
        "entropy": "J/K",
        "entropy rate": "W/K",
        # dynamics
        "time": "s",
        "length": "m",
        "acceleration": "m/s^2",
        "angle": "rad",
        "angular velocity": "rad/s",
        "angular acceleration": "rad/s^2",
    },
    "USCS": {
        "pressure": "psi",
        "specific volume": "ft^3/lb",
        "specific energy": "Btu/lb",
        "specific entropy": "Btu/lb/degR",
        "mass": "lb",
        "mass flow rate": "lb/s",
        "volume": "ft^3",
        "volumetric flow rate": "ft^3/s",
        "velocity": "ft/s",
        "energy": "Btu",
        "power": "hp",
        "heat transfer rate": "Btu/s",
        "molar mass": "lb/lbmol",
        "amount": "lbmol",
        "density": "lb/ft^3",
        "thermal conductivity": "Btu/hr/ft/degR",
        "mass, dry air": "lb_dry_air",
        "mass, water": "lb_water",
        "mass flow rate, dry air": "lb_dry_air/s",
        "mass flow rate, water": "lb_water/s",
        "humidity ratio": "lb_water/lb_dry_air",
        "molar specific energy": "Btu/lbmol",
        "molar specific entropy": "Btu/lbmol/degR",
        "entropy": "Btu/degR",
        "entropy rate": "Btu/s/degR",
        "time": "s",
        "length": "ft",
        "acceleration": "ft/s^2",
        "angle": "rad",
        "angular velocity": "rad/s",
        "angular acceleration": "rad/s^2",
    },
}
_UNITS["kSI"] = {
    **_UNITS["SI"],
    "pressure": "kPa",
    "specific energy": "kJ/kg",
    "specific entropy": "kJ/kg/K",
    "energy": "kJ",
    "power": "kW",
    "heat transfer rate": "kW",
    "amount": "kmol",
    "molar specific energy": "kJ/kmol",
    "molar specific entropy": "kJ/kmol/K",
    "entropy": "kJ/K",
    "entropy rate": "kW/K",
}

SYSTEMS = ("SI", "kSI", "USCS")
# temperature units each system takes, the first its absolute one
_TEMPERATURES = {"SI": ("K", "degC"), "kSI": ("K", "degC"), "USCS": ("degR", "degF")}
# the name kiloJoule's property modules know each combination by
_LEGACY = {
    ("SI", "K"): "SI", ("SI", "degC"): "SI_C",
    ("kSI", "K"): "kSI", ("kSI", "degC"): "kSI_C",
    ("USCS", "degR"): "USCS_R", ("USCS", "degF"): "USCS_F",
}
_TEMPERATURE_ALIASES = {"C": "degC", "°C": "degC", "F": "degF", "°F": "degF", "R": "degR",
                        "°R": "degR", "kelvin": "K", "celsius": "degC", "fahrenheit": "degF",
                        "rankine": "degR"}


def legacy_unit_system(system: str, T: str) -> str:
    """The unit-system name the property modules use for `system` with
    temperatures in `T` (``"kSI"``, ``"degC"`` -> ``"kSI_C"``)"""
    return _LEGACY[system, T]


def session_unit_system(default: str) -> str:
    """The unit system a new property object uses when not given one:
    ``setup()``'s units, or `default`, the module's own, before
    ``setup()`` has run"""
    system, T = params["units.system"], params["units.T"]
    if system is None:
        return default
    return legacy_unit_system(system, T or _TEMPERATURES[system][0])


# ---------------------------------------------------------------- presets

# columns shared by the thermo, fluids and heat transfer tables
_THERMO = {
    "T": "temperature",
    "p": "pressure",
    "v": "specific volume",
    "u": "specific energy",
    "h": "specific energy",
    "s": "specific entropy",
    "x": "dimensionless",
    "phase": "dimensionless",
    "m": "mass",
    "mdot": "mass flow rate",
    "Vol": "volume",
    "Vdot": "volumetric flow rate",
    "Vel": "velocity",
    "X": "energy",
    "Xdot": "power",
    "phi": "specific energy",  # specific exergy
    "psi": "specific energy",  # specific flow exergy
    "y": "dimensionless",  # mole fraction
    "mf": "dimensionless",  # mass fraction
    "M": "molar mass",
    "N": "amount",
    "R": "specific entropy",
    "c_v": "specific entropy",
    "c_p": "specific entropy",
    "gamma": "dimensionless",  # ratio of specific heats
}

# the thermo columns, with density after v
_FLUIDS = {}
for _name, _kind in _THERMO.items():
    _FLUIDS[_name] = _kind
    if _name == "v":
        _FLUIDS["density"] = "density"

_HUMID_AIR = {
    "T": "temperature",
    "p": "pressure",
    "v": "specific volume",
    "h": "specific energy",
    "s": "specific entropy",
    "x": "dimensionless",
    "m_a": "mass, dry air",
    "m_w": "mass, water",
    "mdot_a": "mass flow rate, dry air",
    "mdot_w": "mass flow rate, water",
    "Vol": "volume",
    "Vdot": "volumetric flow rate",
    "Vel": "velocity",
    "X": "energy",
    "Xdot": "power",
    "psi": "specific energy",
    "y": "dimensionless",  # mole fraction of water vapor
    "c_v": "specific entropy",
    "c_p": "specific entropy",
    "k": "thermal conductivity",
    "T_wb": "temperature",
    "T_dp": "temperature",
    "p_w": "pressure",
    "rel_hum": "dimensionless",  # relative humidity: phi, by the nomenclature
    "omega": "humidity ratio",
}

# dynamics: what a particle, a point of a body or a link has at an instant.
# A row is an instant (1, 2), a point ("A", "B") or a link.
_DYNAMICS = {
    "time": "time",
    "position": "length",
    "position_vector": "length",
    "Vel": "velocity",
    "acceleration": "acceleration",
    "angle": "angle",
    "angular_velocity": "angular velocity",
    "angular_acceleration": "angular acceleration",
}

#: Columns that have names only under a preset that shows them. Their
#: symbols (``t``, ``s``, ``a``, ``theta``, ``omega``, ``alpha``) are a
#: notebook's own names everywhere else, for a time, a thermal diffusivity
#: or a fin's temperature: a column bound to one would stop it from being
#: an unknown there.
PRESET_ONLY_COLUMNS = {name: kind for name, kind in _DYNAMICS.items() if name != "Vel"}

# the post rules kilojoule.fluids sets: Density -> rho, dudx -> du/dx, ...
_FLUIDS_POST_RULES = {
    r"\b([dD])([a-zA-Z]+)([dD])([xyzrRpT]|theta|phi|gamma)_": r"{\\left.\\frac{\g<1>\g<2>}{\g<3>\g<4>}\\right|}_",
    r"\b([dD])([a-zA-Z]+)([dD])([xyzrRpT]|theta|phi|gamma)": r"{\\frac{\g<1>\g<2>}{\g<3>\g<4>}}",
    r"\b([dD])(theta|phi|gamma)": r"\g<1>\\\g<2>",
    r"(?i)Density": r"{\\rho}",
    r"(?i)Mass": r"{m}",
    r"(?i)HeatRatio": r"{k}",
    r"(?i)Pressure": r"{p}",
    r"(?i)ShearStress": r"{\\tau}",
    r"(?i)SpecificWeight": r"{\\gamma}",
    r"(\b|d)SW(_?)": r"\g<1>{\\gamma}\g<2>",
    r"(?i)SpecificGravity": r"{SG}",
    r"(?i)Velocity": r"{V}",
    r"(?i)KinematicViscosity": r"{\\nu}",
    r"(?i)Viscosity": r"{\\mu}",
    r"(?i)VolumeFlowrate": r"{Q}",
    r"(\b|d)(?i:Volume)(_?)": r"\g<1>\\mathcal{V}\g<2>",
    r"(?i)Weight": r"{\\mathcal{W}}",
}


# the processes table's columns: heat transfer and work, per unit mass, in
# all and per unit time
_PROCESSES = {
    "q": "specific energy",
    "w": "specific energy",
    "Q": "energy",
    "W": "energy",
    "Qdot": "heat transfer rate",
    "Wdot": "power",
}


@dataclass(frozen=True)
class Preset:
    """What ``setup(name)`` sets up"""

    columns: dict  # column: kind of quantity, in display order
    processes: dict  # the processes table's columns, as `columns`
    units: str  # default unit system
    temperature: dict  # default temperature unit, per unit system
    overrides: dict = field(default_factory=dict)  # (system, column): units
    settings: dict = field(default_factory=dict)  # params, as for params.update
    description: str = ""
    differences: bool = False  # fill in the processes table's Delta_ columns
    names: dict = field(default_factory=dict)  # undefined names that start like no column: start -> kind
    relative: bool = False  # a second index is the point the first is seen from, v['B', 'A'], not a species
    own_names: bool = False  # a notebook has its columns' names alone: another preset's x, h or rho is free


_ABSOLUTE = {"SI": "K", "kSI": "K", "USCS": "degR"}

PRESETS = {
    "thermo": Preset(
        _THERMO, _PROCESSES, "kSI", _ABSOLUTE,
        description="thermodynamics: states of real fluids and ideal gases",
        differences=True),
    "humid air": Preset(
        _HUMID_AIR, _PROCESSES, "kSI", {"SI": "degC", "kSI": "degC", "USCS": "degF"},
        overrides={("USCS", "Vdot"): "ft^3/min"},
        description="psychrometrics: humid air and water",
        differences=True),
    "fluids": Preset(
        _FLUIDS, {}, "SI", _ABSOLUTE,
        settings={"display.latex_post_rules": _FLUIDS_POST_RULES,
                  # fluid mechanics writes V for a velocity and a script V for a volume
                  "nomenclature": {"velocity": {"symbol": "Vel", "latex": "V"},
                                   "volume": {"symbol": "Vol", "latex": "\\mathcal{V}"}}},
        description="fluid mechanics"),
    "heat transfer": Preset(
        _FLUIDS, {}, "SI", _ABSOLUTE,
        description="heat transfer: solids and fluid properties"),
    "dynamics": Preset(
        _DYNAMICS, {}, "SI", _ABSOLUTE,
        settings={
            # v is a velocity here, not a specific volume
            "nomenclature": {"velocity": "v"},
            # a vector is the sum of its components along i, j and k
            "display.vector_form": "ijk",
            # a coordinate can be negative
            "solver.positive_lengths": False},
        description="dynamics: the motion of particles, bodies and machines",
        differences=True,
        names={
            # coordinates: x isn't a quality here, nor y a mole fraction
            "x": "length", "y": "length", "z": "length",
            # a height, a diameter, a length, a radius and a radius of curvature
            "h": "length", "d": "length", "L": "length", "R": "length", "rho": "length",
            # the coordinates' rates, as the derivative of an equation names them
            "xdot": "velocity", "ydot": "velocity", "zdot": "velocity",
            "xddot": "acceleration", "yddot": "acceleration", "zddot": "acceleration"},
        relative=True,
        # x, y, h, m, k, rho and T are a notebook's own: a coordinate, a height, a radius of curvature
        own_names=True),
}

#: Every column a preset uses, and its kind in the first preset that has it.
#: ``from kilojoule.symbols import *`` binds them all, so a notebook's names
#: don't depend on its preset.
#: Columns every states table has but no preset shows until they get a
#: value: a species' partial pressure and molar h, s and g, which fix()
#: fills in a mixture state's species rows
SPECIES_COLUMNS = {
    "p_i": "pressure",  # partial pressure, p_i[2, 'CO2']
    "h_molar": "molar specific energy",
    "s_molar": "molar specific entropy",
    "g_molar": "molar specific energy",  # Gibbs function
}

#: Other columns every states table has but no preset shows: the Gibbs
#: function per unit mass, g = h - T s
UNSHOWN_COLUMNS = {
    "g": "specific energy",
}

#: Columns ``from kilojoule.symbols import *`` doesn't bind: a notebook's
#: ``g`` is gravity, which re-running the import cell would replace. The
#: column is ``kj.g``, and ``g[2] = …`` in a ``%%kilojoule`` cell binds it
#: (``Delta_g`` is bound).
UNEXPORTED_COLUMNS = frozenset({"g"})

COLUMNS = {}
for _preset in PRESETS.values():
    for _name, _kind in _preset.columns.items():
        if _name not in PRESET_ONLY_COLUMNS:
            COLUMNS.setdefault(_name, _kind)
for _name, _kind in [*SPECIES_COLUMNS.items(), *UNSHOWN_COLUMNS.items()]:
    COLUMNS.setdefault(_name, _kind)

#: Every column of the processes table, as `COLUMNS`
PROCESS_COLUMNS = dict(_PROCESSES)

#: The ``Delta_`` columns of :data:`PRESET_ONLY_COLUMNS`: an elapsed time,
#: a displacement. They have names only under their preset too.
PRESET_ONLY_DIFFERENCES = [f"Delta_{name}" for name in PRESET_ONLY_COLUMNS]

#: States columns for a substance's constants, which have no ``Delta_``
#: column: their change over a process is noise, or zero
CONSTANT_PROPERTIES = frozenset({"M", "R", "c_v", "c_p"})

#: The processes table's ``Delta_`` columns: the change over a process in
#: each states column with units, other than the constants
DIFFERENCE_COLUMNS = [
    f"Delta_{name}"
    for name, kind in COLUMNS.items()
    if kind != "dimensionless" and name not in CONSTANT_PROPERTIES and name != "p_i"
]

#: Kinds of states columns that add over a process's streams: amounts,
#: volumes and exergies. A process with several inlets or outlets gets
#: Σ out − Σ in in their ``Delta_`` columns, and none in the others'.
EXTENSIVE_KINDS = frozenset({
    "mass", "mass flow rate", "amount", "volume", "volumetric flow rate", "energy", "power",
    "mass, dry air", "mass, water", "mass flow rate, dry air", "mass flow rate, water",
})


@dataclass(frozen=True)
class Flow:
    """A processes column worked out from its states' values, each
    weighted by the state's own amount"""

    source: str  # the states column weighted: "h"
    basis: str  # "amount" (m, or N·M) or "rate" (mdot)
    side: str  # "net" (Σ out − Σ in), "in" or "out"
    kind: str  # kind of quantity, for its units


#: The processes table's flow-weighted columns: the change over a
#: process, Σ out − Σ in, with each state's value weighted by its own
#: amount, and the enthalpy flowing in and out. Filled, as the
#: ``Delta_`` columns are, when every state has the amount and the value.
FLOW_COLUMNS = {
    "Delta_U": Flow("u", "amount", "net", "energy"),
    "Delta_H": Flow("h", "amount", "net", "energy"),
    "Delta_S": Flow("s", "amount", "net", "entropy"),
    "Delta_G": Flow("g", "amount", "net", "energy"),
    "Delta_Udot": Flow("u", "rate", "net", "heat transfer rate"),
    "Delta_Hdot": Flow("h", "rate", "net", "heat transfer rate"),
    "Delta_Sdot": Flow("s", "rate", "net", "entropy rate"),
    "Delta_Gdot": Flow("g", "rate", "net", "heat transfer rate"),
    "H_in": Flow("h", "amount", "in", "energy"),
    "H_out": Flow("h", "amount", "out", "energy"),
    "Hdot_in": Flow("h", "rate", "in", "heat transfer rate"),
    "Hdot_out": Flow("h", "rate", "out", "heat transfer rate"),
}


#: The full name of each table column: the name kiloJoule defines it
#: under. Its short name is the nomenclature's symbol for the full name
#: (:mod:`kilojoule.nomenclature`), and both are names for one column:
#: ``kj.temperature is kj.T``. The keys are the columns' own keys in the
#: tables, which are kiloJoule's default short names.
FULL_NAMES = {
    "T": "temperature",
    "p": "pressure",
    "v": "specific_volume",
    "u": "specific_internal_energy",
    "h": "specific_enthalpy",
    "s": "specific_entropy",
    "x": "quality",
    "m": "mass",
    "mdot": "mass_flow_rate",
    "Vol": "volume",
    "Vdot": "volumetric_flow_rate",
    "Vel": "velocity",
    "X": "exergy",
    "Xdot": "exergy_rate",
    "phi": "specific_exergy",
    "psi": "specific_flow_exergy",
    "y": "mole_fraction",
    "mf": "mass_fraction",
    "M": "molar_mass",
    "N": "amount",
    "R": "specific_gas_constant",
    "c_v": "isochoric_specific_heat",
    "c_p": "isobaric_specific_heat",
    "gamma": "heat_capacity_ratio",
    "density": "density",
    "m_a": "dry_air_mass",
    "m_w": "water_mass",
    "mdot_a": "dry_air_mass_flow_rate",
    "mdot_w": "water_mass_flow_rate",
    "k": "thermal_conductivity",
    "T_wb": "wet_bulb_temperature",
    "T_dp": "dew_point_temperature",
    "p_w": "water_vapor_pressure",
    "rel_hum": "relative_humidity",
    "omega": "humidity_ratio",
    "p_i": "partial_pressure",
    "h_molar": "molar_enthalpy",
    "s_molar": "molar_entropy",
    "g_molar": "molar_gibbs_energy",
    "g": "specific_gibbs_energy",
    # dynamics: each is its own key
    **{name: name for name in PRESET_ONLY_COLUMNS},
    **{name: name for name in PRESET_ONLY_DIFFERENCES},
    # the processes table
    "q": "specific_heat_transfer",
    "w": "specific_work",
    "Q": "heat_transfer",
    "W": "work",
    "Qdot": "heat_transfer_rate",
    "Wdot": "power",
    # flow-weighted, over a process's streams
    "Delta_U": "Delta_internal_energy",
    "Delta_H": "Delta_enthalpy",
    "Delta_S": "Delta_entropy",
    "Delta_G": "Delta_gibbs_energy",
    "Delta_Udot": "Delta_internal_energy_rate",
    "Delta_Hdot": "Delta_enthalpy_rate",
    "Delta_Sdot": "Delta_entropy_rate",
    "Delta_Gdot": "Delta_gibbs_energy_rate",
    "H_in": "enthalpy_in",
    "H_out": "enthalpy_out",
    "Hdot_in": "enthalpy_rate_in",
    "Hdot_out": "enthalpy_rate_out",
}
# the change over a process in a states column: Delta_ and its full name
FULL_NAMES.update({
    name: "Delta_" + FULL_NAMES[name[len("Delta_"):]]
    for name in DIFFERENCE_COLUMNS if name[len("Delta_"):] in FULL_NAMES
})


def full_names(exported: bool = True) -> list[str]:
    """Every column's full name, in the tables' order

    :param exported: leave out the ones ``from kilojoule.symbols import *``
        doesn't bind (Default value = True; none today: a full name is
        never a name a notebook uses for something else)
    """
    return [FULL_NAMES[key] for key in [*COLUMNS, *PROCESS_COLUMNS, *DIFFERENCE_COLUMNS,
                                        *FLOW_COLUMNS] if key in FULL_NAMES]


def short_name(full: str) -> str:
    """The short name of a column's full name, by the nomenclature:
    ``"T"`` for ``"temperature"``, ``"Delta_h"`` for
    ``"Delta_specific_enthalpy"``, ``"H_in"`` for ``"enthalpy_in"``; or
    ``None`` where the nomenclature has no symbol for it"""
    from . import nomenclature

    if full.startswith("Delta_"):
        rest = short_name(full[len("Delta_"):])
        return None if rest is None else "Delta_" + rest
    found = nomenclature.match(full)
    if found is None or found[0] not in nomenclature._entries:
        return None
    start, short, _ = found
    return short + full[len(start):]


def short_names(full: str) -> list[str]:
    """Every short name of a column's full name: its symbol's
    (:func:`short_name`), then one for each alias the nomenclature gives
    the full name it starts with (``"P"`` and ``"Delta_P"`` for an alias
    ``P`` of ``pressure``)"""
    from . import nomenclature

    if full.startswith("Delta_"):
        return ["Delta_" + rest for rest in short_names(full[len("Delta_"):])]
    found = nomenclature.match(full)
    if found is None or found[0] not in nomenclature._entries:
        return []
    start = found[0]
    return [short + full[len(start):] for short in nomenclature.short_names(start)]


def _table_names(table):
    """The names `table`'s columns answer to besides their keys: each
    full name, and each short name the nomenclature gives one, its
    symbol and its aliases. A short name that stands for two columns
    (``phi``: the specific exergy and the relative humidity) is the one
    a course's nomenclature changed, else the one it's the symbol of,
    else the one the table shows, else the first."""
    from . import nomenclature

    names, claims = {}, {}
    states = getattr(table, "states_table", None)
    if states is None:
        states = table
    for key in table.dict:
        full = FULL_NAMES.get(key)
        if full is None:
            continue
        source = key[len("Delta_"):] if key.startswith("Delta_") else key
        if source in PRESET_ONLY_COLUMNS and source not in states._shown:
            continue  # a name of its preset alone
        names[full] = key
        base = full[len("Delta_"):] if full.startswith("Delta_") else full
        found = nomenclature.match(base)
        changed = found is not None and nomenclature.DEFAULTS.get(found[0]) \
            != nomenclature._entries.get(found[0])
        # a change over a process is shown with the states column it's the change in
        shown = key in table._shown or (source != key and source in states._shown)
        for position, short in enumerate(short_names(full)):
            if short != full:
                claims.setdefault(short, []).append(
                    (not changed, position > 0, not shown, key))
    for short, candidates in claims.items():
        if short not in names:  # a full name keeps its own column
            names[short] = min(candidates, key=lambda c: c[:3])[3]
    return names


# names bind_names() added to the package and to kilojoule.symbols, which
# it takes away again when the nomenclature drops them
_added = set()


def bind_names(namespace: dict[str, Any] | None = None) -> tuple[list, list]:
    """Make every column's full name and its short name, by the
    nomenclature in effect, names for the column: on the package
    (``kj.rho is kj.density``), in :mod:`kilojoule.symbols`, in the
    tables (``states[1, "rho"]``), and in `namespace`

    A name that is something else of kiloJoule's (``kj.d``, the math
    ``e``) is left alone. In `namespace`, the notebook's, a name is bound
    only where it has none yet or is one of the tables' columns, so a
    value the notebook gave a name is never replaced. The derivative
    ``d`` that :mod:`kilojoule.symbols` gives makes way for a column the
    nomenclature names ``d``: ``d(...)`` is the derivative in a
    ``%%kilojoule`` cell all the same.

    :param namespace: the notebook's names (Default value = None: none)
    :returns: ``(bound, kept)``: the names bound in `namespace` that
        weren't this column before, and the ones left alone
    """
    import sys

    import kilojoule
    from .organization import Column

    tables = [getattr(kilojoule, "states", None), getattr(kilojoule, "processes", None)]
    if None in tables:
        return [], []  # still importing
    symbols = sys.modules.get("kilojoule.symbols")
    if symbols is not None and not hasattr(symbols, "__all__"):
        symbols = None  # still importing
    columns = {id(column) for table in tables for column in table.dict.values()}

    def ours(value):
        return isinstance(value, Column) and id(value) in columns

    derivative = getattr(kilojoule, "d", None)

    from . import organization

    # left_out: under a preset that keeps to its own names, the names of the columns it doesn't show
    bindings, left_out = {}, set()
    for table in tables:
        names = _table_names(table)
        table.dict.names = names
        for name, key in names.items():
            if name not in bindings:
                # by its own key: table.dict[name] follows the names just set
                bindings[name] = dict.__getitem__(table.dict, key)
                if leaves_out(key, table):
                    left_out.add(name)
    # a process's entry is written with an arrow under any of its names
    organization.process_symbols.update(tables[1].dict.names)
    for module in (kilojoule, symbols):
        if module is None:
            continue
        for name in list(_added - set(bindings)):
            if not ours(vars(module).get(name)):
                continue
            if module is symbols and name == "d":
                symbols.d = derivative
                continue
            delattr(module, name)
            if module is symbols and name in symbols.__all__:
                symbols.__all__.remove(name)
        for name, column in bindings.items():
            if module is symbols and name in UNEXPORTED_COLUMNS:
                continue
            existing = vars(module).get(name)
            if existing is None or (module is symbols and existing is derivative):
                _added.add(name)
            elif not ours(existing):
                continue
            setattr(module, name, column)
            if module is symbols and name not in symbols.__all__:
                symbols.__all__.append(name)
    _added.intersection_update(bindings)
    bound, kept = [], []
    if namespace is not None and any(ours(value) for value in list(namespace.values())):
        # such a name is the notebook's own: x is a coordinate under dynamics, free to be an unknown
        for name in left_out:
            if ours(namespace.get(name)):
                del namespace[name]
        # a name of another preset's alone (dynamics' t, a, alpha) is the notebook's own again
        for name in _preset_only_names() - set(bindings):
            if ours(namespace.get(name)):
                del namespace[name]
        if "d" not in bindings and ours(namespace.get("d")):
            namespace["d"] = derivative
        for name, column in bindings.items():
            if name in UNEXPORTED_COLUMNS or name in left_out:
                continue
            existing = namespace.get(name)
            if existing is column:
                continue
            if existing is None or existing is derivative or ours(existing):
                namespace[name] = column
                bound.append(name)
            else:
                kept.append(name)
    return bound, kept


def name_kinds() -> dict:
    """The kinds of undefined names that the presets in use give, beside
    their columns: ``{"x": "length"}`` under ``"dynamics"``, where an
    undefined ``x_B`` is a coordinate. A preset is in use while the
    states table shows all its columns."""
    import kilojoule

    states = getattr(kilojoule, "states", None)
    if states is None:
        return {}
    kinds = {}
    for preset in PRESETS.values():
        if preset.names and all(column in states._shown for column in preset.columns):
            kinds.update(preset.names)
    return kinds


def leaves_out(key: str, table: Any = None) -> bool:
    """Whether the column `key` is one that the preset in use leaves to the
    notebook: under ``"dynamics"`` the quality's ``x`` and the enthalpy's
    ``h`` are no columns' names, so they are free for a coordinate and a
    height, as values or as unknowns. Only a preset that keeps to its own
    names does this, and only for a column the tables don't show.

    :param key: the column's key in its table
    :param table: the table the column is in (Default value = None: the states table)
    """
    import kilojoule

    states = getattr(kilojoule, "states", None)
    if states is None or not any(preset.own_names and all(column in states._shown for column in preset.columns)
                                 for preset in PRESETS.values()):
        return False
    table = states if table is None else table
    source = key[len("Delta_"):] if key.startswith("Delta_") else key
    return not (key in table._shown or (source != key and source in states._shown))


def kind_units(kind: str) -> str:
    """The units of a kind of quantity (``"length"``) in the unit system
    set up"""
    return _UNITS[params["units.system"] or "SI"][kind]


def _preset_only_names() -> set:
    """Every name the columns of :data:`PRESET_ONLY_COLUMNS` and their
    ``Delta_`` columns have under their preset: full names and symbols"""
    names = set()
    for key in [*PRESET_ONLY_COLUMNS, *PRESET_ONLY_DIFFERENCES]:
        names.add(key)
        names.update(short_names(key))
    return names


def _notebook_namespace(depth=2):
    """The names of the notebook that called ``setup()``: IPython's, or
    the calling module's"""
    import sys

    try:
        from IPython import get_ipython

        shell = get_ipython()
    except Exception:
        shell = None
    if shell is not None:
        return shell.user_ns
    try:
        return sys._getframe(depth).f_globals
    except ValueError:
        return None


def _units_for(preset, system, T, column, kind):
    if (system, column) in preset.overrides:
        return preset.overrides[system, column]
    if kind == "temperature":
        return T
    if kind == "dimensionless":
        return ""
    return _UNITS[system][kind]


def make_states() -> QuantityTable:
    """The ``states`` table that ``import kilojoule`` creates, with
    every column, and the thermo preset's columns shown, in kSI units
    with T in K, as ``kilojoule.templates.default`` had"""
    from .organization import QuantityTable

    table = QuantityTable(unit_system="kSI")
    for name in [*COLUMNS, *PRESET_ONLY_COLUMNS]:
        table.add_property(name, units="").full_name = FULL_NAMES.get(name)
    configure_states(table, "thermo", "kSI", "K")
    return table


def make_processes(states: QuantityTable) -> ProcessTable:
    """The ``processes`` table that ``import kilojoule`` creates, with
    every column, and the thermo preset's columns shown, in kSI units


    :param states: the ``states`` table, where its processes' states are
    """
    from .organization import ProcessTable

    table = ProcessTable(states=states, unit_system="kSI")
    for name in [*PROCESS_COLUMNS, *DIFFERENCE_COLUMNS, *PRESET_ONLY_DIFFERENCES, *FLOW_COLUMNS]:
        table.add_property(name, units="").full_name = FULL_NAMES.get(name)
    configure_processes(table, "thermo", "kSI", "K")
    return table


def process_units(column: str, unit_system: str) -> str:
    """The units of process column `column` (``"q"``, ``"Qdot_in"``,
    by its first part) in a property module's unit system (``"kSI_C"``),
    or ``None`` if it isn't one of :data:`PROCESS_COLUMNS`"""
    kind = PROCESS_COLUMNS.get(column) or PROCESS_COLUMNS.get(column.split("_")[0])
    system = str(unit_system).split("_")[0]
    if kind is None or system not in _UNITS:
        return None
    return _UNITS[system][kind]


def configure_processes(table: ProcessTable, preset_name: str, system: str, T: str) -> None:
    """Empty `table`, and give it the preset's process columns in
    `system`'s units, as :func:`configure_states` does for states"""
    from .organization import DifferenceColumn, FlowColumn, _difference_units

    preset = PRESETS[preset_name]
    table.clear()
    table.differences = preset.differences
    for name, column in table.dict.items():
        if isinstance(column, FlowColumn):
            column.unit_system = legacy_unit_system(system, T)
            column.set_units(_units_for(preset, system, T, name, column.flow.kind))
            continue
        if isinstance(column, DifferenceColumn):
            # in the units of its states column, as configure_states left it
            states = table.states_table
            if states is not None and states.dict.own(column.source) is not None:
                column.unit_system = legacy_unit_system(system, T)
                column.set_units(_difference_units(states.dict.own(column.source)))
            continue
        kind = preset.processes.get(name, PROCESS_COLUMNS.get(name))
        if kind is None:
            continue  # the path, or a column the notebook added
        column.unit_system = legacy_unit_system(system, T)
        column.set_units(_units_for(preset, system, T, name, kind))
    table._shown[:] = [name for name in preset.processes if name in table.dict]
    table._removed.clear()
    table.unit_system = legacy_unit_system(system, T)


def configure_states(table: QuantityTable, preset_name: str, system: str, T: str) -> None:
    """Empty `table` and give it the preset's columns, in `system`'s
    units with temperatures in `T`. Every column stays in the table, so
    a column outside the preset appears once it gets a value."""
    preset = PRESETS[preset_name]
    for name, column in table.dict.items():
        column.dict.clear()
        column.relative = preset.relative and name in preset.columns
        kind = preset.columns.get(name, COLUMNS.get(name, PRESET_ONLY_COLUMNS.get(name)))
        if kind is None:
            continue  # a column the notebook added itself; keep its units
        column.unit_system = legacy_unit_system(system, T)
        column.set_units(_units_for(preset, system, T, name, kind))
    table._shown[:] = [name for name in preset.columns if name in table.dict]
    table._removed.clear()
    table.unit_system = legacy_unit_system(system, T)
    table.property_source = None
    table._clear_species()


# ----------------------------------------------------------------- setup


def _choose(value, choices, what):
    if value in choices:
        return value
    close = difflib.get_close_matches(str(value), list(choices), n=1, cutoff=0.5)
    hint = f" Did you mean {close[0]!r}?" if close else ""
    raise ParameterError(
        f"{value!r} isn't a {what}. The choices are {', '.join(repr(c) for c in choices)}.{hint}")


def _temperature(value, system):
    value = _TEMPERATURE_ALIASES.get(value, value)
    allowed = _TEMPERATURES[system]
    if value not in allowed:
        raise ParameterError(
            f"T={value!r} doesn't go with {system} units; use "
            f"{' or '.join(repr(a) for a in allowed)}.")
    return value


_PROFILE_KEYS = ("preset", "units", "convention", "textbook", "display", "styles", "names",
                 "nomenclature", "matplotlib", "aliases", "properties", "solver", "optimize", "uncertainty",
                 "devices",
                 # read by kilojoule.assignments.export_worksheet, not setup()
                 "worksheet")


def _profile_settings(name, config):
    """(preset, units, T, settings, file) from the profile `name`"""
    definition, path = find_definition("profiles", name, config=config)
    if not isinstance(definition, dict):
        raise ParameterError(f"The profile {name!r} in {path} must be a table, [profiles.{name}]")
    unknown = [key for key in definition if key not in _PROFILE_KEYS]
    if unknown:
        raise ParameterError(
            f"The profile {name!r} in {path} has {', '.join(map(repr, unknown))}, which a "
            f"profile can't set. It can set {', '.join(_PROFILE_KEYS)}.")
    preset = definition.get("preset")
    units = definition.get("units", {})
    if isinstance(units, str):
        units = {"system": units}
    if not isinstance(units, dict) or set(units) - {"system", "T"}:
        raise ParameterError(f"units in the profile {name!r} ({path}) takes system and T, "
                             f"e.g. units = {{ system = \"kSI\", T = \"degC\" }}")
    settings = {}
    for section in ("display", "styles", "properties", "solver", "optimize", "uncertainty", "devices"):
        for key, value in definition.get(section, {}).items():
            settings[f"{section}.{key}"] = value
    for section in ("names", "nomenclature", "matplotlib"):
        if section in definition:
            settings[section] = definition[section]
    if "aliases" in definition:
        settings["properties.aliases"] = definition["aliases"]
    if "convention" in definition:
        settings["properties.convention"] = _convention(definition["convention"], config).name
    if "textbook" in definition:  # textbook = "bergman7", or a list
        try:
            settings["formulas.textbooks"] = _textbooks(definition["textbook"])
        except ParameterError as error:
            raise ParameterError(f"profile {name!r} ({path}): textbook: {error}") from None
    for key in settings:
        try:
            params._locate(key)
        except ParameterError as error:
            raise ParameterError(f"profile {name!r} ({path}): {error}") from None
    return preset, units.get("system"), units.get("T"), settings, path


def _convention(name, config):
    """The convention `name`, read from the settings files (with
    `config`) and kept for the property objects created afterwards"""
    from . import conventions

    try:
        convention = conventions.load(name, config) if isinstance(name, str) else conventions.get(name)
    except conventions.ConventionError as error:
        raise ParameterError(str(error)) from None
    conventions.remember(convention)
    return convention


def setup(preset: str | None = None, *, units: str | None = None, T: str | None = None,
          profile: str | None = None, config: str | Path | None = None, convention: str | None = None,
          textbook: str | list[str] | None = None, aliases: dict[str, str | None] | None = None,
          nomenclature: dict[str, str | list | dict] | None = None,
          display: dict | None = None, styles: dict | None = None, names: dict[str, str] | None = None,
          matplotlib: dict | None = None, solver: dict | None = None, optimize: dict | None = None,
          uncertainty: dict | None = None, devices: dict | None = None, quiet: bool = False) -> None:
    """Set up a notebook: its subject, its units and its settings

    ::

        import kilojoule as kj
        from kilojoule.symbols import *
        kj.setup("thermo", units="kSI", T="degC")
        kj.setup("humid air", units="USCS")        # T in degF, the preset's own
        kj.setup("thermo", profile="me321")        # a course's profile
        kj.setup("thermo", convention="formation") # h with the enthalpy of formation
        kj.setup("heat transfer", textbook="bergman7")  # formulas cite the course's textbook

    It starts from kiloJoule's own settings every time, plus the display
    settings of your own ``kilojoule.toml``, so deleting an argument and
    running the cell again takes effect. The ``states`` and ``processes``
    tables are emptied, and so is the record of sources that
    ``kj.Sources()`` lists. It prints one line saying what it set up.

    :param preset: the subject: ``"thermo"``, ``"humid air"``,
        ``"fluids"``, ``"heat transfer"`` or ``"dynamics"``. It chooses
        the tables' columns, and the units used when you don't give them
    :param units: the unit system: ``"SI"``, ``"kSI"`` (kPa, kJ) or
        ``"USCS"`` (default: the profile's, or the preset's)
    :param T: the unit temperatures are shown in: ``"K"`` or ``"degC"``
        with SI and kSI, ``"degR"`` or ``"degF"`` with USCS (default: the
        profile's, or the preset's)
    :param profile: a course's settings, by the name a ``kilojoule.toml``
        gives them under ``[profiles.<name>]``. kiloJoule looks in the
        notebook's folder and the folders above it, in your own settings
        file, and in `config`. If none defines the profile, it warns,
        says where it looked, and goes on with the preset's own settings
    :param config: a settings file to look in for the profile or the
        convention
    :param convention: where enthalpy and entropy are zero:
        ``"standard"``, ``"formation"``, ``"legacy"``, or one a
        ``kilojoule.toml`` defines (default: the profile's, or
        ``"standard"``)
    :param textbook: the textbook whose equation numbers formulas cite,
        by its name in the formula set ``textbooks`` (``"bergman7"``), or
        a list of them (default: the profile's, or none)
    :param aliases: property shortcuts to change, such as
        ``{"conductivity": "electrical_conductivity"}``; ``None`` as a
        value removes one
    :param nomenclature: the symbols to change from the course's and
        kiloJoule's, each full name with its short name, such as
        ``{"heat_capacity_ratio": "k", "thermal_conductivity": "kappa"}``.
        A value can be a list, the symbol and then aliases, or a dict
        with ``symbol``, ``aliases`` and ``latex``
    :param display: display settings, such as
        ``{"significant_figures": 4}``
    :param styles: how unknowns, found values and results are marked,
        such as ``{"unknown": {"color": "blue", "decoration": "boxed"}}``
    :param names: the symbol a name is shown as, in LaTeX, such as
        ``{"eff": r"\\varepsilon"}``
    :param matplotlib: Matplotlib ``rcParams`` for the notebook's plots
    :param solver: the solver's settings: ``{"enabled": True}`` solves
        each ``%%kilojoule`` cell's equations for its unknowns
    :param optimize: the optimizer's settings, such as
        ``{"grid_points": 41}``
    :param uncertainty: how uncertainty is followed: ``{"typed": "exact"}``
        gives a typed number none, ``{"properties": False}`` a property
        value none, and ``{"track": False}`` turns it all off. Whether
        it's shown is in the display's show letters, the u after the r:
        ``display={"show": "SNr"}`` hides it
    :param devices: how the devices of ``kj.devices`` work:
        ``{"incompressible": True}`` has every pump take its liquid as
        incompressible
    :param quiet: ``True`` leaves out the line it prints
    :raises ParameterError: for a preset, a unit, a profile or a setting
        kiloJoule doesn't know. Nothing is changed then
    """
    import kilojoule

    profile_preset = profile_system = profile_T = None
    profile_settings, profile_path = {}, None
    if profile is not None:
        try:
            profile_preset, profile_system, profile_T, profile_settings, profile_path = (
                _profile_settings(profile, config))
        except DefinitionNotFound as missing:
            # e.g. a notebook copied away from its course's kilojoule.toml:
            # say so, and go on with the defaults (a profile found but wrong
            # still raises)
            import warnings

            from .common import ProfileNotFoundWarning

            warnings.warn(f"{missing} Going on with the preset's defaults instead.",
                          ProfileNotFoundWarning, stacklevel=2)
            profile_path = None
    elif config is not None and convention is None:
        raise ParameterError("config= names a file to find a profile or convention in; "
                             "give profile= or convention= too")
    name = preset if preset is not None else profile_preset
    if name is None:
        raise ParameterError(
            "setup() needs a preset: " + ", ".join(repr(p) for p in PRESETS)
            + ', e.g. setup("thermo", units="kSI", T="degC")')
    name = _choose(name, PRESETS, "preset")
    chosen = PRESETS[name]
    system = _choose(units or profile_system or chosen.units, SYSTEMS, "unit system")
    temperature = _temperature(T or profile_T or chosen.temperature[system], system)

    arguments = {}
    if aliases is not None:
        if not isinstance(aliases, dict):
            raise ParameterError(f"aliases= takes a dict of shortcut: full name, not {aliases!r}")
        arguments["properties.aliases"] = aliases
    for section, values in (("display", display), ("styles", styles), ("names", names),
                            ("nomenclature", nomenclature), ("matplotlib", matplotlib),
                            ("solver", solver), ("optimize", optimize), ("uncertainty", uncertainty),
                            ("devices", devices)):
        if values is None:
            continue
        if not isinstance(values, dict):
            raise ParameterError(f"{section}= takes a dict, not {values!r}")
        if section in ("display", "styles", "solver", "optimize", "uncertainty", "devices"):
            arguments.update({f"{section}.{k}": v for k, v in values.items()})
        else:
            arguments[section] = values
    if convention is not None:
        arguments["properties.convention"] = _convention(convention, config).name
    if textbook is not None:
        arguments["formulas.textbooks"] = _textbooks(textbook)
    for key in arguments:
        params._locate(key)

    from . import nomenclature as _nomenclature

    course_nomenclature = _nomenclature.from_files(config=config)
    saved = params._snapshot()
    try:
        user_file = params.reset()
        params.update(chosen.settings)
        baseline = dict(_nomenclature._entries)  # kiloJoule's, the user's own and the preset's
        for entries, _ in course_nomenclature:
            params.update({"nomenclature": entries})
        params.update(profile_settings)
        params.update(arguments)
        params.update({"units.system": system, "units.T": temperature})
    except Exception:
        params._restore(saved)
        raise
    configure_states(kilojoule.states, name, system, temperature)
    configure_processes(kilojoule.processes, name, system, temperature)
    # after the tables: a symbol two columns share goes to the one shown
    _, kept = bind_names(_notebook_namespace())
    from kilojoule.references import _sources

    _sources.clear()  # kj.Sources() lists what this run uses
    from ._showcalc import labels, unknowns

    unknowns.reset()
    labels.reset()  # equation numbers start again from 1

    if not quiet:
        print(_summary(name, system, temperature, profile, profile_path, user_file,
                       _nomenclature_note(baseline, [path for _, path in course_nomenclature],
                                          kept)))


def _textbooks(textbook):
    """The books `textbook` names, checked against the formula set
    ``textbooks`` (the built-in books and a course's own)"""
    from ._params import _parameters
    from .formulas._sets import library

    books = _parameters()["formulas.textbooks"].check(textbook)
    known = library.sets()["textbooks"].subsets if "textbooks" in library.sets() else {}
    for book in books:
        if book not in known:
            hint = difflib.get_close_matches(book, known, n=1)
            raise ParameterError(
                f"there's no textbook {book!r}" + (f"; did you mean {hint[0]!r}?" if hint else "")
                + f" Textbooks: {', '.join(known) or 'none'}. A course's own goes in "
                "formulas/textbooks/<name>/ beside a kilojoule.toml (see the formulas guide).")
    return books


def _convention_note():
    """How setup()'s line names the convention: nothing for the default"""
    from . import conventions

    name = params["properties.convention"]
    if name == "standard":
        return None
    convention = conventions.get(name)
    where = f" from {_short(convention.path)}" if convention.path else ""
    return f"convention {name!r}{where}"


def _nomenclature_note(baseline, files, kept):
    """How setup()'s line tells what the course's files, the profile and
    the arguments changed in the nomenclature: nothing if nothing"""
    from . import nomenclature

    now = nomenclature._entries
    changed = [name for name, value in now.items() if baseline.get(name) != value]
    removed = [name for name in baseline if name not in now]
    if not changed and not removed:
        return None
    notes = [f"{', '.join(nomenclature.short_names(name))} = {name}" for name in changed]
    notes += [f"no symbol for {name}" for name in removed]
    text = "nomenclature: " + ", ".join(notes)
    if files:
        text += " (from " + ", ".join(_short(path) for path in files) + ")"
    shorts = {short for name in changed for short in nomenclature.short_names(name)}
    own = sorted(name for name in kept if name in shorts)
    if own:
        text += f"; {', '.join(own)} in the notebook {'keep their' if len(own) > 1 else 'keeps its'} " \
                f"own value{'s' if len(own) > 1 else ''}"
    return text


def _summary(name, system, T, profile, profile_path, user_file, nomenclature_note=None):
    from kilojoule.units import ureg

    symbol = {"K": "K", "degC": "°C", "degF": "°F", "degR": "°R"}[T]
    # a preset with no temperature among its columns has no unit for one to name
    shown = f", T in {symbol}" if "T" in PRESETS[name].columns else ""
    parts = [f"kiloJoule set up for {name}: {system} units{shown}, states and processes tables empty"]
    if profile and profile_path:
        parts.append(f"profile {profile!r} from {_short(profile_path)}")
    elif profile:
        parts.append(f"profile {profile!r} not found, so the preset's defaults")
    if user_file:
        parts.append(f"your display settings from {_short(user_file)}")
    note = _convention_note()
    if note:
        parts.append(note)
    books = params["formulas.textbooks"]
    if books:
        parts.append(f"equation numbers from {', '.join(books)}")
    shortcuts = params["properties.aliases"]
    from kilojoule import aliases

    changed = {k: v for k, v in shortcuts.items() if aliases.DEFAULTS.get(k) != v}
    removed = [k for k in aliases.DEFAULTS if k not in shortcuts]
    notes = [f"{k} = {v}" for k, v in changed.items()] + [f"no {k}" for k in removed]
    if notes:
        parts.append("shortcuts: " + ", ".join(notes))
    if nomenclature_note:
        parts.append(nomenclature_note)
    return "; ".join(parts) + "."


def _short(path):
    """A settings file's path for setup()'s line, which an exported notebook
    shows, so it doesn't name the user's folders: relative to the working
    folder (``../../kilojoule.toml`` for a course's), unless that climbs more
    than three folders or crosses drives, then from the home folder
    (``~/...``)"""
    import os

    path = Path(path)
    try:
        relative = Path(os.path.relpath(path)).as_posix()
    except ValueError:  # on another drive
        relative = None
    try:
        home = "~/" + path.relative_to(Path.home()).as_posix()
    except ValueError:
        home = None
    if relative and (relative.count("../") <= 3 or not home):
        return relative
    return home or str(path)
