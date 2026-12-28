"""
    _shim
    ~~~~~
    What the old template modules do since ``setup()`` replaced them
    (feature 9, D11): each warns with the lines that replace its
    import, runs that ``setup()``, and gives the names
    a template gave: every name ``from kilojoule.symbols import *``
    gives, the functions and objects ``from kilojoule import *`` gave
    before D56 (``setup``, ``states``, ``Summary``, ...), ``kj`` for the
    new form, and the few the template gave that kilojoule no longer
    exports. They go at kiloJoule 1.0.

    A template module is these two lines::

        from kilojoule.templates._shim import load
        __all__ = load(globals())
"""

from __future__ import annotations

import importlib
import itertools
import os
import warnings
from pathlib import Path

import numpy as np

import kilojoule
from kilojoule import _lazy, symbols
from kilojoule.common import KilojouleDeprecationWarning
from kilojoule.migrate import TEMPLATES, setup_call
from typing import Any

# warnings point at the line that imported the template, past kiloJoule's
# own modules and the import machinery
_SKIP = ("<frozen importlib", os.path.dirname(importlib.__file__), str(Path(__file__).parents[1]))

# the humid-air templates' property objects, in the units they had
_HUMID_AIR_UNITS = {
    "templates.humidair_default": ("kSI_C", "SI_C"),  # humidair, water
    "templates.humidair_USCS_F": ("USCS_F", "USCS_F"),
}


#: what ``from kilojoule import *`` gave before D56 besides the names
#: ``from kilojoule.symbols import *`` gives now
_BEFORE_D56 = (
    "setup", "params", "Style", "realfluid", "idealgas", "humidair", "solid", "constants",
    "ureg", "Summary", "Equation", "formulas", "Formula", "Text", "Design", "maximize",
    "minimize", "target", "tradeoff", "Calculations", "set_latex", "QuantityTable",
    "ProcessTable", "check_solutions", "store_solutions", "name_and_date",
    "states", "processes",
)


def _other_packages():
    """What ``from kilojoule import *`` gave before D56 that was never
    kiloJoule's: a notebook now imports these itself, and there is no
    ``kj.np``, ``kj.plt`` or ``kj.Image``"""
    from IPython.display import Image

    return {"Image": Image, "np": np, "plt": _lazy.pyplot}


def _bisect(*args, **kwargs):
    """`scipy.optimize.bisect`, imported on first use"""
    from scipy.optimize import bisect

    return bisect(*args, **kwargs)


def _extras(template, preset):
    """The names `template` gave that ``from kilojoule import *`` doesn't,
    or gives with another meaning"""
    from kilojoule.friction import moody_friction_factor

    extras = {"kilojoule": kilojoule, "kj": kilojoule, "moody_friction_factor": moody_friction_factor,
              "properties_dict": {name: column.units for name, column in kilojoule.states.dict.items()}}
    if preset in ("thermo", "fluids"):
        # the template's k column was the ratio of specific heats, now gamma
        kilojoule.states.dict["k"].set_units("")
    if preset == "humid air":
        # the template's humidair was a property object, not the module
        air_units, water_units = _HUMID_AIR_UNITS[template]
        extras["humidair"] = kilojoule.humidair.Properties(unit_system=air_units)
        extras["water"] = kilojoule.realfluid.Properties("Water", unit_system=water_units)
    if template in ("templates.ht", "templates.fluids", "templates.colab"):
        extras["bisect"] = _bisect
        extras["scipy"] = _lazy.scipy
    if template in ("templates.fluids", "templates.colab"):
        # its angle-aware trigonometric functions; numpy's take angles as
        # Quantities and plain numbers as radians, as they did
        extras.update(sine=np.sin, cosine=np.cos, tangent=np.tan, secant=kilojoule.sec,
                      cosecant=kilojoule.csc, cotangent=kilojoule.cot,
                      combinations_with_replacement=itertools.combinations_with_replacement)
    if template == "fluids":
        from kilojoule.solution_hash import export_html

        extras["export_html"] = export_html
    return extras


def load(namespace: dict[str, Any]) -> list[str]:
    """Set up a notebook as the template module whose globals are
    `namespace` did, and say what replaces it

    :param namespace: the template module's ``globals()``; its names are
        added to it
    :returns: the names, for the module's ``__all__``
    """
    template = namespace["__name__"].removeprefix("kilojoule.")
    preset, units, T = TEMPLATES[template]
    warnings.warn(
        f"kilojoule.{template} is deprecated and will be removed in kiloJoule 1.0. Replace\n"
        f"    from kilojoule.{template} import *\n"
        f"with\n"
        f"    import kilojoule as kj\n"
        f"    from kilojoule.symbols import *\n"
        f"    kj.{setup_call(template)}\n"
        f"In a terminal, `kilojoule migrate notebook.ipynb` does this for a whole notebook.",
        KilojouleDeprecationWarning,
        skip_file_prefixes=_SKIP,
    )
    kilojoule.setup(preset, units=units, T=T)
    names = {name: getattr(symbols, name) for name in symbols.__all__}
    names.update({name: getattr(kilojoule, name) for name in _BEFORE_D56})
    names.update(_other_packages())
    names.update(_extras(template, preset))
    namespace.update(names)
    return list(names)
