"""
units
~~~~~
The package-wide pint `UnitRegistry` (`ureg`), `Quantity`, and
`Measurement` classes, plus custom unit definitions needed for
humid-air properties (dry-air/humid-air/water mass and mole units)
and a few conveniences (`cfm`, `USD`).
"""

from pint import UnitRegistry

try:
    # pint caches its parsed unit definitions on disk, which cuts building
    # the registry from ~0.2 s to ~0.03 s after the first run
    ureg = UnitRegistry(cache_folder=":auto:")
except Exception:  # e.g. no writable cache folder
    ureg = UnitRegistry()
DEFAULT_FORMAT = r".5g~P"  # explicit 'g' so integer magnitudes format too
if hasattr(ureg, "formatter"):  # pint >= 0.24
    ureg.formatter.default_format = DEFAULT_FORMAT
else:  # older pint
    ureg.default_format = DEFAULT_FORMAT
ureg.default_LaTeX_format = r"~L"
Quantity = ureg.Quantity
Measurement = ureg.Measurement

# define custom ureg for dealing with humid air
# lbmol
ureg.define("pound_mole = 453.59237*mol = lbmol")
# mass of dry air
ureg.define("gram_dry_air = [mass_dry_air] = g_a = g_dry_air = ga ")
ureg.define(
    "pound_dry_air = 453.59237 * gram_dry_air = lb_dry_air = lba = lb_a = lbm_a = lbma = lb_dry_air = lbm_dry_air"
)
# mass of humid air
ureg.define("gram_humid_air = [mass_humid_air] = g_ha = gha = g_humid_air")
ureg.define(
    "pound_humid_air = 453.59237 * gram_humid_air = lb_humid_air = lbha = lbmha = lbm_humid_air"
)
# mass of water
ureg.define("gram_water = [mass_water] = g_water = gw = g_w")
ureg.define(
    "pound_water = 453.59237 * gram_water = lb_water = lb_w = lbw = lbmw = lbm_w = lbm_water"
)
# molecules of dry air
ureg.define(
    "mole_dry_air = [substance_dry_air] = mol_dry_air = mol_a = mola = mol_da = molda"
)
ureg.define(
    "pound_mole_dry_air = 453.59237 * mol_dry_air = lbmol_dry_air = lbmol_a = lbmola = lbmol_da = lbmolda"
)
# molecules of humid air
ureg.define(
    "mole_humid_air = [substance_humid_air] = mol_humid_air = mol_ha = molha = mol_ha = molha"
)
ureg.define(
    "pound_mole_humid_air = 453.59237 * mol_humid_air = lbmol_humid_air = lbmol_ha = lbmolha = lbmol_ha = lbmolha"
)
# molecules of water
ureg.define("mole_water = [substance_water] = mol_water = mol_w = molw")
ureg.define("pound_mole_water = 453.59237 * mol_water = lbmol_water = lbmol_w = lbmolw")
# cubic feet per minute
ureg.define("cubic_feet_per_minute = ft^3/min = cfm = CFM")

# Currency
ureg.define("USD = [currency]")


# ---------------------------------------------------------------------------
# Substance-specific units (kg_water, kJ/kg_a, kmol_water, ...) display with
# the substance as a subscript, kg_w, instead of a literal "kg_water"
# ---------------------------------------------------------------------------
import re as _re
from functools import lru_cache as _lru_cache

#: Subscript shown for a substance suffix, the same abbreviations as the
#: psychrometric chart's axis labels. Any other suffix shows as written.
SUBSTANCE_SUBSCRIPTS = {"water": "w", "dry_air": "a", "da": "a", "humid_air": "ha"}

_PLAIN_DIMENSIONS = ({"[mass]": 1}, {"[substance]": 1})


@_lru_cache(maxsize=None)
def split_substance_unit(symbol):
    """Split a substance-specific unit into its mass or mole unit and the
    subscript to show for the substance

    A unit counts as substance-specific when its pint dimension is one of
    kilojoule's own, such as ``[mass_water]``, so ordinary units with an
    underscore in their name (``degree_Celsius``) are never split.

    :param symbol: one unit, as pint writes it, e.g. ``"kg_water"``,
        ``"lbmol_dry_air"``, ``"kilogram_water"``
    :returns: ``("kg", "w")``, or ``None`` if `symbol` isn't
        substance-specific
    """
    if "_" not in symbol:
        return None
    try:
        dims = ureg.get_dimensionality(symbol)
    except Exception:
        return None
    if not any(str(d).startswith(("[mass_", "[substance_")) for d in dims):
        return None
    # the longest prefix that is a plain mass or mole unit: pound_mole_dry_air
    # splits after pound_mole, not after pound
    for i in reversed([i for i, c in enumerate(symbol) if c == "_"]):
        base, substance = symbol[:i], symbol[i + 1:]
        try:
            base_dims = dict(ureg.get_dimensionality(base))
        except Exception:
            continue
        if base_dims in _PLAIN_DIMENSIONS:
            return base, SUBSTANCE_SUBSCRIPTS.get(substance, substance)
    return None


_LATEX_UNIT_RE = _re.compile(r"\\mathrm\{((?:[^{}\\]|\\_)+)\}")


def substance_subscripts_latex(latex):
    r"""Rewrite each ``\mathrm{kg\_water}`` in pint's LaTeX for a unit as
    ``\mathrm{kg}_{\mathrm{w}}``; anything else is left as it is"""

    def _replace(m):
        split = split_substance_unit(m.group(1).replace("\\_", "_"))
        if split is None:
            return m.group(0)
        base, substance = (s.replace("_", "\\_") for s in split)
        return f"\\mathrm{{{base}}}_{{\\mathrm{{{substance}}}}}"

    return _LATEX_UNIT_RE.sub(_replace, latex)


_TEXT_UNIT_RE = _re.compile(r"[A-Za-z][A-Za-z0-9_]*")


def substance_subscripts_text(text):
    r"""Write each substance-specific unit in plain unit text with a math
    subscript, ``"kJ/kg_water"`` -> ``"kJ/kg$_\mathrm{w}$"``, for text that
    MathJax, matplotlib, or the PDF export typesets (table headers, axis
    labels). Unicode has no subscript for most letters, w included."""

    def _replace(m):
        split = split_substance_unit(m.group(0))
        if split is None:
            return m.group(0)
        return f"{split[0]}$_\\mathrm{{{split[1]}}}$"

    return _TEXT_UNIT_RE.sub(_replace, text)


def units_text(units):
    """Units as text for a table header or axis label: pint's short form
    (``kJ/kg``) with substance subscripts (see
    :func:`substance_subscripts_text`)

    :param units: a pint ``Unit``, or anything ``Quantity(1, units)`` accepts
    """
    return substance_subscripts_text(f"{Quantity(1, units).units:~P}")


if hasattr(ureg, "formatter"):  # pint >= 0.24; older pint keeps kg_water
    from pint.delegates.formatter.latex import LatexFormatter as _LatexFormatter

    class _SubstanceLatexFormatter(_LatexFormatter):
        """pint's LaTeX formatter (``~L``), with substance subscripts"""

        def format_unit(self, unit, uspec="", sort_func=None, **babel_kwds):
            return substance_subscripts_latex(
                super().format_unit(unit, uspec, sort_func=sort_func, **babel_kwds)
            )

    ureg.formatter._formatters["L"] = _SubstanceLatexFormatter(ureg)

    from pint.delegates.formatter.plain import PrettyFormatter as _PrettyFormatter

    class _MeasurementPrettyFormatter(_PrettyFormatter):
        """pint's pretty formatter (``~P``, the default format), able to
        format a measurement (``x.plus_minus(u)``)

        pint passes a measurement's whole format spec to the uncertainties
        package, which rejects pint's ``~`` (abbreviated units), so
        ``str()`` of a measurement raised ``ValueError`` with the default
        ``.5g~P``. The units still get the ``~``.
        """

        def format_uncertainty(self, uncertainty, unc_spec="", sort_func=None, **babel_kwds):
            return super().format_uncertainty(
                uncertainty, unc_spec.replace("~", ""), sort_func=sort_func, **babel_kwds
            )

    ureg.formatter._formatters["P"] = _MeasurementPrettyFormatter(ureg)
