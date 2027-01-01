"""Unit conversion factors in the substituted form

pint converts units without saying so: ``(v*(p_2 - p_1)).to('kJ/kg')``
turns MPa·m³/kg into kJ/kg, a table column stores a value in its own
units, and ``250 kJ/kg + (30 m/s)**2/2`` converts the second term before
adding. The substituted form shows each conversion as a factor equal to
one, the way it is written on paper::

    w = 0.001 m³/kg · (5 MPa · (1000 kPa / 1 MPa) − 100 kPa) · (1 kJ / 1 kPa·m³)

A :class:`Plan` decides, before an expression is rendered, which of its
parts get a factor:

- The whole right side is wanted in the result's units: those of a
  conversion that ends it (``.to('kJ/kg')``), a table column's, or else
  the value's own, so a line with no conversion gets no final factor.
- Each term of a sum is shown in one unit. A sum that is wanted in some
  units (the whole right side, a term of another sum) takes those; any
  other sum takes the one of its terms' units that makes the factors
  after it simplest, so ``v*(p_2 - p_1)`` converted to kJ/kg adds in kPa
  (kPa·m³ is a kJ), and ``m*v*(p_2 - p_1)`` left in MPa·m³ adds in MPa.
- A conversion inside an expression (``p.to('kPa')*A``) shows the value
  before it, with a factor.
- The argument of a square root is wanted in the square of the units the
  root is wanted in, so the factor goes under the root; the argument of
  ``log`` or ``exp`` is wanted as a plain number, and a ratio wanted as a
  plain number has its numerator converted to the denominator's units.

Temperatures get no factor: an offset unit (°C) can't be multiplied, a
difference (Δ°C) is the size of a kelvin, and the display already shows
an absolute temperature in K where it is calculated with.

The planner reads a value only where reading it can't change anything:
names, table entries, attributes and constants, and expressions whose
calls only calculate (numpy, math, builtins such as ``abs``, conversions)
or are a kiloJoule object's methods (property lookups).
"""

from __future__ import annotations

import ast
import functools
import logging
import math
from dataclasses import dataclass, field, replace

from pint.util import UnitsContainer
from typing import Any, TYPE_CHECKING

from .._uncertainty._digits import as_text
from . import unknowns

if TYPE_CHECKING:
    import pint
    from .equations import EquationEvaluator
    from .evaluate import Evaluator, Outcome

logger = logging.getLogger(__name__)

# a difference unit and the absolute unit of the same size
_SAME_SIZE = {"delta_degree_Celsius": "kelvin", "delta_degree_Fahrenheit": "degree_Rankine"}
_OFFSETS = frozenset({"degree_Celsius", "degree_Fahrenheit"})
_CONVERSIONS = frozenset({"to", "to_base_units", "to_reduced_units", "to_root_units", "to_compact"})
_MATH_MODULES = frozenset({"np", "numpy", "math", "scipy", "sp", "sympy"})
# functions whose argument has to be a plain number
_PLAIN_ARGUMENT = frozenset({"log", "log10", "log2", "log1p", "ln", "exp", "expm1"})
_DIMENSIONLESS = UnitsContainer()


def _function_name(call: ast.Call) -> tuple:
    """``(owner, name)`` of a call: ``("np", "sqrt")`` for ``np.sqrt(x)``,
    ``(None, "sqrt")`` for ``sqrt(x)``"""
    match call.func:
        case ast.Name(id=name):
            return None, name
        case ast.Attribute(value=ast.Name(id=owner), attr=name):
            return owner, name
        case ast.Attribute(attr=name):
            return "", name
    return "", ""


def _is_conversion(node) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _CONVERSIONS


def _is_sum(node) -> bool:
    return isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub))


def _is_root(node) -> bool:
    if not (isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords):
        return False
    owner, name = _function_name(node)
    return name == "sqrt" and (owner is None or owner in _MATH_MODULES)


def _needs_plain(node) -> bool:
    if not (isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords):
        return False
    owner, name = _function_name(node)
    return name in _PLAIN_ARGUMENT and (owner is None or owner in _MATH_MODULES)


def terms(node: ast.expr) -> list:
    """The terms of a sum, ``a + b - c`` as ``[a, b, c]``: the chain of
    sums on the left, as Python groups them; a sum in parentheses on the
    right (``a - (b + c)``) is one term"""
    if not _is_sum(node):
        return [node]
    return [*terms(node.left), node.right]


def units_of(value: Any) -> pint.util.UnitsContainer | None:
    """`value`'s units as a pint ``UnitsContainer``: empty for a plain
    number, ``None`` for anything else (a string, a table, an error)"""
    if isinstance(value, bool) or value is None:
        return None
    units = getattr(value, "_units", None)
    if isinstance(units, UnitsContainer) and hasattr(value, "magnitude"):
        return units
    if isinstance(value, (int, float)) or (hasattr(value, "dtype") and getattr(value.dtype, "kind", "") in "iuf"):
        return _DIMENSIONLESS
    return None


def _normalized(units: UnitsContainer) -> UnitsContainer:
    """`units` with Δ°C as K and Δ°F as °R, which are the same size"""
    if not any(name in _SAME_SIZE for name in units):
        return units
    result = UnitsContainer()
    for name, exponent in units.items():
        result *= UnitsContainer({_SAME_SIZE.get(name, name): exponent})
    return result


@dataclass(frozen=True, slots=True)
class Factor:
    """A conversion factor equal to one, ``(top / bottom)``: `top` of the
    units converted to over `bottom` of those converted from, each a
    number and units, with the units both share cancelled. `then` is a
    second factor written after it, for a ratio unit such as %:
    (1 kW·min / 60 kJ) (100 % / 1)"""

    top: float
    to_units: UnitsContainer
    bottom: float
    from_units: UnitsContainer
    then: "Factor | None" = None

    @property
    def scale(self) -> float:
        """What a value in the units converted from is multiplied by"""
        return self.top / self.bottom * (self.then.scale if self.then else 1)

    def latex(self, significant_figures: int = 5) -> str:
        top = _quantity_latex(self.top, self.to_units, significant_figures)
        bottom = _quantity_latex(self.bottom, self.from_units, significant_figures)
        text = f"\\left( \\frac{{ {top} }}{{ {bottom} }} \\right)"
        return f"{text} {self.then.latex(significant_figures)}" if self.then else text


def conversion(from_units: pint.util.UnitsContainer | None, to_units: pint.util.UnitsContainer | None) -> Factor | None:
    """The :class:`Factor` that converts `from_units` to `to_units`, or
    ``None`` if there is nothing to show: the same units (Δ°C and K
    count as the same, and so do kg and a substance's kg_w, which only
    label the value), a temperature in °C or °F, units that don't
    convert, or either side unknown"""
    if from_units is None or to_units is None:
        return None
    if any(name in _OFFSETS for name in (*from_units, *to_units)):
        return None
    ratio_from, rest_from = _split_ratios(from_units)
    ratio_to, rest_to = _split_ratios(to_units)
    if (ratio_from or ratio_to) and (rest_from or rest_to):
        # a ratio unit gets a factor of its own, (1 kW·min / 60 kJ) (100 % / 1),
        # not one folded into the rest's, (1 kW·min·% / 0.6 kJ)
        first, second = conversion(rest_from, rest_to), conversion(ratio_from, ratio_to)
        if first is None or second is None:
            return first or second
        return replace(first, then=second)
    from ..units import _drop

    source, target = _unlabeled(_normalized(from_units), _normalized(to_units))
    if source == target:
        return None
    plain_source, plain_target = _drop(source), _drop(target)
    if plain_source == plain_target:
        return None  # kg to kg_w: a label, not a conversion
    scale = _scale(plain_source, plain_target)
    if scale is not None:
        # substance labels don't change the number: written without them
        source, target = plain_source, plain_target
    else:
        # kmol_w to kg_w, through the molar mass
        scale = _scale(source, target)
    if scale is None:
        return None
    # cancel what both share: MPa·m³/kg to kJ/kg is (1000 kJ / 1 MPa·m³)
    source, target = dict(source.items()), dict(target.items())
    for name in list(source):
        a, b = source[name], target.get(name, 0)
        if a * b > 0:
            shared = min(abs(a), abs(b)) * (1 if a > 0 else -1)
            source[name] -= shared
            target[name] -= shared
    source = UnitsContainer({k: v for k, v in source.items() if v})
    target = UnitsContainer({k: v for k, v in target.items() if v})
    if all(e < 0 for e in source.values()) or all(e < 0 for e in target.values()):
        # a side with nothing above its line: units below a line move to
        # the other side, (60 s / 1 min) rather than (60 min⁻¹ / 1 s⁻¹),
        # (1 kJ / 1 kPa·m³) rather than (1 / 1 kPa·m³/kJ)
        source, target = (
            _above(source) / _below(target),
            _above(target) / _below(source),
        )
    elif _below(source) and not _below(target) and not _per(target, _below(source)):
        # one side with units below a line: they move to the other side,
        # (1 kPa·m³ / 1 kJ) rather than (1 m³ / 1 kJ/kPa), unless the other
        # side's units are already "per" them: (1 kW / 1 kJ/s) stays
        source, target = _above(source), target / _below(source)
    elif _below(target) and not _below(source) and not _per(source, _below(target)):
        source, target = source / _below(target), _above(target)
    # 1 of the units converted to is `1/scale` of those converted from:
    # write the side with the simpler number, preferring one of at least 1
    # (1 kJ/kg / 1000 m²/s², 3.6 kJ / 1 W·h, 1 ft / 0.3048 m)
    # (digits past those shown don't count: 1 lb/ft³ / 16.018 kg/m³)
    inverse = 1 / scale
    if (min(_digits(scale), _EXACT), scale < 1) <= (min(_digits(inverse), _EXACT), inverse < 1):
        return Factor(scale, target, 1, source)
    return Factor(1, target, inverse, source)


def _unlabeled(source, target):
    """`source` and `target` without their radians, where no other unit of
    angle is in either: a radian dropped from a product (rad/s times m, in
    m/s) changes no number, so it's no conversion to show. Degrees, rpm
    or Hz on either side keep the radians, and their factor"""
    from ..units import _RADIAN, _angle_root, _hertz

    if _RADIAN not in source and _RADIAN not in target:
        return source, target
    if any(name != _RADIAN and (_angle_root(name) is not None or _hertz(name) is not None)
           for name in (*source, *target)):
        return source, target
    return (UnitsContainer({k: v for k, v in source.items() if k != _RADIAN}),
            UnitsContainer({k: v for k, v in target.items() if k != _RADIAN}))


#: digits a factor's number is written with when it has more: a
#: conversion constant is exact (1 atm = 101.325 kPa), so it isn't
#: rounded to the value's significant figures
_EXACT = 7


def _split_ratios(units):
    """`units` as (its ratio units, the rest): a ratio unit is a plain
    number's other than 1 (%, ‰, ppm); an angle's (°) isn't, since it's
    a radian's"""
    ratios, rest = {}, {}
    for name, exponent in units.items():
        (ratios if _is_ratio(name) else rest)[name] = exponent
    return UnitsContainer(ratios), UnitsContainer(rest)


@functools.cache
def _is_ratio(name) -> bool:
    from ..units import ureg

    try:
        scale, root = ureg.get_root_units(name)
    except Exception:
        return False
    return not root.dimensionality and not dict(root._units) and not math.isclose(scale, 1)


def _scale(source, target):
    """What a value in `source` units is multiplied by in `target` units,
    or ``None`` if they don't convert"""
    from ..units import Quantity, ureg

    try:
        scale = float(Quantity(1, ureg.Unit(source)).to(ureg.Unit(target)).magnitude)
    except Exception as error:
        logger.debug("no conversion from %s to %s: %s", source, target, error)
        return None
    return scale if math.isfinite(scale) and scale > 0 else None


def _per(units, below):
    """Whether `units` already measure something per the units `below` a
    line (negative exponents, as :func:`_below` gives them): each of
    their dimensions appears in `units` with the same sign, as time in kW
    (energy per time) or length in kPa (force per area); m³ isn't per
    kPa"""
    from ..units import ureg

    try:
        dims = ureg.Unit(units).dimensionality
        per = ureg.Unit(below).dimensionality
    except Exception as error:
        logger.debug("no dimensions for %s or %s: %s", units, below, error)
        return True  # leave the factor as it is
    return bool(per) and all(dims.get(k, 0) * e > 0 for k, e in per.items())


def _above(units):
    return UnitsContainer({k: v for k, v in units.items() if v > 0})


def _below(units):
    return UnitsContainer({k: v for k, v in units.items() if v < 0})


def _digits(x: float) -> int:
    """The significant digits `x` needs to be written exactly (15 at most)"""
    for n in range(1, 16):
        if math.isclose(float(f"{x:.{n}g}"), x, rel_tol=1e-12):
            return n
    return 16


def _number_latex(x: float, significant_figures: int) -> str:
    rounded = round(x)
    if rounded and math.isclose(x, rounded, rel_tol=1e-12):
        text = str(int(rounded))
        if len(text) > 5 and text.rstrip("0") == "1":
            return f"10^{{{len(text) - 1}}}"
        return text
    text = as_text(x, min(_digits(x), max(significant_figures, _EXACT)))
    if "e" in text:
        mantissa, exponent = text.split("e")
        power = f"10^{{{int(exponent)}}}"
        return power if mantissa == "1" else f"{mantissa} \\times {power}"
    return text


def _unit_latex(name: str, exponent) -> str:
    from ..units import exponent_text, ureg

    symbol = f"{ureg.Unit(name):~L}"
    return symbol if exponent == 1 else f"{symbol}^{{{exponent_text(exponent)}}}"


def units_latex(units: UnitsContainer) -> str:
    """`units` written inline, numerator / denominator (kJ/kg,
    kg/(m·s²)): a factor's fraction shouldn't hold more fractions"""
    items = sorted(units.items())  # by name, as pint writes them
    above = [_unit_latex(n, e) for n, e in items if e > 0]
    below = [_unit_latex(n, -e) for n, e in items if e < 0]
    if not below:
        return " \\cdot ".join(above)
    if not above:
        return " \\cdot ".join(_unit_latex(n, e) for n, e in items)
    denominator = below[0] if len(below) == 1 else "\\left(" + " \\cdot ".join(below) + "\\right)"
    return " \\cdot ".join(above) + "/" + denominator


def _quantity_latex(number, units, significant_figures) -> str:
    text = _number_latex(number, significant_figures)
    return f"{text}\\ {units_latex(units)}" if units else text


@dataclass
class Plan:
    """Which parts of an expression get a conversion factor, and the
    units each sum's terms are shown in

    :ivar factors: ``{node: Factor}``, the factor shown after the node's
        substituted form
    :ivar sums: ``{node: units}`` for the first ``+``/``-`` of a sum (see
        :func:`terms`): the units its terms are shown in
    """

    evaluator: object
    namespace: dict
    factors: dict = field(default_factory=dict)
    sums: dict = field(default_factory=dict)
    _top: object = None
    _wanted: object = None

    # ------------------------------------------------------------- values

    def _evaluable(self, node) -> bool:
        """Whether reading `node`'s value can't change anything: each of
        its calls only calculates, or is a method of a kiloJoule object"""
        for child in ast.walk(node):
            if not isinstance(child, ast.Call):
                continue
            bare = ast.Call(func=child.func, args=[], keywords=[])
            if unknowns.only_calculates(bare, self.namespace):
                continue
            if isinstance(child.func, ast.Attribute) and isinstance(child.func.value, (ast.Name, ast.Attribute)):
                owner = self.evaluator.outcome(child.func.value)
                if outcome_is_kilojoule(owner):
                    continue
            return False
        return True

    def value_units(self, node: ast.expr) -> pint.util.UnitsContainer | None:
        """The units of `node`'s value, or ``None`` if it isn't read or
        has none"""
        if not self._evaluable(node):
            return None
        outcome = self.evaluator.outcome(node)
        if not outcome.ok:
            return None
        return units_of(outcome.value)

    def shown_units(self, node: ast.expr) -> pint.util.UnitsContainer | None:
        """The units `node`'s substituted form reads in: those of the
        values shown, multiplied as written, and of any factor in it"""
        if node in self.factors:
            return self.factors[node][1]
        match node:
            case ast.BinOp(op=ast.Add() | ast.Sub()) if node in self.sums:
                return self.sums[node]
            case ast.BinOp(op=ast.Mult() | ast.Div() as op):
                left, right = self.shown_units(node.left), self.shown_units(node.right)
                if left is None or right is None:
                    return None
                return left * right if isinstance(op, ast.Mult) else left / right
            case ast.BinOp(op=ast.Pow()):
                base = self.shown_units(node.left)
                exponent = self.evaluator.outcome(node.right) if self._evaluable(node.right) else None
                if base is None or exponent is None or not exponent.ok:
                    return None
                if not isinstance(exponent.value, (int, float)) or isinstance(exponent.value, bool):
                    return None
                return base ** exponent.value if base else base
            case ast.UnaryOp(op=ast.USub() | ast.UAdd()):
                return self.shown_units(node.operand)
            case ast.Call() if _is_root(node):
                inner = self.shown_units(node.args[0])
                return None if inner is None else inner ** 0.5
        return self.value_units(node)

    # ------------------------------------------------------------ planning

    def _score(self) -> float:
        """How simple the factor the whole right side needs is: 0 for
        none, else more the further its number is from 1"""
        if self._wanted is None:
            return 0.0
        factor = conversion(self.shown_units(self._top), self._wanted)
        if factor is None:
            return 0.0
        return 0.5 + abs(math.log10(factor.scale))

    def walk(self, node: ast.expr, wanted: pint.util.UnitsContainer | None = None) -> None:
        """Plan `node`, which is to be shown in `wanted` units (or in
        whatever units it reads in, for ``None``)"""
        if _is_sum(node):
            self._plan_sum(node, wanted)
            return
        match node:
            case ast.BinOp(op=ast.Div()) if wanted == _DIMENSIONLESS:
                # a ratio that has to be a plain number: the numerator in
                # the denominator's units, ln(5 MPa · (1000 kPa / 1 MPa) / 100 kPa)
                self.walk(node.right)
                self.walk(node.left, self.shown_units(node.right))
            case ast.BinOp():
                self.walk(node.left)
                self.walk(node.right)
            case ast.UnaryOp(op=ast.USub() | ast.UAdd()):
                self.walk(node.operand, wanted)
            case ast.Call() if _is_conversion(node):
                # p.to('kPa'): p's value with a factor
                self.walk(node.func.value, self.value_units(node))
            case ast.Call() if _is_root(node):
                # the factor goes under the root
                self.walk(node.args[0], None if wanted is None else wanted ** 2)
            case ast.Call() if _needs_plain(node):
                self.walk(node.args[0], _DIMENSIONLESS)
            case ast.Call():
                for arg in [*node.args, *(kw.value for kw in node.keywords)]:
                    self.walk(arg)
            case ast.List() | ast.Tuple():
                for element in node.elts:
                    self.walk(element)
        if wanted is not None:
            self._convert(node, wanted)

    def _convert(self, node, wanted):
        factor = conversion(self.shown_units(node), wanted)
        if factor is not None:
            self.factors[node] = (factor, wanted)

    def _plan_sum(self, node, wanted):
        parts = terms(node)
        total = self.value_units(node)
        if total is None:
            # no value because of a symbol without units (an equation's
            # h[2] - h[1]): the terms with units are shown in the units
            # wanted, else in the first's. A sum that fails with every
            # term's units known (kJ/kg_w + kJ/kg_a) gets no factors.
            known = [units for units in map(self.shown_units, parts) if units is not None]
            if known and len(known) < len(parts) and not any(map(_is_temperature, known)):
                fits = wanted is not None and any(
                    _normalized(units) == _normalized(wanted) or conversion(units, wanted) for units in known
                )
                total = wanted if fits else known[0]
        if total is None or _is_temperature(total):
            for part in parts:
                self.walk(part)
            return
        if wanted is not None and (_normalized(total) == _normalized(wanted) or conversion(total, wanted)):
            chosen = wanted
        else:
            # the sum's own units first: pint's, kept when nothing is simpler
            candidates = [total]
            for part in parts:
                units = self.shown_units(part)
                if units is not None and units not in candidates and conversion(units, total) is not None:
                    candidates.append(units)
            chosen, best = total, None
            for units in candidates:
                saved = dict(self.factors), dict(self.sums)
                self.sums[node] = units
                for part in parts:
                    self.walk(part, units)
                score = (self._score(), len(self.factors) - len(saved[0]))
                self.factors, self.sums = saved
                if best is None or score < best:
                    chosen, best = units, score
        self.sums[node] = chosen
        for part in parts:
            self.walk(part, chosen)

    def add(self, node: ast.expr, wanted: pint.util.UnitsContainer | None = None) -> None:
        """Plan expression `node`, to be shown in `wanted` units (a
        ``UnitsContainer``), or in its own if ``None``"""
        factors, sums = dict(self.factors), dict(self.sums)
        self._top, self._wanted = node, wanted
        try:
            self.walk(node, wanted)
        except Exception:
            # never stop a calculation from showing: it just has no factors
            logger.debug("no conversion factors for %s", ast.unparse(node), exc_info=True)
            self.factors, self.sums = factors, sums
            return
        if logger.isEnabledFor(logging.DEBUG):
            for part, (factor, _) in self.factors.items():
                if part not in factors:
                    logger.debug("factor after %s: %s", ast.unparse(part), factor.latex())

    def wanted_units(self, value: ast.expr, target: ast.expr | None = None) -> pint.util.UnitsContainer | None:
        """The units an assignment's right side `value` is shown in:
        those of a conversion that ends it (``.to('kJ/kg')``), else those
        of the table column `target` is an entry of, else its value's"""
        from ..units import Quantity

        inner = value
        while _is_conversion(inner):
            inner = inner.func.value
        if inner is not value:
            units = self.value_units(value)
            if units is None and value.func.attr == "to" and len(value.args) == 1 and self._evaluable(value.args[0]):
                argument = self.evaluator.outcome(value.args[0])
                if argument.ok and (isinstance(argument.value, str) or hasattr(argument.value, "dimensionality")):
                    try:
                        units = Quantity(1, argument.value)._units
                    except Exception:
                        units = None
            return units
        if isinstance(target, ast.Subscript) and isinstance(target.value, (ast.Name, ast.Attribute)):
            column = self.evaluator.outcome(target.value)
            units = getattr(column.value, "units", None) if column.ok else None
            if (isinstance(units, str) and units) or hasattr(units, "dimensionality"):
                try:
                    return Quantity(1, units)._units
                except Exception:
                    pass
        return self.value_units(inner)

    def factor_latex(self, node: ast.expr, significant_figures: int = 5) -> str | None:
        """The LaTeX of the factor shown after `node`, or ``None``"""
        entry = self.factors.get(node)
        return None if entry is None else entry[0].latex(significant_figures)


def _is_temperature(units) -> bool:
    from ..units import ureg

    try:
        return ureg.Unit(units).dimensionality == {"[temperature]": 1}
    except Exception:
        return False


def outcome_is_kilojoule(outcome: Outcome) -> bool:
    """Whether `outcome` is a kiloJoule object (a property lookup's
    owner), whose methods only look values up"""
    if not outcome.ok:
        return False
    module = type(outcome.value).__module__ or ""
    return module.split(".")[0] == "kilojoule"


def plan(evaluator: EquationEvaluator | Evaluator, namespace: dict[str, Any]) -> Plan:
    """An empty :class:`Plan`: :meth:`Plan.add` plans each expression"""
    return Plan(evaluator, namespace)


def final_factor(plan_: Plan, node: ast.expr, value: Any) -> Factor | None:
    """The factor the whole right side `node` still needs to read in
    `value`'s units, once the statement has run (a table column's
    units the plan couldn't know), or ``None``"""
    if plan_ is None or node in plan_.factors:
        return None
    return conversion(plan_.shown_units(node), units_of(value))
