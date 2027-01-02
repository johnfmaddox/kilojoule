---
title: Quantities, units and math
updated: 2026-12-27
---

# Quantities, units and math

Values with units, the constants, and the functions written inside a calculation. [Units and quantities](../units.md) is the guide.

## Quantities

| Name | What it does | Guide |
| --- | --- | --- |
| `Quantity`, `qty` | a value with its units, and with its uncertainty: `Quantity(25.0, "degC")` | [Writing a quantity](../units.md#writing-a-quantity), [Uncertainty](../uncertainty.md) |
| `kj.ureg` | kiloJoule's unit registry, from [Pint](https://pint.readthedocs.io) | [Units and quantities](../units.md) |
| `kj.propagate` | a function of your own, with the uncertainty of its arguments carried to its results | [How it's carried](../uncertainty.md#how-its-carried) |
| `kj.correlated` | values that are uncertain together, given with their covariance | [Values that are uncertain together](../uncertainty.md#values-that-are-uncertain-together) |
| `kj.Calibration` | an instrument's calibration: from a reading to its value, with the calibration's uncertainty | [Calibrations](../uncertainty.md#calibrations) |
| `kj.UncertaintyWarning` | the warning for an uncertainty that couldn't be worked out | [Uncertainty](../uncertainty.md) |

```{eval-rst}
.. autoclass:: kilojoule.Quantity
   :members: uncertainty, input_uncertainty, correlation_uncertainty, relative_uncertainty, is_exact, exact, plus_minus, uncertainty_budget

.. py:data:: kilojoule.ureg

   The unit registry every quantity belongs to. ``kj.ureg.define(...)``
   adds a unit of your own, and ``kj.ureg("5 kW")`` reads a quantity from
   text. Use this one: a quantity from another Pint registry can't be
   combined with kiloJoule's.

.. autoexception:: kilojoule.units.AmbiguousTemperatureError

.. autofunction:: kilojoule.propagate

.. autofunction:: kilojoule.correlated

.. autoclass:: kilojoule.Calibration
   :members: fit, covariance, __call__

.. autoexception:: kilojoule.UncertaintyWarning
```

## Constants

`kj.constants` has the constants a course uses, each a quantity. In a `%%kilojoule` cell a constant is shown by its name ([Constants](../units.md#constants)).

| Name | Value |
| --- | --- |
| `gravity` | 9.8067 m/s² |
| `gravity_english` | 32.174 ft/s² |
| `stefan_boltzmann` | 5.6704×10⁻⁸ W/(m²·K⁴) |
| `universal_gas_constant` | 8.3145 kJ/(kmol·K) |
| `density_water`, `density_water_4C`, `density_water_max` | 999.97 kg/m³ |
| `density_air`, `density_air_20C`, `density_air_STP` | 1.2046 kg/m³ |
| `density_mercury` | 13.595 g/cm³ |
| `density_mercury_english` | 26.379 slug/ft³ |
| `specific_weight_water` | 9.8064 kN/m³ |
| `specific_weight_water_english` | 62.426 lbf/ft³ |
| `specific_weight_mercury` | 133.32 kN/m³ |
| `specific_weight_mercury_english` | 848.71 lbf/ft³ |

## Math functions

These take quantities. An angle can be in degrees or radians, and what goes into `exp` or `ln` must have no units left ([Pure numbers](../units.md#pure-numbers)).

| Names | What they are |
| --- | --- |
| `pi`, `e` | the numbers π and e |
| `sqrt`, `exp` | square root, and e to a power |
| `ln`, `log`, `log10` | natural logarithm (`ln` and `log` are the same), and logarithm to base 10 |
| `sin`, `cos`, `tan` | trigonometric functions |
| `sec`, `csc`, `cot` | their reciprocals |
| `arcsin`, `arccos`, `arctan` | inverse trigonometric functions |
| `sinh`, `cosh`, `tanh` | hyperbolic functions |
| `arcsinh`, `arccosh`, `arctanh` | inverse hyperbolic functions |

```{eval-rst}
.. autofunction:: kilojoule.sec

.. autofunction:: kilojoule.csc

.. autofunction:: kilojoule.cot
```

## Special functions

The functions that solutions of heat conduction, fins and radiation are written with.

| Names | What they are |
| --- | --- |
| `erf`, `erfc`, `erfinv`, `ierfc` | the error function, its complement, its inverse, and the integral of its complement |
| `exp1` | the exponential integral E₁ |
| `Gamma` | the gamma function (`gamma` is the ratio of specific heats) |
| `J_0`, `J_1`, `Y_0`, `Y_1` | Bessel functions of the first and second kind |
| `I_0`, `I_1`, `I_2`, `K_0`, `K_1` | modified Bessel functions of the first and second kind |
| `blackbody_fraction` | the fraction of a blackbody's emission below a wavelength |

```{eval-rst}
.. autofunction:: kilojoule.erf

.. autofunction:: kilojoule.erfc

.. autofunction:: kilojoule.erfinv

.. autofunction:: kilojoule.ierfc

.. autofunction:: kilojoule.exp1

.. autofunction:: kilojoule.Gamma

.. autofunction:: kilojoule.J_0

.. autofunction:: kilojoule.J_1

.. autofunction:: kilojoule.Y_0

.. autofunction:: kilojoule.Y_1

.. autofunction:: kilojoule.I_0

.. autofunction:: kilojoule.I_1

.. autofunction:: kilojoule.I_2

.. autofunction:: kilojoule.K_0

.. autofunction:: kilojoule.K_1

.. autofunction:: kilojoule.blackbody_fraction
```
