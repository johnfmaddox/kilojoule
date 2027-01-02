---
title: Specific heats
summary: The energy needed to warm a unit mass of a substance by one degree, in kJ/kg·K. It is larger at constant pressure, c_p, than at constant volume, c_v, and the ratio of the two is written gamma.
group: Thermodynamics
symbol: c_p
terms: [specific heat, ratio of specific heats, specific heat ratio, heat capacity]
formulas: [thermo.ideal_gas_specific_heat, thermo.specific_heat_difference]
builds_on: [enthalpy, state-and-properties]
---

# Specific heats

## Two specific heats

A specific heat says how much energy it takes to warm a unit mass of a substance by one degree. The answer depends on what is held fixed while it warms, so there are two:

$$
c_v = \left(\frac{\partial u}{\partial T}\right)_v \qquad c_p = \left(\frac{\partial h}{\partial T}\right)_p
$$

$c_v$ is the change of the specific internal energy $u$ with temperature at constant volume, and $c_p$ the change of the [enthalpy](enthalpy.md) $h$ with temperature at constant pressure. Both are properties, in kJ/kg·K. $c_p$ is the larger, because a substance heated at constant pressure expands and does work on its surroundings, and that energy has to be supplied as well.

## Gases

For an [ideal gas](ideal-gas.md), $u$ and $h$ depend on temperature alone. So $\Delta u = c_v \Delta T$ and $\Delta h = c_p \Delta T$ hold in every process, whether or not the volume or the pressure stays constant. The two specific heats differ by the gas constant, and their ratio $\gamma$, which some books write $k$, is the exponent of every isentropic relation:

$$
c_p - c_v = R \qquad \gamma = \frac{c_p}{c_v}
$$

Given $R$ and $\gamma$, [each specific heat follows](../thermo/ideal_gas_specific_heat.toml).

| Gas | $\gamma$ near room temperature |
|---|---|
| Monatomic: helium, argon | 5/3 |
| Diatomic: air, nitrogen, oxygen | about 1.4 |
| Larger molecules: carbon dioxide, methane, propane | 1.3 or less |

Except for monatomic gases, the specific heats rise with temperature: $c_p$ of air is 1.005 kJ/kg·K at 300 K and about 1.14 at 1000 K. A constant value taken at the average temperature serves over a few hundred degrees. Over a wider range, use property lookups, which carry the variation.

## Liquids and solids

A liquid or a solid hardly changes its volume, so its two specific heats are nearly equal and one value $c$ is used for both. Water's is about 4.18 kJ/kg·K, among the highest of any common substance, and those of metals lie mostly between 0.1 and 0.9. The exact difference, for any substance, follows from how much it expands when heated and how much it yields to pressure: [Difference of the specific heats](../thermo/specific_heat_difference.toml).

## Heat capacity

The heat capacity of a whole body is its mass times its specific heat, $m c$, in kJ/K: the energy that warms the body by one degree. For each unit of volume it is $\rho c_p$, which the [thermal diffusivity](thermal-diffusivity.md) sets against the conductivity. For a stream, $\dot{m} c_p$ in kW/K is its heat capacity rate, which decides how much a fluid's temperature changes in a [heat exchanger](effectiveness-ntu.md).
