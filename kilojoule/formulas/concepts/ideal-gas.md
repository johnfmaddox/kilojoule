---
title: Ideal gas
summary: A gas whose pressure, specific volume and temperature obey p v = R T, and whose internal energy and enthalpy depend on temperature alone. Real gases behave this way at low density, which means a pressure well below the critical pressure or a temperature well above the critical temperature.
group: Thermodynamics
terms: [ideal gas, ideal gas law, perfect gas, gas constant, universal gas constant]
applies_to: [substance=ideal gas]
formulas: [thermo.ideal_gas_law]
builds_on: [state-and-properties, specific-heats]
---

# Ideal gas

## The model

A gas at low density is mostly empty space. Its molecules are far apart and rarely feel one another. In that limit every gas follows the same [equation of state](equations-of-state.md), the [ideal gas law](../thermo/ideal_gas_law.toml):

$$
p v = R T
$$

$p$ is the absolute pressure, $v$ the specific volume and $T$ the absolute temperature, in kelvins. $R$ is the gas constant of the particular gas: the universal gas constant, $R_u = 8.314$ kJ/kmol·K, divided by the gas's molar mass $M$. For air it is 0.287 kJ/kg·K. The same law is also written $pV = mRT$, $p = \rho R T$, and $pV = N R_u T$ for an amount $N$ in kmol.

## When it holds

A gas is ideal when its density is low: at a pressure well below its critical pressure, or at a temperature well above its critical temperature. The critical point is the state above which a substance no longer has separate liquid and vapor phases.

| Treat as an ideal gas | Don't |
|---|---|
| Air, nitrogen, oxygen, hydrogen and helium at ordinary temperatures and pressures | Steam in a power plant |
| Combustion gases | A refrigerant in a refrigerator |
| The water vapor in atmospheric air, at its low partial pressure | Any vapor close to condensing, or near its critical point |

The [compressibility factor](equations-of-state.md) $Z = pv/RT$ measures how far a gas is from ideal. It's 1 for an ideal gas. A formula whose `substance` is an ideal gas was derived from this model, so it holds only where the model does.

## What follows from it

The molecules of an ideal gas don't interact, so its internal energy $u$ is that of the molecules themselves and depends on temperature alone. So does its [enthalpy](enthalpy.md), since $h = u + pv = u + RT$. In any process, then,

$$
\Delta u = c_v \Delta T \qquad \Delta h = c_p \Delta T
$$

with [specific heats](specific-heats.md) that differ by $R$, taken as constant over the change. The entropy of an ideal gas depends on the pressure as well as the temperature.

## Constant or variable specific heats

The ideal gas law says nothing about how the specific heats change with temperature, and they do rise. Over a few hundred degrees, constant values at the average temperature give good answers and simple formulas. Over a wider range, as in an engine or a gas turbine, use tabulated $u$, $h$ and $s^\circ$, as kiloJoule's ideal-gas properties do. The name perfect gas is used by some authors for any ideal gas, and by others only for one with constant specific heats.
