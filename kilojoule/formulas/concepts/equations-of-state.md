---
title: Equations of state and the compressibility factor
summary: An equation of state ties together a substance's pressure, volume and temperature. The compressibility factor, Z = pv/RT, says how far a gas is from the ideal gas law, and it's nearly the same for every gas at the same reduced temperature and pressure.
group: Thermodynamics
symbol: Z
terms: [equation of state, equations of state, compressibility factor, corresponding states, acentric factor, reduced pressure, reduced temperature, real gas, virial equation, virial coefficient]
applies_to: [topic=equations of state]
formulas: [thermo.compressibility_factor, thermo.van_der_waals]
builds_on: [ideal-gas, state-and-properties, saturation-and-quality]
---

# Equations of state and the compressibility factor

## Pressure, volume and temperature

Two independent properties fix the [state](state-and-properties.md) of a simple substance, so its pressure is some function of its temperature and specific volume. That function is its equation of state. The simplest is the [ideal gas](ideal-gas.md) law, $p v = R T$, which holds when the molecules are far apart: at low pressure, or at a temperature well above that of the [critical point](saturation-and-quality.md). A real gas is a gas at a state where that law is noticeably wrong.

## The compressibility factor

The compressibility factor is the ratio of the volume a gas has to the volume the ideal gas law gives it at the same temperature and pressure:

$$
Z = \frac{p v}{R T}
$$

It is 1 for an ideal gas. Below 1, attraction between the molecules has drawn them closer than an ideal gas would be, and the gas is denser. Above 1, at very high pressures, the room the molecules themselves take up holds them apart.

## Corresponding states

Gases differ, but mostly in scale. Measure the pressure and temperature of each against its own critical point, as the reduced pressure $p_r = p/p_c$ and the reduced temperature $T_r = T/T_c$, and nearly all gases have the same $Z$. This is the principle of corresponding states.

![The compressibility factor against reduced pressure at several reduced temperatures](../thermo/figures/compressibility_chart.svg)

A gas is ideal within a few percent when $p_r$ is much less than 1, or when $T_r$ is above 2 and $p_r$ is no more than a few. It is furthest from ideal near its critical point. For a closer match, a third number places each fluid: the acentric factor $\omega$, found from the saturation pressure at $T_r = 0.7$. It's about zero for argon, 0.011 for methane, 0.152 for propane and 0.344 for water.

## Models for real fluids

| Equation | Constants | Good for |
|---|---|---|
| [Van der Waals](../thermo/van_der_waals.toml) | $T_c$, $p_c$ | the idea: one term for the molecules' volume, one for their attraction |
| [Redlich–Kwong](../thermo/redlich_kwong.toml) | $T_c$, $p_c$ | gases |
| [Soave–Redlich–Kwong](../thermo/soave_redlich_kwong.toml), [Peng–Robinson](../thermo/peng_robinson.toml) | $T_c$, $p_c$, $\omega$ | nonpolar gases and liquids, and the saturation curve between them |
| [Virial, in Pitzer's form](../thermo/pitzer_virial.toml) | $T_r$, $p_r$, $\omega$ | gases at low and moderate pressure |

The equations in the first three rows are cubic in the volume, which is how one equation can describe both the liquid and the vapor. Don't confuse $Z$ with the isothermal compressibility $\kappa_T$, which is how much a substance's volume shrinks as pressure rises, or with compressible flow, which is about the [Mach number](mach-number.md).
