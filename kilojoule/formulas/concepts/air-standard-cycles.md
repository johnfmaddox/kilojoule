---
title: Air-standard cycles
summary: Ideal models of combustion engines, in which a fixed mass of air, taken as an ideal gas, goes around a closed cycle of reversible processes and is heated from outside in place of burning fuel. The Otto, Diesel, dual and Brayton cycles are the common ones.
group: Thermodynamics
terms: [air-standard, air-standard cycle, cold-air-standard, gas power cycle, Otto cycle, Diesel cycle, dual cycle, Brayton cycle, compression ratio, cutoff ratio, mean effective pressure, back work ratio]
applies_to: [cycle=gas power]
formulas: [thermo.otto_efficiency, thermo.compression_ratio, thermo.mean_effective_pressure]
builds_on: [ideal-gas, thermal-efficiency-and-cop, reversible-and-isentropic-processes, specific-heats]
---

# Air-standard cycles

## The assumptions

A piston engine or a gas turbine draws in air, burns fuel in it and throws the products away, so its working fluid never completes a cycle. A gas power cycle is a model of it that does, with a fluid that stays a gas throughout. The air-standard assumptions make the model:

1. The working fluid is a fixed mass of air, an [ideal gas](ideal-gas.md), going around a closed loop.
2. Every process is [internally reversible](reversible-and-isentropic-processes.md).
3. Combustion is replaced by heat added from an outside source.
4. The exhaust is replaced by heat rejected to the surroundings, which returns the air to its first state.

With the [specific heats](specific-heats.md) also held at their room-temperature values, the model is cold-air-standard, and the [thermal efficiency](thermal-efficiency-and-cop.md) comes out as a short formula.

## The cycles

In each, the compression and the expansion are isentropic. They differ in how the heat goes in and out.

| Cycle | Models | Heat added at | Heat rejected at | Efficiency |
|---|---|---|---|---|
| Otto | spark-ignition engines | constant volume | constant volume | [Otto](../thermo/otto_efficiency.toml) |
| Diesel | compression-ignition engines | constant pressure | constant volume | [Diesel](../thermo/diesel_efficiency.toml) |
| Dual | either kind, more closely | constant volume, then constant pressure | constant volume | [dual](../thermo/dual_cycle_efficiency.toml) |
| Brayton | gas turbines | constant pressure | constant pressure | [Brayton](../thermo/brayton_efficiency.toml) |

## The ratios that describe them

![Pressure against volume for the air-standard Otto, Diesel and dual cycles](../thermo/figures/reciprocating_cycles.svg)

- The **compression ratio** $r$ of a piston engine is the largest volume of the cylinder over the smallest, $v_{max}/v_{min}$. It's a ratio of volumes, not of pressures, and comes from the [displacement and the clearance](../thermo/compression_ratio.toml).
- The **cutoff ratio** $r_c$ of a Diesel cycle is the volume at the end of the heat addition over the volume at its start.
- The **pressure ratio** $r_p$ of a Brayton cycle is the compressor's exit pressure over its inlet pressure.
- The [**mean effective pressure**](../thermo/mean_effective_pressure.toml) is the net work of a cycle over the volume the piston sweeps, $w_{net}/(v_{max} - v_{min})$. It compares engines of different sizes.
- The [**back work ratio**](../thermo/back_work_ratio.toml) is the part of a turbine's work that the compressor takes back.

## What they're good for

An air-standard efficiency shows the trend: it rises with the compression ratio or the pressure ratio, as a real engine's does. Its value is too high. Real engines lose to friction, heat transfer and incomplete combustion, and hot gas doesn't have the specific heats of cold air. A real spark-ignition engine reaches roughly half its Otto figure.
