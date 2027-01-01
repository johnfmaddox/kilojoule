---
title: Thermal efficiency and coefficient of performance
summary: How well a device that works in a cycle does its job, as what it delivers over what it costs. For a heat engine that is the net work over the heat supplied, the thermal efficiency. For a refrigerator or a heat pump it is the heat moved over the work put in, the coefficient of performance.
group: Thermodynamics
terms: [thermal efficiency, coefficient of performance, COP, heat engine, heat pump, refrigerator]
applies_to: [device=heat engine, device=refrigerator, device=heat pump]
formulas: [thermo.thermal_efficiency, thermo.coefficient_of_performance]
builds_on: [conservation-of-energy, work-and-heat]
---

# Thermal efficiency and coefficient of performance

## Three devices that work in a cycle

Each of the three takes its working fluid around a cycle, back to the state it started in, and exchanges heat with a hot body and a cold one.

- A **heat engine** takes in heat $Q_{in}$ from a hot source, turns part of it into net work $W_{net}$ and rejects the rest, $Q_{out}$, to a cold sink. A steam power plant and a car's engine are heat engines.
- A **refrigerator** takes in work $W_{in}$ to remove heat $Q_L$ from a cold space, and rejects heat $Q_H$ to warmer surroundings.
- A **heat pump** is the same machine with the other purpose: the heat $Q_H$ it delivers to a warm space.

![A heat engine and a refrigerator or heat pump between two reservoirs](../thermo/figures/heat_engine_and_refrigerator.svg)

Over a cycle the fluid's energy doesn't change, so the [energy balance](conservation-of-energy.md) leaves $W_{net} = Q_{in} - Q_{out}$ for the engine and $Q_H = Q_L + W_{in}$ for the other two.

## What you get over what you pay for

Each measure is the wanted output over the required input:

$$
\eta_{th} = \frac{W_{net}}{Q_{in}} \qquad \mathrm{COP}_R = \frac{Q_L}{W_{in}} \qquad \mathrm{COP}_{HP} = \frac{Q_H}{W_{in}}
$$

They are the [thermal efficiency](../thermo/thermal_efficiency.toml) and the [coefficient of performance](../thermo/coefficient_of_performance.toml), COP for short. From the energy balances, $\eta_{th} = 1 - Q_{out}/Q_{in}$, and a heat pump's coefficient is one more than the same machine's as a refrigerator. Rates, in kW, give the same ratios.

## What to expect

A thermal efficiency is always below 1, because an engine must reject some heat: that's the [second law](second-law.md). Car engines reach roughly 25 to 35 percent, large diesel engines and steam plants about 40, and combined gas and steam plants up to about 60.

A coefficient of performance is usually above 1, which is why it isn't called an efficiency: the work doesn't become the heat, it moves it. Values of 2 to 4 are common. Both measures have a ceiling set by the temperatures they work between, the [Carnot limit](carnot-limit.md).

## Not the same as

The [isentropic efficiency](isentropic-efficiency.md) rates a single turbine or compressor against an ideal one, not a cycle. The second-law efficiency of [exergy](exergy.md) analysis rates a cycle against its Carnot limit.
