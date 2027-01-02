---
title: Enthalpy
summary: The property h = u + p v, a fluid's internal energy plus the work of pushing it into place against the pressure around it. It is the energy each unit mass of a flowing stream carries across a boundary, in kJ/kg.
group: Thermodynamics
symbol: h
terms: [enthalpy]
builds_on: [state-and-properties, work-and-heat, system-and-control-volume]
---

# Enthalpy

## What it is

Enthalpy is a combination of properties that turns up so often it has a name and a symbol of its own:

$$
h = u + p v
$$

$u$ is the specific internal energy: the energy of the molecules' motion and of the forces between them, for each unit of mass. $p$ is the pressure and $v$ the specific volume. Since $u$, $p$ and $v$ are [properties](state-and-properties.md), $h$ is one too, in kJ/kg. For a mass $m$ the total is $H = m h$.

## Why a flowing fluid carries it

Fluid entering a [control volume](system-and-control-volume.md) has to be pushed in against the pressure at the inlet. Pushing in a unit mass, of volume $v$, against a pressure $p$ takes the [flow work](work-and-heat.md) $pv$. So each unit mass that crosses the boundary brings its internal energy and the flow work done on it, and together they are $h$.

That's why the energy balances of [steady-flow devices](steady-flow-devices.md) are written in enthalpy. The work of an adiabatic turbine is the drop in $h$ across it, the heat added in a boiler is the rise in $h$, and a [throttling valve](../thermo/throttling_valve.toml) leaves $h$ as it was.

Enthalpy appears in a closed system too. When a gas is heated in a cylinder at constant pressure, some of the heat goes into the boundary work $p \Delta v$, and the heat added is $\Delta u + p \Delta v = \Delta h$.

## Finding a change in it

Only differences in enthalpy matter. Where its zero lies is a convention, and it differs from one table to another, so take both values of a difference from the same source.

| Substance | Change in enthalpy |
|---|---|
| Any, from a table or a property lookup | $h_2 - h_1$, each found at its own state |
| An [ideal gas](ideal-gas.md) | depends on temperature alone: $c_p (T_2 - T_1)$ with a constant [specific heat](specific-heats.md) |
| A liquid or a solid | $c (T_2 - T_1) + v (p_2 - p_1)$ |
| Boiling or condensing at constant pressure | the [latent heat](latent-heat.md) $h_{fg}$ |

The shortcut $c_p \Delta T$ is for ideal gases only. For steam or a refrigerant near saturation, look both values up.
