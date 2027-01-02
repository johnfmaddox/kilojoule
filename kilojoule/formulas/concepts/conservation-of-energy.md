---
title: Conservation of energy
summary: Energy is never created or destroyed, so the energy that enters a system, less the energy that leaves, is the change in the energy it stores. Written for a chosen system, this is an energy balance, and it is the first law of thermodynamics.
group: Foundations
terms: [conservation of energy, energy balance, first law of thermodynamics, energy equation, internal energy]
applies_to: [law=first law]
formulas: [thermo.closed_system_energy, thermo.steady_flow_energy]
builds_on: [system-and-control-volume]
---

# Conservation of energy

## The principle

Energy can change its form and move from place to place, but the total never changes. Applied to a [system](system-and-control-volume.md), a fixed mass or a region of space with a boundary drawn around it, that gives a balance:

$$
E_{\mathrm{in}} - E_{\mathrm{out}} = \Delta E_{\mathrm{st}}
$$

What crosses the boundary inward, less what crosses it outward, is the change in what's stored inside. Divided by the time it takes, the same statement is a balance of rates, $\dot{E}_ {\mathrm{in}} - \dot{E}_ {\mathrm{out}} = dE_{\mathrm{st}}/dt$, in watts. The first law of thermodynamics is this statement with heat counted as a transfer of energy.

![Two energy balances: a control volume, a dashed boundary around a region that energy enters and leaves and in which energy is generated and stored, and a surface, a thin dashed box around a piece of a solid's face, where what arrives on one side is what leaves on the other](figures/energy_balance.svg)

## One law in three subjects

Each subject writes the balance with the terms that matter to it.

| Where | The balance | What's in it |
|---|---|---|
| Thermodynamics, a closed system | $Q - W = \Delta U$ | heat in, work out, and the change in the internal energy that the system's matter holds: [First law, closed system](../thermo/closed_system_energy.toml) |
| Thermodynamics, a steady flow | $\dot{Q} - \dot{W} = \dot{m}(h_e - h_i)$, with kinetic and potential energy where they matter | the energy a stream carries in and out, as [enthalpy](enthalpy.md): [First law, steady flow](../thermo/steady_flow_energy.toml) |
| Fluid mechanics | the pressure, speed and height of a flow, each as a head | mechanical energy alone, with what friction turns to heat counted as a [head loss](head-and-head-loss.md): [Mechanical energy balance](../fluids/mechanical_energy_balance.toml) |
| Heat transfer | $\dot{E}_ {\mathrm{in}} - \dot{E}_ {\mathrm{out}} + \dot{E}_ g = \dot{E}_ {\mathrm{st}}$ | thermal energy, with $\dot{E}_ g$ for the [heat generated](heat-generation.md) inside from electrical, chemical or nuclear energy |

In the last row, generation isn't energy from nowhere. It's another form of energy turning into thermal energy inside the boundary, counted as a source because the balance follows thermal energy alone.

## Using it

Every analysis goes the same way. Draw the boundary. Decide whether the system is at a [steady state](steady-state.md), which makes the storage term zero. List every way energy crosses the boundary: [heat, work](work-and-heat.md) and flowing mass. Then write the balance and fill in each term.

A surface is a system too. It has no volume, so it stores nothing, and what reaches it has to leave it: conduction to a wall's surface equals the convection and radiation from it.

## What it doesn't say

The balance counts energy. It doesn't say how fast heat flows, which is the job of the rate equations for [conduction, convection and radiation](modes-of-heat-transfer.md). And it doesn't say which way a process can go, which is the [second law](second-law.md).
