---
title: System and control volume
summary: A system is whatever is chosen for study, set apart from its surroundings by a boundary. A closed system is a fixed mass that no matter enters or leaves; a control volume is a region of space that matter flows through.
group: Foundations
terms: [control volume, closed system, open system, control surface, control mass, system boundary]
applies_to: [system=closed system, system=control volume]
---

# System and control volume

## Drawing the boundary

Every analysis starts by choosing what is being studied. That is the system, and everything else is its surroundings. The surface between them is the boundary. It can be a real wall, like the inside of a tank, or an imagined surface, like a plane across a pipe, and it can move, as the face of a piston does.

The laws of thermodynamics are bookkeeping on this boundary: they compare what crosses it with what changes inside it. Nothing can be counted until the boundary is drawn, and most mistakes in an energy balance come from a boundary that was never made clear.

![A closed system and a control volume in steady flow, with the heat, work and mass that cross each boundary](../thermo/figures/energy_balances.svg)

## Closed system

A closed system, also called a control mass, is a fixed amount of matter. No mass crosses its boundary, but energy can, as [work and heat](work-and-heat.md). The gas in a piston and cylinder is one, and so is the water in a sealed tank. Its energy balance follows the same mass from one [state](state-and-properties.md) to another: [First law, closed system](../thermo/closed_system_energy.toml). A closed system that exchanges no energy either is called isolated.

## Control volume

A control volume, or open system, is a region of space that matter flows through: a turbine, a nozzle, a length of pipe, a whole power plant. Its boundary is the control surface. Mass crosses it at inlets and exits and carries energy with it, so the balance counts the flows as well as the heat and the work. Most control volumes of interest run at [steady state](steady-state.md), with nothing inside changing in time, and the balance is then between rates: [First law, steady flow](../thermo/steady_flow_energy.toml).

## Choosing between them

The choice is one of convenience. It doesn't change the physics, only the bookkeeping.

| | Closed system | Control volume |
|---|---|---|
| Mass crosses the boundary | no | yes |
| Energy crosses as | heat and work | heat, work, and the energy the flow carries |
| The balance is written | between two states of the same mass | between rates in and out, at one time |
| Typical use | a tank, a piston and cylinder | a turbine, compressor, nozzle or heat exchanger |

A formula's `system` says which of the two it was written for.
