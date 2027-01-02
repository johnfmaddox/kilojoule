---
title: Work and heat
summary: "The two ways energy crosses the boundary of a closed system: heat, which a temperature difference drives, and work, which is every other transfer. Both depend on the path of the process. A process with no heat transfer, or a boundary that lets none through, is called adiabatic."
group: Thermodynamics
terms: [boundary work, shaft work, flow work, path function, adiabatic]
formulas: [thermo.polytropic_boundary_work, thermo.isothermal_boundary_work]
builds_on: [system-and-control-volume, state-and-properties]
---

# Work and heat

## Energy in transit

The energy of a [closed system](system-and-control-volume.md) changes only when energy crosses its boundary, and it crosses in two ways. Heat, $Q$, is energy transferred because the system and its surroundings are at different temperatures. Work, $W$, is any other transfer: a force acting through a distance, a turning shaft, an electric current.

Neither is something a system contains. A system has energy. Heat and work exist only while crossing the boundary, and once inside they can't be told apart. A process with no heat transfer is adiabatic: the boundary is well insulated, or the process is too quick for heat to flow. A surface that lets no heat through is called adiabatic too.

## Signs and symbols

The formulas here count heat as positive when it enters the system, and work as positive when the system does it on its surroundings. The energy balance of a closed system is then $Q - W = \Delta U$ ([First law, closed system](../thermo/closed_system_energy.toml)). Some books count work done on the system as positive, which changes that sign, so check before combining formulas from two sources.

Lower case $q$ and $w$ are amounts for each unit of mass, in kJ/kg. A dot marks a rate: $\dot{Q}$ and $\dot{W}$, in kW. Formulas for heat transfer write the [heat rate](heat-rate-and-heat-flux.md) as $q$, in watts.

## Boundary work

When a gas pushes a piston outward, the force on the piston times the distance it moves is work done by the gas. For a [quasi-equilibrium process](state-and-properties.md), and for each unit of mass,

$$
w_b = \int_1^2 p \mathrm{d}v
$$

This is the area under the path on pressure-volume axes, positive in an expansion and negative in a compression.

![Boundary work as the area under a process on pressure-volume axes, for a polytropic expansion and an isothermal one](../thermo/figures/boundary_work.svg)

The area depends on the path, so two processes between the same two states do different amounts of work. Work is a path function, and so is heat. That's why neither is a property. The integral has a closed form for the common paths: [polytropic](../thermo/polytropic_boundary_work.toml), [isothermal](../thermo/isothermal_boundary_work.toml), and $p(v_2 - v_1)$ at constant pressure.

## Shaft work and flow work

Shaft work is carried by a rotating shaft. It's what a turbine delivers and what a compressor or a pump takes. Flow work, $pv$ for each unit of mass, is the work of pushing fluid across the boundary of a control volume. It's counted inside the [enthalpy](enthalpy.md) of the stream, so the work in a steady-flow energy balance is shaft work and electrical work only.
