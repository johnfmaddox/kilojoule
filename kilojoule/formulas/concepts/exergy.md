---
title: Exergy
summary: The most useful work that could be had from a system, a stream or a heat transfer as it comes to equilibrium with its environment. Unlike energy, exergy isn't conserved, and every irreversibility destroys some of it.
group: Thermodynamics
symbol: X
terms: [exergy, dead state, exergy destruction, second-law efficiency, work potential, exergetic efficiency]
applies_to: [topic=exergy]
formulas: [thermo.flow_exergy, thermo.closed_system_exergy, thermo.exergy_destruction]
builds_on: [second-law, entropy, reversible-and-isentropic-processes, carnot-limit]
---

# Exergy

## What energy is worth

Energy measures quantity, and exergy measures what the energy is worth. The exergy of a system is the most useful work it could deliver if it were brought [reversibly](reversible-and-isentropic-processes.md) into equilibrium with its environment, exchanging heat with nothing else. Older texts call it availability. It has the units of energy, kJ, or kJ/kg for each unit of mass.

The environment is taken to be so large that nothing done to it changes its temperature $T_0$ or its pressure $p_0$. A system at $T_0$ and $p_0$, at rest, is at the dead state: it can't drive anything, and its exergy is zero. So exergy depends on two things, the state and the environment, and a value of it needs both stated.

## Its forms

| What | Exergy |
|---|---|
| A mass in a closed system, for each kilogram | $\phi = (u - u_0) + p_0 (v - v_0) - T_0 (s - s_0)$ |
| A flowing stream, for each kilogram | $\psi = (h - h_0) - T_0 (s - s_0)$, plus its kinetic and potential energy |
| Heat $Q$ crossing a boundary at temperature $T$ | $Q (1 - T_0/T)$, the work a [Carnot engine](carnot-limit.md) would make of it |
| Work | all of it |

A subscript 0 marks a property of the same substance at the dead state. In each form the term with $T_0$ is the part of the energy that the [second law](second-law.md) says must end up in the environment as heat: the [entropy](entropy.md) that came in has to go somewhere.

## Destroyed, not conserved

A reversible process hands on all the exergy it receives. A real one generates entropy $S_{gen}$ and destroys exergy in proportion:

$$
X_{destroyed} = T_0 S_{gen}
$$

The exergy destroyed is the work that was there to be had and wasn't. The second-law efficiency of a device, or its exergetic efficiency, is the exergy it recovers over the exergy it uses up, so it is 1 only for a reversible device.

![Energy and exergy of the steam through a turbine, for each kilogram: the energy that goes in all comes out, while part of the exergy is destroyed](figures/exergy_bars.svg)

## Not the same as energy

Energy is conserved and exergy is not. Energy depends on the state alone, and exergy on the environment too. The two can rank losses very differently. The condenser of a steam power plant throws away about half of the fuel's energy, but as heat barely warmer than the environment, which carries almost no exergy. The large loss of exergy is in the boiler, where combustion and heat transfer across a large temperature difference destroy work potential while losing very little energy.
