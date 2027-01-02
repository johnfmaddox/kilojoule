---
title: Entropy
summary: A property of matter that heat carries across a boundary and that every real process generates. It is never destroyed, and that is how the second law is put into numbers.
group: Thermodynamics
symbol: s
terms: [entropy, entropy generation, entropy generated, entropy balance, specific entropy, entropy change]
formulas: [thermo.second_law_closed_system, thermo.second_law_steady_flow, thermo.entropy_generation_heat_transfer]
builds_on: [second-law, state-and-properties, work-and-heat]
---

# Entropy

## A property, defined by its change

Entropy, $S$, is a property, as energy and volume are: its value is fixed by the [state](state-and-properties.md). It is defined through its change. When a system at the absolute temperature $T$ takes in a small amount of heat $\delta Q$ in a [reversible](reversible-and-isentropic-processes.md) process, its entropy rises by

$$
dS = \frac{\delta Q_{rev}}{T}
$$

Its units are kJ/K, and the specific entropy $s$, for a unit mass, is in kJ/kg·K. On the scale of molecules it measures disorder, the number of ways the molecules can share their energy, and it rises when a substance is heated, melts or evaporates, or when a gas spreads into more room at the same temperature.

Because it's a property, its change between two states is the same whatever the process between them, reversible or not. Its value is looked up as enthalpy's is, and for an ideal gas it has a closed form: the [entropy change of an ideal gas](../thermo/ideal_gas_entropy_change.toml).

## The entropy balance

Energy is conserved. Entropy isn't: it can be generated, though never destroyed. So its balance has one more term than an energy balance:

$$
\Delta S_{system} = \sum \frac{Q}{T_b} + \sum m_i s_i - \sum m_e s_e + S_{gen}
$$

Heat $Q$ that enters across a boundary at the absolute temperature $T_b$ brings entropy $Q/T_b$ with it, and heat that leaves takes entropy out. Mass carries its own entropy, in at the inlets $i$ and out at the exits $e$. Work carries none. The last term is the entropy generated inside the system, and the [second law](second-law.md) says it is never negative. The library has the balance for a [closed system](../thermo/second_law_closed_system.toml) and for a [steady flow](../thermo/second_law_steady_flow.toml).

![The entropy that crosses a system's boundary, drawn as a dashed line: heat Q that enters where the boundary is at T_b carries Q/T_b, the mass that flows in and out carries its own, and work carries none, while inside the system the entropy generated is never negative](figures/entropy_balance.svg)

## What generates it

Anything irreversible: friction, heat flowing across a temperature difference, mixing, a fluid dropping in pressure through a valve, combustion, current in a resistance. When heat $Q$ passes from a body at $T_H$ to one at $T_L$, for example, the cold body gains more entropy than the hot one loses, and the difference is the [entropy generated](../thermo/entropy_generation_heat_transfer.toml):

$$
S_{gen} = Q \left( \frac{1}{T_L} - \frac{1}{T_H} \right)
$$

The entropy generated measures what a process loses. Multiplied by the temperature of the surroundings, it's the work that could have been had and wasn't: the [exergy](exergy.md) destroyed.

## What it doesn't say

The entropy of a system can fall: a hot casting loses entropy as it cools, because heat leaving takes entropy with it. What can't fall is the total, the system's entropy together with that of everything it exchanges heat with.

A process with no heat transfer, an adiabatic one, doesn't keep entropy constant either, unless it's also reversible. Only then is it [isentropic](reversible-and-isentropic-processes.md).
