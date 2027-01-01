---
title: Reversible and isentropic processes
summary: A reversible process is an ideal one that generates no entropy, so it could be undone and leave no trace. One that is also adiabatic keeps its entropy constant and is called isentropic. Real processes are measured against both.
group: Thermodynamics
terms: [reversible process, reversible, reversibly, internally reversible, irreversible process, irreversible, irreversibility, irreversibilities, isentropic process, isentropic, isentropically]
formulas: [thermo.isentropic_temperature, thermo.isentropic_pressure]
builds_on: [entropy, second-law]
---

# Reversible and isentropic processes

## Reversible: the ideal

A process is reversible if it could be run backward so that the system and its surroundings both return to where they started, with nothing left changed. Put another way, it generates no [entropy](entropy.md). No real process manages that. Something irreversible always takes part:

- friction, in a bearing or in a flowing fluid;
- heat transfer across a temperature difference;
- a gas or a liquid dropping in pressure with nothing to push against, as through a valve;
- mixing, and chemical reactions such as combustion.

These are called irreversibilities. A reversible process is the limit as they're made small. It matters because it's the best case: of all the processes between the same end states, the reversible one gives the most work, or takes the least.

## Internally reversible

A process is internally reversible if nothing irreversible happens inside the system's boundary. There may still be irreversibility outside it, usually the heat transfer between the system and surroundings at another temperature. The ideal cycles of engines are internally reversible and no more, which is why they fall short of the [Carnot limit](carnot-limit.md).

## Isentropic: reversible and adiabatic

Adiabatic means with no heat transfer. Then no entropy crosses the boundary with heat, and the entropy balance leaves $s_2 - s_1 = s_{gen} \ge 0$: the entropy of the fluid can only rise or stay the same. If the process is also reversible, it stays the same:

$$
s_2 = s_1
$$

That is an isentropic process. It is the ideal for turbines, compressors, pumps and nozzles, which exchange little heat, and it fixes the ideal exit state: the exit pressure with the inlet's entropy. For an ideal gas with constant specific heats it has a closed form, $p v^\gamma$ constant: see the [temperature](../thermo/isentropic_temperature.toml) and the [pressure](../thermo/isentropic_pressure.toml) at the end of an isentropic process.

## Three words to keep apart

| Process | Heat transfer | Entropy generated | Entropy of the fluid |
|---|---|---|---|
| Adiabatic | none | zero or more | rises or stays the same |
| Reversible | any | zero | rises with heat in, falls with heat out |
| Isentropic | none | zero | stays the same |

An adiabatic process isn't isentropic unless it's reversible. A throttling valve is adiabatic, and the entropy rises through it. How close a real adiabatic device comes to the isentropic one is its [isentropic efficiency](isentropic-efficiency.md).
