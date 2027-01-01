---
title: State, property and process
summary: A property is a characteristic of a system that has a value whenever the system is in equilibrium, such as its pressure, temperature or specific volume. The values of its properties are its state, and a process is a change from one state to another.
group: Thermodynamics
terms: [thermodynamic state, thermodynamic property, thermodynamic properties, intensive property, intensive properties, extensive property, extensive properties, state postulate, state function, thermodynamic equilibrium, quasi-equilibrium process, quasi-equilibrium, quasi-static]
formulas: [thermo.gibbs_phase_rule]
builds_on: [system-and-control-volume]
---

# State, property and process

## Properties and the state

A property is any characteristic of a [system](system-and-control-volume.md) whose value doesn't depend on how the system got there: pressure $p$, temperature $T$, volume, mass, energy. The state is the condition those values describe. Two samples of a substance with the same values are in the same state, whatever their histories.

A system has one value of each property only when it is in equilibrium: the same temperature and pressure throughout, and no tendency to change by itself. Thermodynamics works with equilibrium states.

## Intensive, extensive and specific

An extensive property depends on how much matter there is, and an intensive one doesn't. Dividing an extensive property by the mass gives a specific property, written in lower case, which is intensive. Formulas and tables work in specific properties, so they hold for any amount.

| Kind | Examples |
|---|---|
| Intensive | temperature $T$, pressure $p$, density $\rho$ |
| Extensive | mass $m$, volume $V$, internal energy $U$, entropy $S$ |
| Specific | specific volume $v = V/m$, and likewise $u$, $h$ and $s$ |

## How many properties fix a state

The state postulate answers this: for a simple compressible substance, one of fixed composition with no electric, magnetic or surface effects, two independent intensive properties fix the state. Given those two, every other property follows from a table, an [equation of state](equations-of-state.md) or a property lookup.

Temperature and pressure are independent in a single phase. While a liquid boils they aren't, because each pressure has one [saturation temperature](saturation-and-quality.md), and a second property is needed, such as the quality: the fraction of the mass that is vapor. The [Gibbs phase rule](../thermo/gibbs_phase_rule.toml) gives the count for mixtures and for several phases.

## Process, path and cycle

A process is a change from one state to another, and the series of states it passes through is its path. A process slow enough that the system stays close to equilibrium all the way is a quasi-equilibrium, or quasi-static, process. Only such a process can be drawn as a line on a diagram of properties. Some paths have names: isothermal for constant temperature, isobaric for constant pressure, isochoric for constant volume, and [isentropic](reversible-and-isentropic-processes.md) for constant entropy. A cycle is a series of processes that returns to its first state.

The change in a property depends only on the two end states, which is why a property is also called a state function. [Work and heat](work-and-heat.md) depend on the path between the states, and that is what makes them different from properties.
