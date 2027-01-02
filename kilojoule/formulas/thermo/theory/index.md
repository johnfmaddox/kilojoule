---
title: Thermodynamics
summary: "The science of energy: how much of it a system holds, how it moves as heat and work, and how much of it can be turned to use. Its two laws stand behind every engine, refrigerator, compressor and power plant."
builds_on: [system-and-control-volume, state-and-properties, conservation-of-energy, conservation-of-mass]
---

# Thermodynamics

## What the subject is about

Thermodynamics deals with energy and with what happens to matter when energy moves. A fuel burns and a shaft turns. A gas is squeezed and warms. A liquid evaporates and chills what it touches. Of any such change the subject asks two questions: where does the energy go, and how good can the result be? It answers both from the states at the start and at the end, without following the change in detail.

It doesn't say how fast anything happens. The rate at which heat crosses a wall belongs to [heat transfer](../../heat_transfer/theory/index.md), and the pressure a flow loses on its way belongs to [fluid mechanics](../../fluids/theory/index.md). Thermodynamics gives both of them their energy balances and their properties.

## Four ideas carry it

Everything in the subject is built from four ideas, and each has a page of its own.

| Idea | What it says |
|---|---|
| [System](../../concepts/system-and-control-volume.md) | Choose what to study and draw a boundary around it: a fixed mass, or a region that fluid flows through. |
| [State](../../concepts/state-and-properties.md) | At equilibrium a substance is described by its properties, and two of them fix all the others. |
| First law | [Energy is conserved](../../concepts/conservation-of-energy.md). It crosses a boundary as [heat and work](../../concepts/work-and-heat.md), and with any mass that flows. |
| [Second law](../../concepts/second-law.md) | Changes go one way by themselves. [Entropy](../../concepts/entropy.md) keeps the score, and it sets the best that any device can do. |

## Two laws, two kinds of answer

The first law is bookkeeping: the energy that enters a system either leaves it or stays. The second law is a limit. A heat engine shows both at once.

![A heat engine and a refrigerator or heat pump, each between a hot and a cold reservoir](../figures/heat_engine_and_refrigerator.svg)

By the first law, the net work of the engine is the heat it takes in less the heat it rejects. By the second, it must reject some: no engine turns all of its heat into work, and the fraction it can turn is capped by the two temperatures it works between. A refrigerator is the same picture run backward, with work going in to move heat from cold to hot. Problems about amounts need the first law. Problems about limits, losses and efficiencies need the second as well.

## How a problem is worked

Nearly every problem goes the same way, whatever the device:

1. Choose the system and draw its boundary. Decide whether it is a closed system or a control volume.
2. Fix each state. Find two independent properties, then look up the rest, or use the formulas for an [ideal gas](../../concepts/ideal-gas.md).
3. Write the balances: mass, then energy, and entropy when the question is about a limit or a loss.
4. Add what is known of each process: its path, such as constant pressure or constant entropy, or the efficiency of the device.

In a kiloJoule notebook the states go in [a table](../../../../docs/tables.md), the properties come from [lookups by substance](../../../../docs/substances.md), and each balance is a formula from the pages below.

## The topics, in order

The first three pages are the core, and are best read in order. The other five each apply the core to one field, and can be read in any order after it.

| Topic | What it adds |
|---|---|
| [The first law: energy balances](energy-balances.md) | The energy balance for a fixed mass and for a device in steady flow, boundary work, and the scores of a cycle. |
| [Ideal gases](ideal-gases.md) | A substance whose properties are simple formulas, and the processes that compress and expand it. |
| [The second law: entropy and efficiencies](second-law.md) | The Carnot limits, the entropy balance, and the isentropic efficiencies of real devices. |
| [Gas power cycles](gas-power-cycles.md) | Ideal-gas processes joined into the Otto, Diesel and Brayton cycles of engines and gas turbines. |
| [Exergy](exergy.md) | Both laws in one quantity: the work a state or a stream could give, and how much of it a process destroys. |
| [Property relations and equations of state](property-relations.md) | How properties depend on one another, and models of real gases and vapors. |
| [Moist air and cooling towers](moist-air.md) | Air with water vapor in it: humidity, and the energy balances of air conditioning. |
| [Combustion](combustion.md) | Fuel and air in the right proportion, and the heat that burning releases. |

## Before you start

The subject needs little beforehand: the ideas of force, work and kinetic and potential energy from mechanics, pressure as a force on an area, and enough calculus to read a derivative and an integral. Two habits matter more than any formula. Use absolute temperature and absolute pressure wherever a formula multiplies or divides by them, and carry units through every line. kiloJoule does the second for you: [Your first notebook](../../../../docs/first-notebook.md) shows how.
