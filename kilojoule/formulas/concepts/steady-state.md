---
title: Steady state and transient
summary: At steady state nothing at any point of a system changes with time, so the system stores nothing and what enters equals what leaves. A transient is the change on the way from one steady state to another.
group: Foundations
terms: [steady state, steady flow, steady operation, transient, unsteady]
applies_to: [operation=steady, operation=transient, conduction=steady, conduction=transient]
builds_on: [conservation-of-energy]
---

# Steady state and transient

## What steady means

A system is at steady state when nothing at any point of it changes with time: not the temperature, the pressure or the velocity there. A steady flow is the same idea for a moving fluid. The fluid may speed up as it passes through a nozzle, but the velocity at each point of the nozzle stays what it was.

Steady isn't the same as still, and it isn't the same as uniform. Heat flows through the wall of a house all night at a steady rate, and the wall is warmer on one side than the other the whole time.

| Word | What doesn't change |
|---|---|
| Steady | anything, with time, at a fixed point |
| Uniform | a quantity, from one point to another |
| Equilibrium | anything at all, because nothing is driving a change |

## What it does to a balance

A system at steady state stores nothing, so the storage term of every balance is zero. For [energy](conservation-of-energy.md),

$$
\dot{E}_{\mathrm{in}} - \dot{E}_{\mathrm{out}} = \frac{dE_{\mathrm{st}}}{dt} = 0
$$

and for [mass](conservation-of-mass.md), the flow in equals the flow out. Time drops out of the problem, and differential equations in time become algebra. That's why most formulas assume a steady state, and why a formula's `operation` or `conduction` says so. A [thermal resistance](thermal-resistance.md) is defined only for one.

## Transient

A transient, or unsteady, process is one in which something does change with time: an engine warming up, a casting cooling, a tank filling. The system is storing energy or mass, or giving it up, and the storage term stays in the balance. The answer is now a history, such as a temperature as a function of time, and the question is usually how long.

When the surroundings hold steady, a transient runs toward a steady state and ends there. How long it takes is set by a [time constant](lumped-capacitance.md) for a body at one temperature, and by the [Fourier number](fourier-number.md) for conduction within a solid.

## Close to steady

Some flows are steady only on average. In [turbulent flow](laminar-and-turbulent-flow.md) the velocity at a point fluctuates all the time, and the formulas use its mean. And a process that changes slowly can often be treated as steady at each instant, which is called quasi-steady: the heat loss from a house is worked out hour by hour with steady formulas while the weather changes.
