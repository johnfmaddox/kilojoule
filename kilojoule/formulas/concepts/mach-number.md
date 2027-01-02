---
title: Mach number and the speed of sound
summary: The speed of sound is how fast a small change of pressure travels through a fluid, and the Mach number is a flow's speed over it. Below about Mach 0.3 a gas flows as if it couldn't be compressed, and above Mach 1 the flow is supersonic.
group: Dimensionless groups
symbol: Ma
terms: [Mach number, speed of sound, subsonic, supersonic, sonic, compressible flow, Mach angle, Mach cone, Mach wave]
applies_to: [flow=compressible]
formulas: [fluids.mach_number, fluids.speed_of_sound, fluids.mach_angle]
builds_on: [ideal-gas, specific-heats, dimensionless-groups]
---

# Mach number and the speed of sound

## The speed of sound

A change of pressure made at one place in a fluid doesn't reach the rest of it at once. It spreads as a wave, and a small one travels at the speed of sound $c$. The stiffer the fluid is against being squeezed, and the lighter it is, the faster the wave. In an [ideal gas](ideal-gas.md)

$$
c = \sqrt{\gamma R T}
$$

where $\gamma$ is the [ratio of specific heats](specific-heats.md), $R$ the gas constant of that gas and $T$ its absolute temperature. So the speed of sound in a gas depends on its temperature alone: 340 m/s in air at 15 °C. Liquids are far stiffer, and sound in water travels at about 1480 m/s.

## The Mach number

The Mach number compares a flow's speed $V$ with the speed of sound in the fluid at that place:

$$
\mathrm{Ma} = \frac{V}{c}
$$

It has no units, and it sorts flows into kinds:

| Mach number | The flow is | What that means |
|---|---|---|
| Below about 0.3 | as good as incompressible | the density changes by less than 5 percent, and [Bernoulli's equation](bernoulli-equation.md) holds |
| 0.3 to 1 | subsonic, compressible | the density changes, but the flow still adjusts smoothly to what's ahead |
| 1 | sonic | the condition at the throat of a [choked](choked-flow.md) nozzle |
| Above 1 | supersonic | [shock waves](shock-waves.md) appear |

A compressible flow is one in which the density changes enough to count. Every gas can be compressed, but one that flows slowly hardly is. A formula marked `flow = compressible` is for the fast flows, and nearly all of them take an ideal gas with constant specific heats.

![A source of sound that moves slower than sound, at a Mach number of 0.5: the circular waves it sent out earlier, each centered where the source was then, lie one inside the next, crowded together ahead of the source and spread apart behind it, so the sound gets ahead of the source](figures/subsonic_source.svg)

## Faster than sound

Pressure waves are how a fluid learns of a body ahead: they run upstream, and the fluid starts to move aside before it arrives. In a supersonic flow they can't run upstream. A source that moves faster than sound leaves its waves behind, inside a Mach cone of half-angle $\mu$, the Mach angle, with $\sin \mu = 1/\mathrm{Ma}$.

![A source of sound moving faster than sound, with the waves it has sent out lying inside a cone](../fluids/figures/mach_cone.svg)

Fluid outside the cone hasn't felt the body at all. That's why a supersonic flow changes speed and direction abruptly, through shocks, where a subsonic one adjusts gradually. A disturbance too weak to be a shock lies along a line at the Mach angle to the flow, a Mach wave.

The speed of sound in a Mach number is the local one, at the temperature of the moving gas there, so the Mach number changes along a flow wherever the temperature does.
