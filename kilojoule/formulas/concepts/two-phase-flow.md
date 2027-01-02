---
title: Two-phase flow
summary: A liquid and a gas, most often a liquid and its own vapor, flowing together in one channel, as in a boiler tube, an evaporator or a condenser. The vapor takes most of the room and moves faster than the liquid, and the friction is far higher than for either alone.
group: Fluid flow
terms: [two-phase flow, two-phase multiplier, two-phase friction, two-phase pressure drop, two-phase frictional pressure drop, void fraction of a two-phase flow, homogeneous model, separated flow model, slip ratio, Martinelli parameter, Lockhart-Martinelli method]
applies_to: [phase=two-phase]
formulas: [fluids.void_fraction, fluids.homogeneous_density, fluids.two_phase_friction_gradient]
builds_on: [saturation-and-quality, friction-factor, mass-flow-rate]
---

# Two-phase flow

## Two fluids in one channel

In a two-phase flow a liquid and a gas share a channel. Usually they're a liquid and its own vapor, in a boiler tube, an evaporator or a condenser, and sometimes two substances, such as water and air. They don't blend into one uniform fluid. The vapor is far less dense, so it takes most of the room and runs ahead of the liquid, and the two arrange themselves in patterns that change along the channel: bubbles in liquid, then large slugs of vapor, then annular flow, a film of liquid on the wall around a core of vapor.

![Flow boiling in a heated tube: bubbles in liquid at first, then a liquid film around a vapor core as the quality rises](../heat_transfer/figures/flow_boiling_tube.svg)

## What describes it

| Quantity | Symbol | What it is |
|---|---|---|
| Mass flux | $m''$ | mass flow rate of both phases over the channel's cross-section, kg/s·m² |
| Quality | $X$ | the vapor's share of the mass flow |
| Void fraction | $\alpha$ | the vapor's share of the cross-section |
| Slip ratio | $S$ | the vapor's velocity over the liquid's |

The void fraction is far larger than the [quality](saturation-and-quality.md). In water boiling at atmospheric pressure, vapor that is a tenth of the mass fills over nine tenths of the tube. The homogeneous model takes both phases at one velocity, a slip ratio of 1, and treats them as a single fluid with a [mixture density](../fluids/homogeneous_density.toml). A separated flow model lets the vapor slip ahead, which gives a smaller [void fraction](../fluids/void_fraction.toml).

![Four lengths of a vertical tube in which gas and liquid flow upward together, as the share of gas grows: bubbly flow, with small bubbles spread through the liquid; slug flow, with bullet-shaped bubbles nearly as wide as the tube and liquid between them; annular flow, with a film of liquid on the wall around a core of gas; and mist flow, with drops carried by the gas past a dry wall](figures/flow_patterns.svg)

## Pressure drop

The pressure falls along a two-phase flow for three reasons: friction, the acceleration of the mixture as liquid turns to vapor, and in a channel that rises, the weight of the fluid. The friction is written as the pressure gradient of a single-phase flow, found from a [friction factor](friction-factor.md), times a two-phase multiplier $\phi^2$. The Lockhart-Martinelli method multiplies the gradient of the liquid flowing alone in the channel, and chooses $\phi^2$ by the Martinelli parameter, whose square is that gradient over the one of the vapor flowing alone. Multipliers run from a few to a few hundred, and the best correlations are good to about 30 percent.

## Flow boiling

A liquid that boils as it's pumped through a heated channel makes its own two-phase flow. The quality rises along the channel, and the patterns follow one another: bubbles, slugs, a film on the wall, and then drops in vapor. How much heat the wall passes on depends on which of them is there, and above all on whether the wall is still wet. [Flow boiling regimes](flow-boiling.md) goes through them in order. A formula marked `phase = flow boiling` is for this heat transfer, and one marked `phase = two-phase` for the pressure drop or the void fraction of any liquid flowing with its vapor or a gas.
