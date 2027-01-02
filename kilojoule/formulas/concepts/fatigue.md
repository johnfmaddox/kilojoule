---
title: Fatigue
summary: The failure of a part under a stress that repeats, at a level far below the strength it shows under a steady load. A crack starts, usually at a stress raiser, grows a little with each cycle, and ends in a sudden break.
group: Solid mechanics
symbol: S_e
terms: [fatigue, endurance limit, fatigue limit, S-N curve, stress amplitude, mean stress]
applies_to: [solids.loading=cyclic]
formulas: [solids.stress_amplitude, solids.basquin_equation, solids.fatigue_safety_factor]
builds_on: [stress, strength-and-factor-of-safety, stress-concentration]
---

# Fatigue

## Failure by repetition

Bend a paper clip once and it holds. Bend it back and forth twenty times and it snaps. A load that a part carries easily once can break it when it is applied thousands or millions of times. This is fatigue, and it is the cause of most failures of machine parts: shafts, springs, bolts, anything that turns or vibrates.

It happens in three stages. A small crack starts, nearly always at the surface and at a [stress concentration](stress-concentration.md). The crack grows a little with every cycle. When what is left of the section can't carry the load, it breaks at once. There is little or no yielding to give warning, even in a ductile material.

## Describing a cycle

What matters is how the [stress](stress.md) changes, so a cycle is described by two numbers in place of one: the [stress amplitude](../solids/stress_amplitude.toml) $\sigma_a$, half the range between the largest and the smallest stress, and the [mean stress](../solids/cycle_mean_stress.toml) $\sigma_m$, their average. A rotating shaft under a steady bending load has a fully reversed cycle, with zero mean.

![A stress that cycles between a largest and a smallest value, with its amplitude and its mean](../solids/figures/stress_cycle.svg)

## The S-N curve

Test many specimens, each at its own amplitude, and count the cycles to failure. The plot of amplitude against life, on logarithmic axes, is the S-N curve, or stress-life curve. It falls along a nearly straight line, which [Basquin's equation](../solids/basquin_equation.toml) describes. Fatigue data scatter widely: lives at one amplitude can differ by a factor of ten.

![A stress-life curve, falling along a straight line on logarithmic axes](../solids/figures/sn_curve.svg)

For steels the curve levels off after about a million cycles. Below that stress, the endurance limit $S_e$, also called the fatigue limit, the part lasts indefinitely. It is roughly half the ultimate strength for a polished laboratory specimen, and less for a real part with a rough surface or a larger size. Aluminum and most other metals have no such limit, and a strength at a stated number of cycles is used.

## Mean stress and notches

A tensile mean stress shortens the life, because it holds the crack open. Criteria such as [Goodman's](../solids/fatigue_safety_factor.toml) trade the amplitude against the mean: the larger the mean stress, the smaller the amplitude the part survives.

A notch counts for more in fatigue than under a steady load, though a little less than its full stress concentration factor. The [fatigue notch factor](../solids/fatigue_notch_factor.toml) is the part of it that applies.

## Two other approaches

When the loads are high enough to yield the material in each cycle, and lives are short, strain is the better measure: the [strain-life relation](../solids/coffin_manson.toml). When a crack is already there, its growth is followed cycle by cycle with the [stress intensity factor](fracture-toughness.md), by the [Paris law](../solids/paris_law.toml).
