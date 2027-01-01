---
title: Strain
summary: How much a material deforms, as a ratio with no units. A normal strain is a change of length for each unit of length, and a shear strain is the change of a right angle.
group: Solid mechanics
symbol: epsilon
terms: [strain, normal strain, shear strain]
formulas: [solids.normal_strain, solids.shear_strain]
builds_on: []
---

# Strain

## Deformation for each unit of length

A long bar stretches more than a short one under the same [stress](stress.md), so a stretch in millimeters says little about the material. Divide the stretch by the length it happened over and the result is the same for both bars. That ratio is the [normal strain](../solids/normal_strain.toml):

$$
\epsilon = \frac{\delta}{L}
$$

where $\delta$ is the change of a length $L$. It is positive when the length grows. A strain has no units, and in metals under working loads it is small, about a thousandth or less. It is often written in microstrain, millionths, or in percent.

![A bar in tension with the stress over a section and the stretch of its length](../solids/figures/axial_bar.svg)

## Shear strain

A shear stress doesn't change lengths. It changes angles: a square drawn on the material becomes a rhombus. The [shear strain](../solids/shear_strain.toml), $\gamma$, is the change of the angle between two lines that were at right angles, in radians. For a block of height $h$ whose top slides a small distance $\delta_s$ over its base, $\gamma = \delta_s/h$.

![A block sheared by a stress on its faces, its sides turned through a small angle](../solids/figures/shear_element.svg)

## Sideways strain

A bar that is pulled gets thinner as it gets longer. The sideways strain is a fixed fraction of the lengthwise one, with the opposite sign, and the fraction is Poisson's ratio: see [Hooke's law](hookes-law.md). So a stress in one direction gives strains in all three.

## Strain at a point

Like stress, the strain at a point depends on direction. Three numbers describe it in a plane: the normal strains along two axes and the shear strain between them. From these follow the strains along any other direction, and the directions in which the stretch is largest. A strain gauge measures the normal strain along its own axis, so three gauges at known angles, a rosette, give the whole state: see [Stress and strain at a point](../solids/theory/transformation.md).

## Other causes

Stress isn't the only cause of strain. A change of temperature strains a material with no stress at all: see [thermal expansion](thermal-expansion.md). The strain that stress causes is what [Hooke's law](hookes-law.md) gives. In a fluid the matching idea is the rate of strain, how fast the fluid is being deformed, which its [viscosity](viscosity.md) ties to the shear stress.
