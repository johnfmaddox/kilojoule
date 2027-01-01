---
title: Thermal expansion
summary: Most materials grow when they warm and shrink when they cool, by a strain in proportion to the change of temperature. A part that is free to grow has no stress from it, and one that is held does.
group: Solid mechanics
symbol: alpha
terms: [thermal expansion, coefficient of thermal expansion, thermal strain, thermal stress]
applies_to: [solids.loading=thermal]
formulas: [solids.thermal_strain, solids.thermal_stress]
builds_on: [strain]
---

# Thermal expansion

## Strain without stress

Warm a bar and it gets longer, with no force on it at all. The [strain](strain.md) is in proportion to the change of temperature:

$$
\epsilon_T = \alpha\thinspace\Delta T
$$

This is the [thermal strain](../solids/thermal_strain.toml), and $\alpha$ is the coefficient of thermal expansion, a property of the material with units of one over temperature. Steel has about $12 \times 10^{-6}$ per kelvin and aluminum about twice that. The strain is the same in every direction, so a part grows in proportion and keeps its shape, and a hole grows as if it were filled with the same material.

The numbers are small, but so are the strains that stresses cause. A change of 100 K strains steel as much as a stress of about 240 MPa does.

![A bar that warms: free at one end it lengthens, and held between walls it is compressed](../solids/figures/thermal_bar.svg)

## Stress comes from restraint

A part that is free to grow just grows. Stress appears only when something stops the growth.

- A bar held between two rigid walls can't lengthen. The walls press on it with whatever force brings it back to its first length, which gives the [thermal stress](../solids/thermal_stress.toml) $-E\alpha\thinspace\Delta T$, compression when it warms. The length of the bar doesn't enter.
- Two materials joined together, such as a steel bolt through an aluminum sleeve, want to grow by different amounts. Each restrains the other.
- One part of a body that is hotter than the rest is held back by the cooler part around it. An uneven temperature causes stress with no outside restraint at all.

These are [statically indeterminate](statically-indeterminate.md) problems. The thermal strain is added to the strain from stress, and the condition that the parts still fit gives the forces.

## Uses and precautions

Expansion joints in bridges and loops in long pipes give the growth somewhere to go. A shrink fit uses it on purpose: a heated hub slips over a shaft and grips it when it cools. A thermostat's strip of two metals bends because one side grows more than the other.

## Volume, and fluids

A solid's volume grows by about three times its linear coefficient. For a fluid only the volume has a meaning, and its coefficient is written $\beta$. For an ideal gas $\beta$ is one over the absolute temperature. It is what makes warm fluid lighter than cold, and so it appears in the [Grashof and Rayleigh numbers](rayleigh-number.md) of free convection.
