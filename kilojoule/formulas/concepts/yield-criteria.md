---
title: Yield criteria
summary: Rules that say when a ductile material under stresses in several directions starts to yield, from its yield strength in a simple tension test. Each turns the state of stress into one equivalent stress, the von Mises stress or the Tresca stress.
group: Solid mechanics
symbol: sigma_vm
terms: [yield criterion, von Mises stress, von Mises, Tresca stress, Tresca, distortion energy]
formulas: [solids.von_mises_stress, solids.tresca_stress]
builds_on: [principal-stresses, strength-and-factor-of-safety]
---

# Yield criteria

## The question

A tension test gives the [yield strength](strength-and-factor-of-safety.md) for a stress in one direction. A point on a shaft has a bending stress and a shear stress together, and the wall of a tank has tension in two directions. No one of these stresses alone says whether the material yields. A yield criterion is a rule that combines them into one number to compare with the yield strength.

Two facts from experiment shape the rules for ductile metals. Yielding is a sliding of planes of atoms past each other, driven by shear. And a stress that is equal in all directions, like the pressure deep under water, causes no yielding however large it is. So a criterion should depend on the differences between the [principal stresses](principal-stresses.md), not on their size.

## Maximum shear stress: Tresca

The simplest rule says yielding starts when the largest shear stress reaches the value it has in a tension test at yield, $S_y/2$. The largest shear stress is half the difference of the largest and the smallest principal stress, so the [Tresca stress](../solids/tresca_stress.toml) to compare with $S_y$ is

$$
\sigma_T = \sigma_1 - \sigma_3
$$

## Distortion energy: von Mises

The second rule uses the part of the [strain energy](strain-energy.md) that changes the shape of the material and not its volume, the distortion energy. Yielding starts when it reaches its value at yield in a tension test. The [von Mises stress](../solids/von_mises_stress.toml) is the equivalent stress that results:

$$
\sigma' = \sqrt{\frac{(\sigma_1-\sigma_2)^2 + (\sigma_2-\sigma_3)^2 + (\sigma_3-\sigma_1)^2}{2}}
$$

It takes all three differences. For a normal stress $\sigma$ with a shear stress $\tau$, as on a shaft, it is $\sqrt{\sigma^2 + 3\tau^2}$.

![The distortion energy ellipse around the maximum shear stress hexagon, in the plane of two principal stresses](../solids/figures/yield_surfaces.svg)

## Which to use

Plotted for two principal stresses, Tresca is a hexagon and von Mises is the ellipse through its corners. They agree for tension in one direction and differ most in pure shear, by 15 %. Tests on ductile metals fall closer to the ellipse, so the von Mises stress is the usual choice, and Tresca is the safer and simpler one. With either, the [factor of safety](strength-and-factor-of-safety.md) against yielding is $S_y$ over the equivalent stress.

Neither applies to a brittle material, which breaks by tension and is stronger in compression: it needs a criterion with both strengths, such as [Coulomb-Mohr](../solids/brittle_coulomb_mohr.toml).
