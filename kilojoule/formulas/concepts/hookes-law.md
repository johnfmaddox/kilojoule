---
title: Hooke's law
summary: Up to a limit, the strain of a material is in proportion to the stress on it, and it springs back when the load is taken off. The ratio is the modulus of elasticity, a property of the material.
group: Solid mechanics
symbol: E
terms: ["Hooke's law", modulus of elasticity, "Young's modulus", shear modulus, "Poisson's ratio", linear elastic]
formulas: [solids.hookes_law, solids.hookes_law_shear, solids.shear_modulus, solids.poisson_ratio]
builds_on: [stress, strain]
---

# Hooke's law

## Stress in proportion to strain

Load a bar of steel lightly and it stretches a little. Double the load and the stretch doubles. Take the load off and the bar returns to its first length. This behavior is called linear elastic: elastic because the deformation is recovered, linear because it is in proportion to the load. Written for the material instead of the bar, it is [Hooke's law](../solids/hookes_law.toml):

$$
\sigma = E \epsilon
$$

The [stress](stress.md) $\sigma$ is in proportion to the [strain](strain.md) $\epsilon$, and the constant $E$ is the modulus of elasticity, also called Young's modulus. It is the slope of the first, straight part of the material's stress-strain curve, and it has the units of stress. It measures stiffness, not strength. Steel has about 200 GPa and aluminum about 70 GPa, so an aluminum part deflects about three times as much as a steel one of the same shape under the same load, whichever is the stronger.

![A stress-strain curve of a ductile metal, straight at first, then yielding](../solids/figures/stress_strain_curve.svg)

## Shear, and the sideways strain

Shear follows the same law with its own constant, the shear modulus $G$. [Hooke's law in shear](../solids/hookes_law_shear.toml) is $\tau = G\gamma$, with the shear stress $\tau$ and the shear strain $\gamma$.

A bar in tension also narrows. The ratio of the sideways strain to the lengthwise strain, with its sign changed, is [Poisson's ratio](../solids/poisson_ratio.toml), $\nu$. For most metals it is near 0.3, and for rubber, which hardly changes its volume, it is near 0.5.

## Two constants are enough

A material that behaves the same in every direction, an isotropic one, has only two independent elastic constants. Given $E$ and $\nu$, the [shear modulus](../solids/shear_modulus.toml) follows:

$$
G = \frac{E}{2(1+\nu)}
$$

With stresses in more than one direction, each strain gets a part from each stress through Poisson's ratio. That is the [generalized Hooke's law](../solids/generalized_hookes_law.toml).

## Where it stops

Hooke's law holds up to about the yield strength of a metal, where permanent deformation starts: see [strength](strength-and-factor-of-safety.md). Nearly every formula of solid mechanics assumes it. Because the law is linear, the effects of separate loads add, which is the basis of [superposition](superposition.md), and the work done in deforming the material is stored as [strain energy](strain-energy.md) and given back on unloading.
