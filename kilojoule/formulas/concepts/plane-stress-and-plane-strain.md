---
title: Plane stress and plane strain
summary: Two ways a three-dimensional problem becomes a two-dimensional one. In plane stress the stresses across the thickness are zero, as in a thin plate. In plane strain the strains across the thickness are zero, as in a long or thick body held by the material around it.
group: Solid mechanics
symbol: sigma_z
terms: [plane stress, plane strain]
formulas: [solids.plane_stress_from_strains, solids.generalized_hookes_law]
builds_on: [stress, strain, hookes-law]
---

# Plane stress and plane strain

## Plane stress

A free surface carries no [stress](stress.md): nothing pushes on it. In a thin plate loaded in its own plane, both faces are free and they are close together, so the stresses across the thickness, $\sigma_z$, $\tau_{xz}$ and $\tau_{yz}$, are close to zero all the way through. What is left is $\sigma_x$, $\sigma_y$ and $\tau_{xy}$. That is plane stress.

It covers most of what is measured and calculated: the wall of a pressure vessel, the surface of a shaft or a beam, a sheet with a hole. Every point on an unloaded surface is in plane stress, which is why a strain gauge on a surface is enough to find the stresses there, with [Hooke's law for plane stress](../solids/plane_stress_from_strains.toml).

The plate is free to change its thickness, and it does: by [Poisson's ratio](hookes-law.md), $\epsilon_z$ is not zero.

## Plane strain

Now take a body that is long or thick in the $z$ direction, with the same loading at every section: a dam, a roller, the material deep inside a thick plate ahead of a crack. The material on each side of a slice keeps it from getting thicker or thinner, so $\epsilon_z$ is zero. That is plane strain.

Holding the thickness takes a stress. From the [generalized Hooke's law](../solids/generalized_hookes_law.toml) with $\epsilon_z = 0$,

$$
\sigma_z = \nu\thinspace (\sigma_x + \sigma_y)
$$

so in plane strain there is a third stress, though it isn't an independent one.

## Why the difference matters

- **The largest shear stress.** In plane stress the zero stress across the thickness is one of the three [principal stresses](principal-stresses.md). When the two in-plane ones have the same sign, the largest shear stress is out of the plane, and larger than the in-plane formula gives.
- **Yielding.** The third stress of plane strain raises the stress at which the material yields, by holding it in from the sides.
- **Fracture.** A thin plate, in plane stress, yields over a larger zone at a crack tip and resists the crack better. A thick one, in plane strain, gives the lowest, and so the standard, value of the [fracture toughness](fracture-toughness.md).

A formula that has both forms takes `state = "plane stress"` or `state = "plane strain"`.
