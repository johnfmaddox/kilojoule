---
title: Strain energy
summary: The work done in deforming an elastic body, stored in it like the energy of a spring and given back when the load is taken off. It leads to deflections without solving for the deformed shape, and to the loads of an impact.
group: Solid mechanics
symbol: U
terms: [strain energy, strain energy density]
applies_to: [solids.topic=energy]
formulas: [solids.strain_energy_density, solids.axial_strain_energy, solids.castigliano_theorem]
builds_on: [stress, strain, hookes-law]
---

# Strain energy

## Work stored

A force that stretches a bar does work on it. If the material is elastic, the work isn't lost. It is stored in the stretched material, as in a spring, and the bar gives it back when the force is taken off. This stored work is the strain energy, $U$.

A load that is put on slowly grows from zero along with the deformation, so its work is the area under the straight line of force against stretch, half of their product. For a bar under an axial force $P$, which stretches by $PL/(AE)$, the [strain energy](../solids/axial_strain_energy.toml) is

$$
U = \frac{P^2 L}{2AE}
$$

The energy goes as the square of the load. Shafts in torsion and beams in bending have the same form, with the torque or the bending moment in the place of $P$.

## Energy in each unit of volume

Divide by the volume and the result depends only on the [stress](stress.md) and the material. The [strain energy density](../solids/strain_energy_density.toml) is the area under the stress-strain curve, $\sigma^2/(2E)$ for a material that follows [Hooke's law](hookes-law.md). Its value at the yield strength, the modulus of resilience, is the most energy the material can take in without a permanent set.

![A stress-strain curve of a ductile metal, the area under which is energy for each unit of volume](../solids/figures/stress_strain_curve.svg)

The part of this energy that changes the shape of the material, and not its volume, is the distortion energy of the von Mises [yield criterion](yield-criteria.md).

## What it is used for

- **Deflections.** The deflection at a load, in the load's direction, is the rate at which the strain energy grows with that load. This is [Castigliano's theorem](../solids/castigliano_theorem.toml). It finds a deflection of a frame or a curved member from the internal forces alone, and handles [statically indeterminate](statically-indeterminate.md) supports the same way.
- **Impact.** A falling weight gives up its potential energy to the member it strikes. Setting that equal to the strain energy at the largest deflection gives the [impact factor](../solids/impact_factor.toml), the number of times the weight's own stress and deflection are multiplied.
- **Fracture.** A crack grows when the strain energy released by its growth pays for the new surface. That is [Griffith's](../solids/griffith_fracture_stress.toml) idea, behind [fracture toughness](fracture-toughness.md).

![A beam under a force, with the deflection at the force](../solids/figures/castigliano.svg)
