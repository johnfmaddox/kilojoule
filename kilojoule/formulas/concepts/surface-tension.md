---
title: Surface tension
summary: The pull along the surface between a liquid and a gas or another liquid, as if the surface were a stretched skin. It is a force for each unit of length, in N/m, and it shapes drops, bubbles, thin films and the liquid in narrow tubes.
group: Fluid flow
symbol: sigma
terms: [surface tension, capillary rise, capillary number, capillary pressure, capillary length, contact angle, meniscus, Young-Laplace, Young–Laplace, Weber number, Bond number]
formulas: [fluids.young_laplace, fluids.capillary_rise, fluids.weber_number]
builds_on: [hydrostatic-pressure, dimensionless-groups]
---

# Surface tension

## A surface in tension

Inside a liquid, a molecule is pulled equally by its neighbors on every side. At the surface it has neighbors on one side only, and the result is that the surface behaves like a stretched skin that tries to shrink. The surface tension $\sigma$ is the force this skin exerts across each unit of length of a line drawn in it, in N/m. It is also the energy needed to make each unit of new surface, which is why a free drop pulls itself into a sphere, the shape with the least surface.

Water against air has $\sigma$ = 0.073 N/m at 20 °C, which is high for a liquid: most oils and solvents have 0.02 to 0.03 N/m. It falls as the liquid warms, and is zero at the critical point, where liquid and vapor become one.

## Pressure inside a drop or a bubble

A curved surface in tension squeezes what is inside it. For a drop, or a bubble in a liquid, of radius $R$, the pressure inside is higher than outside by

$$
\Delta p = \frac{2 \sigma}{R}
$$

This is the [Young–Laplace equation](../fluids/young_laplace.toml), and the difference is also called the capillary pressure. The smaller the drop, the larger it is: about 150 Pa for a water drop of 1 mm radius, and a thousand times that for one of 1 μm.

![Capillary rise in a tube, with the contact angle at the wall, and the pressure inside a drop](../fluids/figures/surface_tension.svg)

## Wetting and capillary rise

Where a liquid surface meets a solid, it makes a contact angle with it. A small angle means that the liquid wets the solid, as water wets clean glass. An angle above 90 degrees means that it doesn't, as with mercury on glass. In a narrow tube that the liquid wets, the curved surface, called the meniscus, pulls the liquid up until the weight of the column balances the pull: this is [capillary rise](../fluids/capillary_rise.toml). Water climbs about 30 mm in a glass tube 1 mm across inside. A liquid that doesn't wet the tube is pushed down instead.

## When it matters

Surface tension matters at small scales. Weight and surface tension are in balance at the capillary length, $\sqrt{\sigma/\rho g}$, which is 2.7 mm for water: drops and menisci smaller than that are shaped by surface tension. For a flow, a [dimensionless group](dimensionless-groups.md) makes the comparison. The [Weber number](../fluids/weber_number.toml) sets inertia against surface tension, the [Bond number](../heat_transfer/bond_number.toml) weight, and the [capillary number](../fluids/capillary_number.toml) viscous forces. Where they are about one or less, surface tension shapes the flow: in sprays, coating films and wicks, and in the bubbles and films of [boiling](boiling-curve.md) and [condensation](film-condensation.md). It also decides how hot a liquid must be before its first bubble can grow ([nucleation](nucleation.md)).
