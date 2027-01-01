---
title: Principal stresses and Mohr's circle
summary: At any point of a loaded body there are planes at right angles that carry no shear stress. The normal stresses on them, the principal stresses, are the largest and the smallest at the point, and Mohr's circle shows how the stresses change as the plane turns.
group: Solid mechanics
symbol: sigma_1
terms: [principal stress, "Mohr's circle", principal plane, principal direction]
formulas: [solids.principal_stresses, solids.maximum_in_plane_shear_stress, solids.principal_angle]
builds_on: [stress]
---

# Principal stresses and Mohr's circle

## The same point, another plane

The [stress](stress.md) at a point is described by the stresses on the faces of a small element there: $\sigma_x$, $\sigma_y$ and $\tau_{xy}$ for an element in a plane. Those numbers belong to the element's directions as much as to the point. Turn the element and the same state of stress gives other numbers, by the [stress transformation](../solids/plane_stress_normal.toml) equations, which are nothing but the balance of forces on a wedge cut from the element.

![A plane stress element, and the same point's stresses on an element turned through an angle](../solids/figures/stress_transformation.svg)

## Principal stresses

As the element turns, the normal stress on a face rises and falls. At one angle it is as large as it gets, and on that face the shear stress is exactly zero. The face at right angles to it carries the smallest normal stress, also with no shear. These two faces are the principal planes, their normal stresses are the [principal stresses](../solids/principal_stresses.toml), and the [angle](../solids/principal_angle.toml) to them is the principal direction. In three dimensions there are three, written in order $\sigma_1 \ge \sigma_2 \ge \sigma_3$.

The principal stresses are what the material feels, whatever axes the analysis used. Brittle materials break across the plane of the largest tension, and the [yield criteria](yield-criteria.md) for ductile ones are written with them.

## The largest shear stress

Halfway between the principal planes, at 45 degrees to them, the shear stress is largest. It is half the difference of the two principal stresses. Taking all three principal stresses, the [largest shear stress of all](../solids/absolute_maximum_shear_stress.toml) is $(\sigma_1 - \sigma_3)/2$. In a thin part with no stress on its surface, one principal stress is zero, and it has to be counted among the three: see [plane stress](plane-stress-and-plane-strain.md).

## Mohr's circle

Plot the normal stress on a face against the shear stress on it, for every angle of the face, and the points lie on a circle. Its center is at the average normal stress $(\sigma_x + \sigma_y)/2$. Its radius is the largest in-plane shear stress. The two points where it crosses the axis are the principal stresses. A turn of the element through an angle is a turn around the circle through twice that angle.

![Mohr's circle for plane stress, with its center, its radius and the principal stresses](../solids/figures/mohr_circle.svg)

The circle is a picture of the transformation equations, and it makes the results easy to remember and to check. In kiloJoule, [`kj.stress.State`](../../../docs/stress.md) finds all of these from the stresses on one element and draws the circle. Strains transform the same way, with half the shear strain in the place of the shear stress.
