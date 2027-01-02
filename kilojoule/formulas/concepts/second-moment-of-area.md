---
title: Second moment of area
summary: A property of a section's shape that measures how far its area lies from an axis. It sets how stiff and how strong a beam of that section is in bending, and the polar second moment does the same for a round shaft in torsion.
group: Solid mechanics
symbol: I
terms: [second moment of area, polar second moment of area, polar second moment, section modulus, radius of gyration, neutral axis]
formulas: [solids.second_moment_of_area, solids.parallel_axis_theorem, solids.polar_second_moment]
builds_on: []
---

# Second moment of area

## Area times distance squared

Take a flat shape and an axis in its plane. Split the shape into small pieces of area, multiply each by the square of its distance from the axis, and add them up. The sum is the second moment of area about that axis:

$$
I = \int y^2 \thinspace dA
$$

Its units are a length to the fourth power. It is often called the moment of inertia of the area, though it has nothing to do with mass. Because the distance is squared, area far from the axis counts for much more than area near it. A rectangle of width $b$ and height $h$ has $I = bh^3/12$ about the axis through its middle: twice the height gives eight times the value.

![Sections and the dimensions their second moments of area are written with](../solids/figures/section_shapes.svg)

## Why bending depends on it

A beam bends about a line through its section where the length doesn't change, the neutral axis. It passes through the centroid, the center of the section's area. The strain, and so the [stress](stress.md), grows in proportion to the distance from it. Adding up the moments of those stresses over the section brings in $\int y^2 dA$, so both results of bending carry $I$:

- the stress at a distance $y$ from the neutral axis is $My/I$ in size, the [flexure formula](../solids/flexure_formula.toml);
- the curvature is $M/(EI)$, so the product $EI$ is the beam's stiffness in bending.

This is why a beam is deep and not wide, and why an I-section puts most of its area in two flanges far from the neutral axis.

## Related properties

- The **section modulus**, $S = I/c$, divides by the distance $c$ to the farthest fiber, so the largest bending stress is simply $M/S$.
- The **radius of gyration**, $r = \sqrt{I/A}$, is the distance at which all of the area would give the same $I$. It measures how slender a column is: see [buckling](buckling.md).
- The **polar second moment of area**, $J$, takes distances from a point, the center of a shaft, and does for torsion what $I$ does for bending. For a round section it is $I_x + I_y$.

## Another axis

The tables give $I$ about an axis through the centroid. About a parallel axis a distance $d$ away it is larger by $Ad^2$, the [parallel axis theorem](../solids/parallel_axis_theorem.toml). That is how the $I$ of a section built from simple parts is found: shift each part's own value to the common centroid and add. A section also has two directions, its principal axes, about which $I$ is largest and smallest. In kiloJoule, [`kj.sections`](../../../docs/sections.md) does all of this for a section made of parts.

![A section's centroidal axis and a parallel axis a distance away](../solids/figures/parallel_axis.svg)
