---
title: View factor
summary: The fraction of the radiation leaving one surface that lands directly on another. It depends only on the shapes, sizes and positions of the two surfaces, not on their temperatures or what they're made of.
group: Radiation
symbol: F_ij
terms: [view factor, configuration factor, angle factor, reciprocity relation, reciprocity, summation rule]
applies_to: [radiation=view factors]
formulas: [heat_transfer.view_factor_reciprocity, heat_transfer.view_factor_2d, heat_transfer.view_factor_3d]
builds_on: [blackbody]
---

# View factor

## What it is

Radiation travels in straight lines, so how much two surfaces exchange depends on how well each can see the other. The view factor $F_{ij}$ is the fraction of the radiation leaving surface $i$ that strikes surface $j$ directly. It's a number from 0 to 1, and it's also called a configuration factor.

For diffuse surfaces, which send radiation out equally in all directions, and evenly from every part of their area, it's pure geometry. Some values need no calculation. Two large parallel plates close together see only each other, so the factor between them is 1. A flat or convex surface can't see itself, so $F_{ii} = 0$, while a concave one can. And everything that leaves a convex body goes to the surface that encloses it.

![Three pairs of surfaces with known view factors: aligned parallel rectangles, coaxial parallel disks, and perpendicular rectangles with a common edge](../heat_transfer/figures/view_factors_3d.svg)

## Two rules

[Reciprocity](../heat_transfer/view_factor_reciprocity.toml) ties the two directions together through the areas:

$$
A_i F_{ij} = A_j F_{ji}
$$

An enclosure is a set of surfaces that together close off a space. The summation rule says that the radiation leaving one of them all lands somewhere in the enclosure, so its view factors, $F_{ii}$ included, add to one.

An enclosure of $N$ surfaces has $N^2$ view factors, and the two rules leave only $N(N-1)/2$ of them to be found from the geometry.

## Finding one

| The surfaces | Formula |
|---|---|
| One wholly inside another | [a convex surface inside another](../heat_transfer/view_factor_enclosed_surface.toml) |
| Long, with the same cross-section all along | [two-dimensional geometries](../heat_transfer/view_factor_2d.toml), or [crossed strings](../heat_transfer/crossed_strings.toml) for any pair |
| Rectangles and disks that line up | [three-dimensional geometries](../heat_transfer/view_factor_3d.toml) |
| Rectangles anywhere in parallel or perpendicular planes | [rectangles of any size and offset](../heat_transfer/view_factor_rectangles.toml) |

The [Radiation](../heat_transfer/theory/radiation.md) page lists many more, and [Radiation in an enclosure](../../../docs/radiation.md) has a tool that works out the factor between any two flat polygons and fills in the rest of an enclosure by the two rules.

## What to watch for

The factor isn't symmetric: $F_{ij}$ and $F_{ji}$ are equal only when the two areas are. It says where radiation goes, not how much there is, which takes the surfaces' temperatures and [emissivities](emissivity-and-absorptivity.md). And a tabulated factor assumes a clear view: anything standing between the surfaces lowers it.

It isn't the [conduction shape factor](shape-factor.md) either, though some books call both a shape factor.
