---
title: Radiation in an enclosure
status: draft
updated: 2027-01-01
---

# Radiation in an enclosure

`kj.radiation.Enclosure` solves radiation exchange among any number of diffuse, gray surfaces that together form an enclosure. You name the surfaces, give each its area, its emissivity, and either its temperature or its net radiation rate, and give the view factors you know. The enclosure fills in the other view factors, solves the radiation network, and gives each surface's net radiation rate, radiosity and (where you gave the rate) temperature, all with units.

```python
import kilojoule as kj
from kilojoule.symbols import *

oven = kj.radiation.Enclosure()
oven.surface('heater', A=Quantity(1, 'm^2'), epsilon=0.8, T=Quantity(500, 'K'))
oven.surface('load', A=Quantity(1, 'm^2'), epsilon=0.8, T=Quantity(300, 'K'))
oven.surface('walls', A=Quantity(2, 'm^2'), q=0)   # insulated: reradiating
oven.view_factor('heater', 'load', 0.5)
oven.solve()
oven.q['heater']      # 1682.6 W
oven.T['walls']       # 433.45 K
oven.table()
```

For two surfaces, or three with one of them reradiating, the formulas `two_surface_enclosure`, `radiation_shield` and `reradiating_surface_enclosure` give the same answers in one line. The enclosure is for the rest: three or more surfaces at different temperatures, a surface with a heat input instead of a temperature, an opening to the surroundings.

## The surfaces

| Call | What it does |
| --- | --- |
| `surface(name, A, epsilon, T=...)` | a surface held at temperature `T` |
| `surface(name, A, epsilon, q=...)` | a surface with net radiation rate `q` leaving it (W): a heater, or a surface cooled at a known rate (negative `q`) |
| `surface(name, A, q=0)` | a reradiating surface: insulated, with no convection. Its emissivity doesn't matter, so it needn't be given |
| `view_factor(i, j, F)` | the view factor from surface `i` to surface `j` |
| `solve()` | solves the network; returns the enclosure |

A plain number is taken to be in SI units: m², K, W.

Each surface is opaque, diffuse and gray, isothermal, and has a uniform radiosity. If a surface's temperature or radiosity varies a lot over it, divide it into several surfaces.

An opening, such as a furnace door or a cavity facing the sky, is a black surface (`epsilon=1`) the size of the opening, at the temperature of the surroundings it faces.

At least one surface needs a temperature: net rates alone don't fix the temperatures.

## View factors

Give the view factors that a table or a formula gives you (`kj.formulas.view_factor_2d`, `view_factor_3d` and the others listed [below](#related-formulas)), or that `kj.radiation.view_factor` finds for two flat polygons (see [View factors between polygons](#view-factors-between-polygons)). The enclosure finds the rest from:

- reciprocity, $A_i F_{ij} = A_j F_{ji}$;
- summation: the view factors from a surface add to 1, since an enclosure's surfaces see only one another.

A surface's view factor to itself is found the same way when it can be. The outer of two concentric cylinders sees itself, and summation finds that. When the rest can't be found without it, a surface's view factor to itself is taken as 0, as a flat or convex surface's is. This is done one surface at a time, starting with the surface that has the fewest unknown view factors.

> [!warning] Give the view factor of a concave surface to itself
>
> If a surface is concave (a hemispherical dome, a cavity) and its view factor to itself isn't fixed by the others, give it with `view_factor(name, name, F)`. Otherwise it may be taken as 0.

`oven.F` is the full array of view factors, in the order the surfaces were added, as a dimensionless quantity. If some can't be found, or the given ones don't add to 1 from some surface or break reciprocity, it raises an error that names them.

## View factors between polygons

`kj.radiation.view_factor(i, j)` finds the view factor from one flat polygon to another, wherever they are: parallel, at an angle, touching along an edge, of different shapes. Each polygon is its corners in order, each corner as `(x, y, z)`, with units of length or as plain numbers in one unit. `kj.radiation.rectangle(corner, side_1, side_2)` makes the four corners of a rectangle from one corner and the two sides that leave it, and `kj.radiation.area(polygon)` gives a polygon's area.

```python
floor = kj.radiation.rectangle((0, 0, 0), (4, 0, 0), (0, 3, 0))       # 4 by 3, lying flat
window = [(0, 1, 1), (0, 2, 1), (0, 2, 2), (0, 1, 2)]                 # 1 by 1, in the wall x = 0
F = kj.radiation.view_factor(floor, window)                           # 0.0177
kj.radiation.area(floor)*F == kj.radiation.area(window)*kj.radiation.view_factor(window, floor)   # reciprocity
```

- Each polygon faces the side the other's center is on, so you don't say which way a surface faces.
- A part of either polygon that's behind the other's plane sees nothing of it and is left out. The factor is still for the whole of polygon `i`.
- For rectangles in parallel or perpendicular planes, the formulas `view_factor_3d` and `view_factor_rectangles` give the same numbers in closed form.

> [!warning] Nothing is taken to be in the way
>
> The view factor is for two surfaces with a clear view of each other. If a third surface blocks part of the view, the result is too large.

The method is Sparrow's contour integral, $A_i F_{ij} = \frac{1}{2\pi}\oint\oint \ln r\thinspace d\mathbf{r}_ i \cdot d\mathbf{r}_ j$, around the two outlines. The integral along each straight side is taken in closed form and the other numerically, as in Walton's NIST report (2002). Results agree with the closed forms to six digits or better.

## View factors from the library

The formula library has the geometries that come up most. Each formula's page has a figure that shows what its symbols measure.

| You have | Formula |
| --- | --- |
| one surface wholly inside another: concentric spheres, a pipe in a duct, an object in a room | `view_factor_enclosed_surface` |
| long surfaces that keep their cross-section: plates, cylinders | `view_factor_2d`, or `crossed_strings` for any two |
| rectangles in parallel or perpendicular planes | `view_factor_3d` where they line up, `view_factor_rectangles` anywhere |
| coaxial disks and rings | `view_factor_disks_rings` |
| the inside of a cylinder, a cone or a frustum, with its ends | `view_factor_cylinder`, `view_factor_cone` |
| sections of a tube's wall, each at its own temperature | `view_factor_cylinder_sections` |
| a tube's wall whose temperature changes smoothly along it | `view_factor_cylinder_ring` and `cylinder_ring_kernel`, for an integral equation |
| the gap between two concentric cylinders of finite length | `view_factor_concentric_cylinders` |
| parts of the inside of a sphere, a dome | `view_factor_inside_sphere` |
| a sphere and a disk, a rectangle, a surface around its axis, or another sphere | `view_factor_sphere`, `view_factor_between_angles`, `view_factor_spheres` |
| a wall and the rows of tubes in front of it | `view_factor_tube_rows` |
| a small surface and a rectangle or a disk | `view_factor_element` |
| a small surface and a sphere, whichever way it faces | `view_factor_element_sphere` |
| a small surface beside a cylinder, such as a target near a flame | `view_factor_element_cylinder` |
| a cavity and itself | `cavity_view_factor` |

![Two coaxial rings in parallel planes, and the inside of a cone's frustum with its two ends](../kilojoule/formulas/heat_transfer/figures/view_factors_coaxial.svg)

A formula that covers several pairs of surfaces takes the pair as an option. The inside of a furnace shaped like a frustum, 2 m across at the base, 1 m across at the top and 1.2 m tall:

```python
shape = dict(r_1=qty(1, "m"), r_2=qty(0.5, "m"), L=qty(1.2, "m"))
F_side_base = kj.formulas.view_factor_cone(**shape, pair="side to base")      # 0.463
F_side_top = kj.formulas.view_factor_cone(**shape, pair="side to top")        # 0.079
F_side_side = kj.formulas.view_factor_cone(**shape, pair="side to itself")    # 0.458, and the three add to 1
```

Two of these have no closed form, two separate spheres and more than one row of tubes: the formula works them out numerically, to six digits.

## What the enclosure solves

Each surface's radiosity $J_i$ is unknown. Between two surfaces is a space resistance $1/(A_i F_{ij})$ (Bergman Eq. 13.21). Between a surface's blackbody emissive power and its radiosity is a surface resistance $(1 - \varepsilon_i)/(\varepsilon_i A_i)$ (Eq. 13.19). For each surface:

- held at $T_i$: $\dfrac{\sigma T_i^4 - J_i}{(1 - \varepsilon_i)/(\varepsilon_i A_i)} = \sum_j A_i F_{ij} (J_i - J_j)$, or $J_i = \sigma T_i^4$ for a black surface;
- given its net rate $q_i$: $q_i = \sum_j A_i F_{ij} (J_i - J_j)$.

These are linear in the radiosities, so the enclosure solves them all at once. A surface's net rate then follows from its radiosity. A surface given its rate has its temperature from $\sigma T_i^4 = J_i + q_i (1 - \varepsilon_i)/(\varepsilon_i A_i)$.

## Results

| | |
| --- | --- |
| `q[name]`, `surface.q` | net radiation leaving the surface (W); negative if it gains |
| `T[name]`, `surface.T` | temperature: given, or found |
| `J[name]`, `surface.J` | radiosity (W/m²) |
| `exchange(i, j)` | net radiation from `i` to `j`, $A_i F_{ij} (J_i - J_j)$ |
| `table()` | every surface and its results, as text; a notebook shows the solved enclosure as a table |

The net rates add to zero over the enclosure.

## Uncertainty

Every result carries the [uncertainty](uncertainty.md) of the areas, the emissivities, the temperatures, the net rates and the view factors you give. An emissivity from a table is seldom known better than this:

```python
epsilon = Quantity(0.80, '', uncertainty=0.05)
unsure = kj.radiation.Enclosure()
unsure.surface('heater', A=Quantity(1, 'm^2'), epsilon=epsilon, T=Quantity(500, 'K', uncertainty=5))
unsure.surface('load', A=Quantity(1, 'm^2'), epsilon=Quantity(0.80, '', uncertainty=0.05), T=Quantity(300, 'K'))
unsure.surface('walls', A=Quantity(2, 'm^2'), q=0)
unsure.view_factor('heater', 'load', Quantity(0.50, '', uncertainty=0.02))
unsure.solve()
print(unsure.table())
```

```text
surface         A (m²)           ε       T (K)              q (W)          J (W/m²)
heater               1 0.80 ± 0.05     500 ± 5  (1.68 ± 0.13)e+03 (3.12 ± 0.17)e+03
load                 1 0.80 ± 0.05      300.00 (-1.68 ± 0.13)e+03   (8.8 ± 1.2)e+02
walls                2           – 433.5 ± 6.3                  0 (2.00 ± 0.12)e+03
```

- **How it's found.** The enclosure is solved again with each uncertain value raised and lowered by its uncertainty, and half the difference is that value's part in each result. `unsure.q['heater'].uncertainty_budget()` lists the parts.
- **The view factors it fills in** follow the ones you gave, by reciprocity and summation, and so does their uncertainty. If you give a factor that the ones before it already fix, it follows from them too: a surface's view factors can't each change alone and still add to 1.
- **The same material twice.** Two surfaces given one emissivity, the same variable, change together. Two values typed or given separately change independently, as above.
- **Polygons.** `view_factor`, `rectangle` and `area` carry the uncertainty of corners given with units. A view factor is then a dimensionless quantity. Where the corners have uncertainties of their own, one of them can move out of the polygon's plane by its uncertainty, and the polygon is then taken as flat triangles between its corners. The uncertainty takes two more integrations for each uncertain value, which `%%kilojoule --uncertainty quick` leaves out.

What the ± leaves out is the model's: surfaces that aren't gray, diffuse or at one temperature.

## Related formulas

- `blackbody_exchange`: two black surfaces (Eq. 13.13)
- `surface_radiative_resistance`, `space_radiative_resistance`: the network's resistances
- `surface_radiation_rate`: a surface's net rate from its temperature and radiosity
- `two_surface_enclosure`, `radiation_shield`, `reradiating_surface_enclosure`: the closed forms of Table 13.3 and Eqs. 13.23–13.30
- `view_factor_reciprocity`, and the view factors [listed above](#view-factors-from-the-library)
- `cavity_apparent_emissivity`: the emissivity a cavity's opening appears to have
