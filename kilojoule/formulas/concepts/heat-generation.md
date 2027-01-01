---
title: Heat generation
summary: The conversion of electrical, chemical or nuclear energy to thermal energy inside a material, at a rate for each unit of volume in W/m³. It makes the heat flow grow along its path and bends the temperature profile.
group: Conduction
symbol: q_dot
terms: [heat generation, volumetric heat generation, heat generated per unit volume]
applies_to: [conduction=generation]
formulas: [heat_transfer.generation_surface_temperature, heat_transfer.plane_wall_generation_temperature, heat_transfer.radial_generation_temperature]
builds_on: [fouriers-law, conservation-of-energy, steady-state]
---

# Heat generation

## What it is

Heat is generated inside a material wherever another form of energy turns into thermal energy there: an electric current in a wire or a heating element, fission in a nuclear fuel rod, a chemical reaction such as the curing of concrete, microwaves absorbed in food, metabolism in living tissue. No energy is created. In the material's [energy balance](conservation-of-energy.md) the conversion is a source, written $\dot{q}$, the rate for each unit of volume, in W/m³. For a wire that carries a current $I$ through an electrical resistance $R_e$, it's $I^2 R_e$ over the wire's volume.

A formula marked `generation` is for a solid with such a source. Most other conduction formulas assume there's none.

## What it does to the temperature

Without generation, the same heat passes through every layer of a wall. With it, each layer adds its own share, so the flux grows toward the cooled surface and the temperature profile bends. For uniform generation in a plane wall of thickness $2L$ with both faces at $T_s$, it's a parabola:

$$
T(x) = T_s + \frac{\dot{q} L^2}{2k}\left(1 - \frac{x^2}{L^2}\right)
$$

$x$ is measured from the midplane, where the temperature is highest, and $k$ is the wall's [thermal conductivity](fouriers-law.md). The peak is $\dot{q}L^2/(2k)$ above the surface in the wall, $\dot{q}r_o^2/(4k)$ in a long rod of radius $r_o$, and $\dot{q}r_o^2/(6k)$ in a sphere. Because the heat rate isn't the same all along the path, a [thermal resistance](thermal-resistance.md) can't stand for a layer that generates heat.

![A plane wall of thickness 2L, a long cylinder and a sphere of radius r_o, each in a fluid that cools its surface](../heat_transfer/figures/symmetric_solids.svg)

## The surface temperature comes first

In a [steady state](steady-state.md) all the heat generated leaves through the surface. Where a fluid at $T_\infty$ cools the surface with a [convection coefficient](convection-coefficient.md) $h$, that one balance gives the surface temperature:

$$
\dot{q} V = h A_s (T_s - T_\infty)
$$

The volume over the surface area, $V/A_s$, is $L$ for the wall, $r_o/2$ for the rod and $r_o/3$ for the sphere. The solid's conductivity isn't in it: $k$ decides only how far the inside rises above the surface. So find $T_s$ from the [surface balance](../heat_transfer/generation_surface_temperature.toml) first, then the temperature inside a [wall](../heat_transfer/plane_wall_generation_temperature.toml) or a [rod or sphere](../heat_transfer/radial_generation_temperature.toml).
