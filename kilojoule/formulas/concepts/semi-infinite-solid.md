---
title: Semi-infinite solid
summary: A solid so thick that, over the time of interest, a change at its surface doesn't reach its far side. Its temperature then depends on depth and time only through the combination x/(2√(αt)).
group: Conduction
terms: [semi-infinite solid, semi-infinite body, semi-infinite medium, penetration depth, thermal effusivity, effusivity, contact temperature]
applies_to: [geometry=semi-infinite solid]
formulas: [heat_transfer.semi_infinite_solid_temperature, heat_transfer.penetration_depth, heat_transfer.thermal_effusivity]
builds_on: [thermal-diffusivity, fourier-number, steady-state]
---

# Semi-infinite solid

## A body with one surface

Just after the surface of a body is heated or cooled, only a thin layer under the surface has changed. The rest is still at its first temperature $T_i$ and doesn't yet take part. While that lasts, the body's thickness and its other surfaces don't matter, and it can be treated as a solid that has one plane surface and goes on forever behind it: a semi-infinite solid. The ground through a cold night is one, and so is any thick slab for a short enough time. A formula with the geometry `semi-infinite solid` is for this case.

![A semi-infinite solid at T_i whose surface is suddenly held at a temperature, given a heat flux, or exposed to a fluid](../heat_transfer/figures/semi_infinite_solid.svg)

## One variable instead of two

The problem has no length of its own, so depth $x$ and time $t$ can enter only together, as $\eta = x/(2\sqrt{\alpha t})$, with $\alpha$ the [thermal diffusivity](thermal-diffusivity.md). For a surface suddenly held at $T_s$:

$$
\frac{T - T_s}{T_i - T_s} = \mathrm{erf}\left(\frac{x}{2\sqrt{\alpha t}}\right)
$$

The error function erf rises from 0 at the surface to 1 deep inside. The profile keeps its shape and stretches as $\sqrt{t}$, and the heat flux into the surface, $k(T_s - T_i)/\sqrt{\pi \alpha t}$ with $k$ the thermal conductivity, falls as $1/\sqrt{t}$. A constant heat flux on the surface and convection to a fluid have solutions of the [same kind](../heat_transfer/semi_infinite_solid_temperature.toml).

## The penetration depth

The change has got in to a depth of a few times $\sqrt{\alpha t}$. The usual measure is the penetration depth at which 90 percent of the first temperature difference is still there, $\delta_p = 2.3\sqrt{\alpha t}$. A wall of half-thickness $L$ behaves as semi-infinite while $\delta_p$ is less than $L$, which is a [Fourier number](fourier-number.md) $\alpha t/L^2$ below about 0.2. After that the solutions for a wall take over: see [Transient conduction](../heat_transfer/theory/transient-conduction.md).

## Two solids in contact

When two semi-infinite solids at different temperatures are pressed together, the surface between them goes at once to a [contact temperature](../heat_transfer/contact_temperature.toml) and stays there:

$$
T_s = \frac{e_A T_{A,i} + e_B T_{B,i}}{e_A + e_B}
$$

The weights are the thermal effusivities, $e = \sqrt{k \rho c_p}$, from each solid's conductivity, density and specific heat. The solid with the larger effusivity pulls the contact temperature toward its own. That's why steel at room temperature feels colder to the hand than wood at the same temperature: the steel's effusivity is far larger than the skin's, and the wood's is smaller.
