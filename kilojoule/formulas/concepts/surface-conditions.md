---
title: Uniform temperature and uniform heat flux
summary: The two ideal thermal conditions a surface can have. An isothermal surface is at one temperature everywhere and its heat flux varies. An isoflux surface gives off the same heat flux everywhere and its temperature varies.
group: Convection
terms: [uniform surface temperature, uniform heat flux, uniform surface heat flux, isothermal surface, isoflux, constant heat flux, constant surface temperature, uniform wall temperature]
applies_to: [surface=isothermal, surface=isoflux]
builds_on: [convection-coefficient, heat-rate-and-heat-flux]
---

# Uniform temperature and uniform heat flux

## Two ideal surfaces

A convection formula is worked out, or measured, for a surface in a stated thermal condition. Two ideal conditions cover most of them.

An **isothermal** surface has a uniform temperature $T_s$: every point of it is at the same temperature, and the [heat flux](heat-rate-and-heat-flux.md) differs from point to point. A wall with steam condensing or a liquid boiling on its other side is close to this, and so is a thick wall of a good conductor.

An **isoflux** surface has a uniform heat flux $q_s''$: every point gives off the same flux, and the temperature differs from point to point. An electrically heated wall, a surface in sunlight and a nuclear fuel rod are close to this.

Real surfaces lie somewhere between the two. The same pair appears in conduction, as the two simplest conditions at a boundary: a surface held at a temperature, or given a heat flux.

## What each leaves to find

| | Isothermal | Isoflux |
|---|---|---|
| Known | $T_s$ | $q_s''$ |
| To find | the heat flux, and the total heat rate | the surface temperature, and where it is highest |
| From | $q = \overline{h} A_s (T_s - T_\infty)$, with the average coefficient | $T_s(x) = T_\infty + q_s''/h_x$, with the local coefficient |

$T_\infty$ is the temperature of the fluid away from the surface. Inside a tube the fluid's [mean temperature](mean-temperature.md) $T_m$ takes its place, and the two conditions make it change differently. Under a uniform flux it rises in a straight line. Under a uniform surface temperature it approaches $T_s$ exponentially, and the heat rate takes a [log mean temperature difference](log-mean-temperature-difference.md).

![The surface and the mean temperature along a heated tube, for a uniform heat flux and for a uniform surface temperature](figures/tube_temperatures.svg)

## When it matters

In laminar flow the condition changes the [convection coefficient](convection-coefficient.md). For [fully developed](fully-developed-flow.md) laminar flow in a tube the [Nusselt number](nusselt-number.md) is 3.66 for a [uniform surface temperature](../heat_transfer/laminar_isothermal_tube.toml) and 4.36 for a [uniform heat flux](../heat_transfer/laminar_isoflux_tube.toml). On a flat plate the local coefficient of a [laminar boundary layer](../heat_transfer/flat_plate_laminar_local.toml) is 36 percent higher with a uniform flux.

In turbulent flow the mixing swamps the difference, and one correlation serves both. Liquid metals are the exception, with a formula for each.

A formula's `surface` says which condition it is for. When neither describes the problem well, work out both to see how much the choice matters.
