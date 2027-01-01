---
title: Friction factor
summary: The pressure drop of a flow along a pipe with its dimensions taken out, the number of dynamic pressures lost to wall friction in each diameter of length. It depends on the Reynolds number and on the roughness of the wall.
group: Fluid flow
symbol: f
terms: [friction factor, Darcy friction factor, Fanning friction factor, Moody chart, "Moody's chart", Moody diagram, Colebrook equation, Colebrook, relative roughness]
formulas: [fluids.darcy_weisbach, fluids.moody_friction_factor]
builds_on: [reynolds-number, laminar-and-turbulent-flow, fully-developed-flow, viscosity]
---

# Friction factor

## What it is

A fluid flowing along a pipe is held back by friction at the wall, and its pressure falls along the pipe to keep it moving. The Darcy friction factor $f$ is that pressure drop with its dimensions taken out. The [Darcy–Weisbach equation](../fluids/darcy_weisbach.toml) defines it:

$$
\Delta p = f \frac{L}{D} \frac{\rho V^2}{2}
$$

$L$ is the pipe's length, $D$ its diameter and $V$ the mean velocity. $\rho V^2/2$ is the flow's dynamic pressure, so $f$ counts the dynamic pressures lost in each diameter of length: with $f = 0.02$, one in every 50 diameters. The equation is for [fully developed flow](fully-developed-flow.md), past the pipe's entrance.

## What it depends on

It depends on the [Reynolds number](reynolds-number.md) $\mathrm{Re}_ D = V D/\nu$, and in turbulent flow also on the relative roughness $\varepsilon/D$, the height of the bumps on the wall over the diameter.

| Flow | $f$ |
|---|---|
| [Laminar](laminar-and-turbulent-flow.md), $\mathrm{Re}_ D$ below about 2300 | $64/\mathrm{Re}_ D$ exactly, whatever the roughness |
| Turbulent, smooth wall | falls slowly as $\mathrm{Re}_ D$ rises: 0.031 at $10^4$, 0.018 at $10^5$, 0.012 at $10^6$ |
| Turbulent, rough wall, high $\mathrm{Re}_ D$ | a constant set by $\varepsilon/D$ alone |

A turbulent flow keeps a very thin layer of slow, smooth flow against the wall. While the bumps are buried in it the wall acts as smooth. As the Reynolds number rises the layer thins, the bumps stand out of it, and the friction comes to depend on them alone.

## The Colebrook equation and the Moody chart

For turbulent flow, one equation covers smooth and rough pipes:

$$
\frac{1}{\sqrt{f}} = -2.0 \log_{10}\left(\frac{\varepsilon/D}{3.7} + \frac{2.51}{\mathrm{Re}_D \sqrt{f}}\right)
$$

This is the Colebrook equation, a fit to measurements on commercial pipes, good to about 15 percent. The Moody chart is a plot of it and of the laminar line: $f$ against $\mathrm{Re}_ D$, with a curve for each relative roughness. Because $f$ is on both sides, it's solved by trial, which the [Moody friction factor](../fluids/moody_friction_factor.toml) formula does. [Haaland](../fluids/haaland.toml) and [Swamee–Jain](../fluids/swamee_jain.toml) come within a few percent of it with $f$ on one side only. The roughness $\varepsilon$ is about 0.05 mm for commercial steel and 0.26 mm for cast iron.

![The Moody chart: the Darcy friction factor against the Reynolds number, with the laminar line and a curve of the Colebrook equation for each relative roughness](figures/moody_chart.svg)

## Darcy or Fanning

Two friction factors are in use, and they differ by a factor of four. The Fanning friction factor is the shear stress at the wall over the dynamic pressure, the same thing as the [friction coefficient](drag-and-lift.md) $C_f$ of a flow over a surface. The Darcy friction factor, the one on this page, is four times that: in laminar flow, 64 over the Reynolds number against 16. Before using a value from a chart or a paper, check which one it is.
