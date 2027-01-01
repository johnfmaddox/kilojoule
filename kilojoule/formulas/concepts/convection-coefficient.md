---
title: Convection coefficient
summary: The heat flux between a surface and a fluid for each degree of temperature difference between them, in W/m²·K. Newton's law of cooling defines it.
group: Convection
symbol: h
terms: [convection coefficient, convection heat transfer coefficient, heat transfer coefficient, "Newton's law of cooling"]
formulas: [heat_transfer.newton_cooling]
builds_on: [heat-rate-and-heat-flux, boundary-layer]
---

# Convection coefficient

## Newton's law of cooling

Convection is heat transfer between a surface and a fluid moving over it. Its rate is written

$$
q = h A_s (T_s - T_\infty)
$$

for a surface of area $A_s$ at $T_s$ in a fluid at $T_\infty$. The convection coefficient $h$, in W/m²·K, is the [heat flux](heat-rate-and-heat-flux.md) for each degree of difference.

The law looks like a law of nature, and it isn't one. It's the definition of $h$. All of the physics of the flow is inside that one number, and finding it is the whole of a convection problem.

## What it depends on

$h$ isn't a property of the fluid. It depends on the fluid's properties, on the speed and the kind of flow, and on the size and shape of the surface, through the thickness of the [boundary layer](boundary-layer.md). Typical values:

| Process | $h$, W/m²·K |
|---|---|
| Free convection, gases | 2 to 25 |
| Free convection, liquids | 50 to 1000 |
| Forced convection, gases | 25 to 250 |
| Forced convection, liquids | 100 to 20 000 |
| Boiling and condensation | 2500 to 100 000 |

## Finding it

$h$ comes from a correlation for the geometry, which gives it without dimensions as a [Nusselt number](nusselt-number.md). The topic pages for [external](../heat_transfer/theory/external-convection.md), [internal](../heat_transfer/theory/internal-convection.md) and [free](../heat_transfer/theory/free-convection.md) convection each say how to choose one.

## Local and average

$h$ usually changes over a surface. The local coefficient gives the flux at one point, and the average $\overline{h}$ over the surface gives the total rate. In a circuit of [thermal resistances](thermal-resistance.md), convection at a surface is the resistance $1/(hA_s)$.
