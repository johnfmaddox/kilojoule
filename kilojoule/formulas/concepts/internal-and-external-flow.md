---
title: Internal and external flow
summary: A flow is external when it passes over the outside of a body, with an undisturbed free stream beyond it, and internal when walls confine it, as in a tube or duct. The reference velocity, temperature and length differ between the two.
group: Fluid flow
terms: [internal flow, external flow, free stream]
applies_to: [flow=internal, flow=external]
builds_on: [boundary-layer]
---

# Internal and external flow

## Over a body, or inside walls

In an **external flow** the fluid passes over the outside of a body: a plate, a cylinder, a sphere, a wing, a car. The fluid reaches far beyond the surface, and the [boundary layer](boundary-layer.md) on the body can grow without meeting anything. Outside it lies the **free stream**: the flow far enough from the body to be undisturbed by it, at the velocity $V$ (also written $u_\infty$) and temperature $T_\infty$ it arrived with.

In an **internal flow** walls confine the fluid: a tube, a duct, the passage between two plates. The boundary layers on the walls can't keep growing. They meet, fill the passage, and from there on the flow is [fully developed](fully-developed-flow.md). No free stream is left.

## What changes

| | External | Internal |
|---|---|---|
| Velocity to use | the free stream's, $V$ | the mean over the cross section, $u_m$ |
| Fluid temperature to use | the free stream's, $T_\infty$, which stays fixed | the [mean temperature](mean-temperature.md) $T_m$, which changes along the passage |
| Length in the groups | distance along a plate, or a body's diameter | the diameter, or the [hydraulic diameter](hydraulic-diameter.md) |
| Properties taken at | the [film temperature](film-temperature.md), as a rule | the mean temperature |
| Turns [turbulent](laminar-and-turbulent-flow.md) at about | $\mathrm{Re}_ x = 5 \times 10^5$ on a flat plate | $\mathrm{Re}_ D = 2300$ |
| Fluid mechanics asks for | drag and lift | pressure drop |
| Heat transfer asks for | the heat rate from the body | the heat rate, and the fluid's outlet temperature |

The last rows are the practical difference. A body in a free stream can't change the stream, so its heat transfer is one application of Newton's law of cooling. A fluid in a tube warms or cools as it goes, so an internal problem pairs the convection coefficient with an energy balance on the fluid.

## In the formulas

A formula's `flow` says which kind it is for. The topics are [External flow](../fluids/theory/external-flow.md) and [Flow in pipes and ducts](../fluids/theory/pipe-flow.md) in fluid mechanics, and [External](../heat_transfer/theory/external-convection.md) and [Internal forced convection](../heat_transfer/theory/internal-convection.md) in heat transfer.

Some flows are neither. Fluid shut inside an enclosure, with no flow through it, circulates by [free convection](../heat_transfer/theory/free-convection.md) alone. A liquid with a free surface, as in a river or a partly full pipe, is an [open-channel flow](../fluids/theory/open-channel.md).
