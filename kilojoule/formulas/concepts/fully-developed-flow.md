---
title: Fully developed flow and the entry length
summary: Flow in a tube or duct is fully developed once the shape of its velocity profile, or of its temperature profile, no longer changes along the tube. The entry length is the distance from the inlet that takes, and the flow before it is developing.
group: Fluid flow
terms: [fully developed, entry length, entrance length, entry region, entrance region, hydrodynamic entry, hydrodynamic entry length, thermal entry, thermal entry length, thermal entry region, combined entry, combined entry region, developing flow, Graetz number]
applies_to: [development=fully developed, development=developing, development=thermal entry, development=combined entry]
formulas: [fluids.laminar_hydrodynamic_entry_length, heat_transfer.laminar_thermal_entry_length, heat_transfer.graetz_number]
builds_on: [internal-and-external-flow, boundary-layer, laminar-and-turbulent-flow, prandtl-number]
---

# Fully developed flow and the entry length

## The velocity profile

Fluid enters a tube with nearly the same velocity all across it. At the wall it must be at rest, so a [boundary layer](boundary-layer.md) grows inward from the wall, and the fluid in the middle speeds up to make room for the slowed fluid outside it. Where the layers meet at the centreline, the profile has taken its final shape, a parabola in [laminar flow](laminar-and-turbulent-flow.md). Up to that point the flow is developing, in the hydrodynamic entry region. Beyond it the flow is hydrodynamically fully developed: the velocity profile is the same at every section, and the pressure falls at a steady rate.

The [hydrodynamic entry length](../fluids/laminar_hydrodynamic_entry_length.toml) of a laminar flow is about $0.05 \mathrm{Re}_ D D$, with $\mathrm{Re}_ D$ the [Reynolds number](reynolds-number.md) on the diameter $D$. That is over 100 diameters at a Reynolds number of 2300. A turbulent flow mixes across the tube and develops much sooner, in some 10 to 60 diameters almost whatever its Reynolds number. It is usually taken as developed after 10.

![Flow enters a tube with a uniform velocity, a boundary layer grows from each wall, and where the two meet on the centerline, a distance x_fd,h from the inlet, the entry region ends: from there the flow is fully developed, with the parabolic velocity profile of laminar flow](figures/tube_entry_region.svg)

## The temperature profile

The same happens to the temperature, from the point where heating starts. A thermal boundary layer grows from the wall until it fills the tube. The flow is then thermally fully developed. The fluid goes on warming, so the temperatures themselves keep changing, but the shape of the profile no longer does, and the [convection coefficient](convection-coefficient.md) is constant from there on. Before that point the layer is thinner and the coefficient higher, so a short tube has a higher average coefficient than a long one.

The [thermal entry length](../heat_transfer/laminar_thermal_entry_length.toml) of a laminar flow is about $0.05 \mathrm{Re}_ D \mathrm{Pr} D$: the hydrodynamic length times the [Prandtl number](prandtl-number.md). In an oil it can exceed any practical tube. In turbulent flow it is again about 10 diameters.

## Which case a formula is for

A formula's `development` says what it assumes about the two profiles:

| `development` | The profiles | Typical case |
|---|---|---|
| fully developed | velocity and temperature both developed | a long tube |
| thermal entry | velocity developed, temperature developing | heating that starts after an unheated length, or a fluid with a large Prandtl number |
| combined entry | both developing | heating that starts at the inlet |
| developing | one or both still developing | a formula for an entry length, or one that covers the entry region along with the developed flow |

## The Graetz number

Formulas for the laminar entry region are written in the [Graetz number](../heat_transfer/graetz_number.toml), $\mathrm{Gz}_ D = (D/x) \mathrm{Re}_ D \mathrm{Pr}$, with $x$ the distance from where heating starts. It is large near the inlet and falls along the tube, and the thermal entry length above is where it has fallen to 20. A tube whose Graetz number, worked out with its whole length, is far below that can be treated as fully developed. Otherwise use a formula for the entry region, which gives the higher average coefficient.
