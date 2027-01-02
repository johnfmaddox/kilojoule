---
title: Characteristic length
summary: The one length chosen to stand for the size of a body or a flow in a dimensionless group, such as a tube's diameter or a plate's length. A group's value means something only together with the length it was built on.
group: Foundations
symbol: L_c
terms: [characteristic length, length scale]
builds_on: [dimensionless-groups]
---

# Characteristic length

## One length for the size

Nearly every [dimensionless group](dimensionless-groups.md) has a length in it: the [Reynolds number](reynolds-number.md) $VL/\nu$, the [Nusselt number](nusselt-number.md) $hL/k$, the [Biot number](biot-number.md), the [Rayleigh number](rayleigh-number.md). A real body has many lengths, though: a plate has a length, a width and a thickness. The characteristic length, written $L$ or $L_c$, is the one picked to stand for the body's size in the group. It is the length that most controls what the group describes: the distance a boundary layer has had to grow, the gap a flow must pass through, the distance heat must be conducted.

## The usual choices

Each kind of problem has its convention, and a formula's symbols say which it uses:

| Problem | Length |
|---|---|
| Flow along a flat plate | distance from the leading edge $x$ for a local value, the plate's length $L$ for an average |
| Flow across a cylinder or a sphere | diameter $D$ |
| Flow in a tube | diameter $D$ |
| Flow in a duct that isn't round | [hydraulic diameter](hydraulic-diameter.md) $D_h = 4A_c/P$ |
| Free convection on a vertical plate | the plate's height |
| Free convection on a horizontal plate | the surface's area over its perimeter, $A_s/P$ |
| Free convection in an enclosure | the gap between the hot and cold walls |
| A solid taken as being at one temperature ([lumped capacitance](lumped-capacitance.md)) | its volume over its surface area, $V/A_s$ |
| Transient conduction in a wall, cylinder or sphere | the wall's half-thickness, or the radius |

A subscript on a group names the length: $\mathrm{Re}_ x$, $\mathrm{Re}_ D$, $\mathrm{Nu}_ L$.

## What to watch for

The choice is a convention. Another length would serve as well, but the numbers in every formula would change with it. Three things follow.

- **Use the formula's own length.** A correlation fitted with the diameter can't be fed a Reynolds number built on a length, and the Nusselt number it gives turns back into a coefficient with that same diameter: $h = \mathrm{Nu}_ D k/D$.
- **Don't compare groups built on different lengths.** A flow along a plate turns turbulent at $\mathrm{Re}_ x$ near $5 \times 10^5$, and a flow in a tube at $\mathrm{Re}_ D$ near 2300. The two numbers describe different things.
- **Powers magnify mistakes.** The Rayleigh number has the length cubed, so using a plate's width in place of its height can change it a thousandfold.
