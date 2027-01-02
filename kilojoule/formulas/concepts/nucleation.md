---
title: Nucleation
summary: The start of a new phase, such as the first bubble of vapor in a liquid. Surface tension squeezes a small bubble so hard that the liquid has to be hotter than its boiling point before one can grow, and the smaller the bubble, the hotter.
group: Phase change
terms: [nucleation, homogeneous nucleation, heterogeneous nucleation, bubble nucleation, critical bubble radius]
formulas: [heat_transfer.cavity_superheat, heat_transfer.small_cavity_superheat, fluids.young_laplace, thermo.clapeyron]
builds_on: [surface-tension, saturation-and-quality, latent-heat]
---

# Nucleation

## Why a liquid doesn't boil at its boiling point

Nucleation is the start of a new phase: the first bubble of vapor in a liquid, or the first drop of liquid in a vapor. It takes more than reaching the [saturation temperature](saturation-and-quality.md), because every bubble begins small, and a small bubble is hard to keep open.

[Surface tension](surface-tension.md) squeezes a bubble of radius $r$, so the vapor in it has to push back with a pressure higher than the liquid's by $2 \sigma/r$. Vapor at a higher pressure is saturated at a higher temperature. So a bubble can hold its own only where the liquid is superheated, above its boiling point by

$$
\Delta T \approx \frac{2 \sigma T_\mathrm{sat}}{\rho_v h_{fg} r}
$$

with $T_\mathrm{sat}$ in kelvins. This is the [superheat a cavity needs](../heat_transfer/cavity_superheat.toml), with the radius of the cavity that the bubble grows from. It comes from two formulas: the [Young–Laplace equation](../fluids/young_laplace.toml) gives the pressure in the bubble, and the [Clapeyron equation](../thermo/clapeyron.toml) says how much hotter saturated vapor is at that pressure.

## The smaller the bubble, the hotter the liquid

The superheat goes as one over the radius. In water at 1 atm, a bubble of 10 μm radius needs about 3 K, and one of 1 μm about 22 K. (The equation above takes the saturation curve as a straight line, and is a little high where the superheat is large: it gives 33 K for 1 μm. The chart follows the curve, and so does the [formula for a small cavity](../heat_transfer/small_cavity_superheat.toml) at low pressure.) At a higher pressure the vapor is denser and a bubble needs less.

![The superheat that water needs to grow a bubble, against the radius of the cavity's mouth it grows from, at 1 and at 10 atm: at 1 atm about 22 K for 1 micrometer and 3 K for 10 micrometers, and far less at 10 atm](figures/cavity_superheat.svg)

At a given superheat, then, there's one critical radius. A smaller bubble is squeezed shut and its vapor condenses. A larger one grows, and as it grows it needs less pressure to stay open, so it goes on growing.

## Homogeneous nucleation: in the liquid itself

With no surface, no gas and no dirt to start from, a bubble has to come from the random motion of the molecules. The bubbles that chance can make are tens of nanometers across, and by the equation above those need an enormous superheat. Water at 1 atm can be heated to about 300 °C, some 200 K above its boiling point, before it bursts into vapor. This is homogeneous nucleation, and it sets the limit to how far a liquid can be superheated.

## Heterogeneous nucleation: at a surface

Water in a pot boils with its bottom only 5 to 10 K above 100 °C. So its bubbles don't start from nothing. Nucleation that begins at a surface is heterogeneous nucleation. The surface by itself is little help: on perfectly smooth metal the superheat would still be about 200 K. What helps is that real surfaces are full of pits and scratches, and some of these hold a pocket of gas or vapor that is already micrometers across. A bubble grows from that pocket, and the hard first step is skipped. Such a place is a [nucleation site](nucleation-sites.md).

The same holds for other changes of phase. [Cavitation](cavitation.md) starts from tiny pockets of gas in the liquid or on a surface, and in dropwise [condensation](film-condensation.md) the drops form at particular spots on the cold wall.
