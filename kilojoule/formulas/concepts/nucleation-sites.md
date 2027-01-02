---
title: Nucleation sites and cavities
summary: The small pits in a surface where bubbles begin when a liquid boils. A site works as long as it holds some vapor. A reentrant cavity, narrower at its mouth than inside, keeps its vapor even under a liquid that wets the surface well.
group: Phase change
terms: [nucleation site, nucleation sites, active site, reentrant cavity, reentrant cavities, re-entrant cavity, onset of nucleate boiling, boiling incipience, incipience superheat, temperature overshoot in boiling, boiling hysteresis]
formulas: [heat_transfer.cavity_superheat, heat_transfer.active_cavity_radius, heat_transfer.onset_of_nucleate_boiling]
builds_on: [nucleation, surface-tension, boiling-curve, boundary-layer]
---

# Nucleation sites and cavities

## A bubble leaving a cavity

Bubbles in a boiling liquid come from particular spots on the surface, one after another from each. Each spot is a nucleation site: a pit or a scratch, called a cavity, that holds a little vapor or gas. When the surface is hot enough, the vapor grows out through the cavity's mouth.

![A bubble growing out of a cavity whose mouth has radius r_c, in three steps: first a shallow cap with a radius larger than r_c, then half a sphere whose radius is r_c, the smallest it ever has, and then most of a larger sphere, which grows by itself](figures/bubble_leaving_a_cavity.svg)

The bubble's radius is smallest when it's half a sphere across the mouth, and there it equals the mouth's radius $r_c$. That is the hardest moment, since [the smaller the radius, the more superheat a bubble needs](nucleation.md). So the mouth decides how hot the surface must be:

$$
\Delta T \approx \frac{2 \sigma T_\mathrm{sat}}{\rho_v h_{fg} r_c}
$$

Once past it, the bubble grows and breaks away, and leaves some vapor behind in the cavity. That vapor starts the next bubble.

## Which cavities trap vapor

A cavity is a nucleation site only if some gas or vapor stayed in it when the liquid first covered the surface. The liquid's edge moves over the surface at its [contact angle](surface-tension.md) $\theta$, and what happens at a conical cavity depends on how that compares with the cone's angle $\beta$.

![Liquid flowing over three cavities in a surface: over a steep cone whose angle is smaller than the contact angle, the liquid's leaning front reaches the far lip before the bottom and traps vapor below it; in a wide cone, a liquid with a small contact angle runs down the near wall and drives the vapor out; and a reentrant cavity, a narrow neck that opens into a wider space, holds its vapor even where the liquid wets the surface](figures/vapor_in_cavities.svg)

- **Contact angle larger than the cone's angle:** the liquid's front leans so far forward that it meets the far lip first. Vapor is shut in below it.
- **Contact angle smaller than the cone's angle:** the liquid runs down the near wall to the bottom and fills the cavity. A flooded cavity isn't a nucleation site.

So steep, narrow cavities make the best sites, and a liquid that wets the surface well, with a contact angle near zero, floods most of them. Refrigerants and the liquids that cool electronics are like that.

A conical cavity can also lose its vapor later. When the surface cools below the saturation temperature, the vapor's pressure falls below the liquid's, and a liquid that wets the surface is drawn in.

## Reentrant cavities

A reentrant cavity is narrower at its mouth than inside: a narrow neck that opens into a wider space. Liquid can enter the neck, but at its inner end the wall turns away. To go farther, the liquid's surface would have to bulge into the vapor, and surface tension resists that. So the vapor stays, even under a liquid that wets the surface well, and even if the surface cools a little below saturation.

What the cavity needs to start boiling is still set by its narrowest opening, the neck. Single cavities made for the purpose have shown that reentrant ones start easily and keep working for a long time.

Surfaces made for boiling use this. Fins are rolled onto a tube and then bent over until only narrow slots are left between them, or metal particles are sintered onto it as a porous layer, full of cavities with small openings. Such a surface can have several times the [heat transfer coefficient](convection-coefficient.md) of a smooth one at the same superheat.

## Which sizes are active

The equation above says that a larger mouth is always better. In a real liquid there's an upper limit too, because the liquid is superheated only in a thin layer on the wall. A bubble on a large cavity stands up into liquid that is too cool for it.

![Which cavities are active under a layer of warm water 50 micrometers thick on a wall 5 K above the boiling point: the liquid's superheat falls in a straight line away from the wall, the superheat a bubble needs falls with its radius, and between the two places where they cross, about 8 and 42 micrometers, the liquid at the bubble's top is warm enough](figures/active_cavity_sizes.svg)

Between the two limits are the [active sizes](../heat_transfer/active_cavity_radius.toml). This is Hsu's model, drawn here with the bubble as tall as its radius. Too small a cavity needs more superheat than the liquid has anywhere, and too large a one reaches out of the warm layer.

On a wall that is hardly superheated, the two curves don't meet, and nothing boils. Where they first touch is the [onset of nucleate boiling](../heat_transfer/onset_of_nucleate_boiling.toml), also called boiling incipience: the foot of the nucleate part of the [boiling curve](boiling-curve.md). As the wall gets hotter the range widens and more sites join in. That is much of the reason the heat flux climbs so steeply there.

## Flooded sites: the temperature overshoots

Where a liquid wets the surface well, few sites are left with vapor in them, and those are tiny. Heated slowly, the surface can then go far past the temperature at which it would normally boil: 20 to 50 K of superheat has been measured with the liquids used to cool electronics. When a bubble finally grows, it sets off its neighbors, boiling spreads at once, and the surface temperature drops suddenly. On the way back down, the sites are full of vapor and go on boiling at a small superheat. The path up and the path down the boiling curve are different, which is called boiling hysteresis.

The overshoot is a hazard for a chip that is cooled by boiling, since it comes at low power, before boiling has begun. Reentrant cavities and porous coatings reduce it.

## Wetting works both ways

A surface that the liquid wets poorly keeps vapor in more of its cavities, and it starts to boil at a lower superheat. But the vapor also spreads over it more easily, so it reaches its [critical heat flux](boiling-curve.md) sooner. In one set of tests on smooth silicon, a water-repellent coating started boiling at a fifth of the superheat of a wetting one, and reached only about a quarter of its critical heat flux.
