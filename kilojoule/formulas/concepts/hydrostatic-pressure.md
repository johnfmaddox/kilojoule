---
title: Hydrostatic pressure
summary: The pressure in a fluid at rest, which rises with depth because each layer carries the weight of the fluid above it. In a fluid of constant density it rises by the density times g for each unit of depth.
group: Fluid flow
terms: [hydrostatic pressure, hydrostatic, gauge pressure, absolute pressure, manometer, barometer, center of pressure]
applies_to: [flow=hydrostatic]
formulas: [fluids.hydrostatic_pressure, fluids.manometer_pressure_difference, fluids.hydrostatic_force]
builds_on: []
---

# Hydrostatic pressure

## Pressure in a fluid at rest

A fluid at rest carries no shear stress, so its parts push on one another with pressure alone. Pressure acts at right angles to any surface, and at a point it is the same in every direction. Each layer has to hold up the weight of the fluid above it, so the pressure rises with depth. In a fluid of constant density $\rho$, at a depth $h$ below a surface where the pressure is $p_0$,

$$
p = p_0 + \rho g h
$$

Only the depth counts, not the shape of the container, and two points at one level in a connected fluid at rest are at one pressure. In water the pressure rises by about 9.8 kPa for each meter, so 10 m of water adds about one atmosphere. In air it is only about 12 Pa for each meter, so the pressure of a gas in a tank is taken as uniform.

![A tank of liquid with the pressure at a depth h, and a U-tube manometer](../fluids/figures/hydrostatics.svg)

## Absolute and gauge pressure

An absolute pressure is measured from a perfect vacuum. A gauge pressure is measured from the pressure of the surrounding atmosphere, so it is the absolute pressure less the atmosphere's, and it is negative in a partial vacuum. The net force on a tank wall with air outside comes from the gauge pressure, since the atmosphere pushes on both sides. Properties such as a gas's density need the absolute pressure. With $p_0 = 0$ at a surface open to the air, the [formula](../fluids/hydrostatic_pressure.toml) above gives the gauge pressure.

## Manometers and barometers

A column of liquid measures a pressure by its height. A [manometer](../fluids/manometer_pressure_difference.toml) is a tube of liquid whose two ends are at different pressures: the difference holds up a column of height $h$, and is $\rho g h$ for a manometer liquid of density $\rho$ under a gas. Under another liquid, the difference of the two densities takes the place of $\rho$. A barometer is a column held up by the atmosphere against a vacuum: 760 mm of mercury at one standard atmosphere. A pressure is often quoted as such a height, its head $p/\rho g$ ([head and head loss](head-and-head-loss.md)).

## What hydrostatic formulas cover

A formula marked hydrostatic is for a fluid with no shear in it: one at rest, or one that moves as a rigid body in a tank that accelerates or spins steadily. The same balance of pressure and weight then gives the [force on a submerged surface](../fluids/hydrostatic_force.toml), which acts at the [center of pressure](../fluids/center_of_pressure.toml), below the center of the surface's area; the [buoyancy](buoyancy.md) of a body; and the [pressure of the atmosphere](../fluids/standard_atmosphere_pressure.toml) at an altitude. The topic page is [Fluid statics](../fluids/theory/statics.md).
