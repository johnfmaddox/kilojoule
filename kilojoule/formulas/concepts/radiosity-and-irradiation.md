---
title: Radiosity and irradiation
summary: Irradiation is all the radiation that arrives at a surface, for each unit of its area, and radiosity is all that leaves it, emitted and reflected together. Written with radiosities, the exchange among the gray surfaces of an enclosure becomes a network of resistances.
group: Radiation
symbol: J
terms: [radiosity, irradiation, irradiance, surface radiative resistance, space radiative resistance, space resistance, radiation network, radiation shield, reradiating surface, reradiating]
applies_to: [radiation=enclosures]
formulas: [heat_transfer.radiosity, heat_transfer.surface_radiative_resistance, heat_transfer.space_radiative_resistance]
builds_on: [emissivity-and-absorptivity, view-factor, thermal-resistance]
---

# Radiosity and irradiation

## Arriving and leaving

Two fluxes describe the radiation at a surface, both in W/m². The irradiation $G$, which solar engineering calls irradiance, is everything that arrives, from every direction and every source. The [radiosity](../heat_transfer/radiosity.toml) $J$ is everything that leaves. For an opaque, diffuse, [gray surface](emissivity-and-absorptivity.md) that's what it emits and what it reflects:

$$
J = \varepsilon E_b + (1 - \varepsilon) G
$$

with $E_b = \sigma T^4$ the emissive power of a [blackbody](blackbody.md) at the surface's temperature. The net flux leaving the surface is $J - G$. An instrument that looks at the surface sees $J$, and can't tell the emitted part from the reflected part. A black surface reflects nothing, so its radiosity is $E_b$.

## Two resistances

Taking $G$ out of those two statements gives [the net rate leaving a surface](../heat_transfer/surface_radiation_rate.toml) of area $A_i$ as a difference over a resistance, and the [view factor](view-factor.md) gives the exchange between two surfaces the same way:

$$
q_i = \frac{E_{bi} - J_i}{(1 - \varepsilon_i)/(\varepsilon_i A_i)} \qquad q_{ij} = \frac{J_i - J_j}{1/(A_i F_{ij})}
$$

The first denominator is the [surface resistance](../heat_transfer/surface_radiative_resistance.toml). It's zero for a black surface and large for a shiny one. The second is the [space resistance](../heat_transfer/space_radiative_resistance.toml), which is large when the surfaces see little of each other.

## The network

![Two surfaces that form an enclosure, and the network between them: a surface resistance at each end, a space resistance between, and a reradiating surface as a third node](../heat_transfer/figures/radiation_networks.svg)

An enclosure is a set of surfaces that together close off a space, so that all the radiation leaving any one of them lands somewhere on them. Each surface is a node at $E_b$, joined through its surface resistance to a node at $J$, and the $J$ nodes are joined to each other by space resistances. It's solved like a circuit of [thermal resistances](thermal-resistance.md), except that the potentials are emissive powers, not temperatures, and the resistances are in 1/m².

## Networks that come up often

| The enclosure | What the network is | Formula |
|---|---|---|
| Two surfaces | three resistances in series | [Two-surface enclosure](../heat_transfer/two_surface_enclosure.toml) |
| A radiation shield, a thin sheet between two surfaces | two more surface resistances and one more space resistance in the series | [Radiation shields](../heat_transfer/radiation_shield.toml) |
| A reradiating surface, one that's insulated so that its net rate is zero | a node that floats between the others, whatever its emissivity | [Enclosure with a reradiating surface](../heat_transfer/reradiating_surface_enclosure.toml) |
| More surfaces | a set of linear equations in the radiosities | [Radiation in an enclosure](../../../docs/radiation.md) |
