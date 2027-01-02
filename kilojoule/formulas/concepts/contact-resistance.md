---
title: Contact resistance
summary: The thermal resistance of a joint between two solids. Real surfaces touch only at the high points of their roughness, so the temperature drops across the joint.
group: Conduction
symbol: R_tc
terms: [contact resistance, thermal contact resistance, contact conductance, gap conductance]
formulas: [heat_transfer.contact_resistance, heat_transfer.contact_conductance, heat_transfer.gap_conductance]
builds_on: [thermal-resistance, fouriers-law]
---

# Contact resistance

## Why a joint resists

No machined surface is flat. Pressed together, two surfaces touch only where the high points of their roughness, the asperities, meet, and that's a small fraction of the area they seem to share. Heat crosses the joint two ways. It squeezes through the solid spots, or it conducts across the gaps between them, which are usually filled with air, a poor conductor.

![Two rough surfaces pressed together, touching at a few solid spots with gaps between them](../heat_transfer/figures/contact_joint.svg)

The result is a drop in temperature $\Delta T$ across a layer of no thickness. The contact resistance for a unit of area is that drop over the [heat flux](heat-rate-and-heat-flux.md) through the joint:

$$
R''_{t,c} = \frac{\Delta T}{q''}
$$

It's in m²·K/W. For a joint of area $A$ the [thermal resistance](thermal-resistance.md) is $R''_ {t,c}/A$, in series with the solids on each side. Its reciprocal, in W/m²·K, is the contact conductance.

## What it depends on

The materials, their roughness, the pressure that holds them together, and what fills the gaps. More pressure flattens the asperities and enlarges the solid spots. A softer or more conductive material helps too. Filling the gaps with something that conducts better than air lowers the resistance: a thermal grease, a soft metal foil, or helium. In a vacuum only the solid spots are left, and the resistance is at its highest.

Values run from about $10^{-6}$ to $10^{-3}$ m²·K/W. Most are measured. The library's models estimate the two paths for surfaces of known roughness: the [solid spots](../heat_transfer/contact_conductance.toml) and the [gas in the gaps](../heat_transfer/gap_conductance.toml). The two act in parallel, so their conductances add.

## When it matters

When the other resistances in the circuit are small: good conductors, thin parts and high heat fluxes, as between an electronic chip and its heat sink or between a fin and the wall it's pressed onto. A joint of $10^{-4}$ m²·K/W resists as much as 40 mm of copper. In a wall of brick and insulation the same joint wouldn't be noticed.
