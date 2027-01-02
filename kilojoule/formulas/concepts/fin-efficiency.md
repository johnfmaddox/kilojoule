---
title: Fins and fin efficiency
summary: A fin is a strip or pin of conducting material that adds surface to a wall, to increase the heat it exchanges with a fluid. Its efficiency is the heat it transfers over what it would transfer if all of it were at the temperature of its base.
group: Conduction
symbol: eta_f
terms: [fin efficiency, fin effectiveness, extended surface, overall surface efficiency, fin parameter, corrected fin length, corrected length of the fin, finned surface]
applies_to: [geometry=straight fin, geometry=pin fin, geometry=annular fin]
formulas: [heat_transfer.fin_efficiency, heat_transfer.fin_effectiveness, heat_transfer.overall_surface_efficiency]
builds_on: [thermal-resistance, convection-coefficient, fouriers-law]
---

# Fins and fin efficiency

## What a fin does

Convection from a surface of area $A$ at $T_s$ to a fluid at $T_\infty$ is $q = hA(T_s - T_\infty)$. When the [convection coefficient](convection-coefficient.md) $h$ is low, as it is in a gas, the way to move more heat is more area. A fin, or extended surface, supplies it: a strip of metal (a straight fin), a pin (a pin fin) or a disk around a tube (an annular fin) that stands out from the wall into the fluid.

![A fin of uniform cross section and length L on a wall at T_b, losing heat by convection from its sides to a fluid at T_inf](../heat_transfer/figures/fin_uniform.svg)

The added area isn't as good as the wall's own. Heat has to conduct along the fin to reach its surface, so the fin's temperature falls from the base temperature $T_b$ toward the fluid's, and the far end does the least.

## The fin parameter

For a fin of uniform cross section, the balance between conduction along it and convection from its sides leaves one [parameter](../heat_transfer/fin_parameter.toml), in 1/m:

$$
m = \sqrt{\frac{hP}{kA_c}}
$$

$P$ is the perimeter of the cross section, $A_c$ its area and $k$ the fin's [thermal conductivity](fouriers-law.md). The temperature difference from the fluid dies away over a distance of about $1/m$, so the product $mL$ describes a fin of length $L$. If it's small, the fin is nearly all at the base temperature. Beyond about 2.65, more length adds less than 1 percent to the heat rate.

## Efficiency

The fin efficiency compares a fin with an ideal one of the same shape whose whole surface $A_f$ is at the base temperature:

$$
\eta_f = \frac{q_f}{h A_f (T_b - T_\infty)}
$$

For a uniform fin with an insulated tip it's $\tanh(mL)/(mL)$. Convection from the tip is allowed for by making the fin a little longer, a [corrected fin length](../heat_transfer/corrected_fin_length.toml) $L_c$: $L + t/2$ for a strip of thickness $t$, $L + D/4$ for a pin of diameter $D$. Tapered and annular fins have formulas of their own: see [Fins](../heat_transfer/theory/fins.md).

A wall with $N$ fins has an overall surface efficiency for its whole area $A_t$, fins and bare wall together: $\eta_o = 1 - (N A_f/A_t)(1 - \eta_f)$. Such a finned surface then acts as the [thermal resistance](thermal-resistance.md) $1/(\eta_o h A_t)$.

## Effectiveness is something else

The fin effectiveness compares a fin with no fin: its heat rate over what the patch of wall it covers would transfer bare, $\varepsilon_f = q_f/(h A_{c,b} (T_b - T_\infty))$, with $A_{c,b}$ the cross section at the base. An efficiency is at most 1. An effectiveness should be well above 1, and a fin is rarely worth adding below about 2. A short stub has a high efficiency and does little, while a long thin fin of a good conductor in a gas has a lower efficiency and a high effectiveness.
