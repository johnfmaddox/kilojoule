---
title: Hydraulic diameter
summary: The length that stands in for the diameter of a duct that isn't round, four times the flow's cross-sectional area over its wetted perimeter. Reynolds numbers, Nusselt numbers and friction factors for such ducts are built on it.
group: Fluid flow
symbol: D_h
terms: [hydraulic diameter, hydraulic radius, wetted perimeter]
formulas: [fluids.hydraulic_diameter, fluids.hydraulic_radius]
builds_on: [characteristic-length, internal-and-external-flow, reynolds-number]
---

# Hydraulic diameter

## A diameter for any duct

Formulas for flow in a round tube are built on its diameter. A duct of another shape has no diameter, so one is made for it:

$$
D_h = \frac{4 A_c}{P}
$$

$A_c$ is the cross-sectional area of the flow and $P$ the wetted perimeter: the length of wall, around the cross section, that the fluid touches. The 4 is there so that a round tube's hydraulic diameter is its own diameter.

## Why area over perimeter

![Ducts that are not round: a rectangle, a triangle and an ellipse, each with a flow area and a wetted perimeter](../fluids/figures/duct_sections.svg)

In a steady, [fully developed](fully-developed-flow.md) flow the pressure difference between two sections pushes on the area $A_c$, and the friction of the wall holds back along the perimeter $P$. The balance of the two contains the duct's size only as $A_c/P$. So that ratio is the length that matters to the flow, whatever the shape.

## Using it

| Cross section | $D_h$ |
|---|---|
| Circle of diameter $D$ | $D$ |
| Square of side $a$ | $a$ |
| Rectangle $a$ by $b$ | $2ab/(a + b)$ |
| Wide parallel plates $a$ apart | $2a$ |
| Annulus between diameters $D_i$ and $D_o$ | $D_o - D_i$ |

Put $D_h$ wherever a tube's formula has $D$: in the [Reynolds number](reynolds-number.md) $u_m D_h/\nu$, in the [Nusselt number](nusselt-number.md) $h D_h/k$, and in the pressure drop from the [friction factor](friction-factor.md). The mean velocity $u_m$ is still the flow rate over the true area $A_c$, not over the area of a circle of diameter $D_h$.

In turbulent flow, the round tube's correlations with $D_h$ are accurate enough for most work. In laminar flow they aren't: the friction factor and the Nusselt number depend on the shape, and each shape has its own values, as for a [rectangular duct](../heat_transfer/rectangular_duct_laminar.toml).

## Hydraulic radius

Open-channel flow uses the [hydraulic radius](../fluids/hydraulic_radius.toml) $R_h = A/P$ instead, where the free surface doesn't count as wetted perimeter. It is a quarter of the hydraulic diameter, not half: a round pipe flowing full has $R_h = D/4$. Some fields, the pores of a heat pipe's wick among them, define a hydraulic radius as $2A/P$, so that a round pore's is its own radius. Check which one a formula means.
