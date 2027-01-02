---
title: Overall heat transfer coefficient
summary: One coefficient that stands for every resistance between two fluids separated by a wall, convection on each side, conduction through the wall and any fouling. The heat rate is U times an area times the temperature difference between the fluids.
group: Heat exchangers
symbol: U
terms: [overall heat transfer coefficient, overall conductance, UA product, fouling factor, fouling resistance]
formulas: [heat_transfer.overall_heat_transfer_coefficient, heat_transfer.tube_overall_heat_transfer_coefficient]
builds_on: [thermal-resistance, convection-coefficient, fouriers-law, fin-efficiency]
---

# Overall heat transfer coefficient

## Resistances in series

Heat that passes from a hot fluid to a cold one through a wall crosses three things in turn: convection on the hot side, conduction through the wall, and convection on the cold side. These are [thermal resistances](thermal-resistance.md) in series, and they add. The overall heat transfer coefficient $U$ writes their sum in the form of Newton's law of cooling, $q = U A \Delta T$, where $\Delta T$ is the difference between the two fluids' temperatures. So $1/(UA)$ is the total resistance:

$$
\frac{1}{UA} = \frac{1}{h_h A_h} + \frac{R''_{f,h}}{A_h} + R_w + \frac{R''_{f,c}}{A_c} + \frac{1}{h_c A_c}
$$

![The resistances in series between a hot and a cold fluid: convection, fouling, the wall, fouling and convection](../heat_transfer/figures/overall_coefficient.svg)

$h_h$ and $h_c$ are the two [convection coefficients](convection-coefficient.md), $A_h$ and $A_c$ the areas they act on, and $R_w$ the wall's conduction resistance. The $R''_ f$ terms are fouling, below.

## Which area

For a flat wall the two areas are equal. For a tube they aren't, and $U$ depends on which one it's based on: $U_i A_i = U_o A_o$. Only the product $UA$, the overall conductance in W/K, has one value, so a value of $U$ should always come with its area. On a side with fins, the area is the whole finned area times its [overall surface efficiency](fin-efficiency.md).

## The largest resistance rules

For a flat wall, $U$ is always smaller than the smaller of the two convection coefficients. When one side is a gas and the other a liquid, the gas side sets $U$, and that's the side to put fins on. Typical values:

| Fluids | $U$, W/m²·K |
|---|---|
| Water to water | 850 to 1700 |
| Water to oil | 110 to 350 |
| Steam condensing, water in the tubes | 1000 to 6000 |
| Water in finned tubes, air across them | 25 to 50 |

## Fouling

In service, surfaces collect scale, rust and other deposits. Each layer adds a resistance, written as a fouling factor $R''_ f$ in m²·K/W for a unit of the surface it's on. It's of the order of 0.0001 m²·K/W for most liquids. That matters where the clean coefficient is large and hardly at all where a gas side limits $U$ ([Overall heat transfer coefficient of a fouled surface](../heat_transfer/fouled_overall_coefficient.toml)).

With $UA$ in hand, the heat rate comes from the [log mean temperature difference](log-mean-temperature-difference.md) or from the [effectiveness and NTU](effectiveness-ntu.md).
