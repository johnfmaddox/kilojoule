---
title: Thermal resistance
summary: The temperature difference it takes to drive one watt of heat through a wall, a fluid film or a joint, in K/W. Resistances combine in series and in parallel as electrical ones do, which turns a steady heat-transfer problem into a circuit.
group: Conduction
symbol: R_t
terms: [thermal resistance, thermal circuit, resistance network, conduction resistance, convection resistance, spreading resistance, constriction resistance]
formulas: [heat_transfer.resistance_heat_rate, heat_transfer.wall_conduction_resistance, heat_transfer.convection_resistance]
builds_on: [fouriers-law, convection-coefficient, steady-state]
---

# Thermal resistance

## Heat flow as a current

In steady conduction through a plane wall, [Fourier's law](fouriers-law.md) gives a heat rate proportional to the temperature difference between the two faces. Written as Ohm's law is, with the temperature difference in place of the voltage and the heat rate in place of the current, it defines the thermal resistance $R_t$, in K/W:

$$
q = \frac{T_1 - T_2}{R_t}
$$

Anything that passes heat in proportion to a temperature difference has one:

| Path | $R_t$ |
|---|---|
| Plane wall of thickness $L$ and area $A$ | $L/(kA)$ |
| Cylindrical wall of length $L$, from radius $r_1$ to $r_2$ | $\ln(r_2/r_1)/(2\pi L k)$ |
| Spherical wall, from radius $r_1$ to $r_2$ | $(1/r_1 - 1/r_2)/(4\pi k)$ |
| Convection at a surface of area $A_s$ | $1/(hA_s)$ |
| A joint of area $A$ between two solids | $R''_ {t,c}/A$ |

$k$ is the wall's thermal conductivity, $h$ the [convection coefficient](convection-coefficient.md), and $R''_ {t,c}$ the joint's [contact resistance](contact-resistance.md) for a unit of area.

Only in the plane wall does the temperature fall in a straight line. In a cylindrical or a spherical wall the area the heat crosses grows with the radius, so the gradient is steepest at the inner surface:

![The temperature through a plane, a cylindrical and a spherical wall between the same two surface temperatures: a straight line only in the plane wall](figures/wall_profiles.svg)

## Circuits

Resistances that the same heat passes through one after another are in series, and they add. Resistances that join the same two temperatures side by side are in parallel, and their reciprocals add. A wall between two fluids is a series circuit from one fluid's temperature to the other's: convection, any layer of deposit, the wall, and convection again.

![A wall of two layers, A and B, between a hot fluid and a cold one, with the temperature drawn across it, a drop in each fluid's film and a straight line of its own slope through each layer, and under it the circuit: four resistances in series from one fluid's temperature to the other's, with the heat rate q through them all](figures/composite_wall.svg)

Once the total resistance gives $q$, the temperature at any junction follows from $q$ and the resistance up to it. The largest resistance in a series takes the largest share of the temperature difference, and it's the one worth changing: lower it to cool something better, raise it to insulate. The reciprocal of the total is often written $UA$, with $U$ the [overall heat transfer coefficient](overall-heat-transfer-coefficient.md). [Steady conduction](../heat_transfer/theory/steady-conduction.md) works through a circuit for an insulated pipe.

## What it assumes

A resistance stands for a path along which the heat rate is the same from end to end. That takes a [steady state](steady-state.md), no heat generated along the path, and heat flowing in one direction. The formulas in the table also take $k$ as constant.

Heat that spreads in two or three dimensions can still be given a resistance when it flows between two surfaces at fixed temperatures: $1/(Sk)$, from a [conduction shape factor](shape-factor.md) $S$. And where heat enters a large body through a small spot, the crowding of the flow near the spot adds a [spreading resistance](../heat_transfer/half_space_disk_resistance.toml), also called a constriction resistance, to the one-dimensional value.
