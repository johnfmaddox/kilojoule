---
title: Stanton number
summary: The convection coefficient made dimensionless with the stream's own capacity to carry heat, h/(ρ V c_p). It equals the Nusselt number over the product of the Reynolds and Prandtl numbers, and with a Prandtl number correction it is the Colburn j factor.
group: Dimensionless groups
symbol: St
terms: [Stanton number, Colburn j factor]
formulas: [heat_transfer.stanton_number, heat_transfer.colburn_j_factor]
builds_on: [convection-coefficient, nusselt-number, peclet-number, dimensionless-groups]
---

# Stanton number

## What it compares

A stream of density $\rho$, velocity $V$ and specific heat $c_p$ that is $\Delta T$ away from a wall's temperature could give up $\rho V c_p \Delta T$ for each unit of area it flows through. The wall actually takes a flux of $h \Delta T$, with $h$ the [convection coefficient](convection-coefficient.md). The Stanton number is the second over the first:

$$
\mathrm{St} = \frac{h}{\rho V c_p} = \frac{\mathrm{Nu}_L}{\mathrm{Re}_L \mathrm{Pr}}
$$

So it compares the heat flux into the wall with the flux of heat the stream carries along past it, and it is a small number, often a few thousandths. $V$ is the velocity the formula at hand is built on: the free stream's, the mean velocity in a duct, or the velocity in the empty channel of a packed bed.

## Stanton or Nusselt

Both are the convection coefficient without its dimensions. The [Nusselt number](nusselt-number.md) sets it against conduction in the fluid, and needs a length and the conductivity. The Stanton number sets it against the flow, and needs no length at all. The two differ by the [Peclet number](peclet-number.md): $\mathrm{St} = \mathrm{Nu}_ L/\mathrm{Pe}_ L$.

The Stanton number is the natural one wherever a stream is followed as it heats up. In a tube with a wall at a uniform temperature, the fluid's [mean temperature](mean-temperature.md) approaches the wall's as the exponential of $-\overline{h} A_s/(\dot{m} c_p)$, and that exponent is the Stanton number times the ratio of the wall's area to the flow's cross section, $4 \mathrm{St} L/D$ for a round tube. It is also the group the [analogy between friction and heat transfer](heat-and-momentum-analogy.md) is written in: $\mathrm{St} = C_f/2$ for a fluid with a Prandtl number of 1.

## The Colburn j factor

Multiplied by the [Prandtl number](prandtl-number.md) to the power 2/3, the Stanton number becomes the Colburn j factor for heat transfer:

$$
j_H = \mathrm{St} \mathrm{Pr}^{2/3}
$$

The factor takes out most of the difference between one fluid and another, so that, by the Chilton–Colburn analogy, $j_H$ equals half the friction coefficient for any fluid with a Prandtl number between 0.6 and 60. Measurements on compact heat exchanger surfaces and packed beds are reported as $j_H$ against the [Reynolds number](reynolds-number.md). To use one, read $j_H$ and solve for $h$: $h = j_H \rho V c_p \mathrm{Pr}^{-2/3}$. Mass transfer has a twin, built the same way with the Schmidt number.
