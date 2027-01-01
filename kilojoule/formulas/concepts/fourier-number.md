---
title: Fourier number
summary: Time made dimensionless for conduction, α t/L². It compares how far heat has diffused in a time t with the size of the body, so it says how far along a heating or cooling process is.
group: Dimensionless groups
symbol: Fo
terms: [Fourier number]
formulas: [heat_transfer.fourier_number]
builds_on: [thermal-diffusivity, characteristic-length, dimensionless-groups]
---

# Fourier number

## What it is

When a body is heated or cooled from its surface, the change works its way inward by conduction. In a time $t$ it reaches a depth of about $\sqrt{\alpha t}$, where $\alpha$ is the [thermal diffusivity](thermal-diffusivity.md). The Fourier number compares that depth with the size of the body, as the square of the ratio:

$$
\mathrm{Fo} = \frac{\alpha t}{L_c^2}
$$

$L_c$ is a [characteristic length](characteristic-length.md): the half-thickness of a wall heated on both faces, or the radius of a cylinder or sphere. It's the clock of transient conduction. Two bodies of the same shape at the same Fourier number are at the same stage of the process, whatever their size and material.

## What it tells you

| Fourier number | Stage | What to use |
|---|---|---|
| Below about 0.2 | only a layer near the surface has changed, and the middle is still at its first temperature | the [semi-infinite solid](semi-infinite-solid.md) |
| Above about 0.2 | the whole body is responding, and every point approaches the new temperature along the same exponential | the [one-term solutions](../heat_transfer/one_term_center_temperature.toml) |

How long the process takes in all depends on the [Biot number](biot-number.md) as well. When conduction inside is the bottleneck, the body is close to its new temperature by a Fourier number of 1 or 2. When convection at the surface is, it takes much longer, and for a [lumped](lumped-capacitance.md) body the time over the time constant is exactly $\mathrm{Bi}\thinspace\mathrm{Fo}$, both on $L_c = V/A_s$.

![The temperature across a wall whose faces are suddenly cooled, at Fourier numbers from 0.01 to 1: the change works inward from the faces, and then the whole profile sinks](figures/fourier_profiles.svg)

## Using it

Because time enters as $\alpha t/L^2$, the time to reach a given state goes as the square of the size. With its surfaces held at a fixed temperature, a slab twice as thick takes four times as long to heat through.

Use the same length in the Fourier number as in the Biot number that goes with it. In the [finite-difference method](finite-difference-method.md) the length is the grid spacing and the time is the time step, and that grid Fourier number limits how long a step can be.
