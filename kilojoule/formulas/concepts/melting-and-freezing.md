---
title: Melting and freezing
summary: Conduction with a moving boundary between solid and liquid. The boundary advances only as fast as the latent heat released or absorbed there can be conducted through the layer that has already changed phase.
group: Phase change
terms: [Stefan number, Stefan problem, Stefan solution, Neumann solution, melting front, freezing front, solidification]
applies_to: [conduction=phase change]
formulas: [heat_transfer.stefan_number, heat_transfer.stefan_growth_constant, heat_transfer.phase_change_front]
builds_on: [latent-heat, semi-infinite-solid, thermal-diffusivity]
---

# Melting and freezing

## A front that moves

Hold the surface of a liquid below its melting temperature $T_m$, and a solid layer grows from the surface. The boundary between the layer and the liquid, the freezing front, stays at $T_m$. Every bit of liquid that freezes there gives up its [latent heat](latent-heat.md) of fusion $h_{sf}$, and that heat has only one way out: by conduction through the solid layer to the cold surface. The thicker the layer, the slower the heat leaves and the slower the front moves. Melting is the mirror image, with a liquid layer and heat conducted in to a melting front. A formula marked `phase change` is for a front like this, between solid and liquid and moved by conduction.

![A layer of thickness X that has frozen on a cold surface, with the front at the melting temperature, and the temperature profile through the layer and beyond it](../heat_transfer/figures/phase_change_front.svg)

## The Stefan number

The layer that forms also has to be cooled below $T_m$, and the Stefan number compares that sensible heat with the latent heat:

$$
\mathrm{Ste} = \frac{c_p \Delta T}{h_{sf}}
$$

$\Delta T$ is the difference between the surface temperature and $T_m$, and $c_p$ is the specific heat of the phase that forms. Water freezing under a surface 20 K below 0 °C has a Stefan number of 0.12. When it's small, below about 0.1, nearly all the heat that leaves is latent heat, the temperature in the layer is close to a straight line, and the layer's thickness after a time $t$ is $X = \sqrt{2\thinspace\mathrm{Ste}\thinspace\alpha t}$, with $\alpha$ the layer's [thermal diffusivity](thermal-diffusivity.md).

## The exact solutions

For a thick body that starts at its melting temperature, with its surface suddenly held at another temperature, the Stefan problem has an exact solution: $X = 2\lambda\sqrt{\alpha t}$, with the [growth constant](../heat_transfer/stefan_growth_constant.toml) $\lambda$ a function of the Stefan number alone. Either way the layer grows as the square root of time, so twice the thickness takes four times as long. The [Neumann solution](../heat_transfer/neumann_growth_constant.toml) does the same for a body that starts at some other temperature, where conduction between the body and the front slows the front further.

With convection at the surface in place of a fixed temperature, the [quasi-steady formulas](../heat_transfer/quasi_steady_phase_change_time.toml) put the surface's resistance in series with the layer's. All of these take the two phases to have the same density and the liquid to be still. They're listed under [Transient conduction](../heat_transfer/theory/transient-conduction.md).

Boiling and condensation, the changes between liquid and vapor, are a different subject: see [Boiling and condensation](../heat_transfer/theory/boiling-condensation.md). Their counterpart of the Stefan number is the [Jakob number](jakob-number.md).
