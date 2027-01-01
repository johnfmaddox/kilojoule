---
title: Blackbody radiation
summary: A blackbody absorbs all the radiation that falls on it, and no surface at the same temperature emits more. What it emits depends on its temperature alone, in proportion to the fourth power of the absolute temperature, and real surfaces are measured against it.
group: Radiation
symbol: E_b
terms: [blackbody, blackbodies, blackbody radiation, black surface, thermal radiation, emissive power, Stefan–Boltzmann law, Stefan-Boltzmann law, Stefan–Boltzmann constant, Stefan-Boltzmann constant, "Wien's displacement law", Planck distribution, "Planck's law", "Planck's distribution"]
applies_to: [radiation=blackbody]
formulas: [heat_transfer.blackbody_emissive_power, heat_transfer.planck_distribution, heat_transfer.wien_displacement]
builds_on: [modes-of-heat-transfer, heat-rate-and-heat-flux]
---

# Blackbody radiation

## The ideal emitter

Everything emits electromagnetic radiation because of its temperature. This is thermal radiation, at wavelengths from about 0.1 to 100 μm: the near ultraviolet, the visible (0.4 to 0.7 μm) and the infrared.

A blackbody is the ideal surface that real ones are compared with. It absorbs all the radiation that reaches it, at every wavelength and from every direction. No surface at the same temperature can emit more than it does, and it emits equally in all directions. Nothing is perfectly black, but a small hole in the wall of a [cavity](../heat_transfer/cavity_apparent_emissivity.toml) kept at one temperature comes very close.

## How much it emits

The emissive power $E_b$ is the rate at which a blackbody emits, for each unit of its area, in W/m². The [Stefan–Boltzmann law](../heat_transfer/blackbody_emissive_power.toml) gives it from the temperature alone:

$$
E_b = \sigma T^4
$$

$\sigma = 5.670 \times 10^{-8}$ W/m²·K⁴ is the Stefan–Boltzmann constant, and $T$ must be an absolute temperature, in kelvins. The fourth power is steep. A black surface emits 459 W/m² at 300 K and 56.7 kW/m² at 1000 K, and doubling its temperature multiplies what it emits by 16.

## At which wavelengths

![The spectral emissive power of a blackbody at four temperatures, each curve with a single peak that moves to shorter wavelengths as the temperature rises](../heat_transfer/figures/blackbody_spectrum.svg)

The [Planck distribution](../heat_transfer/planck_distribution.toml) gives the emission at each wavelength, and the area under its curve is $\sigma T^4$. The curve has one peak, and [Wien's displacement law](../heat_transfer/wien_displacement.toml) says where: $\lambda_{\max} T = 2898$ μm·K. The sun, at about 5800 K, peaks near 0.5 μm, in the visible. A surface at 300 K peaks near 10 μm, far into the infrared, and emits nothing the eye can see.

The fraction of the emission that lies between two wavelengths depends only on the product $\lambda T$: the [blackbody band fraction](../heat_transfer/blackbody_band_fraction.toml).

## Black isn't a color

A blackbody is defined by what it absorbs, not by how it looks. White paint reflects most sunlight, but it absorbs and emits infrared radiation nearly as well as black paint does. For the radiation that surfaces at room temperature exchange, it's nearly black. How close a real surface comes to a blackbody is its [emissivity](emissivity-and-absorptivity.md).
