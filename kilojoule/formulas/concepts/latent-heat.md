---
title: Latent heat
summary: The energy each kilogram of a substance takes in or gives up to change phase, at constant temperature and pressure. Boiling and condensation move so much heat because it is large.
group: Phase change
symbol: h_fg
terms: [latent heat, latent heat of vaporization, heat of vaporization, enthalpy of vaporization, latent heat of fusion, heat of fusion, latent energy]
builds_on: [enthalpy, saturation-and-quality]
---

# Latent heat

## Energy that a thermometer doesn't show

Heat a pan of water at atmospheric pressure and its temperature climbs to 100 °C, and stays there. From then on the energy turns liquid into vapor at that one temperature, the [saturation temperature](saturation-and-quality.md) for the pressure. The energy that changes the phase of each kilogram is the latent heat of vaporization:

$$
h_{fg} = h_g - h_f
$$

It's the [enthalpy](enthalpy.md) of the saturated vapor less that of the saturated liquid, in J/kg. A vapor that condenses gives up the same amount. Energy that does change a temperature is called sensible heat, to set the two apart.

Melting and freezing have a latent heat too, the latent heat of fusion $h_{sf}$: see [Melting and freezing](melting-and-freezing.md).

![The temperature of a kilogram of water at 1 atm as heat is added: it rises in the liquid, stays at 100 °C while the liquid boils, and rises again in the vapor](figures/heating_water.svg)

## How large it is

| Substance | Changes phase at | Latent heat, kJ/kg |
|---|---|---|
| Water, boiling at 1 atm | 100 °C | 2257 |
| Ammonia, boiling at 1 atm | −33 °C | 1370 |
| Refrigerant R-134a, boiling at 1 atm | −26 °C | 217 |
| Ice, melting at 1 atm | 0 °C | 334 |

Boiling a kilogram of water takes as much energy as warming it by about 540 K would, if it could stay liquid. So a small flow of boiling or condensing fluid carries a great deal of heat.

The latent heat of vaporization falls as the saturation temperature rises. For water it's 2442 kJ/kg at 25 °C and 1940 kJ/kg at 200 °C, and it reaches zero at the critical point, 374 °C, where liquid and vapor are no longer different.

## In heat transfer

The rate at which a liquid boils away or a vapor condenses follows from the heat rate, $\dot{m} = q/h_{fg}$ ([Condensation rate](../heat_transfer/condensation_rate.toml)). A stream that changes phase takes in heat without changing temperature, so in a heat exchanger its [heat capacity rate](effectiveness-ntu.md) is in effect infinite. And $h_{fg}$ is in every correlation for [boiling](boiling-curve.md) and [condensation](film-condensation.md).

In kiloJoule it's the difference of two property lookups at the same pressure, one at a quality of 1 and one at 0: `water.h(p=p_atm, x=1) - water.h(p=p_atm, x=0)`.

## Corrected for sensible heat

A film of condensate isn't all at the saturation temperature. It's colder toward the wall, and it gives up that sensible heat as well. The formulas for film condensation allow for it with a modified latent heat, $h'_ {fg} = h_{fg} + 0.68 c_{p,l} (T_\mathrm{sat} - T_s)$ ([Modified latent heat of condensation](../heat_transfer/condensation_modified_latent_heat.toml)), and film boiling has a like correction for the vapor it superheats. The [Jakob number](jakob-number.md) says how large the correction is.
