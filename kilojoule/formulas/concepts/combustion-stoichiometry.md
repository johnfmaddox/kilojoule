---
title: Stoichiometry and heating values
summary: The bookkeeping of combustion. Counting atoms gives the air a fuel needs, as an air-fuel ratio. The equivalence ratio compares a real mixture with that, and the heating value is the heat the fuel gives off when it burns completely.
group: Thermodynamics
terms: [stoichiometric, stoichiometry, air fuel ratio, fuel air ratio, equivalence ratio, theoretical air, excess air, complete combustion, heating value, higher heating value, lower heating value]
applies_to: [topic=combustion]
formulas: [thermo.stoichiometric_air_fuel_ratio, thermo.equivalence_ratio, thermo.lower_heating_value]
builds_on: [conservation-of-mass, species-concentration, enthalpy, latent-heat]
---

# Stoichiometry and heating values

## Counting atoms

Combustion is the fast reaction of a fuel with oxygen, which gives off heat. Stoichiometry is the counting that goes with it. A reaction rearranges atoms and makes or destroys none, so each element balances between the reactants and the products. Combustion is complete when all of the fuel's carbon ends up as CO₂ and all of its hydrogen as H₂O. For methane in air:

$$
\mathrm{CH_4} + 2 (\mathrm{O_2} + 3.76 \mathrm{N_2}) \rightarrow \mathrm{CO_2} + 2 \mathrm{H_2O} + 7.52 \mathrm{N_2}
$$

The 3.76 is the nitrogen that comes with each unit of oxygen in air, counted in moles. It takes no part in the reaction, but it has to be heated along with everything else. Mass is conserved across a reaction, and so is each kind of atom. The number of moles is not.

## How much air

The stoichiometric air, or theoretical air, is the amount with exactly the oxygen that complete combustion needs. As a ratio of masses it is the stoichiometric air-fuel ratio:

| Fuel | Stoichiometric air-fuel ratio, kg of air for each kg of fuel |
|---|---|
| Hydrogen | 34.2 |
| Methane | 17.2 |
| Propane | 15.6 |
| Octane | 15.1 |
| Ethanol | 9.0 |

The equivalence ratio compares a mixture with this: $\phi = \mathrm{AF}_ {st}/\mathrm{AF}$. Below 1 the mixture is lean, with excess air, and oxygen is left over in the products. Above 1 it is rich, and the products hold CO and unburned fuel. A mixture with 20 percent excess air has 120 percent of the theoretical air and $\phi = 1/1.2 = 0.83$.

## How much heat

The heating value of a fuel is the heat given off when a unit mass of it burns completely and the products are brought back to the temperature the reactants started at, by convention 25 °C. There are two, because the products hold water. The higher heating value counts the water as condensed to liquid. The lower heating value leaves it as vapor, and is smaller by the [latent heat](latent-heat.md) of that water. For methane they are 55.5 and 50.0 MJ/kg, and for hydrogen 141.8 and 120.0 MJ/kg.

## Mix-ups to avoid

An air-fuel ratio may be by mass or by moles, and the fuel-air ratio is its reciprocal: check which one a source means. Engine builders use $\lambda = 1/\phi$. An efficiency quoted on the lower heating value is larger than the same efficiency on the higher one, by about 10 percent for natural gas.
