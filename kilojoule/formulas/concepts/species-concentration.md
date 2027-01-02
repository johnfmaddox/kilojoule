---
title: Concentration, mass fraction and mole fraction
summary: The ways of saying how much of one species a mixture holds. By mass or by moles, per volume of mixture or as a share of the whole, and in a gas by its partial pressure.
group: Mass transfer
terms: [mole fraction, molar concentration, species concentration, mass concentration, partial pressure, "Dalton's law"]
builds_on: [ideal-gas]
---

# Concentration, mass fraction and mole fraction

## Two ways to count

A mixture is made of species: the nitrogen, oxygen and water vapor of air, the salt and the water of brine. Mass transfer follows one of them, called A, and has to say how much of it is at each place. The amount is counted in kilograms or in kilomoles, per volume of mixture or as a share of the whole:

| Counted by | Amount of A per volume | The whole mixture | Share that is A |
|---|---|---|---|
| Mass | mass density $\rho_A$, kg/m³ | $\rho = \rho_A + \rho_B + \dots$ | mass fraction $w_A = \rho_A/\rho$ |
| Moles | molar concentration $C_A$, kmol/m³ | $C = C_A + C_B + \dots$ | mole fraction $x_A = C_A/C$ |

The molar mass $\mathcal{M}_ A$, in kg/kmol, ties the two rows together: $\rho_A = \mathcal{M}_ A C_A$. The two fractions of one species differ: oxygen is 21 percent of air by moles and 23 percent by mass.

## In a gas: partial pressure

In a mixture of [ideal gases](ideal-gas.md) each species behaves as if it had the volume to itself. The pressure it would then exert is its partial pressure $p_A$, and the partial pressures add up to the total pressure $p$, which is Dalton's law. The ideal gas law holds for each species:

$$
C_A = \frac{p_A}{R_u T} \qquad \rho_A = \frac{\mathcal{M}_A p_A}{R_u T} \qquad x_A = \frac{p_A}{p}
$$

$R_u$ is the universal gas constant, 8.314 kJ/kmol·K, and $T$ the absolute temperature. At 25 °C and 1 atm a gas holds $C = p/(R_u T) = 0.0409$ kmol/m³ in all. In air saturated with water vapor at that temperature the vapor's partial pressure is 3.17 kPa, so $x_A = 0.031$ and $\rho_A = 0.023$ kg/m³. [Humidity](humidity.md) has measures of its own for water vapor in air, built on the same partial pressure.

## At an interface

Temperature is the same on the two sides of a surface. Concentration isn't: the oxygen dissolved in water is far less concentrated than the oxygen in the air above it, though the two are in equilibrium. A law for the pair of phases gives one from the other: [Raoult's law](../mass_transfer/raoults_law.toml) for a liquid evaporating, [Henry's law](../mass_transfer/henrys_law.toml) for a gas dissolving in a liquid, and a [solubility](../mass_transfer/gas_solubility.toml) for a gas dissolving in a solid. So always say which phase a concentration is in.

## Which to use

The rate equations come on either basis: [Fick's law](ficks-law.md) and the [mass transfer coefficient](mass-transfer-coefficient.md) work with $C_A$ and with $\rho_A$ alike. Use moles where the ideal gas law or a reaction sets the numbers, and mass where the answer is wanted in kilograms. Don't mix the two in one equation.
