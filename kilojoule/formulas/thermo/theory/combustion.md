---
title: Combustion
summary: Burning a fuel in air. How much air the fuel needs, how lean or rich a mixture is, and how much heat the fuel gives off, as its higher or its lower heating value.
builds_on: [combustion-stoichiometry, conservation-of-mass, species-concentration, enthalpy, latent-heat]
---

# Combustion

## Balancing the reaction

Combustion is the fast reaction of a fuel with oxygen, and it's where most of the world's heat and power starts. A reaction rearranges atoms and neither makes nor destroys them, so the first step of any combustion problem is to count them, which is called [stoichiometry](../../concepts/combustion-stoichiometry.md). When a hydrocarbon, a fuel made of carbon and hydrogen, burns completely, all of its carbon becomes carbon dioxide and all of its hydrogen becomes water:

$$
\mathrm{C}_x\mathrm{H}_y + \left(x + \frac{y}{4}\right) (\mathrm{O_2} + 3.76 \mathrm{N_2}) \rightarrow x \mathrm{CO_2} + \frac{y}{2} \mathrm{H_2O} + 3.76 \left(x + \frac{y}{4}\right) \mathrm{N_2}
$$

Each carbon atom takes one molecule of oxygen, and every four hydrogen atoms take another. The oxygen comes from air, which brings 3.76 molecules of nitrogen with each molecule of oxygen. The nitrogen takes no part in the reaction, but it passes through the flame and has to be heated with everything else.

## How much air

The air that brings exactly the oxygen the reaction needs is the stoichiometric air, or theoretical air. Counted by mass, it gives the stoichiometric air-fuel ratio: about 17 kg of air for each kilogram of methane, and about 15 for octane, a stand-in for gasoline. A fuel that carries oxygen of its own, such as ethanol, needs less.

Real burners rarely run at exactly this ratio. A furnace is given some excess air, so that every bit of fuel finds oxygen before it leaves the flame. A mixture with too little air can't burn completely, and its products hold carbon monoxide and unburned fuel. The equivalence ratio $\phi$ puts a number on this. It's the stoichiometric air-fuel ratio over the actual one: below 1 the mixture is lean, with air to spare, and above 1 it is rich.

## How much heat

The heating value of a fuel is the heat given off when a unit mass of it burns completely and the products are cooled back to the temperature the fuel and air started at. Fuels that contain hydrogen make water, and that gives two heating values. The higher heating value counts the water as condensed, so it includes the [latent heat](../../concepts/latent-heat.md) the water gives up. The lower heating value leaves the water as vapor. Burning a kilogram of hydrogen makes about 9 kg of water, so the two differ most for fuels rich in hydrogen: by about 10 percent for natural gas.

Most equipment sends its exhaust out hot, with the water still vapor, and the lower heating value is what it can use. A condensing furnace cools its flue gas far enough to collect part of the difference.

## Beyond these formulas

Heating values answer the question for products that leave near 25 °C. When they leave hot, the heat released comes from an energy balance in which each substance's [enthalpy](../../concepts/enthalpy.md) includes its enthalpy of formation, which accounts for the energy in its chemical bonds. The same balance with no heat loss gives the adiabatic flame temperature, the hottest the products can get. At such temperatures the products partly break up into carbon monoxide, hydrogen and other species, and their makeup follows from chemical equilibrium. None of that is a single formula. kiloJoule does it with reactions written on its process table, which the links at the end of this page describe.

## Choosing a formula

| You want | Use | Note |
|---|---|---|
| The air a fuel needs | [Stoichiometric air-fuel ratio](../stoichiometric_air_fuel_ratio.toml) | for a fuel of formula $\mathrm{C}_ x\mathrm{H}_ y\mathrm{O}_ z$, by mass |
| How lean or rich a mixture is | [Equivalence ratio](../equivalence_ratio.toml) | the percent of theoretical air is 100 over it |
| The heat a fuel gives off with its water left as vapor | [Lower heating value from the higher](../lower_heating_value.toml) | needs the mass fraction of hydrogen in the fuel |

An air-fuel ratio can be by mass or by moles, and some fields use its reciprocal, the fuel-air ratio, so check which one a number is. Engine builders use $\lambda$, which is 1 over the equivalence ratio. An efficiency means little without its basis: the same boiler has a higher efficiency on the lower heating value than on the higher one.

## Example: fuel and air for a gas furnace

A furnace burns methane with 15 percent excess air and has to release 30 kW of heat, counted on the lower heating value. How much fuel and how much air does it need?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("thermo", T="degC")
-->

The higher heating value of methane comes from kiloJoule's table of fuels.

```python
from kilojoule.tables import combustion
fuels = combustion.Table("fuels")
HHV = fuels.HHV("CH4")
Qdot = Quantity(30, "kW")
```

Methane is $\mathrm{CH_4}$, so $x = 1$ and $y = 4$. With 15 percent excess air, the air-fuel ratio is 1.15 times the stoichiometric one. The mass fraction of hydrogen in the fuel comes from the atomic masses of carbon and hydrogen.

```python
%%kilojoule
AF_st = kj.formulas.stoichiometric_air_fuel_ratio(x=1, y=4)
AF = 1.15*AF_st
phi_mix = kj.formulas.equivalence_ratio(AF_st=AF_st, AF=AF)
w_H = 4*1.008/(12.011 + 4*1.008)
LHV = kj.formulas.lower_heating_value(HHV=HHV, w_H=w_H)
LHV_table = fuels.LHV("CH4")
mdot_fuel = (Qdot/LHV).to("kg/h")
mdot_air = AF*mdot_fuel
```

<!-- kj:output -->
> [!example] Output
>
> Stoichiometric air-fuel ratio:
>
> $$
> \begin{aligned}
>   \mathrm{AF}_{\mathrm{st}} &=  \frac{   \left(  1 + \frac{ 4 }{ 4 } - \frac{ 0 }{ 2 }  \right)  \cdot  4.76   \cdot  28.97  }{  12.011  \cdot  1  +  1.008  \cdot  4  +  15.999  \cdot  0  }  = 17.191 
> \end{aligned}
> $$
>
> where $\mathrm{AF}_ {\mathrm{st}}$ is the stoichiometric air-fuel ratio, by mass; and $z = 0$ (its default). Each carbon atom needs one molecule of oxygen and each four hydrogen atoms another, less the oxygen the fuel brings; each kmol of oxygen comes with 3.76 kmol of nitrogen, 4.76 kmol of air of molar mass 28.97. It is 17.2 for methane, 15.1 for octane and 9.0 for ethanol.
>
> $$
> \begin{aligned}
>   \mathrm{AF} &=   1.15  \cdot  \mathrm{AF}_{\mathrm{st}} \\
>     &=  1.15  \cdot  17.191 \\
>     &= 19.77
> \end{aligned}
> $$
>
> Equivalence ratio:
>
> $$
> \begin{aligned}
>   \phi_{\mathrm{mix}} &=  \frac{ \mathrm{AF}_{\mathrm{st}} }{ \mathrm{AF} } \\
>     &= \frac{ 17.191 }{ 19.77 } \\
>     &= 0.86957
> \end{aligned}
> $$
>
> where $\mathrm{AF}_ {\mathrm{st}}$ is the stoichiometric air-fuel ratio and $\mathrm{AF}$ is the actual air-fuel ratio. The percent of theoretical air is 100 over the equivalence ratio, and the excess air is that less 100: an equivalence ratio of 0.833 is 120% theoretical air, 20% excess. Engine builders use $\lambda$, its reciprocal.
>
> $$
> \begin{aligned}
>   w_{H} &=  \frac{  4  \cdot  1.008  }{ 12.011 +  4  \cdot  1.008  }  =  0.25132  
> \end{aligned}
> $$
>
> Lower heating value from the higher:
>
> $$
> \begin{aligned}
>   \mathrm{LHV} &=   \mathrm{HHV} -   8.936  \cdot  w_{H}   \cdot  h_{fg} \\
>     &=  5.5513\times 10^{4}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{CH}_{4}}} -   8.936  \cdot   0.25132    \cdot  2442.0\ \frac{\mathrm{kJ}}{\mathrm{kg}} \\
>     &= 5.0029\times 10^{4}\ \frac{\mathrm{kJ}}{\mathrm{kg}}
> \end{aligned}
> $$
>
> where $\mathrm{LHV}$ is the lower heating value, $\mathrm{HHV}$ is the higher heating value, and $w_{H}$ is the mass fraction of hydrogen in the fuel. Burning a unit mass of hydrogen makes 8.936 units of water; the two heating values differ by the latent heat of that water at 25 ${}^{\circ}\mathrm{C}$. Furnaces that condense the water in their flue gas recover part of it. For a fuel that holds moisture, the moisture's latent heat comes off as well.
>
> $$
> \begin{aligned}
>   \mathrm{LHV}_{\mathrm{table}} &=  \mathrm{ \underset{ fuels }{ LHV } }\left( CH4 \right)  = 5.0027\times 10^{4}\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{CH}_{4}}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \dot{m}_{\mathrm{fuel}} &=  \frac{ \dot{Q} }{ \mathrm{LHV} } \\
>     &= \frac{ 30\ \mathrm{kW} }{ 5.0029\times 10^{4}\ \frac{\mathrm{kJ}}{\mathrm{kg}} } \cdot \left( \frac{ 3600\ \mathrm{kJ} }{ 1\ \mathrm{h} \cdot \mathrm{kW} } \right) \\
>     &= 2.1588\ \frac{\mathrm{kg}}{\mathrm{h}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \dot{m}_{\mathrm{air}} &=   \mathrm{AF}  \cdot  \dot{m}_{\mathrm{fuel}} \\
>     &=  19.77  \cdot  2.1588\ \frac{\mathrm{kg}}{\mathrm{h}} \\
>     &= 42.678\ \frac{\mathrm{kg}}{\mathrm{h}}
> \end{aligned}
> $$
<!-- kj:end -->

The furnace needs 2.2 kg of methane an hour and 43 kg of air, about 20 kg of air for each kilogram of fuel. The lower heating value from the formula, 50 029 kJ/kg, matches the table's 50 027 kJ/kg. The 10 percent between it and the higher heating value is the latent heat of the water the flame makes, more than 2 kg of it for each kilogram of methane. Counted on the higher heating value the same flame releases 33 kW, so an efficiency quoted for this furnace depends on which heating value is meant.

## Where to go from here

- Reactions on the process table, for the heat released at any temperature, and chemical equilibrium for the flame temperature: [State and process tables](../../../../docs/tables.md).
- Heating values, enthalpies of formation and ideal-gas tables for fuels and products: [Combustion tables](../../../../docs/combustion-tables.md).
- The energy balance that a burner or an engine cylinder obeys: [The first law: energy balances](energy-balances.md).
- The engines and gas turbines that the burned gas drives: [Gas power cycles](gas-power-cycles.md).
