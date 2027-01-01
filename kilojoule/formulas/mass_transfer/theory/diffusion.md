---
title: Diffusion
summary: How a species moves through a solid or a still fluid by molecular motion alone. Fick's law in a wall and in a stagnant gas, what sets the concentration at a surface, and diffusion with a chemical reaction.
builds_on: [ficks-law, species-concentration, fouriers-law, thermal-resistance, ideal-gas]
---

# Diffusion

## Fick's law in a medium at rest

In a solid, or in a fluid that isn't flowing, a species (one chemical component of a mixture) moves only by diffusion: the random motion of its molecules carries it from where it's concentrated to where it isn't. [Fick's law](../../concepts/ficks-law.md) gives the molar flux $N''_ A$, in kmol/m²·s. It has the form of [Fourier's law](../../concepts/fouriers-law.md), with the [molar concentration](../../concepts/species-concentration.md) $C_A$ of species A in place of the temperature and the diffusion coefficient $D_{AB}$ of A in the medium B in place of the conductivity:

$$
N''_A = -D_{AB} \frac{dC_A}{dx}
$$

So steady diffusion through a plane layer of thickness $L$ has a straight concentration profile and [the rate](../plane_wall_diffusion.toml) $N_A = D_{AB} A (C_{A,1} - C_{A,2})/L$. The layer has a diffusion resistance $L/(D_{AB} A)$, which adds in series as a [thermal resistance](../../concepts/thermal-resistance.md) does, and the conduction results for cylinders and spheres carry over in the same way.

## What sets the concentration at a surface

![A species diffusing through a wall from a gas at a high partial pressure to one at a low partial pressure, with the three laws for its concentration at an interface](../figures/diffusion_wall.svg)

Here mass transfer parts from heat transfer. Temperature is continuous across a surface, and concentration isn't: the helium dissolved just inside a glass wall is not at the concentration of the helium gas just outside it. The two are in equilibrium, and a law for the pair of materials relates them. For a gas dissolving in a solid it's the [solubility](../gas_solubility.toml) $S$. For a gas dissolving slightly in a liquid it's [Henry's law](../henrys_law.toml). For a liquid evaporating into a gas it's [Raoult's law](../raoults_law.toml), which for a pure liquid says that the vapor at the surface is at its saturation pressure. The concentrations in the rate equation are always those inside the medium the species diffuses through.

## Evaporation into a still gas

![A tube with liquid at the bottom, whose vapor diffuses up a column of still gas to a stream across the top](../figures/stefan_tube.svg)

Water at the bottom of a tube evaporates, and the vapor A diffuses up through the air B to the mouth. Air is more concentrated at the top, so it diffuses down. But air can't enter the water, so the whole mixture must drift upward just fast enough to cancel that. The drift carries vapor as well, on top of its diffusion, and [the flux](../stefan_tube_evaporation.toml) comes out as a logarithm:

$$
N''_A = \frac{C D_{AB}}{L} \ln \frac{1 - x_{A,L}}{1 - x_{A,0}}
$$

$C$ is the total molar concentration of the gas, and $x_{A,0}$ and $x_{A,L}$ are the vapor's mole fractions at the liquid and at the top. While the mole fractions are small the drift is negligible, and the result is Fick's law alone. The drift matters for a volatile liquid, or for water near its boiling point.

## Diffusion with a reaction

A species may be consumed as it diffuses. If the reaction takes place [at a catalytic surface](../catalytic_surface_reaction.toml), one that makes the reaction go without being used up itself, the species first has to cross the layer of fluid over it. Diffusion and reaction then act in series, and the slower of the two limits the rate. If the reaction takes place [all through the layer](../homogeneous_reaction_flux.toml), as when a dissolved gas is used up in a liquid film, the concentration falls with depth in the way the temperature falls along a fin, and the formulas are the fin's with other names.

## Choosing a formula

| The situation | Start with |
|---|---|
| A species diffusing through a wall or a still layer | [Diffusion through a plane wall](../plane_wall_diffusion.toml) |
| The concentration of a gas just inside a solid | [Gas solubility in a solid](../gas_solubility.toml) |
| The mole fraction of a gas dissolved at a liquid's surface | [Henry's law](../henrys_law.toml) |
| The vapor's partial pressure over a liquid or a solid | [Raoult's law](../raoults_law.toml) |
| A liquid evaporating up a column of still gas | [Evaporation in a column](../stefan_tube_evaporation.toml) |
| A species consumed at a catalytic surface | [Diffusion to a catalytic surface](../catalytic_surface_reaction.toml) |
| A species consumed all through a layer | [Diffusion with a homogeneous first-order reaction](../homogeneous_reaction_flux.toml) |
| A gas pair's diffusion coefficient at another temperature or pressure | [Gas mass diffusivity scaling](../mass_diffusivity_scaling.toml) |

Keep to one basis, molar (kmol, $C_A$, $x_A$) or mass (kg, $\rho_A$), through a problem. The diffusion coefficient belongs to the pair of species and changes with temperature and, in a gas, with pressure. kiloJoule looks it up for pairs of gases with `kj.diffusion`; for a liquid or a solid it has to come with the problem. The plane-wall formula assumes the medium stays at rest, so for evaporation at a high vapor fraction use the column formula.

## Example: water evaporating from a tube

A narrow tube holds water, with a column of still air 100 mm tall between the water and the tube's mouth. Everything is at 25 °C and 1 atm, and dry air blowing across the mouth carries the vapor away. How fast does the water evaporate, and how fast does its level fall?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("heat transfer", T="degC")
-->

```python
water = kj.realfluid.Properties("water")
vapor = kj.diffusion.Properties("H2O", "air")
R_u = kj.constants.universal_gas_constant
L = Quantity(100, "mm")
T_air = Quantity(25, "degC")
p_atm = Quantity(1, "atm")
x_A_L = 0
```

The water is pure, so Raoult's law gives the vapor's partial pressure at the surface as the saturation pressure, and its mole fraction there follows. The ideal gas law gives the total concentration of the gas, with the universal gas constant $R_u$ (kiloJoule shows it as $\overline{R}$). The column formula then gives the molar flux, and Fick's law alone is worked out beside it for comparison. The water's molar mass and density turn the flux into the speed at which the level falls.

```python
%%kilojoule
p_A_sat = water.p(T=T_air, x=1)
p_A_0 = kj.formulas.raoults_law(x_A=1, p_A_sat=p_A_sat)
x_A_0 = (p_A_0/p_atm).to("")
C_tot = (p_atm/(R_u*T_air.to("K"))).to("kmol/m^3")
D_AB = vapor.D_AB(T=T_air, p=p_atm)
N_A = kj.formulas.stefan_tube_evaporation(C=C_tot, D_AB=D_AB, L=L, x_A_L=x_A_L, x_A_0=x_A_0)
N_A_Fick = (C_tot*D_AB*(x_A_0 - x_A_L)/L).to("kmol/m^2/s")
rho_l = water.rho(T=T_air, p=p_atm)
Ldot = (N_A*water.M/rho_l).to("mm/day")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   p_{A,\mathrm{sat}} &=  \underset{ \mathrm{water} }{ p }\left( T = T_{\mathrm{air}}, x = 1 \right)  = \underset{ \mathrm{water} }{ p }\left( T = 25\ \mathrm{{}^{\circ}C}, x = 1 \right) = \left(3169{\color{gray}{.93}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.79}}}\right)\ \mathrm{Pa}
> \end{aligned}
> $$
>
> Raoult's law (Bird et al., 2002):
>
> $$
> \begin{aligned}
>   p_{A,0} &=   1  \cdot  p_{A,\mathrm{sat}} \\
>     &=  1  \cdot  3169{\color{gray}{.93}}\ \mathrm{Pa} \\
>     &= \left(3169{\color{gray}{.93}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.79}}}\right)\ \mathrm{Pa}
> \end{aligned}
> $$
>
> where $p_{A,0}$ is the partial pressure of A in the gas at the surface and $p_{A,\mathrm{sat}}$ is the saturation pressure of A at the surface temperature. $x_A(0)$ is the mole fraction of A in the liquid or solid, and $p_{A,\mathrm{sat}}$ its saturation pressure at the surface temperature. For a pure liquid or solid ($x_A(0) = 1$), $p_A(0) = p_{A,\mathrm{sat}}$.
>
> $$
> \begin{aligned}
>   x_{A,0} &=  \frac{ p_{A,0} }{ p_{\mathrm{atm}} } \\
>     &= \frac{ 3169{\color{gray}{.93}}\ \mathrm{Pa} \cdot \left( \frac{ 1\ \mathrm{atm} }{ 101325\ \mathrm{Pa} } \right) }{ 1\ \mathrm{atm} } \\
>     &= 0.03128{\color{gray}{48}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0000078}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   C_{\mathrm{tot}} &=  \frac{ p_{\mathrm{atm}} }{  \overline{R}  \cdot  T_{\mathrm{air}}  } \\
>     &= \frac{ 1\ \mathrm{atm} }{  8.3145\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kmol}\right)}  \cdot  298.15\ \mathrm{K}  } \cdot \left( \frac{ 101.325\ \mathrm{kJ} }{ 1\ \mathrm{m}^{3} \cdot \mathrm{atm} } \right) \\
>     &= 0.040874\ \frac{\mathrm{kmol}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   D_{\mathrm{AB}} &=  \underset{ \mathrm{vapor} }{ D_{\mathrm{AB}} }\left( T = T_{\mathrm{air}}, p = p_{\mathrm{atm}} \right)  = \underset{ \mathrm{vapor} }{ D_{\mathrm{AB}} }\left( T = 25\ \mathrm{{}^{\circ}C}, p = 1\ \mathrm{atm} \right) = \left(2{\color{gray}{.51}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.25}}}\right)\times 10^{-5}\ \frac{\mathrm{m}^{2}}{\mathrm{s}}
> \end{aligned}
> $$
>
> Evaporation in a column (Stefan tube) (Bird et al., 2002):
>
> $$
> \begin{aligned}
>   N_{A} &=   \frac{  C_{\mathrm{tot}}  \cdot  D_{\mathrm{AB}}  }{ L }  \cdot  \mathrm{ ln }\left( \frac{  1 - x_{A,L}  }{  1 - x_{A,0}  } \right) \\
>     &= \frac{  0.040874\ \frac{\mathrm{kmol}}{\mathrm{m}^{3}}  \cdot  2{\color{gray}{.51}}\times 10^{-5}\ \frac{\mathrm{m}^{2}}{\mathrm{s}}  }{ 100\ \mathrm{mm} }  \cdot  \mathrm{ ln }\left( \frac{  1 -  0   }{  1 - 0.03128{\color{gray}{48}}  } \right) \cdot \left( \frac{ 1000\ \mathrm{mm} }{ 1\ \mathrm{m} } \right) \\
>     &= \left(3{\color{gray}{.25}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.33}}}\right)\times 10^{-7}\ \frac{\mathrm{kmol}}{\left(\mathrm{m}^{2} \cdot \mathrm{s}\right)}
> \end{aligned}
> $$
>
> where $N_{A}$ is the molar evaporation flux, $C_{\mathrm{tot}}$ is the total molar concentration, $D_{\mathrm{AB}}$ is the binary diffusion coefficient, $L$ is the height of the gas column, $x_{A,L}$ is the mole fraction of the vapor at the top of the column, and $x_{A,0}$ is the mole fraction of the vapor at the liquid surface. $L$ is the height of the gas column above the liquid; $x_{A,0}$ is the vapor's mole fraction at the liquid surface $(p_{A,\mathrm{sat}}/p)$ and $x_{A,L}$ at the top of the column. $C = p/(R_{u}\thinspace T)$ is the total molar concentration.
>
> $$
> \begin{aligned}
>   N_{A,\mathrm{Fick}} &=  \frac{   C_{\mathrm{tot}}  \cdot  D_{\mathrm{AB}}   \cdot  \left(  x_{A,0} - x_{A,L}  \right)  }{ L } \\
>     &= \frac{   0.040874\ \frac{\mathrm{kmol}}{\mathrm{m}^{3}}  \cdot  2{\color{gray}{.51}}\times 10^{-5}\ \frac{\mathrm{m}^{2}}{\mathrm{s}}   \cdot  \left(  0.03128{\color{gray}{48}} -  0   \right)  }{ 100\ \mathrm{mm} } \cdot \left( \frac{ 1000\ \mathrm{mm} }{ 1\ \mathrm{m} } \right) \\
>     &= \left(3{\color{gray}{.20}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.32}}}\right)\times 10^{-7}\ \frac{\mathrm{kmol}}{\left(\mathrm{m}^{2} \cdot \mathrm{s}\right)}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \rho_{l} &=  \underset{ \mathrm{water} }{ \rho }\left( T = T_{\mathrm{air}}, p = p_{\mathrm{atm}} \right)  = \underset{ \mathrm{water} }{ \rho }\left( T = 25\ \mathrm{{}^{\circ}C}, p = 1\ \mathrm{atm} \right) = \left(997.04{\color{gray}{76}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0010}}}\right)\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \dot{L} &=  \frac{  N_{A}  \cdot  \underset{ water }{ M }  }{ \rho_{l} } \\
>     &= \frac{  3{\color{gray}{.25}}\times 10^{-7}\ \frac{\mathrm{kmol}}{\left(\mathrm{m}^{2} \cdot \mathrm{s}\right)}  \cdot  18.015\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{kmol}_{\mathrm{w}}}  }{ 997.04{\color{gray}{76}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}} } \cdot \left( \frac{ 86400000\ \mathrm{mm}/\mathrm{d} }{ 1\ \mathrm{m}/\mathrm{s} } \right) \\
>     &= \left(0.5{\color{gray}{08}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.051}}}\right)\ \frac{\mathrm{mm}}{\mathrm{d}}
> \end{aligned}
> $$
<!-- kj:end -->

The level falls about half a millimetre a day. Diffusion through 100 mm of still air is slow, and it gets slower as the level drops, since the flux goes as $1/L$. The vapor's mole fraction at the surface is only 3 percent, so the drift adds less than 2 percent to what Fick's law alone gives: $3.25 \times 10^{-7}$ against $3.20 \times 10^{-7}$ kmol/m²·s. Nearly all of the uncertainty shown is the diffusion coefficient's, which for water vapor in air is known to 5 to 10 percent. Run the other way, with the fall of the level measured, a tube like this is a way of measuring a vapor's diffusion coefficient.

## Where to go from here

- When the fluid over the surface is moving: [Convection mass transfer](convection.md).
- The same methods with temperature in place of concentration: [Steady conduction](../../heat_transfer/theory/steady-conduction.md), and [Fins](../../heat_transfer/theory/fins.md) for the counterpart of a reaction through a layer.
- Where the diffusion coefficients of gases come from, and the pairs kiloJoule has: [Heat-transfer properties](../../../../docs/heat-transfer-properties.md).
