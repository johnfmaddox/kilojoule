---
title: Compressible flow
status: draft
updated: 2026-12-31
---

# Compressible flow

`kj.compressible` has the tools for a gas that flows fast enough for its density to change: a state with its stagnation values, shocks and expansion fans, a nozzle at any back pressure, and a duct with friction or with heating.

<!-- kj:setup
import numpy as np
import matplotlib.pyplot as plt
import kilojoule as kj
from kilojoule.symbols import *
kj.setup('fluids')
-->

```python
air = kj.idealgas.Properties('Air')
nozzle = kj.compressible.Nozzle(air, T_0=Quantity(300, 'K'), p_0=Quantity(500, 'kPa'),
                                A_throat=Quantity(10, 'cm^2'), A_exit=Quantity(30, 'cm^2'),
                                p_back=Quantity(250, 'kPa'))
nozzle.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/compressible-1.png)
<!-- kj:end -->

The results are read from the tool. In a [`%%kilojoule` cell](calculations.md) each one shows with its units:

```python
%%kilojoule
mdot = nozzle.m_dot
Ma_e = nozzle.Ma_exit
A_s = nozzle.A_shock
Ma_1 = nozzle.Ma_shock_1
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \dot{m} &=  \underset{ nozzle }{ \verb!m_dot! }  = \left(1.16{\color{gray}{67}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0040}}}\right)\ \frac{\mathrm{kg}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   Ma_{e} &=  \underset{ nozzle }{ \verb!Ma_exit! }  = 0.380{\color{gray}{34}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00075}}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   A_{s} &=  \underset{ nozzle }{ \verb!A_shock! }  = \left(23.3{\color{gray}{98}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.072}}}\right)\ \mathrm{cm}^{2} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   Ma_{1} &=  \underset{ nozzle }{ \verb!Ma_shock_1! }  = 2.37{\color{gray}{09}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0096}}} 
> \end{aligned}
> $$
<!-- kj:end -->

| Tool | What it is |
| --- | --- |
| [`Flow`](#a-state-of-a-flow) | one state of a gas flow, with its stagnation values |
| [`NormalShock`](#a-normal-shock) | a shock at right angles to the flow |
| [`ObliqueShock`](#an-oblique-shock) | the shock of a wedge or a ramp, which turns the flow |
| [`Expansion`](#an-expansion-fan) | a Prandtl-Meyer fan around a corner |
| [`Cone`](#a-cone) | the shock on a cone |
| [`Nozzle`](#a-nozzle) | a converging or converging-diverging nozzle at any back pressure |
| [`Fanno`](#a-duct-with-friction) | a duct of constant area with friction |
| [`Rayleigh`](#a-duct-with-heating) | a duct of constant area with heating |

Every relation used is a formula of [the library](formulas.md) too, with its figure and its source: `nozzle.formulas` lists the ones a solution rests on.

> [!note] Units
>
> An input that has units is a quantity: `Quantity(300, 'K')`, and `Quantity(10, 'deg')` for an angle, since 10 could be in degrees or in radians. A plain number there is an error, except 0, which is the same in any units but a temperature's. A Mach number, a ratio and a friction factor have no units, so they're plain numbers.

## The gas

The gas is an ideal gas with constant specific heats. Give it one of two ways:

| Given | |
| --- | --- |
| `kj.idealgas.Properties('Air')` | a property object: its ratio of specific heats is taken at the temperature you give (the stagnation temperature for a nozzle), and its gas constant is its own |
| `1.4`, with `R=Quantity(287, 'J/kg/K')` | the ratio of specific heats itself; `R=` is needed for a velocity, a density or a flow rate |

`gamma=` beside a property object replaces its ratio of specific heats. Without a temperature and a pressure a tool gives ratios only, and asking it for a value says what is missing.

## A state of a flow

Brought to rest with no heat transfer, a gas turns its kinetic energy into enthalpy, and reaches its stagnation temperature. Without losses it reaches its stagnation pressure too.

![A flow brought to rest at the nose of a body, where it has its stagnation temperature and pressure; a supersonic flow passes through a shock first](../kilojoule/formulas/fluids/figures/stagnation_state.svg)

```python
%%kilojoule
jet = kj.compressible.Flow(air, Ma=2.0, T=Quantity(220, 'K'), p=Quantity(30, 'kPa'))
jet
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \mathrm{jet} &=  \mathrm{ \underset{ compressible }{ Flow } }\left( \mathrm{air}, \mathrm{ Ma } = 2.0, \mathrm{ T } = 220\ \mathrm{K}, \mathrm{ p } = 30\ \mathrm{kPa} \right)  = \mathrm{ \underset{ compressible }{ Flow } }\left(  <idealgas.Properties: air, ideal gas, NASA Glenn 2002> , \mathrm{ Ma } = 2.0, \mathrm{ T } = 220\ \mathrm{K}, \mathrm{ p } = 30\ \mathrm{kPa} \right) =  Flow(Air, Ma=2) 
> \end{aligned}
> $$
>
> **A state of a gas flow.** The Mach number is the flow's speed over the speed of sound in it:
>
> Brought to rest without heat transfer, the gas turns its kinetic energy into enthalpy: its stagnation temperature is its own plus V squared over 2 c_p, which for an ideal gas with constant specific heats depends on the Mach number alone. Without losses its entropy stays the same too, which gives the pressure and the density:
>
> Stagnation temperature:
>
> $$
> \begin{aligned}
>   T_0 &= T + \frac{ {V}^{2} }{  2  \cdot  c_p  }
> \end{aligned}
> $$
>
> where $T$ is the static temperature, the temperature of the moving gas; $V$ is the velocity; and $c_p$ is the specific heat at constant pressure. The energy balance of a steady flow, $h + V^{2}/2$ the same before and after, with the enthalpy of an ideal gas of constant specific heat. It needs no assumption about losses: friction or a shock doesn't change it. Over the static temperature it is $1 + (\gamma - 1)/2$ $\mathrm{Ma}^{2}$.
>
> Isentropic flow, stagnation to static ratios (Ames Research Staff, 1953), for property = temperature:
>
> $$
> \begin{aligned}
>   T_{\mathrm{ratio}} &=  1 +  \frac{  \gamma - 1  }{ 2 }  \cdot  {Ma}^{2} \\
>     &= 1 +  \frac{  1.4{\color{gray}{01}} - 1  }{ 2 }  \cdot  {2.0}^{2} \\
>     &= 1.8{\color{gray}{02}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.028}}}
> \end{aligned}
> $$
>
> where $T_{\mathrm{ratio}}$ is the stagnation value over static value: $T_{0}/T$, $p_{0}/p$ or $\rho_{0}/\rho$; $\gamma$ is the ratio of specific heats, $c_{p}/c_{v}$; and $Ma$ is the Mach number. The stagnation state is what the gas would reach if brought to rest without losses. The stagnation temperature stays the same along any adiabatic flow; the stagnation pressure also needs the flow to be free of friction and shocks. At Mach 1 the ratios are 1.2, 1.893 and 1.577 for air.
>
> Isentropic flow, stagnation to static ratios (Ames Research Staff, 1953), for property = pressure:
>
> $$
> \begin{aligned}
>   p_{\mathrm{ratio}} &=  {\left(1 +  \frac{  \gamma - 1  }{ 2 }  \cdot  {Ma}^{2} \right)}^{\frac{ \gamma }{  \gamma - 1  }} \\
>     &= {\left(1 +  \frac{  1.4{\color{gray}{01}} - 1  }{ 2 }  \cdot  {2.0}^{2} \right)}^{\frac{ 1.4{\color{gray}{01}} }{  1.4{\color{gray}{01}} - 1  }} \\
>     &= 7.8{\color{gray}{26}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.024}}}
> \end{aligned}
> $$
>
> where $p_{\mathrm{ratio}}$ is the stagnation value over static value: $T_{0}/T$, $p_{0}/p$ or $\rho_{0}/\rho$. The stagnation state is what the gas would reach if brought to rest without losses. The stagnation temperature stays the same along any adiabatic flow; the stagnation pressure also needs the flow to be free of friction and shocks. At Mach 1 the ratios are 1.2, 1.893 and 1.577 for air.
>
> $$
> \begin{aligned}
>   T_{0} &=   T_{\mathrm{ratio}}  \cdot  T \\
>     &=  1.8{\color{gray}{02}}  \cdot  220.0\ \mathrm{K} \\
>     &= \left(39{\color{gray}{6.5}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 6.2}}}\right)\ \mathrm{K}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   p_{0} &=   p_{\mathrm{ratio}}  \cdot  p \\
>     &=  7.8{\color{gray}{26}}  \cdot  30.0\ \mathrm{kPa} \\
>     &= \left(234{\color{gray}{.79}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.71}}}\right)\ \mathrm{kPa}
> \end{aligned}
> $$
>
> Speed of sound in an ideal gas (Ames Research Staff, 1953):
>
> $$
> \begin{aligned}
>   c &=  \sqrt{  \gamma  \cdot  R   \cdot  T } \\
>     &= \sqrt{  1.4{\color{gray}{01}}  \cdot  287.05\ \frac{\mathrm{J}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)}   \cdot  220.0\ \mathrm{K} } \cdot \left( \frac{ 1\ \mathrm{m}/\mathrm{s} }{ 1\ \mathrm{J}^{0.5}/\mathrm{kg}^{0.5} } \right) \\
>     &= \left(29{\color{gray}{7.5}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.5}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> where $c$ is the speed of sound; $R$ is the gas constant of the gas, the universal constant over its molar mass; and $T$ is the absolute temperature. It depends on the temperature alone: 340 $\mathrm{m/s}$ in air at 15 ${}^{\circ}\mathrm{C}$. In general it is the square root of the derivative of pressure with density at constant entropy, which for a liquid is $\sqrt{K/\rho}$.
>
> $$
> \begin{aligned}
>   V &=   Ma  \cdot  c \\
>     &=  2.0  \cdot  29{\color{gray}{7.5}}\ \frac{\mathrm{m}}{\mathrm{s}} \\
>     &= \left(59{\color{gray}{4.9}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 3.0}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> The area the same flow would pass through, over the throat at which it would be sonic:
>
> Area ratio of isentropic nozzle flow (Ames Research Staff, 1953):
>
> $$
> \begin{aligned}
>   A_{\mathrm{ratio}} &=   \frac{ 1 }{ Ma }  \cdot  {\left( \frac{ 2 }{ \gamma + 1 }  \cdot  \left( 1 +  \frac{  \gamma - 1  }{ 2 }  \cdot  {Ma}^{2}  \right) \right)}^{\frac{ \gamma + 1 }{  2  \cdot  \left(  \gamma - 1  \right)  }} \\
>     &=  \frac{ 1 }{ 2.0 }  \cdot  {\left( \frac{ 2 }{ 1.4{\color{gray}{01}} + 1 }  \cdot  \left( 1 +  \frac{  1.4{\color{gray}{01}} - 1  }{ 2 }  \cdot  {2.0}^{2}  \right) \right)}^{\frac{ 1.4{\color{gray}{01}} + 1 }{  2  \cdot  \left(  1.4{\color{gray}{01}} - 1  \right)  }} \\
>     &= 1.6{\color{gray}{87}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.011}}}
> \end{aligned}
> $$
>
> where $A_{\mathrm{ratio}}$ is the area over the sonic throat area, $A/A^*$. The area has its minimum at Mach 1: a subsonic flow speeds up as a duct narrows, a supersonic one as it widens, so a nozzle must converge and then diverge to reach supersonic speed. Each area ratio above 1 has two Mach numbers, one on each side of 1.
>
> A small disturbance spreads in this supersonic flow within a cone of half-angle
>
> Mach angle (Ames Research Staff, 1953):
>
> $$
> \begin{aligned}
>   \mu &=   \mathrm{rad}_{1}  \cdot  \mathrm{ sin }^{-1}\left( \frac{ 1 }{ Ma } \right) \\
>     &= 1\ \mathrm{rad}  \cdot  \mathrm{ sin }^{-1}\left( \frac{ 1 }{ 2.0 } \right) \cdot \left( \frac{ 57.29578\ \mathrm{deg} }{ 1\ \mathrm{rad}^{2} } \right) \\
>     &= 30.0\ \mathrm{deg}
> \end{aligned}
> $$
>
> In the time a body moving at $V$ goes a distance $V\thinspace t$, the sound it made at the start has spread to a distance $c\thinspace t$, and $c$ over $V$ is 1 over the Mach number. Nothing is heard outside the cone. It is also the angle of a shock too weak to turn the flow, and of each wave of an expansion fan.
<!-- kj:end -->

A line that ends in a solved tool shows its steps, as here. `jet.steps()` gives the same anywhere, and `print(jet.steps().source)` the lines themselves.

| Given | |
| --- | --- |
| `Ma=` | the Mach number |
| `V=` with `T=` or `T_0=` | a velocity and a temperature |
| `p=` with `p_0=` | a static and a stagnation pressure, as a Pitot-static tube reads in a subsonic flow |
| `T=` with `T_0=` | a static and a stagnation temperature |

Results: `Ma`, `T`, `p`, `rho`, `T_0`, `p_0`, `rho_0`, `c`, `V`, `mass_flux`, the ratios `T_ratio`, `p_ratio`, `rho_ratio` (stagnation over static), `A_ratio` (the area over the sonic throat's) and `mach_angle`. `jet.at(Ma=...)`, `jet.at(A_ratio=..., supersonic=False)` and `jet.at(p=...)` are other states of the same flow, reached without losses.

## A normal shock

Mass, momentum and energy are the same on the two sides of a shock, which fixes everything behind it from the Mach number ahead.

![A control volume around a normal shock: what enters at 1 leaves at 2](../kilojoule/formulas/fluids/figures/shock_control_volume.svg)

```python
shock = kj.compressible.NormalShock(air, Ma=2.0, T=Quantity(300, 'K'), p=Quantity(100, 'kPa'))
shock.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/compressible-4.png)
<!-- kj:end -->

```python
%%kilojoule
shock
```

<!-- kj:output -->
> [!example] Output
>
> **A normal shock.** The gas passes through it too quickly to exchange heat, and it is too thin for friction on a wall to count. Mass, momentum and energy are therefore the same on its two sides:
>
> Mass balance across a shock:
>
> $$
> \begin{aligned}
>    \rho_1  \cdot  V_1  &=  \rho_2  \cdot  V_2 
> \end{aligned}
> $$
>
> where $\rho_1$ is the density ahead of the shock; $V_1$ is the velocity ahead of the shock, normal to it; $\rho_2$ is the density behind the shock; and $V_2$ is the velocity behind the shock, normal to it. The first of the three balances that fix what is behind a shock. For an oblique shock the velocities are the parts normal to it.
>
> Momentum balance across a shock:
>
> $$
> \begin{aligned}
>   p_1 +  \rho_1  \cdot  {V_1}^{2}  &= p_2 +  \rho_2  \cdot  {V_2}^{2} 
> \end{aligned}
> $$
>
> where $p_1$ is the pressure ahead of the shock; $\rho_1$ is the density ahead of the shock; $V_1$ is the velocity ahead of the shock, normal to it; $p_2$ is the pressure behind the shock; $\rho_2$ is the density behind the shock; and $V_2$ is the velocity behind the shock, normal to it. The second of the three balances. No wall is long enough in a shock's thickness for friction to count, so pressure is the only force.
>
> Energy balance across a shock:
>
> $$
> \begin{aligned}
>   h_1 + \frac{ {V_1}^{2} }{ 2 } &= h_2 + \frac{ {V_2}^{2} }{ 2 }
> \end{aligned}
> $$
>
> where $h_1$ is the specific enthalpy ahead of the shock; $V_1$ is the velocity ahead of the shock, normal to it; $h_2$ is the specific enthalpy behind the shock; and $V_2$ is the velocity behind the shock, normal to it. The third of the three balances. The gas passes through a shock too quickly to exchange heat, so its stagnation enthalpy, and for an ideal gas its stagnation temperature, is the same on both sides.
>
> For an ideal gas with constant specific heats these three have one solution besides no change at all, which gives everything behind the shock from the Mach number ahead:
>
> Normal shock relations (Ames Research Staff, 1953), for property = Mach number behind:
>
> $$
> \begin{aligned}
>   Ma_{2} &=  \sqrt{\frac{ {Ma_{1}}^{2} + \frac{ 2 }{  \gamma - 1  } }{  \frac{   2  \cdot  \gamma   \cdot  {Ma_{1}}^{2}  }{  \gamma - 1  } - 1  }} \\
>     &= \sqrt{\frac{ {2.0}^{2} + \frac{ 2 }{  1.4{\color{gray}{00}} - 1  } }{  \frac{   2  \cdot  1.4{\color{gray}{00}}   \cdot  {2.0}^{2}  }{  1.4{\color{gray}{00}} - 1  } - 1  }} \\
>     &= 0.57{\color{gray}{73}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0019}}}
> \end{aligned}
> $$
>
> where $Ma_{2}$ is the Mach number behind the shock, or the value behind over the value ahead; $Ma_{1}$ is the Mach number ahead of the shock; and $\gamma$ is the ratio of specific heats, $c_{p}/c_{v}$. A shock is a jump a few mean free paths thick from supersonic to subsonic flow; mass, momentum and energy balance across it, but the stagnation pressure falls, the more the stronger the shock. The density ratio cannot exceed $(\gamma + 1)/(\gamma - 1)$, 6 for air.
>
> Normal shock relations (Ames Research Staff, 1953), for property = pressure:
>
> $$
> \begin{aligned}
>   p_{\mathrm{ratio}} &=  1 +  \frac{  2  \cdot  \gamma  }{ \gamma + 1 }  \cdot  \left(  {Ma_{1}}^{2} - 1  \right) \\
>     &= 1 +  \frac{  2  \cdot  1.4{\color{gray}{00}}  }{ 1.4{\color{gray}{00}} + 1 }  \cdot  \left(  {2.0}^{2} - 1  \right) \\
>     &= 4.5{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.015}}}
> \end{aligned}
> $$
>
> where $p_{\mathrm{ratio}}$ is the Mach number behind the shock, or the value behind over the value ahead. A shock is a jump a few mean free paths thick from supersonic to subsonic flow; mass, momentum and energy balance across it, but the stagnation pressure falls, the more the stronger the shock. The density ratio cannot exceed $(\gamma + 1)/(\gamma - 1)$, 6 for air.
>
> Normal shock relations (Ames Research Staff, 1953), for property = density:
>
> $$
> \begin{aligned}
>   \rho_{\mathrm{ratio}} &=  \frac{  \left( \gamma + 1 \right)  \cdot  {Ma_{1}}^{2}  }{  \left(  \gamma - 1  \right)  \cdot  {Ma_{1}}^{2}  + 2 } \\
>     &= \frac{  \left( 1.4{\color{gray}{00}} + 1 \right)  \cdot  {2.0}^{2}  }{  \left(  1.4{\color{gray}{00}} - 1  \right)  \cdot  {2.0}^{2}  + 2 } \\
>     &= 2.6{\color{gray}{67}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.026}}}
> \end{aligned}
> $$
>
> where $\rho_{\mathrm{ratio}}$ is the Mach number behind the shock, or the value behind over the value ahead. A shock is a jump a few mean free paths thick from supersonic to subsonic flow; mass, momentum and energy balance across it, but the stagnation pressure falls, the more the stronger the shock. The density ratio cannot exceed $(\gamma + 1)/(\gamma - 1)$, 6 for air.
>
> Normal shock relations (Ames Research Staff, 1953), for property = temperature:
>
> $$
> \begin{aligned}
>   T_{\mathrm{ratio}} &=  \frac{ 1 +  \frac{  2  \cdot  \gamma  }{ \gamma + 1 }  \cdot  \left(  {Ma_{1}}^{2} - 1  \right)  }{ \frac{  \left( \gamma + 1 \right)  \cdot  {Ma_{1}}^{2}  }{  \left(  \gamma - 1  \right)  \cdot  {Ma_{1}}^{2}  + 2 } } \\
>     &= \frac{ 1 +  \frac{  2  \cdot  1.4{\color{gray}{00}}  }{ 1.4{\color{gray}{00}} + 1 }  \cdot  \left(  {2.0}^{2} - 1  \right)  }{ \frac{  \left( 1.4{\color{gray}{00}} + 1 \right)  \cdot  {2.0}^{2}  }{  \left(  1.4{\color{gray}{00}} - 1  \right)  \cdot  {2.0}^{2}  + 2 } } \\
>     &= 1.6{\color{gray}{87}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.022}}}
> \end{aligned}
> $$
>
> where $T_{\mathrm{ratio}}$ is the Mach number behind the shock, or the value behind over the value ahead. A shock is a jump a few mean free paths thick from supersonic to subsonic flow; mass, momentum and energy balance across it, but the stagnation pressure falls, the more the stronger the shock. The density ratio cannot exceed $(\gamma + 1)/(\gamma - 1)$, 6 for air.
>
> The stagnation temperature is the same behind it, since the energy is. The stagnation pressure is lower, which is the shock's loss:
>
> Normal shock relations (Ames Research Staff, 1953), for property = stagnation pressure:
>
> $$
> \begin{aligned}
>   p_{0,\mathrm{ratio}} &=   {\left(\frac{ \frac{  \left( \gamma + 1 \right)  \cdot  {Ma_{1}}^{2}  }{ 2 } }{ 1 + \frac{  \left(  \gamma - 1  \right)  \cdot  {Ma_{1}}^{2}  }{ 2 } }\right)}^{\frac{ \gamma }{  \gamma - 1  }}  \cdot  {\left(1 +  \frac{  2  \cdot  \gamma  }{ \gamma + 1 }  \cdot  \left(  {Ma_{1}}^{2} - 1  \right) \right)}^{\frac{ -1 }{  \gamma - 1  }} \\
>     &=  {\left(\frac{ \frac{  \left( 1.4{\color{gray}{00}} + 1 \right)  \cdot  {2.0}^{2}  }{ 2 } }{ 1 + \frac{  \left(  1.4{\color{gray}{00}} - 1  \right)  \cdot  {2.0}^{2}  }{ 2 } }\right)}^{\frac{ 1.4{\color{gray}{00}} }{  1.4{\color{gray}{00}} - 1  }}  \cdot  {\left(1 +  \frac{  2  \cdot  1.4{\color{gray}{00}}  }{ 1.4{\color{gray}{00}} + 1 }  \cdot  \left(  {2.0}^{2} - 1  \right) \right)}^{\frac{ -1 }{  1.4{\color{gray}{00}} - 1  }} \\
>     &= 0.72{\color{gray}{09}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0026}}}
> \end{aligned}
> $$
>
> where $p_{0,\mathrm{ratio}}$ is the Mach number behind the shock, or the value behind over the value ahead. A shock is a jump a few mean free paths thick from supersonic to subsonic flow; mass, momentum and energy balance across it, but the stagnation pressure falls, the more the stronger the shock. The density ratio cannot exceed $(\gamma + 1)/(\gamma - 1)$, 6 for air.
>
> With the stream's pressure and temperature, the values behind:
>
> $$
> \begin{aligned}
>   p_{2} &=   p_{\mathrm{ratio}}  \cdot  p_{1} \\
>     &=  4.5{\color{gray}{00}}  \cdot  100.0\ \mathrm{kPa} \\
>     &= \left(45{\color{gray}{0.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.5}}}\right)\ \mathrm{kPa}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{2} &=   T_{\mathrm{ratio}}  \cdot  T_{1} \\
>     &=  1.6{\color{gray}{87}}  \cdot  300.0\ \mathrm{K} \\
>     &= \left(50{\color{gray}{6.2}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 6.6}}}\right)\ \mathrm{K}
> \end{aligned}
> $$
>
> Speed of sound in an ideal gas (Ames Research Staff, 1953):
>
> $$
> \begin{aligned}
>   c_{2} &=  \sqrt{  \gamma  \cdot  R   \cdot  T_{2} } \\
>     &= \sqrt{  1.4{\color{gray}{00}}  \cdot  287.05\ \frac{\mathrm{J}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)}   \cdot  50{\color{gray}{6.2}}\ \mathrm{K} } \cdot \left( \frac{ 1\ \mathrm{m}/\mathrm{s} }{ 1\ \mathrm{J}^{0.5}/\mathrm{kg}^{0.5} } \right) \\
>     &= \left(45{\color{gray}{1.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 5.2}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> where $c_{2}$ is the speed of sound; $R$ is the gas constant of the gas, the universal constant over its molar mass; and $T_{2}$ is the absolute temperature. It depends on the temperature alone: 340 $\mathrm{m/s}$ in air at 15 ${}^{\circ}\mathrm{C}$. In general it is the square root of the derivative of pressure with density at constant entropy, which for a liquid is $\sqrt{K/\rho}$.
>
> $$
> \begin{aligned}
>   V_{2} &=   Ma_{2}  \cdot  c_{2} \\
>     &=  0.57{\color{gray}{73}}  \cdot  45{\color{gray}{1.0}}\ \frac{\mathrm{m}}{\mathrm{s}} \\
>     &= \left(26{\color{gray}{0.4}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 3.8}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> The entropy the gas gains follows from that loss:
>
> Entropy rise across a shock:
>
> $$
> \begin{aligned}
>   \Delta{}s &=   -R  \cdot  \mathrm{ ln }\left( p_{0,\mathrm{ratio}} \right) \\
>     &=  -\left( 287.05\ \frac{\mathrm{J}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)} \right)  \cdot  \mathrm{ ln }\left( 0.72{\color{gray}{09}} \right) \\
>     &= \left(9{\color{gray}{4.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.0}}}\right)\ \frac{\mathrm{J}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)}
> \end{aligned}
> $$
>
> where $\Delta{}s$ is the specific entropy behind less ahead and $p_{0,\mathrm{ratio}}$ is the stagnation pressure behind over stagnation pressure ahead. The stagnation temperature doesn't change across a shock, so the entropy of the stagnation states differs by the pressure term alone. It is positive only for a shock in a supersonic flow, which is why none stands in a subsonic one. It holds for any adiabatic flow with losses, a duct with friction for one.
<!-- kj:end -->

Results: `Ma_2`, the ratios `p_ratio`, `T_ratio`, `rho_ratio` and `p_0_ratio` (behind over ahead), the values `p_2`, `T_2`, `rho_2`, `V_2`, `p_01`, `p_02`, `T_0`, the `entropy_rise`, and `pitot_ratio`, what a Pitot tube in the supersonic stream reads over the stream's pressure.

## An oblique shock

A wedge turns a supersonic flow through an oblique shock. Give the angle of the turn, `theta=`, or the shock's own angle, `beta=`:

```python
ramp = kj.compressible.ObliqueShock(air, Ma=2.0, theta=Quantity(10, 'deg'), T=Quantity(300, 'K'), p=Quantity(100, 'kPa'))
ramp.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/compressible-6.png)
<!-- kj:end -->

The picture is drawn at the shock's own angles. A turn has two shocks: the weak one is the one seen on a wedge in a free stream, and `strong=True` gives the other. `ramp.plot(chart=True)` shows both on the curve of deflection against shock angle:

```python
ramp.plot(chart=True);
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/compressible-7.png)
<!-- kj:end -->

Beyond the largest deflection, `ramp.theta_max`, no attached shock exists, and the tool says so:

<!-- kj:raises -->
```python
kj.compressible.ObliqueShock(air, Ma=2.0, theta=Quantity(30, 'deg'))
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> ValueError: no attached shock turns a Mach 2 flow by 30 degrees: the most is 22.974 degrees, and beyond it the shock stands off the body
> ```
<!-- kj:end -->

Results, beside a normal shock's: `beta`, `theta`, `Ma_n1` and `Ma_n2` (the Mach numbers of the velocity normal to the shock), `theta_max`, `beta_at_max` and `mach_angle`.

## An expansion fan

A supersonic flow turns away from itself around a corner through a fan of Mach waves, speeding up without loss. Give the turn, `theta=`, the Mach number behind, `Ma_2=`, or the pressure behind over the pressure ahead, `p_ratio=`:

```python
fan = kj.compressible.Expansion(air, Ma=2.0, theta=Quantity(15, 'deg'), T=Quantity(300, 'K'), p=Quantity(100, 'kPa'))
fan.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/compressible-9.png)
<!-- kj:end -->

Results, beside the two sides' values: `theta`, the Prandtl-Meyer angles `nu_1` and `nu_2`, and the Mach angles `mu_1` and `mu_2` between which the fan lies.

## A cone

The shock on a cone is weaker than a wedge's of the same angle, since the flow can pass around a cone on every side.

![A cone in a supersonic flow: the shock is a cone too, and the flow goes on turning between the shock and the surface](../kilojoule/formulas/fluids/figures/cone_shock.svg)

```python
%%kilojoule
tip = kj.compressible.Cone(air, Ma=2.0, theta_c=Quantity(10, 'deg'))
beta_c = tip.beta
Ma_s = tip.Ma_surface
p_s = tip.p_surface_ratio
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \mathrm{tip} &=  \mathrm{ \underset{ compressible }{ Cone } }\left( \mathrm{air}, \mathrm{ Ma } = 2.0, \mathrm{ \verb!theta_c! } = 10\ \mathrm{deg} \right)  = \mathrm{ \underset{ compressible }{ Cone } }\left(  <idealgas.Properties: air, ideal gas, NASA Glenn 2002> , \mathrm{ Ma } = 2.0, \mathrm{ \verb!theta_c! } = 10\ \mathrm{deg} \right) =  Cone(Air, Ma=2, theta_c=10 deg) 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \beta_{c} &=  \underset{ tip }{ beta }  = \left(31.2{\color{gray}{06}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.010}}}\right)\ \mathrm{deg} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   Ma_{s} &=  \underset{ tip }{ \verb!Ma_surface! }  = 1.83{\color{gray}{40}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0023}}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   p_{s} &=  \underset{ tip }{ \verb!p_surface_ratio! }  = 1.29{\color{gray}{25}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0030}}} 
> \end{aligned}
> $$
<!-- kj:end -->

> [!note] How a cone is solved
>
> Behind the shock the flow goes on turning toward the surface, the same along every ray from the tip. It satisfies the Taylor-Maccoll equation, an ordinary differential equation in the ray's angle with no solution in closed form. It is integrated with a Runge-Kutta method of order 5(4), with a relative tolerance of 1e-10, from a trial shock angle down to the ray on which no velocity is left across the rays, which is the surface. The shock angle is varied by Brent's method until that surface is the cone. `tip.steps()` says the same, with the results.

Results: `beta`, `Ma_2` (just behind the shock), `Ma_surface`, `p_shock_ratio`, `p_surface_ratio`, `C_p`, `p_0_ratio`, `theta_shock` and `theta_max`, the bluntest cone with an attached shock.

## A nozzle

`Nozzle` takes the reservoir's stagnation temperature and pressure, the throat's area, the exit's area and the back pressure. As the back pressure is lowered, a converging-diverging nozzle is in turn:

![The pressure along a converging-diverging nozzle as the back pressure is lowered: subsonic, a shock in the nozzle, and supersonic to the exit](../kilojoule/formulas/fluids/figures/nozzle_regimes.svg)

| `regime` | What happens |
| --- | --- |
| `'subsonic'` | subsonic throughout: not choked |
| `'shock in the nozzle'` | choked, with a normal shock in the diverging part and subsonic flow behind it |
| `'overexpanded'` | supersonic to the exit, where the pressure is below the back pressure: oblique shocks outside |
| `'design'` | supersonic to the exit, which is at the back pressure |
| `'underexpanded'` | supersonic to the exit, where the pressure is above the back pressure: expansion fans outside |
| `'choked'` | a nozzle that only converges (no `A_exit=`), sonic at its exit |

The three back pressures between them are `p_first`, `p_second` and `p_design`.

The flow has no losses except across a shock. For a nozzle known by its efficiency instead of its shape, or for steam or a refrigerant, use [`kj.devices.Nozzle`](devices.md#a-nozzle).

```python
%%kilojoule
nozzle
```

<!-- kj:output -->
> [!example] Output
>
> **A nozzle.** Up to a shock the flow loses nothing, so the reservoir's stagnation temperature and pressure hold along it, and the Mach number at each place follows from the area there.
>
> The exit's area over the throat's:
>
> $$
> \begin{aligned}
>   A_{\mathrm{ratio}} &=  \frac{ A_{e} }{ A_{t} } \\
>     &= \frac{ 30\ \mathrm{cm}^{2} }{ 10\ \mathrm{cm}^{2} } \\
>     &= 3.0
> \end{aligned}
> $$
>
> With a sonic throat and no shock, two flows fill this nozzle: one subsonic after the throat, and one supersonic.
>
> Mach number in a nozzle, subsonic branch (Ames Research Staff, 1953):
>
> $$
> \begin{aligned}
>   Ma_{\mathrm{sub}} &=  \mathrm{ \underset{ formulas }{ \verb!nozzle_mach_subsonic! } }\left( \mathrm{ \verb!A_ratio! } = A_{\mathrm{ratio}}, \mathrm{ gamma } = \gamma \right)  = \mathrm{ \underset{ formulas }{ \verb!nozzle_mach_subsonic! } }\left( \mathrm{ \verb!A_ratio! } = 3.0, \mathrm{ gamma } = 1.4{\color{gray}{00}} \right) = 0.197{\color{gray}{45}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00029}}}
> \end{aligned}
> $$
>
> where $Ma_{\mathrm{sub}}$ is the Mach number; $A_{\mathrm{ratio}}$ is the area over the sonic throat area, $A/A^*$; and $\gamma$ is the ratio of specific heats, $c_{p}/c_{v}$. Upstream of the throat, and downstream of it when the back pressure is too high for the flow to turn supersonic.
>
> Mach number in a nozzle, supersonic branch (Ames Research Staff, 1953):
>
> $$
> \begin{aligned}
>   Ma_{\mathrm{sup}} &=  \mathrm{ \underset{ formulas }{ \verb!nozzle_mach_supersonic! } }\left( \mathrm{ \verb!A_ratio! } = A_{\mathrm{ratio}}, \mathrm{ gamma } = \gamma \right)  = \mathrm{ \underset{ formulas }{ \verb!nozzle_mach_supersonic! } }\left( \mathrm{ \verb!A_ratio! } = 3.0, \mathrm{ gamma } = 1.4{\color{gray}{00}} \right) = 2.6{\color{gray}{37}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.018}}}
> \end{aligned}
> $$
>
> where $Ma_{\mathrm{sup}}$ is the Mach number. In the diverging part of a nozzle that is choked and running supersonic.
>
> Their exit pressures are the highest back pressure at which the nozzle is choked, and the back pressure it is designed for:
>
> Isentropic flow, stagnation to static ratios (Ames Research Staff, 1953), for property = pressure:
>
> $$
> \begin{aligned}
>   p_{\mathrm{first}} &=  \frac{ p_{0} }{ {\left(1 +  \frac{  \gamma - 1  }{ 2 }  \cdot  {Ma_{\mathrm{sub}}}^{2} \right)}^{\frac{ \gamma }{  \gamma - 1  }} } \\
>     &= \frac{ 500\ \mathrm{kPa} }{ {\left(1 +  \frac{  1.4{\color{gray}{00}} - 1  }{ 2 }  \cdot  {0.197{\color{gray}{45}}}^{2} \right)}^{\frac{ 1.4{\color{gray}{00}} }{  1.4{\color{gray}{00}} - 1  }} } \\
>     &= \left(486.5{\color{gray}{91}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.091}}}\right)\ \mathrm{kPa}
> \end{aligned}
> $$
>
> The stagnation state is what the gas would reach if brought to rest without losses. The stagnation temperature stays the same along any adiabatic flow; the stagnation pressure also needs the flow to be free of friction and shocks. At Mach 1 the ratios are 1.2, 1.893 and 1.577 for air.
>
> Isentropic flow, stagnation to static ratios (Ames Research Staff, 1953), for property = pressure:
>
> $$
> \begin{aligned}
>   p_{\mathrm{design}} &=  \frac{ p_{0} }{ {\left(1 +  \frac{  \gamma - 1  }{ 2 }  \cdot  {Ma_{\mathrm{sup}}}^{2} \right)}^{\frac{ \gamma }{  \gamma - 1  }} } \\
>     &= \frac{ 500\ \mathrm{kPa} }{ {\left(1 +  \frac{  1.4{\color{gray}{00}} - 1  }{ 2 }  \cdot  {2.6{\color{gray}{37}}}^{2} \right)}^{\frac{ 1.4{\color{gray}{00}} }{  1.4{\color{gray}{00}} - 1  }} } \\
>     &= \left(23{\color{gray}{.65}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.53}}}\right)\ \mathrm{kPa}
> \end{aligned}
> $$
>
> The stagnation state is what the gas would reach if brought to rest without losses. The stagnation temperature stays the same along any adiabatic flow; the stagnation pressure also needs the flow to be free of friction and shocks. At Mach 1 the ratios are 1.2, 1.893 and 1.577 for air.
>
> A normal shock at the exit of the supersonic flow would raise its pressure to
>
> Normal shock relations (Ames Research Staff, 1953), for property = pressure:
>
> $$
> \begin{aligned}
>   p_{\mathrm{second}} &=   p_{\mathrm{design}}  \cdot  \left( 1 +  \frac{  2  \cdot  \gamma  }{ \gamma + 1 }  \cdot  \left(  {Ma_{\mathrm{sup}}}^{2} - 1  \right)  \right) \\
>     &=  23{\color{gray}{.65}}\ \mathrm{kPa}  \cdot  \left( 1 +  \frac{  2  \cdot  1.4{\color{gray}{00}}  }{ 1.4{\color{gray}{00}} + 1 }  \cdot  \left(  {2.6{\color{gray}{37}}}^{2} - 1  \right)  \right) \\
>     &= \left(187{\color{gray}{.98}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.94}}}\right)\ \mathrm{kPa}
> \end{aligned}
> $$
>
> where $Ma_{\mathrm{sup}}$ is the Mach number ahead of the shock. A shock is a jump a few mean free paths thick from supersonic to subsonic flow; mass, momentum and energy balance across it, but the stagnation pressure falls, the more the stronger the shock. The density ratio cannot exceed $(\gamma + 1)/(\gamma - 1)$, 6 for air.
>
> The back pressure is between the first and the last of these: too low for a subsonic flow throughout, and too high for a supersonic flow to reach the exit. A normal shock stands in the diverging part, and behind it the flow is subsonic and leaves at the back pressure.
>
> The shock lowers the stagnation pressure and widens the throat the flow would be sonic in, by the same factor, since the same mass flows ahead of the shock and behind it. Their product is therefore known, and it leaves one equation for the exit's Mach number:
>
> Nozzle with a shock inside: Mach number at the exit:
>
> $$
> \begin{aligned}
>   Ma_{e} &=  \sqrt{\frac{ -1 + \sqrt{1 +   2  \cdot  \left(  \gamma - 1  \right)   \cdot  {\left(\frac{ {\left(\frac{ 2 }{ \gamma + 1 }\right)}^{\frac{ \gamma + 1 }{  2  \cdot  \left(  \gamma - 1  \right)  }} }{ \frac{  p_{b}  \cdot  A_{e}  }{  p_{0}  \cdot  A_{t}  } }\right)}^{2} } }{  \gamma - 1  }} \\
>     &= \sqrt{\frac{ -1 + \sqrt{1 +   2  \cdot  \left(  1.4{\color{gray}{00}} - 1  \right)   \cdot  {\left(\frac{ {\left(\frac{ 2 }{ 1.4{\color{gray}{00}} + 1 }\right)}^{\frac{ 1.4{\color{gray}{00}} + 1 }{  2  \cdot  \left(  1.4{\color{gray}{00}} - 1  \right)  }} }{ \frac{  250\ \mathrm{kPa}  \cdot  30\ \mathrm{cm}^{2}  }{  500\ \mathrm{kPa}  \cdot  10\ \mathrm{cm}^{2}  } }\right)}^{2} } }{  1.4{\color{gray}{00}} - 1  }} \\
>     &= 0.380{\color{gray}{34}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00075}}}
> \end{aligned}
> $$
>
> where $Ma_{e}$ is the Mach number at the exit; $p_{b}$ is the back pressure, which is the exit's; $A_{e}$ is the area of the exit; $p_{0}$ is the stagnation pressure of the reservoir; and $A_{t}$ is the area of the throat. A shock lowers the stagnation pressure and enlarges the sonic throat area by the same factor, since the same mass flows on both sides, so their product behind the shock is the reservoir's pressure times the throat's area. The exit's pressure over its stagnation pressure, times the exit's area over its sonic area, is then known, and that product depends on the exit's Mach number alone. The exit's pressure is the back pressure, the flow there being subsonic.
>
> $$
> \begin{aligned}
>   p_{e} &=  p_{b}  = 250\ \mathrm{kPa} 
> \end{aligned}
> $$
>
> The stagnation pressure behind the shock, from that Mach number and the back pressure:
>
> Isentropic flow, stagnation to static ratios (Ames Research Staff, 1953), for property = pressure:
>
> $$
> \begin{aligned}
>   p_{02} &=   p_{b}  \cdot  {\left(1 +  \frac{  \gamma - 1  }{ 2 }  \cdot  {Ma_{e}}^{2} \right)}^{\frac{ \gamma }{  \gamma - 1  }} \\
>     &=  250\ \mathrm{kPa}  \cdot  {\left(1 +  \frac{  1.4{\color{gray}{00}} - 1  }{ 2 }  \cdot  {0.380{\color{gray}{34}}}^{2} \right)}^{\frac{ 1.4{\color{gray}{00}} }{  1.4{\color{gray}{00}} - 1  }} \\
>     &= \left(276{\color{gray}{.24}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.15}}}\right)\ \mathrm{kPa}
> \end{aligned}
> $$
>
> where $Ma_{e}$ is the Mach number. The stagnation state is what the gas would reach if brought to rest without losses. The stagnation temperature stays the same along any adiabatic flow; the stagnation pressure also needs the flow to be free of friction and shocks. At Mach 1 the ratios are 1.2, 1.893 and 1.577 for air.
>
> The shock that loses that much stands where the Mach number is
>
> $$
> \begin{aligned}
>   Ma_{1} &=  \mathrm{ \underset{ formulas.\verb!normal_shock! }{ evaluate } }\left( Ma_1, \mathrm{ ratio } = \frac{ p_{02} }{ p_{0} }, \mathrm{ gamma } = \gamma, \mathrm{ property } = stagnation pressure \right) \\
>     &= \mathrm{ \underset{ formulas.\verb!normal_shock! }{ evaluate } }\left( Ma_1, \mathrm{ ratio } = \frac{ 276{\color{gray}{.24}}\ \mathrm{kPa} }{ 500\ \mathrm{kPa} }, \mathrm{ gamma } = 1.4{\color{gray}{00}}, \mathrm{ property } = stagnation pressure \right) \\
>     &= 2.37{\color{gray}{09}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0096}}}
> \end{aligned}
> $$
>
> which is where the nozzle's area is
>
> Area ratio of isentropic nozzle flow (Ames Research Staff, 1953):
>
> $$
> \begin{aligned}
>   A_{s} &=   A_{t}  \cdot   \frac{ 1 }{ Ma_{1} }  \cdot  {\left( \frac{ 2 }{ \gamma + 1 }  \cdot  \left( 1 +  \frac{  \gamma - 1  }{ 2 }  \cdot  {Ma_{1}}^{2}  \right) \right)}^{\frac{ \gamma + 1 }{  2  \cdot  \left(  \gamma - 1  \right)  }} \\
>     &=  10\ \mathrm{cm}^{2}  \cdot   \frac{ 1 }{ 2.37{\color{gray}{09}} }  \cdot  {\left( \frac{ 2 }{ 1.4{\color{gray}{00}} + 1 }  \cdot  \left( 1 +  \frac{  1.4{\color{gray}{00}} - 1  }{ 2 }  \cdot  {2.37{\color{gray}{09}}}^{2}  \right) \right)}^{\frac{ 1.4{\color{gray}{00}} + 1 }{  2  \cdot  \left(  1.4{\color{gray}{00}} - 1  \right)  }} \\
>     &= \left(23.3{\color{gray}{98}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.072}}}\right)\ \mathrm{cm}^{2}
> \end{aligned}
> $$
>
> where $Ma_{1}$ is the Mach number. The area has its minimum at Mach 1: a subsonic flow speeds up as a duct narrows, a supersonic one as it widens, so a nozzle must converge and then diverge to reach supersonic speed. Each area ratio above 1 has two Mach numbers, one on each side of 1.
>
> The exit's temperature, from its Mach number:
>
> Isentropic flow, stagnation to static ratios (Ames Research Staff, 1953), for property = temperature:
>
> $$
> \begin{aligned}
>   T_{e} &=  \frac{ T_{0} }{ 1 +  \frac{  \gamma - 1  }{ 2 }  \cdot  {Ma_{e}}^{2}  } \\
>     &= \frac{ 300\ \mathrm{K} }{ 1 +  \frac{  1.4{\color{gray}{00}} - 1  }{ 2 }  \cdot  {0.380{\color{gray}{34}}}^{2}  } \\
>     &= \left(291{\color{gray}{.57}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.25}}}\right)\ \mathrm{K}
> \end{aligned}
> $$
>
> The stagnation state is what the gas would reach if brought to rest without losses. The stagnation temperature stays the same along any adiabatic flow; the stagnation pressure also needs the flow to be free of friction and shocks. At Mach 1 the ratios are 1.2, 1.893 and 1.577 for air.
>
> Speed of sound in an ideal gas (Ames Research Staff, 1953):
>
> $$
> \begin{aligned}
>   V_{e} &=   Ma_{e}  \cdot  \sqrt{  \gamma  \cdot  R   \cdot  T_{e} } \\
>     &= 0.380{\color{gray}{34}}  \cdot  \sqrt{  1.4{\color{gray}{00}}  \cdot  287.05\ \frac{\mathrm{J}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)}   \cdot  291{\color{gray}{.57}}\ \mathrm{K} } \cdot \left( \frac{ 1\ \mathrm{m}/\mathrm{s} }{ 1\ \mathrm{J}^{0.5}/\mathrm{kg}^{0.5} } \right) \\
>     &= \left(130{\color{gray}{.19}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.34}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> where $R$ is the gas constant of the gas, the universal constant over its molar mass; and $T_{e}$ is the absolute temperature. It depends on the temperature alone: 340 $\mathrm{m/s}$ in air at 15 ${}^{\circ}\mathrm{C}$. In general it is the square root of the derivative of pressure with density at constant entropy, which for a liquid is $\sqrt{K/\rho}$.
>
> The throat is sonic, so the flow rate is the most the reservoir can give through it, whatever the back pressure:
>
> Mass flow rate of a choked nozzle (Ames Research Staff, 1953):
>
> $$
> \begin{aligned}
>   \dot{m} &=     A_{t}  \cdot  p_{0}   \cdot  \sqrt{\frac{ \gamma }{  R  \cdot  T_{0}  }}   \cdot  {\left(\frac{ 2 }{ \gamma + 1 }\right)}^{\frac{ \gamma + 1 }{  2  \cdot  \left(  \gamma - 1  \right)  }} \\
>     &=    10\ \mathrm{cm}^{2}  \cdot  500\ \mathrm{kPa}   \cdot  \sqrt{\frac{ 1.4{\color{gray}{00}} }{  287.05\ \frac{\mathrm{J}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)}  \cdot  300\ \mathrm{K}  }}   \cdot  {\left(\frac{ 2 }{ 1.4{\color{gray}{00}} + 1 }\right)}^{\frac{ 1.4{\color{gray}{00}} + 1 }{  2  \cdot  \left(  1.4{\color{gray}{00}} - 1  \right)  }} \\
>     &= \left(1.16{\color{gray}{67}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0040}}}\right)\ \frac{\mathrm{kg}}{\mathrm{s}}
> \end{aligned}
> $$
>
> where $\dot{m}$ is the mass flow rate, $A_{t}$ is the throat area, $p_{0}$ is the stagnation pressure upstream, and $T_{0}$ is the stagnation temperature upstream. Once the back pressure is below the critical pressure (`critical_pressure_ratio` times $p_0$), lowering it further passes no more flow: news of it cannot travel upstream through the sonic throat. The flow then depends only on the upstream stagnation state, which is how sonic nozzles meter gas. For air it is 0.0404 A $p_0/\sqrt{T_0}$ in SI units.
>
> The thrust is the momentum the flow leaves with, and the exit's pressure above the back pressure on the exit's area:
>
> Thrust of a nozzle:
>
> $$
> \begin{aligned}
>   F &=   \dot{m}  \cdot  V_{e}  +  \left(  p_{e} - p_{b}  \right)  \cdot  A_{e} \\
>     &= \left( 1.16{\color{gray}{67}}\ \frac{\mathrm{kg}}{\mathrm{s}}  \cdot  130{\color{gray}{.19}}\ \frac{\mathrm{m}}{\mathrm{s}}  + \left(  250\ \mathrm{kPa} - 250\ \mathrm{kPa}  \right)  \cdot  30\ \mathrm{cm}^{2} \cdot \left( \frac{ 1\ \mathrm{kg} \cdot \mathrm{m}/\mathrm{s}^{2} }{ 10\ \mathrm{cm}^{2} \cdot \mathrm{kPa} } \right) \right) \cdot \left( \frac{ 1\ \mathrm{N} }{ 1\ \mathrm{kg} \cdot \mathrm{m}/\mathrm{s}^{2} } \right) \\
>     &= \left(151{\color{gray}{.89}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.92}}}\right)\ \mathrm{N}
> \end{aligned}
> $$
>
> where $F$ is the thrust, $V_{e}$ is the velocity at the exit, $p_{e}$ is the pressure at the exit, and $p_{b}$ is the pressure of the surroundings. The momentum balance of the nozzle and what is in it. The second term is zero at the design condition, where the jet leaves at the surroundings' pressure, and the thrust of a given flow is then at its largest. A rocket's nozzle that is underexpanded at altitude loses what a longer nozzle would have turned into velocity.
<!-- kj:end -->

Results: `regime`, `choked`, `m_dot`, `Ma_exit`, `Ma_throat`, `p_exit`, `T_exit`, `V_exit`, `thrust`, `jet_turn` (the angle the jet's edge turns through outside a supersonic exit), and with a shock `A_shock`, `Ma_shock_1`, `Ma_shock_2` and `p_0_exit_ratio`.

The results depend on the areas alone. The plot draws a smooth nozzle, or yours: `nozzle.plot(x=..., A=...)` takes positions along the nozzle and the area at each.

A value given with [an uncertainty](uncertainty.md) is followed into every result, and the plot shows where the shock may stand:

```python
unsure = kj.compressible.Nozzle(air, T_0=Quantity(300, 'K'), p_0=Quantity(500, 'kPa', uncertainty=10),
                                A_throat=Quantity(10, 'cm^2'), A_exit=Quantity(30, 'cm^2'),
                                p_back=Quantity(250, 'kPa', uncertainty=5))
unsure.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/compressible-12.png)
<!-- kj:end -->

> [!note] How a tool's uncertainty is found
>
> A tool chooses between cases and finds roots, which a value with an uncertainty can't go through one operation at a time. The whole solution is worked out again with each uncertain value raised and lowered by its uncertainty, and half the difference is that value's part in each result. With [Monte Carlo](uncertainty.md) on, it is worked out for each trial instead.

## A duct with friction

Friction drives the flow in a duct of constant area toward Mach 1 from either side: Fanno flow.

```python
pipe = kj.compressible.Fanno(air, Ma=0.3, T=Quantity(300, 'K'), p=Quantity(200, 'kPa'),
                             f=0.02, L=Quantity(10, 'm'), D=Quantity(5, 'cm'))
pipe.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/compressible-13.png)
<!-- kj:end -->

```python
%%kilojoule
pipe
```

<!-- kj:output -->
> [!example] Output
>
> **Fanno flow.** With friction on its wall and no heat transfer, a flow in a duct of constant area keeps its stagnation temperature and loses stagnation pressure, and its Mach number moves toward 1 from either side. What counts is the duct's friction length:
>
> $$
> \begin{aligned}
>   \mathrm{fL}_{D} &=  \frac{  f  \cdot  L  }{ D } \\
>     &= \frac{ 0.02  \cdot  10\ \mathrm{m} \cdot \left( \frac{ 100\ \mathrm{cm} }{ 1\ \mathrm{m} } \right) }{ 5\ \mathrm{cm} } \\
>     &= 4.0
> \end{aligned}
> $$
>
> The friction length in which the inlet's flow would reach Mach 1:
>
> Fanno flow: length to choking (Ames Research Staff, 1953):
>
> $$
> \begin{aligned}
>   \mathrm{fL}_{\mathrm{star},1} &=  \frac{  1 - {Ma_{1}}^{2}  }{  \gamma  \cdot  {Ma_{1}}^{2}  } +  \frac{ \gamma + 1 }{  2  \cdot  \gamma  }  \cdot  \mathrm{ ln }\left( \frac{  \left( \gamma + 1 \right)  \cdot  {Ma_{1}}^{2}  }{ 2 +  \left(  \gamma - 1  \right)  \cdot  {Ma_{1}}^{2}  } \right) \\
>     &= \frac{  1 - {0.3}^{2}  }{  1.4{\color{gray}{00}}  \cdot  {0.3}^{2}  } +  \frac{ 1.4{\color{gray}{00}} + 1 }{  2  \cdot  1.4{\color{gray}{00}}  }  \cdot  \mathrm{ ln }\left( \frac{  \left( 1.4{\color{gray}{00}} + 1 \right)  \cdot  {0.3}^{2}  }{ 2 +  \left(  1.4{\color{gray}{00}} - 1  \right)  \cdot  {0.3}^{2}  } \right) \\
>     &= 5.3{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.060}}}
> \end{aligned}
> $$
>
> where $\mathrm{fL}_ {\mathrm{star},1}$ is the friction factor times the length to the sonic point over the hydraulic diameter, $f\thinspace L^*/D$; $Ma_{1}$ is the Mach number; and $\gamma$ is the ratio of specific heats, $c_{p}/c_{v}$. Friction drives both subsonic and supersonic flow toward Mach 1. The length between two Mach numbers is the difference of their values; a duct longer than the length to choking forces the flow at its inlet to change. $f$ is the Darcy friction factor, averaged along the duct.
>
> The duct is shorter, so the flow leaves with this much friction length still ahead of it, at the Mach number that has it:
>
> $$
> \begin{aligned}
>   \mathrm{fL}_{\mathrm{star},2} &=   \mathrm{fL}_{\mathrm{star},1} - \mathrm{fL}_{D} \\
>     &=  5.3{\color{gray}{00}} - 4.0 \\
>     &= 1.3{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.060}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   Ma_{2} &=  \mathrm{ \underset{ formulas.\verb!fanno_length! }{ evaluate } }\left( Ma, \mathrm{ \verb!fL_D! } = \mathrm{fL}_{\mathrm{star},2}, \mathrm{ gamma } = \gamma, \mathrm{ bounds } = \left( 0.0001, 1 \right) \right)  = \mathrm{ \underset{ formulas.\verb!fanno_length! }{ evaluate } }\left( Ma, \mathrm{ \verb!fL_D! } = 1.3{\color{gray}{00}}, \mathrm{ gamma } = 1.4{\color{gray}{00}}, \mathrm{ bounds } = \left( 0.0001, 1 \right) \right) = 0.47{\color{gray}{44}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0044}}}
> \end{aligned}
> $$
>
> Each property over its value at Mach 1 depends on the Mach number alone, so its ratio across the duct is the ratio of two of those:
>
> Fanno flow: ratios to the sonic state, for property = pressure and Fanno flow: ratios to the sonic state, for property = pressure:
>
> $$
> \begin{aligned}
>   p_{\mathrm{ratio}} &=  \frac{  \frac{ 1 }{ Ma_{2} }  \cdot  \sqrt{\frac{ \gamma + 1 }{ 2 +  \left(  \gamma - 1  \right)  \cdot  {Ma_{2}}^{2}  }}  }{  \frac{ 1 }{ Ma_{1} }  \cdot  \sqrt{\frac{ \gamma + 1 }{ 2 +  \left(  \gamma - 1  \right)  \cdot  {Ma_{1}}^{2}  }}  } \\
>     &= \frac{  \frac{ 1 }{ 0.47{\color{gray}{44}} }  \cdot  \sqrt{\frac{ 1.4{\color{gray}{00}} + 1 }{ 2 +  \left(  1.4{\color{gray}{00}} - 1  \right)  \cdot  {0.47{\color{gray}{44}}}^{2}  }}  }{  \frac{ 1 }{ 0.3 }  \cdot  \sqrt{\frac{ 1.4{\color{gray}{00}} + 1 }{ 2 +  \left(  1.4{\color{gray}{00}} - 1  \right)  \cdot  {0.3}^{2}  }}  } \\
>     &= 0.62{\color{gray}{41}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0063}}}
> \end{aligned}
> $$
>
> Fanno flow: ratios to the sonic state: $Ma_{2}$ is the Mach number. The stagnation temperature is the same all along the duct, and so is the mass flow for a unit of area. The ratio of a property between two places is the ratio of its two values here. The stagnation pressure falls toward the sonic state from either side: friction always costs stagnation pressure.
>
> Fanno flow: ratios to the sonic state: The stagnation temperature is the same all along the duct, and so is the mass flow for a unit of area. The ratio of a property between two places is the ratio of its two values here. The stagnation pressure falls toward the sonic state from either side: friction always costs stagnation pressure.
>
> Fanno flow: ratios to the sonic state, for property = temperature:
>
> $$
> \begin{aligned}
>   T_{\mathrm{ratio}} &=  \frac{ \frac{ \gamma + 1 }{ 2 +  \left(  \gamma - 1  \right)  \cdot  {Ma_{2}}^{2}  } }{ \frac{ \gamma + 1 }{ 2 +  \left(  \gamma - 1  \right)  \cdot  {Ma_{1}}^{2}  } } \\
>     &= \frac{ \frac{ 1.4{\color{gray}{00}} + 1 }{ 2 +  \left(  1.4{\color{gray}{00}} - 1  \right)  \cdot  {0.47{\color{gray}{44}}}^{2}  } }{ \frac{ 1.4{\color{gray}{00}} + 1 }{ 2 +  \left(  1.4{\color{gray}{00}} - 1  \right)  \cdot  {0.3}^{2}  } } \\
>     &= 0.97{\color{gray}{42}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0016}}}
> \end{aligned}
> $$
>
> The stagnation temperature is the same all along the duct, and so is the mass flow for a unit of area. The ratio of a property between two places is the ratio of its two values here. The stagnation pressure falls toward the sonic state from either side: friction always costs stagnation pressure.
>
> Fanno flow: ratios to the sonic state, for property = stagnation pressure:
>
> $$
> \begin{aligned}
>   p_{0,\mathrm{ratio}} &=  \frac{  \frac{ 1 }{ Ma_{2} }  \cdot  {\left(\frac{ 1 }{ \frac{ \gamma + 1 }{ 2 +  \left(  \gamma - 1  \right)  \cdot  {Ma_{2}}^{2}  } }\right)}^{\frac{ \gamma + 1 }{  2  \cdot  \left(  \gamma - 1  \right)  }}  }{  \frac{ 1 }{ Ma_{1} }  \cdot  {\left(\frac{ 1 }{ \frac{ \gamma + 1 }{ 2 +  \left(  \gamma - 1  \right)  \cdot  {Ma_{1}}^{2}  } }\right)}^{\frac{ \gamma + 1 }{  2  \cdot  \left(  \gamma - 1  \right)  }}  } \\
>     &= \frac{  \frac{ 1 }{ 0.47{\color{gray}{44}} }  \cdot  {\left(\frac{ 1 }{ \frac{ 1.4{\color{gray}{00}} + 1 }{ 2 +  \left(  1.4{\color{gray}{00}} - 1  \right)  \cdot  {0.47{\color{gray}{44}}}^{2}  } }\right)}^{\frac{ 1.4{\color{gray}{00}} + 1 }{  2  \cdot  \left(  1.4{\color{gray}{00}} - 1  \right)  }}  }{  \frac{ 1 }{ 0.3 }  \cdot  {\left(\frac{ 1 }{ \frac{ 1.4{\color{gray}{00}} + 1 }{ 2 +  \left(  1.4{\color{gray}{00}} - 1  \right)  \cdot  {0.3}^{2}  } }\right)}^{\frac{ 1.4{\color{gray}{00}} + 1 }{  2  \cdot  \left(  1.4{\color{gray}{00}} - 1  \right)  }}  } \\
>     &= 0.68{\color{gray}{40}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0045}}}
> \end{aligned}
> $$
>
> The stagnation temperature is the same all along the duct, and so is the mass flow for a unit of area. The ratio of a property between two places is the ratio of its two values here. The stagnation pressure falls toward the sonic state from either side: friction always costs stagnation pressure.
>
> With the inlet's pressure and temperature, the outlet's:
>
> $$
> \begin{aligned}
>   p_{2} &=   p_{\mathrm{ratio}}  \cdot  p_{1} \\
>     &=  0.62{\color{gray}{41}}  \cdot  200.0\ \mathrm{kPa} \\
>     &= \left(12{\color{gray}{4.8}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.3}}}\right)\ \mathrm{kPa}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{2} &=   T_{\mathrm{ratio}}  \cdot  T_{1} \\
>     &=  0.97{\color{gray}{42}}  \cdot  300.0\ \mathrm{K} \\
>     &= \left(292{\color{gray}{.25}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.49}}}\right)\ \mathrm{K}
> \end{aligned}
> $$
<!-- kj:end -->

- **A duct too long for a subsonic flow** can't pass it: the error gives the length in which that flow chokes, `L_star`, and the fastest flow the duct does pass. `Fanno(..., choked=True)`, with no `Ma=`, solves for that flow.
- **A duct too long for a supersonic flow** gets a normal shock, placed so that the subsonic flow behind it just reaches Mach 1 at the outlet: `x_shock`, `Ma_shock_1`, `Ma_shock_2`. With a higher back pressure the shock would stand further upstream.

Results: `Ma_2`, the ratios `p_ratio`, `T_ratio`, `V_ratio` and `p_0_ratio` (outlet over inlet), the values `p_2`, `T_2`, `V_2`, `p_02`, `L_star`, `choked` and `entropy_rise`.

## A duct with heating

Heating drives the flow in a duct of constant area toward Mach 1 too: Rayleigh flow. Give the heat added for a unit of mass, `q=`, the outlet's stagnation temperature, `T_0_out=`, or `choked=True` for the most heat the flow can take.

```python
burner = kj.compressible.Rayleigh(air, Ma=0.2, T=Quantity(500, 'K'), p=Quantity(400, 'kPa'), q=Quantity(600, 'kJ/kg'))
burner.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/compressible-15.png)
<!-- kj:end -->

```python
%%kilojoule
Ma_2 = burner.Ma_2
T_2 = burner.T_2
p_ratio = burner.p_0_ratio
q_max = burner.q_max
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   Ma_{2} &=  \underset{ burner }{ \verb!Ma_2! }  = 0.31{\color{gray}{47}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0030}}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   T_{2} &=  \underset{ burner }{ \verb!T_2! }  = \left(10{\color{gray}{66}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 14}}}\right)\ \mathrm{K} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   p_{\mathrm{ratio}} &=  \underset{ burner }{ \verb!p_0_ratio! }  = 0.96{\color{gray}{63}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0013}}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q_{\mathrm{max}} &=  \underset{ burner }{ \verb!q_max! }  = \left(24{\color{gray}{85}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 79}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}} 
> \end{aligned}
> $$
<!-- kj:end -->

More heat than `q_max` can't be added to the flow that enters, and the tool says so. Cooling, a negative `q`, moves the flow away from Mach 1.

## Not here yet

- A gas whose specific heats change with temperature along the flow, and a real gas: the tools take one ratio of specific heats.
- A shock in a duct with friction at a back pressure of your choosing, and a duct with friction and heating together.
- Shocks and fans in turn along a body, the design of a nozzle's contour, and moving shocks. The library has the formulas for a thin airfoil in a supersonic flow: `kj.formulas.ackeret_pressure_coefficient`, `kj.formulas.supersonic_thin_airfoil_lift`.
