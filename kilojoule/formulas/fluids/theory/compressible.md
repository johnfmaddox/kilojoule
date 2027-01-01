---
title: Compressible flow
summary: "The flow of a gas fast enough for its density to change: the speed of sound and the Mach number, stagnation properties, nozzles and choking, shock waves, and ducts with friction or heating."
builds_on: [mach-number, stagnation-properties, choked-flow, shock-waves, ideal-gas, reversible-and-isentropic-processes]
---

# Compressible flow

## When the density changes

A liquid keeps its density as it flows, and so does a gas that moves slowly. A fast gas doesn't: as it speeds up its pressure falls, and it expands and cools. How fast is fast is set by the [speed of sound](../../concepts/mach-number.md) $c$, the speed at which a small change of pressure travels through the gas. The flow's speed over it is the Mach number:

$$
\mathrm{Ma} = \frac{V}{c} = \frac{V}{\sqrt{\gamma R T}}
$$

$\gamma$ is the gas's [ratio of specific heats](../../concepts/specific-heats.md), $R$ its gas constant and $T$ its absolute temperature. Below about Mach 0.3 the density changes by less than 5 percent, and the formulas of the other pages hold. A flow below Mach 1 is subsonic and one above it supersonic, and the two behave in opposite ways. Every formula here takes an [ideal gas](../../concepts/ideal-gas.md) with constant specific heats, so each needs only $\gamma$ and a Mach number.

## What a flow carries with it

Bring a gas to rest with no heat transfer, and its kinetic energy turns into enthalpy. The temperature it reaches is its [stagnation temperature](../../concepts/stagnation-properties.md) $T_0$. If it's brought to rest without losses as well, in an [isentropic](../../concepts/reversible-and-isentropic-processes.md) process, the pressure it reaches is its stagnation pressure $p_0$. Against the static values $T$ and $p$ of the moving gas:

$$
\frac{T_0}{T} = 1 + \frac{\gamma - 1}{2} \mathrm{Ma}^2 \qquad \frac{p_0}{p} = \left( \frac{T_0}{T} \right)^{\gamma/(\gamma - 1)}
$$

These two are the bookkeeping of the subject. $T_0$ stays the same along any flow with no heat transfer and no work, whatever the losses. $p_0$ stays the same only where nothing is lost: it falls across a shock and along a duct with friction. Most problems go the same way: decide what stays the same, find the Mach number, and get $T$ and $p$ from the ratios.

## Area, nozzles and choking

A narrowing passage speeds up a subsonic flow, as it does a liquid. In a supersonic flow it's the reverse: the density falls faster than the speed rises, so the passage has to widen for the gas to go faster. A nozzle that takes a gas from rest to supersonic speed therefore converges to a throat, where the flow is at Mach 1, and then diverges.

![A converging-diverging nozzle, subsonic up to its throat, sonic there and supersonic beyond](../figures/nozzle.svg)

The mass flow through each unit of area, $\rho V$, is largest at Mach 1. Once the throat is sonic the nozzle is [choked](../../concepts/choked-flow.md): lowering the pressure downstream passes no more. Each area larger than the throat's fits two Mach numbers, one subsonic and one supersonic, and the pressure of the surroundings, the back pressure, decides which the flow takes.

## Shock waves

A supersonic flow gets no warning of what lies ahead, because the pressure waves that would carry it can't travel upstream. When it meets an obstacle, or a back pressure too high for it, it adjusts all at once in a [shock wave](../../concepts/shock-waves.md): a jump, only a few molecular collisions thick, in which the gas slows and its pressure, temperature and density rise. $T_0$ is the same on both sides, but $p_0$ falls, so a shock is a loss.

![A normal shock in a duct, an oblique shock on a wedge, and an expansion fan around a corner](../figures/shocks.svg)

A normal shock stands square to the flow and leaves it subsonic. An oblique shock, on a wedge or a ramp, turns the flow and usually leaves it supersonic. A turn the other way, around a corner, spreads into an expansion fan, which speeds the flow up and loses nothing.

## Ducts with friction or heating

In a duct of constant area, friction on the wall and heating each push the Mach number toward 1, from either side: a subsonic flow speeds up as its pressure falls, and a supersonic one slows down. With friction and no heat transfer this is Fanno flow, and with heating and no friction, Rayleigh flow. Mach 1 is reached after a certain length of duct, or a certain amount of heat, and then the duct is choked too: it can't be longer, or take more heat, without the flow upstream changing. The formulas give each property over its value at that sonic state.

## Choosing a formula

| The problem | Start with | Also |
|---|---|---|
| A speed and a temperature | [Mach number](../mach_number.toml) with the [speed of sound](../speed_of_sound.toml) | the [Mach angle](../mach_angle.toml) of a supersonic flow |
| A Mach number, and a static or a stagnation value | [Isentropic flow ratios](../isentropic_flow_ratio.toml) | [stagnation temperature](../stagnation_temperature.toml) from a velocity |
| A nozzle: how much flows | [Choked mass flow](../choked_mass_flow.toml) after checking the [critical pressure ratio](../critical_pressure_ratio.toml) | [mass flow at any Mach number](../nozzle_mass_flow.toml) if it isn't choked |
| A nozzle: the flow at a given area | Mach number on the [subsonic](../nozzle_mach_subsonic.toml) or the [supersonic](../nozzle_mach_supersonic.toml) branch | the [area ratio](../area_mach_ratio.toml) from a Mach number, the [thrust](../nozzle_thrust.toml) |
| A normal shock | [Normal shock relations](../normal_shock.toml) | its [entropy rise](../normal_shock_entropy.toml), a [Pitot tube behind one](../rayleigh_pitot.toml), a [shock inside a nozzle](../nozzle_exit_mach_behind_shock.toml) |
| A wedge or a ramp in a supersonic flow | [Oblique shock angle](../oblique_shock_angle.toml) | its [largest deflection](../oblique_shock_maximum_deflection.toml), the [Mach number behind](../oblique_shock_mach_behind.toml), a [cone](../cone_shock_angle.toml) |
| A supersonic flow turning around a corner | [Prandtl–Meyer angle](../prandtl_meyer_angle.toml) | |
| A long duct with friction | [Fanno length to choking](../fanno_length.toml) | the [Fanno ratios](../fanno_flow_ratio.toml) of pressure and temperature |
| A duct with heating, such as a combustor | [Rayleigh stagnation temperature ratio](../rayleigh_stagnation_temperature.toml) | the [Rayleigh ratios](../rayleigh_flow_ratio.toml) |
| A thin airfoil | [Prandtl–Glauert](../prandtl_glauert_correction.toml) below Mach 1 | [Ackeret](../ackeret_pressure_coefficient.toml) and the [lift and wave drag](../supersonic_thin_airfoil_lift.toml) above it |

Keep static and stagnation values apart: putting one where a formula asks for the other is the most common mistake. Temperatures and pressures are absolute. The two nozzle branches give different answers for the same area, so decide first which one the back pressure allows.

## Example: a nozzle on a compressed-air tank

A tank holds air at 300 K and an absolute pressure of 800 kPa. The air leaves to the room, at 101 kPa, through a converging-diverging nozzle with a throat of 1 cm² and an exit of 1.69 cm². How much air flows, and in what state does it leave?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("fluids")
-->

```python
air = kj.idealgas.Properties("air")
T_0 = Quantity(300, "K")
p_0 = Quantity(800, "kPa")
p_b = Quantity(101, "kPa")
A_t = Quantity(1, "cm^2")
A_e = Quantity(1.69, "cm^2")
```

The air in the tank is at rest, so its temperature and pressure are the flow's stagnation values. If the back pressure is low enough for a sonic throat, the flow rate follows from the throat alone, and the exit's Mach number from the area ratio.

```python
%%kilojoule
gamma_air = air.gamma(T=T_0)
R_air = air.R
r_b = p_b/p_0
r_cr = kj.formulas.critical_pressure_ratio(gamma=gamma_air)
mdot = kj.formulas.choked_mass_flow(A_t=A_t, p_0=p_0, T_0=T_0, gamma=gamma_air, R_gas=R_air)
Ma_e = kj.formulas.nozzle_mach_supersonic(A_ratio=A_e/A_t, gamma=gamma_air)
p_e = p_0/kj.formulas.isentropic_flow_ratio(Ma=Ma_e, gamma=gamma_air, property="pressure")
T_e = T_0/kj.formulas.isentropic_flow_ratio(Ma=Ma_e, gamma=gamma_air, property="temperature")
c_e = kj.formulas.speed_of_sound(gamma=gamma_air, R_gas=R_air, T=T_e)
V_e = Ma_e*c_e
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \gamma_{\mathrm{air}} &=  \underset{ \mathrm{air} }{ \gamma }\left( T = T_{0} \right)  = \underset{ \mathrm{air} }{ \gamma }\left( T = 300\ \mathrm{K} \right) = 1.4{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.014}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   R_{\mathrm{air}} &=  \underset{ air }{ R }  = 287.05\ \frac{\mathrm{J}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{a}}\right)} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   r_{b} &=  \frac{ p_{b} }{ p_{0} } \\
>     &= \frac{ 101\ \mathrm{kPa} }{ 800\ \mathrm{kPa} } \\
>     &= 0.12625
> \end{aligned}
> $$
>
> Critical pressure ratio (Ames Research Staff, 1953):
>
> $$
> \begin{aligned}
>   r_{\mathrm{cr}} &=  {\left(\frac{ 2 }{ \gamma_{\mathrm{air}} + 1 }\right)}^{\frac{ \gamma_{\mathrm{air}} }{  \gamma_{\mathrm{air}} - 1  }} \\
>     &= {\left(\frac{ 2 }{ 1.4{\color{gray}{00}} + 1 }\right)}^{\frac{ 1.4{\color{gray}{00}} }{  1.4{\color{gray}{00}} - 1  }} \\
>     &= 0.52{\color{gray}{83}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0024}}}
> \end{aligned}
> $$
>
> where $r_{\mathrm{cr}}$ is the pressure at the throat over the stagnation pressure, $p^*/p_{0}$; and $\gamma_{\mathrm{air}}$ is the ratio of specific heats, $c_{p}/c_{v}$. 0.528 for air and other diatomic gases, 0.546 for steam taken as a gas of $\gamma$ 1.3, 0.487 for monatomic gases. A converging-diverging nozzle chokes at a higher back pressure, since its diverging part recovers pressure.
>
> Mass flow rate of a choked nozzle (Ames Research Staff, 1953):
>
> $$
> \begin{aligned}
>   \dot{m} &=     A_{t}  \cdot  p_{0}   \cdot  \sqrt{\frac{ \gamma_{\mathrm{air}} }{  R_{\mathrm{air}}  \cdot  T_{0}  }}   \cdot  {\left(\frac{ 2 }{ \gamma_{\mathrm{air}} + 1 }\right)}^{\frac{ \gamma_{\mathrm{air}} + 1 }{  2  \cdot  \left(  \gamma_{\mathrm{air}} - 1  \right)  }} \\
>     &=    1\ \mathrm{cm}^{2}  \cdot  800\ \mathrm{kPa}   \cdot  \sqrt{\frac{ 1.4{\color{gray}{00}} }{  287.05\ \frac{\mathrm{J}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{a}}\right)}  \cdot  300\ \mathrm{K}  }}   \cdot  {\left(\frac{ 2 }{ 1.4{\color{gray}{00}} + 1 }\right)}^{\frac{ 1.4{\color{gray}{00}} + 1 }{  2  \cdot  \left(  1.4{\color{gray}{00}} - 1  \right)  }} \\
>     &= \left(0.186{\color{gray}{66}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00064}}}\right)\ \frac{\mathrm{kg}}{\mathrm{s}}
> \end{aligned}
> $$
>
> where $\dot{m}$ is the mass flow rate; $A_{t}$ is the throat area; $p_{0}$ is the stagnation pressure upstream; $R_{\mathrm{air}}$ is the gas constant of the gas, the universal constant over its molar mass; and $T_{0}$ is the stagnation temperature upstream. Once the back pressure is below the critical pressure (`critical_pressure_ratio` times $p_0$), lowering it further passes no more flow: news of it cannot travel upstream through the sonic throat. The flow then depends only on the upstream stagnation state, which is how sonic nozzles meter gas. For air it is 0.0404 A $p_0/\sqrt{T_0}$ in SI units.
>
> Mach number in a nozzle, supersonic branch (Ames Research Staff, 1953):
>
> $$
> \begin{aligned}
>   Ma_{e} &=  \mathrm{ \underset{ formulas }{ \verb!nozzle_mach_supersonic! } }\left( \mathrm{ \verb!A_ratio! } = \frac{ A_{e} }{ A_{t} }, \mathrm{ gamma } = \gamma_{\mathrm{air}} \right) \\
>     &= \mathrm{ \underset{ formulas }{ \verb!nozzle_mach_supersonic! } }\left( \mathrm{ \verb!A_ratio! } = \frac{ 1.69\ \mathrm{cm}^{2} }{ 1\ \mathrm{cm}^{2} }, \mathrm{ gamma } = 1.4{\color{gray}{00}} \right) \\
>     &= 2.00{\color{gray}{17}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0086}}}
> \end{aligned}
> $$
>
> where $Ma_{e}$ is the Mach number. In the diverging part of a nozzle that is choked and running supersonic.
>
> Isentropic flow, stagnation to static ratios (Ames Research Staff, 1953), for property = pressure:
>
> $$
> \begin{aligned}
>   p_{e} &=  \frac{ p_{0} }{ {\left(1 +  \frac{  \gamma_{\mathrm{air}} - 1  }{ 2 }  \cdot  {Ma_{e}}^{2} \right)}^{\frac{ \gamma_{\mathrm{air}} }{  \gamma_{\mathrm{air}} - 1  }} } \\
>     &= \frac{ 800\ \mathrm{kPa} }{ {\left(1 +  \frac{  1.4{\color{gray}{00}} - 1  }{ 2 }  \cdot  {2.00{\color{gray}{17}}}^{2} \right)}^{\frac{ 1.4{\color{gray}{00}} }{  1.4{\color{gray}{00}} - 1  }} } \\
>     &= \left(10{\color{gray}{2.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.6}}}\right)\ \mathrm{kPa}
> \end{aligned}
> $$
>
> The stagnation state is what the gas would reach if brought to rest without losses. The stagnation temperature stays the same along any adiabatic flow; the stagnation pressure also needs the flow to be free of friction and shocks. At Mach 1 the ratios are 1.2, 1.893 and 1.577 for air.
>
> Isentropic flow, stagnation to static ratios (Ames Research Staff, 1953), for property = temperature:
>
> $$
> \begin{aligned}
>   T_{e} &=  \frac{ T_{0} }{ 1 +  \frac{  \gamma_{\mathrm{air}} - 1  }{ 2 }  \cdot  {Ma_{e}}^{2}  } \\
>     &= \frac{ 300\ \mathrm{K} }{ 1 +  \frac{  1.4{\color{gray}{00}} - 1  }{ 2 }  \cdot  {2.00{\color{gray}{17}}}^{2}  } \\
>     &= \left(16{\color{gray}{6.6}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 3.2}}}\right)\ \mathrm{K}
> \end{aligned}
> $$
>
> The stagnation state is what the gas would reach if brought to rest without losses. The stagnation temperature stays the same along any adiabatic flow; the stagnation pressure also needs the flow to be free of friction and shocks. At Mach 1 the ratios are 1.2, 1.893 and 1.577 for air.
>
> Speed of sound in an ideal gas (Ames Research Staff, 1953):
>
> $$
> \begin{aligned}
>   c_{e} &=  \sqrt{  \gamma_{\mathrm{air}}  \cdot  R_{\mathrm{air}}   \cdot  T_{e} } \\
>     &= \sqrt{  1.4{\color{gray}{00}}  \cdot  287.05\ \frac{\mathrm{J}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{a}}\right)}   \cdot  16{\color{gray}{6.6}}\ \mathrm{K} } \cdot \left( \frac{ 1\ \mathrm{m}/\mathrm{s} }{ 1\ \mathrm{J}^{0.5}/\mathrm{kg}^{0.5} } \right) \\
>     &= \left(25{\color{gray}{8.7}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.2}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> where $c_{e}$ is the speed of sound and $T_{e}$ is the absolute temperature. It depends on the temperature alone: 340 $\mathrm{m/s}$ in air at 15 ${}^{\circ}\mathrm{C}$. In general it is the square root of the derivative of pressure with density at constant entropy, which for a liquid is $\sqrt{K/\rho}$.
>
> $$
> \begin{aligned}
>   V_{e} &=   Ma_{e}  \cdot  c_{e} \\
>     &=  2.00{\color{gray}{17}}  \cdot  25{\color{gray}{8.7}}\ \frac{\mathrm{m}}{\mathrm{s}} \\
>     &= \left(517{\color{gray}{.86}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.68}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
<!-- kj:end -->

The back pressure is 0.13 of the tank's pressure, far below the critical ratio of 0.53, so the throat is sonic and the flow rate, 0.187 kg/s, doesn't depend on the room's pressure. The air reaches Mach 2.0 at the exit, at 102 kPa, which is the room's pressure to within the uncertainty shown. So the nozzle runs at its design condition, with no shock in it. The air pays for its 518 m/s with its enthalpy: it leaves at 167 K, where sound travels at only 259 m/s.

## Where to go from here

- A nozzle at any back pressure, shocks, expansion fans and ducts, each solved whole with its steps and a plot: [kiloJoule's compressible flow tools](../../../../docs/compressible.md).
- The slow flows, where the density stays the same: [Basic relations and dimensionless groups](basics.md).
- Nozzles, diffusers, compressors and turbines by their energy balances: [Energy balances](../../thermo/theory/energy-balances.md) in thermodynamics.
