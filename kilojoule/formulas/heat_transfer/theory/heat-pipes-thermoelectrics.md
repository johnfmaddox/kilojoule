---
title: Heat pipes and thermoelectric modules
summary: Two devices that move heat with no moving parts. A heat pipe carries it by evaporating a liquid at one end and condensing it at the other, and a thermoelectric module turns a heat flow into electricity or an electric current into cooling.
builds_on: [latent-heat, surface-tension, porous-media, thermal-resistance, carnot-limit, thermal-efficiency-and-cop]
---

# Heat pipes and thermoelectric modules

## How a heat pipe works

A heat pipe is a sealed tube that holds only a liquid and its vapor, with a wick lining its wall: a porous layer such as wraps of fine wire screen or sintered metal powder. Heat applied at one end, the evaporator, evaporates liquid from the wick. The vapor flows along the core to the cooler end, the condenser, and condenses there, giving up its [latent heat](../../concepts/latent-heat.md). The wick draws the liquid back by capillary action, as a paper towel draws up water.

![A heat pipe in section: heat enters at the evaporator, vapor flows along the core to the condenser, and liquid returns in the wick](../figures/heat_pipe.svg)

Evaporation and condensation happen at nearly one temperature, so a heat pipe needs far less temperature difference between its ends than a solid copper rod of the same size would. Most of what it does need is across the wick at each end, where the heat must conduct through a layer filled with liquid.

## What limits a heat pipe

A heat pipe carries only as much heat as its wick can return liquid for. The curved liquid surfaces in the wick's pores hold a pressure difference of at most $2\sigma/r_\mathrm{eff}$, where $\sigma$ is the [surface tension](../../concepts/surface-tension.md) and $r_\mathrm{eff}$ the effective radius of the pores. That capillary pressure has to pay for the liquid's friction in the wick, which follows Darcy's law for slow flow through a [porous medium](../../concepts/porous-media.md), and for lifting the liquid if the evaporator is above the condenser. When it can't, the evaporator dries out. This is the capillary limit, and it governs most heat pipes.

Fine pores pump harder and resist the flow more, so every wick is a compromise. The working fluid counts through one group of properties, the merit number $\rho_l \sigma h_{fg}/\mu_l$. Three other limits can come first: the vapor reaching the speed of sound, the vapor tearing drops off the wick, and boiling inside the wick.

## Thermoelectric modules

A thermoelectric module is a row of pairs of semiconductor legs, joined electrically in series between two plates, so that heat flows through all the legs side by side. In each pair one leg is p-type, in which positive charges carry the current, and one is n-type, in which negative charges do.

![A thermoelectric pair between a hot and a cold plate, wired to a load or a supply](../figures/thermoelectric_module.svg)

Two effects work in it, each the reverse of the other. Hold the plates at different temperatures and a voltage appears, $S (T_h - T_c)$, with $S$ the module's Seebeck coefficient: the Seebeck effect, which makes the module a generator. Drive a current $I$ through it and the current carries heat from one plate to the other at the rate $S I T$, with $T$ the plate's absolute temperature: the Peltier effect, which makes it a cooler. Two losses work against both. Heat leaks back through the legs by conduction, and the current heats the legs through their electrical resistance, half of that heat going to each plate.

## The figure of merit

Three things make a good module: a large Seebeck coefficient, a small electrical resistance $R_e$, and a small thermal conductance $K_t$, the heat the legs conduct for each kelvin between the plates. They combine into one figure of merit, $Z = S^2/(R_e K_t)$. Its product with the absolute temperature has no units, and for today's materials it's about 1. A generator's best efficiency is the [Carnot efficiency](../../concepts/carnot-limit.md) times a factor below 1 that grows with $ZT$. With $ZT = 1$ between 500 K and 300 K it's 8 percent, against Carnot's 40. A cooler has a largest temperature difference it can hold, $Z T_c^2/2$, which is about 70 K for common modules near room temperature. Thermoelectric devices are chosen for having no moving parts, not for their efficiency.

## Choosing a formula

| What's wanted | Start with | Also |
|---|---|---|
| The most heat a heat pipe can carry | [Capillary limit](../heat_pipe_capillary_limit.toml) with its [effective length](../heat_pipe_effective_length.toml) | the [sonic](../heat_pipe_sonic_limit.toml), [entrainment](../heat_pipe_entrainment_limit.toml) and [boiling](../heat_pipe_boiling_limit.toml) limits |
| The wick's properties | [Permeability](../wick_permeability.toml) and [pore radius](../wick_pore_radius.toml) | a screen's [porosity](../screen_wick_porosity.toml), the wick's [effective conductivity](../wick_effective_conductivity.toml) |
| A working fluid | [Merit number](../heat_pipe_merit_number.toml) | |
| The power of a thermoelectric generator | [Current](../thermoelectric_generator_current.toml) and [power](../thermoelectric_generator_power.toml) | the [heat rates](../thermoelectric_generator_heat_rate.toml) at its two sides, its [best efficiency](../thermoelectric_generator_efficiency.toml) |
| The cooling of a thermoelectric cooler | [Heat rates](../thermoelectric_cooler_heat_rate.toml) and [power](../thermoelectric_cooler_power.toml) | its [best coefficient of performance](../thermoelectric_cooler_cop.toml), its [largest temperature difference](../thermoelectric_cooler_max_temperature_difference.toml) |
| How good a module or material is | [Figure of merit](../thermoelectric_figure_of_merit.toml) | |

A heat pipe's limit is the lowest of the four at its working temperature. The thermoelectric formulas take absolute temperatures, and they are the temperatures of the module's own faces, which run hotter and colder than the air or the part they serve because the heat sinks on each side have thermal resistances of their own.

## Example: the capillary limit of a copper and water heat pipe

A copper heat pipe with water as its working fluid runs at 60 °C. It has a 100 mm evaporator, a 200 mm adiabatic section, through which no heat passes the wall, and a 100 mm condenser. The wall's inner radius is 6 mm, and the wick is two wraps of 100-mesh copper screen, a screen with 100 wires to the inch, of 0.114 mm wire. How much heat can it carry when it lies level, and when it's tilted 10° with the evaporator uppermost?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("heat transfer", T="degC")
-->

```python
water = kj.realfluid.Properties("water")
g = kj.constants.gravity
T_v = Quantity(60, "degC")
L_e = Quantity(100, "mm")
L_a = Quantity(200, "mm")
L_c = Quantity(100, "mm")
L_t = L_e + L_a + L_c
phi = Quantity(10, "deg")
N_mesh = Quantity(100, "1/inch")
d_w = Quantity(0.114, "mm")
r_i = Quantity(6, "mm")
r_v = r_i - 4*d_w
A_w = (pi*(r_i**2 - r_v**2)).to("mm^2")
```

Each wrap of screen is two wire diameters thick, so the vapor core's radius $r_v$ is 5.544 mm, and the wick's cross section $A_w$, the ring between the core and the wall, is 16.5 mm². The wick's properties come first, then the saturated liquid's at the working temperature.

```python
%%kilojoule
epsilon_w = kj.formulas.screen_wick_porosity(N=N_mesh, d=d_w)
K_w = kj.formulas.wick_permeability(d=d_w, epsilon=epsilon_w, wick="screen")
r_eff = kj.formulas.wick_pore_radius(N=N_mesh, wick="screen").to("mm")
L_eff = kj.formulas.heat_pipe_effective_length(L_a=L_a, L_e=L_e, L_c=L_c)
rho_l = water.rho(T=T_v, x=0)
mu_l = water.mu(T=T_v, x=0)
sigma = water.sigma(T=T_v)
h_fg = water.h(T=T_v, x=1) - water.h(T=T_v, x=0)
```

<!-- kj:output -->
> [!example] Output
>
> Screen wick, porosity (Chi, 1971; van Paridon et al., 2024):
>
> $$
> \begin{aligned}
>   \epsilon_{w} &=   1 - \frac{    1.05  \cdot  \pi   \cdot  N_{\mathrm{mesh}}   \cdot  d_{w}  }{ 4 } \\
>     &=  1 - \frac{ 1.05  \cdot   3.1416    \cdot  100\ \frac{1}{\mathrm{in}}   \cdot  0.114\ \mathrm{mm} \cdot \left( \frac{ 1\ \mathrm{in} }{ 25.4\ \mathrm{mm} } \right) }{ 4 } \\
>     &= 0.62{\color{gray}{99}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0018}}}
> \end{aligned}
> $$
>
> where $\epsilon_{w}$ is the porosity of the wick; $N_{\mathrm{mesh}}$ is the mesh number, the wires per length; and $d_{w}$ is the wire diameter. The 1.05 allows for the crimping of the wires where they cross.
>
> Wick permeability (Chi, 1971; van Paridon et al., 2024), for wick = screen:<sup>†</sup>
>
> $$
> \begin{aligned}
>   K_{w} &=  \frac{  {d_{w}}^{2}  \cdot  {\epsilon_{w}}^{3}  }{  122  \cdot  {\left( 1 - \epsilon_{w} \right)}^{2}  } \\
>     &= \frac{  {\left(0.114\ \mathrm{mm} \right)}^{2}  \cdot  {0.62{\color{gray}{99}}}^{3}  }{  122  \cdot  {\left( 1 - 0.62{\color{gray}{99}} \right)}^{2}  } \cdot \left( \frac{ 1\ \mathrm{m}^{2} }{ 10^{6}\ \mathrm{mm}^{2} } \right) \\
>     &= \left(1.9{\color{gray}{43}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.017}}}\right)\times 10^{-10}\ \mathrm{m}^{2}
> \end{aligned}
> $$
>
> where $K_{w}$ is the permeability; and $d_{w}$ is the wire diameter of the screen, or diameter of the spheres. Both are the Blake-Kozeny form, $d^{2}\thinspace\varepsilon^{3}/(C\thinspace (1 - \varepsilon)^{2})$, with $C$ of 122 for screens and 150 for packed spheres. A fine wick pumps hard (a small pore radius) but resists the flow (a small permeability); the best wick balances the two.
>
> Wick, effective pore radius (Chi, 1971; van Paridon et al., 2024), for wick = screen:<sup>‡</sup>
>
> $$
> \begin{aligned}
>   r_{\mathrm{eff}} &=  \frac{ 1 }{  2  \cdot  N_{\mathrm{mesh}}  } \\
>     &= \frac{ 1 }{  2  \cdot  100\ \frac{1}{\mathrm{in}}  } \cdot \left( \frac{ 25.4\ \mathrm{mm} }{ 1\ \mathrm{in} } \right) \\
>     &= 0.127\ \mathrm{mm}
> \end{aligned}
> $$
>
> where $r_{\mathrm{eff}}$ is the effective pore radius; and $N_{\mathrm{mesh}}$ is the mesh number of the screen, the wires per length. For a screen it's half the spacing of the wires' centers, $(w + d)/2$ with $w$ the opening; for sintered or packed spheres, 0.21 of their diameter; for an axial groove, the groove's width.
>
> Heat pipe, effective length (Chi, 1971; van Paridon et al., 2024):
>
> $$
> \begin{aligned}
>   L_{\mathrm{eff}} &=  L_{a} + \frac{ L_{e} + L_{c} }{ 2 } \\
>     &= \left( 200\ \mathrm{mm} + \frac{ 100\ \mathrm{mm} + 100\ \mathrm{mm} }{ 2 } \right) \cdot \left( \frac{ 1\ \mathrm{m} }{ 1000\ \mathrm{mm} } \right) \\
>     &= 0.3\ \mathrm{m}
> \end{aligned}
> $$
>
> where $L_{\mathrm{eff}}$ is the effective length, $L_{a}$ is the length of the adiabatic section, $L_{e}$ is the length of the evaporator, and $L_{c}$ is the length of the condenser. The flow builds up along the evaporator and dies away along the condenser, so on average it travels half of each.
>
> $$
> \begin{aligned}
>   \rho_{l} &=  \underset{ \mathrm{water} }{ \rho }\left( T = T_{v}, x = 0 \right)  = \underset{ \mathrm{water} }{ \rho }\left( T = 60\ \mathrm{{}^{\circ}C}, x = 0 \right) = \left(983.1{\color{gray}{60}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.029}}}\right)\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mu_{l} &=  \underset{ \mathrm{water} }{ \mu }\left( T = T_{v}, x = 0 \right)  = \underset{ \mathrm{water} }{ \mu }\left( T = 60\ \mathrm{{}^{\circ}C}, x = 0 \right) = \left(0.00046{\color{gray}{60}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0000047}}}\right)\ \mathrm{Pa} \cdot \mathrm{s}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \sigma &=  \underset{ \mathrm{water} }{ \sigma }\left( T = T_{v} \right)  = \underset{ \mathrm{water} }{ \sigma }\left( T = 60\ \mathrm{{}^{\circ}C} \right) = \left(0.066{\color{gray}{31}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00034}}}\right)\ \frac{\mathrm{N}}{\mathrm{m}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h_{fg} &=   \underset{ \mathrm{water} }{ h }\left( T = T_{v}, x = 1 \right) - \underset{ \mathrm{water} }{ h }\left( T = T_{v}, x = 0 \right) \\
>     &=  \underset{ \mathrm{water} }{ h }\left( T = 60\ \mathrm{{}^{\circ}C}, x = 1 \right) - \underset{ \mathrm{water} }{ h }\left( T = 60\ \mathrm{{}^{\circ}C}, x = 0 \right) \\
>     &= \left(2.35{\color{gray}{77}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0047}}}\right)\times 10^{6}\ \frac{\mathrm{J}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
>
> <hr width="25%" align="left">
>
> <small><sup>†</sup> No published uncertainty was found for Wick permeability.</small><br>
> <small><sup>‡</sup> No published uncertainty was found for Wick, effective pore radius.</small>
<!-- kj:end -->

The capillary limit comes first for the level pipe. Tilting it takes a share of the wick's capillary pressure to lift the liquid, and the limit falls by that share. The formula gives the same result when it's given the tilt as `phi`.

```python
%%kilojoule
q_level = kj.formulas.heat_pipe_capillary_limit(rho_l=rho_l, sigma=sigma, h_fg=h_fg, mu_l=mu_l, K=K_w, A_w=A_w, L_eff=L_eff, r_eff=r_eff, L_t=L_t).to("W")
p_cap = (2*sigma/r_eff).to("Pa")
p_lift = (rho_l*g*L_t*sin(phi)).to("Pa")
q_tilted = q_level*(1 - p_lift/p_cap)
```

<!-- kj:output -->
> [!example] Output
>
> Heat pipe, capillary limit (Chi, 1971; van Paridon et al., 2024):
>
> $$
> \begin{aligned}
>   q_{\mathrm{level}} &=   \frac{   \frac{   \rho_{l}  \cdot  \sigma   \cdot  h_{fg}  }{ \mu_{l} }  \cdot  K_{w}   \cdot  A_{w}  }{ L_{\mathrm{eff}} }  \cdot  \left(  \frac{ 2 }{ r_{\mathrm{eff}} } - \frac{    \rho_{l}  \cdot  g   \cdot  L_{t}   \cdot  \mathrm{ sin }\left( \phi \right)  }{ \sigma }  \right) \\
>     &= \frac{   \frac{   983.1{\color{gray}{60}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot  0.066{\color{gray}{31}}\ \frac{\mathrm{N}}{\mathrm{m}}   \cdot  2.35{\color{gray}{77}}\times 10^{6}\ \frac{\mathrm{J}}{\mathrm{kg}_{\mathrm{w}}}  }{ 0.00046{\color{gray}{60}}\ \mathrm{Pa} \cdot \mathrm{s} }  \cdot  1.9{\color{gray}{43}}\times 10^{-10}\ \mathrm{m}^{2}   \cdot  16.5{\color{gray}{38}}\ \mathrm{mm}^{2}  }{ 0.3\ \mathrm{m} }  \cdot  \left(  \frac{ 2 }{ 0.127\ \mathrm{mm} } - \frac{    983.1{\color{gray}{60}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}   \cdot  400\ \mathrm{mm}   \cdot  \mathrm{ sin }\left( 0\ \mathrm{deg} \right)  }{ 0.066{\color{gray}{31}}\ \frac{\mathrm{N}}{\mathrm{m}} } \cdot \left( \frac{ 1\ \mathrm{m} \cdot \mathrm{N} \cdot \mathrm{s}^{2} }{ 10^{6}\ \mathrm{kg} \cdot \mathrm{mm}^{2} } \right)  \right) \cdot \left( \frac{ 1\ \mathrm{m}^{3} \cdot \mathrm{Pa} \cdot \mathrm{s} \cdot \mathrm{W} }{ 1000\ \mathrm{J} \cdot \mathrm{mm} \cdot \mathrm{N} } \right) \\
>     &= \left(55{\color{gray}{.64}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.67}}}\right)\ \mathrm{W}
> \end{aligned}
> $$
>
> where $q_{\mathrm{level}}$ is the largest heat rate, $\rho_{l}$ is the density of the liquid, $\sigma$ is the surface tension, $h_{fg}$ is the latent heat of vaporization, $\mu_{l}$ is the viscosity of the liquid, $K_{w}$ is the permeability of the wick, $A_{w}$ is the cross-sectional area of the wick, $L_{\mathrm{eff}}$ is the effective length, $r_{\mathrm{eff}}$ is the effective pore radius of the wick, $L_{t}$ is the total length of the heat pipe, $\phi = 0 deg$ (its default), and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). The largest capillary pressure the wick can hold, $2\thinspace\sigma/r_{eff}$, is spent on the liquid's flow through the wick (Darcy's law) and on lifting the liquid against gravity. This is the limit that governs most heat pipes at their working temperatures.
>
> $$
> \begin{aligned}
>   p_{\mathrm{cap}} &=  \frac{  2  \cdot  \sigma  }{ r_{\mathrm{eff}} } \\
>     &= \frac{  2  \cdot  0.066{\color{gray}{31}}\ \frac{\mathrm{N}}{\mathrm{m}}  }{ 0.127\ \mathrm{mm} } \cdot \left( \frac{ 1000\ \mathrm{Pa} }{ 1\ \mathrm{N}/\left(\mathrm{m} \cdot \mathrm{mm}\right) } \right) \\
>     &= \left(104{\color{gray}{4.2}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 5.4}}}\right)\ \mathrm{Pa}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   p_{\mathrm{lift}} &=     \rho_{l}  \cdot  g   \cdot  L_{t}   \cdot  \mathrm{ sin }\left( \phi \right) \\
>     &= 983.1{\color{gray}{60}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}   \cdot  400\ \mathrm{mm}   \cdot  \mathrm{ sin }\left( 10\ \mathrm{deg} \right) \cdot \left( \frac{ 1\ \mathrm{Pa} }{ 1000\ \mathrm{kg} \cdot \mathrm{mm}/\left(\mathrm{m}^{2} \cdot \mathrm{s}^{2}\right) } \right) \\
>     &= \left(669.6{\color{gray}{92}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.020}}}\right)\ \mathrm{Pa}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   q_{\mathrm{tilted}} &=   q_{\mathrm{level}}  \cdot  \left(  1 - \frac{ p_{\mathrm{lift}} }{ p_{\mathrm{cap}} }  \right) \\
>     &=  55{\color{gray}{.64}}\ \mathrm{W}  \cdot  \left(  1 - \frac{ 669.6{\color{gray}{92}}\ \mathrm{Pa} }{ 104{\color{gray}{4.2}}\ \mathrm{Pa} }  \right) \\
>     &= \left(19{\color{gray}{.95}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.36}}}\right)\ \mathrm{W}
> \end{aligned}
> $$
<!-- kj:end -->

Lying level, the pipe can carry about 56 W. A solid copper rod as thick as the pipe's bore would need more than 300 K between its ends to conduct that much over the same 0.3 m. Tilted 10°, lifting the water takes 670 Pa of the 1040 Pa the wick can hold, so only a third of its pumping is left to drive the flow, and the limit falls to 20 W. A heat pipe does best with its evaporator at the bottom, where gravity helps the liquid back.

## Where to go from here

- Evaporation and condensation at a surface, which a heat pipe has one of at each end: [Boiling and condensation](boiling-condensation.md).
- Flow through a porous wick, and surface tension: [Two-phase flow and porous media](../../fluids/theory/two-phase-porous.md) in fluid mechanics.
- The thermal resistances around a module or a heat pipe, its heat sinks and joints: [Steady conduction](steady-conduction.md) and [Fins](fins.md).
- The Carnot limit that a thermoelectric generator or cooler is measured against: [The second law](../../thermo/theory/second-law.md) in thermodynamics.
