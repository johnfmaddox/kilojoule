---
title: Internal forced convection
summary: Heat transfer to or from a fluid pumped through a tube or duct. The fluid's mean temperature changes along the passage, the flow develops and then settles, and laminar and turbulent flow follow different rules.
builds_on: [mean-temperature, fully-developed-flow, surface-conditions, convection-coefficient, reynolds-number, nusselt-number, hydraulic-diameter]
---

# Internal forced convection

## A flow with no free stream

![Flow through a circular tube of diameter D and length L, entering at one mean temperature and leaving at another](../figures/tube_flow.svg)

Inside a tube the fluid is confined, which makes this an [internal flow](../../concepts/internal-and-external-flow.md). The [boundary layers](../../concepts/boundary-layer.md) that grow from the wall soon meet, and no undisturbed stream is left, so there is no free-stream temperature $T_\infty$ to measure from. Its place is taken by the [mean temperature](../../concepts/mean-temperature.md) $T_m$: the temperature the fluid crossing a section would have if it were mixed. The [convection coefficient](../../concepts/convection-coefficient.md) is defined with it, so the heat flux at the wall is $q_s'' = h (T_s - T_m)$. Unlike $T_\infty$, $T_m$ isn't fixed. The fluid has nowhere to send the heat it takes up, so it warms as it goes, and finding how $T_m$ changes along the tube is half of every problem.

## The energy balance

What the wall gives, the fluid carries away. A mass flow rate $\dot{m}$ of specific heat $c_p$ that goes from $T_{m,i}$ at the inlet to $T_{m,o}$ at the outlet takes up $q = \dot{m} c_p (T_{m,o} - T_{m,i})$, the tube's [energy balance](../tube_energy_balance.toml). How $T_m$ climbs depends on [what the wall imposes](../../concepts/surface-conditions.md). A wall that supplies a uniform heat flux [raises it in a straight line](../isoflux_tube_mean_temperature.toml). A wall at a uniform temperature $T_s$ draws the fluid toward $T_s$ ever more slowly, and the [difference dies away exponentially](../isothermal_surface_outlet_temperature.toml):

$$
\frac{T_s - T_{m,o}}{T_s - T_{m,i}} = \exp\left(-\frac{\overline{h} A_s}{\dot{m} c_p}\right)
$$

$\overline{h}$ is the coefficient averaged over the wall, and $A_s$ the wall's area. The heat rate is then $q = \overline{h} A_s \Delta T_{\mathrm{lm}}$, with the [log mean](../surface_log_mean_temperature_difference.toml) of the differences at the inlet and the outlet.

![The surface and the mean temperature along a heated tube: under a uniform heat flux the two rise together, and under a uniform surface temperature the fluid closes on the wall](../../concepts/figures/tube_temperatures.svg)

## Entry region and fully developed flow

Just inside the inlet the boundary layers are thin and $h$ is high. It falls along the tube until the layers fill it. From there on the flow is [fully developed](../../concepts/fully-developed-flow.md): the shapes of the velocity and temperature profiles no longer change, and $h$ is constant. In laminar flow the entry region is long: for the temperature, about $0.05 \mathrm{Re}_ D \mathrm{Pr}$ diameters, with $\mathrm{Re}_ D$ the Reynolds number of the next section and $\mathrm{Pr}$ the fluid's [Prandtl number](../../concepts/prandtl-number.md). A short tube, or one carrying a viscous oil, may never leave it, and its average coefficient is then well above the fully developed one. In turbulent flow about ten diameters are enough, and most tubes can be taken as fully developed over their whole length.

## Laminar or turbulent

The [Reynolds number](../../concepts/reynolds-number.md) of a tube is built on its diameter and the mean velocity $u_m$, which makes it $\mathrm{Re}_ D = u_m D/\nu$, or [from the mass flow rate](../../fluids/mass_flow_reynolds_number.toml), $4 \dot{m}/(\pi D \mu)$. Below about 2300 the flow is [laminar](../../concepts/laminar-and-turbulent-flow.md). Fully developed laminar flow has a [Nusselt number](../../concepts/nusselt-number.md) that is simply a constant, 3.66 for a uniform surface temperature and 4.36 for a uniform heat flux, so $h$ depends on $k/D$ and not on the speed. Turbulent flow is different. Its Nusselt number is many times larger, rises nearly as $\mathrm{Re}_ D^{0.8}$, and hardly notices which of the two conditions the wall imposes. A duct that isn't round is handled with its [hydraulic diameter](../../concepts/hydraulic-diameter.md) in place of $D$.

## Choosing a formula

| The flow | Start with | Also |
|---|---|---|
| Laminar, fully developed, uniform surface temperature | [Nu = 3.66](../laminar_isothermal_tube.toml) | the [viscosity correction](../laminar_viscosity_correction.toml) for liquids |
| Laminar, fully developed, uniform heat flux | [Nu = 4.36](../laminar_isoflux_tube.toml) | |
| Laminar, in the entry region | [Hausen](../hausen.toml), when the velocity profile is already developed or Pr is above about 5 | [Baehr–Stephan](../baehr_stephan.toml) when both profiles develop, [Sieder–Tate](../sieder_tate_laminar.toml), the [Graetz number](../graetz_number.toml) they are written in, the [thermal entry length](../laminar_thermal_entry_length.toml) |
| Turbulent or in transition, $\mathrm{Re}_ D$ from 3000 | [Gnielinski](../gnielinski.toml), with the [Petukhov friction factor](../../fluids/petukhov_friction_factor.toml) | [Dittus–Boelter](../dittus_boelter.toml), [Sieder–Tate](../sieder_tate_turbulent.toml) for large changes of viscosity, [Notter–Sleicher](../notter_sleicher.toml) from liquid metals to oils, the [short-tube correction](../turbulent_entry_region.toml) |
| Any Reynolds number, in one formula that joins the regimes | [Gnielinski, laminar to turbulent](../gnielinski_all_regimes.toml) | |
| Uniform heat flux, through the transition from laminar to turbulent | [Meyer et al.](../meyer_tube.toml) | |
| Liquid metal, turbulent | [Skupinski](../skupinski.toml) for a uniform heat flux | [Seban–Shimazaki](../seban_shimazaki.toml) for a uniform temperature |
| Laminar, in a duct that isn't round | [Rectangular duct](../rectangular_duct_laminar.toml) | [parallel plates and triangles](../noncircular_duct_laminar.toml), [any shape](../muzychka_yovanovich_duct.toml) |
| A tube or a channel roughened with ribs | [Ribbed tube](../ribbed_tube_stanton.toml) | [ribbed channel](../ribbed_channel_stanton.toml), [ribs on one wall](../liou_ribbed_wall.toml) |
| Annulus, or helical coil | [Annulus, one surface isothermal](../annulus_laminar_isothermal.toml) | [uniform flux on both](../annulus_laminar_isoflux.toml), [helical coil](../helical_coil_laminar.toml) |
| Then, for the temperatures and the heat rate | [Outlet temperature](../isothermal_surface_outlet_temperature.toml) for a uniform surface temperature | [mean temperature](../isoflux_tube_mean_temperature.toml) for a uniform flux, the [energy balance](../tube_energy_balance.toml), the [log mean temperature difference](../surface_log_mean_temperature_difference.toml) |

Properties are taken at the mean temperature, averaged between inlet and outlet, and not at the film temperature of external flow. When the outlet temperature is the unknown, guess it, solve, and repeat with the new average. For turbulent flow in a duct that isn't round, the circular-tube correlations serve with the [hydraulic diameter](../../fluids/hydraulic_diameter.toml). With a uniform surface temperature, the heat rate takes the log mean difference, never the difference at the inlet alone.

## Example: how long a tube to heat water

Water at 300 kPa flows at 0.250 kg/s through a tube of 25 mm inside diameter, whose wall is kept at 100 °C by steam condensing on its outside. The water enters at 15 °C. How long must the tube be for it to leave at 57 °C?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("heat transfer", T="degC")
-->

```python
water = kj.realfluid.Properties("water")
D = Quantity(25, "mm")
m_dot = Quantity(0.250, "kg/s")
T_m_i = Quantity(15, "degC")
T_m_o = Quantity(57, "degC")
T_s = Quantity(100, "degC")
p_w = Quantity(300, "kPa")
```

Both mean temperatures are known, so the properties can be looked up at their average straight away.

```python
%%kilojoule
T_m = T_m_i + (T_m_o - T_m_i)/2
mu_w = water.mu(T=T_m, p=p_w)
k_w = water.k(T=T_m, p=p_w)
c_p_w = water.c_p(T=T_m, p=p_w)
Pr_w = water.Pr(T=T_m, p=p_w)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   T_{m} &=  T_{m,i} + \frac{  T_{m,o} - T_{m,i}  }{ 2 } \\
>     &= 15\ \mathrm{{}^{\circ}C} + \frac{  57\ \mathrm{{}^{\circ}C} - 15\ \mathrm{{}^{\circ}C}  }{ 2 } \\
>     &= 36.0\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mu_{w} &=  \underset{ \mathrm{water} }{ \mu }\left( T = T_{m}, p = p_{w} \right)  = \underset{ \mathrm{water} }{ \mu }\left( T = 36.0\ \mathrm{{}^{\circ}C}, p = 300\ \mathrm{kPa} \right) = \left(0.00070{\color{gray}{50}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0000071}}}\right)\ \mathrm{Pa} \cdot \mathrm{s}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   k_{w} &=  \underset{ \mathrm{water} }{ k }\left( T = T_{m}, p = p_{w} \right)  = \underset{ \mathrm{water} }{ k }\left( T = 36.0\ \mathrm{{}^{\circ}C}, p = 300\ \mathrm{kPa} \right) = \left(0.62{\color{gray}{32}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0093}}}\right)\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   c_{p,w} &=  \underset{ \mathrm{water} }{ c_{p} }\left( T = T_{m}, p = p_{w} \right)  = \underset{ \mathrm{water} }{ c_{p} }\left( T = 36.0\ \mathrm{{}^{\circ}C}, p = 300\ \mathrm{kPa} \right) = \left(417{\color{gray}{8.7}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 4.2}}}\right)\ \frac{\mathrm{J}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{w}}\right)}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   Pr_{w} &=  \underset{ \mathrm{water} }{ Pr }\left( T = T_{m}, p = p_{w} \right)  = \underset{ \mathrm{water} }{ Pr }\left( T = 36.0\ \mathrm{{}^{\circ}C}, p = 300\ \mathrm{kPa} \right) = 4.7{\color{gray}{27}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.085}}}
> \end{aligned}
> $$
<!-- kj:end -->

The Reynolds number says whether the flow is turbulent. If it is, Gnielinski's correlation gives the coefficient, and the energy balance and the log mean temperature difference give the length.

```python
%%kilojoule
Re_D = kj.formulas.mass_flow_reynolds_number(mdot=m_dot, D=D, mu=mu_w)
f_D = kj.formulas.petukhov_friction_factor(Re_D=Re_D)
Nu_D = kj.formulas.gnielinski(Re_D=Re_D, Pr=Pr_w, f=f_D)
h_bar = (Nu_D*k_w/D).to("W/m^2/K")
q_w = kj.formulas.tube_energy_balance(mdot=m_dot, c_p=c_p_w, T_m_i=T_m_i, T_m_o=T_m_o)
Delta_T_lm = kj.formulas.surface_log_mean_temperature_difference(T_s=T_s, T_i=T_m_i, T_o=T_m_o)
L = (q_w/(h_bar*pi*D*Delta_T_lm)).to("m")
```

<!-- kj:output -->
> [!example] Output
>
> Reynolds number from the mass flow rate:
>
> $$
> \begin{aligned}
>   Re_{D} &=  \frac{  4  \cdot  \dot{m}  }{   \pi  \cdot  D   \cdot  \mu_{w}  } \\
>     &= \frac{  4  \cdot  0.250\ \frac{\mathrm{kg}}{\mathrm{s}}  }{    3.1416   \cdot  25\ \mathrm{mm}   \cdot  0.00070{\color{gray}{50}}\ \mathrm{Pa} \cdot \mathrm{s}  } \cdot \left( \frac{ 1000\ \mathrm{mm} \cdot \mathrm{Pa} \cdot \mathrm{s}^{2} }{ 1\ \mathrm{kg} } \right) \\
>     &= \left(1.8{\color{gray}{06}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.019}}}\right)\times 10^{4}
> \end{aligned}
> $$
>
> where $Re_{D}$ is the Reynolds number, $\dot{m}$ is the mass flow rate, $D$ is the tube diameter, and $\mu_{w}$ is the dynamic viscosity. The same as $\rho\thinspace u_{m}\thinspace D/\mu$ with $u_{m}$ the mean velocity. Flow in a smooth tube is laminar below about 2300.
>
> Petukhov friction factor (Petukhov, 1970):<sup>†</sup>
>
> $$
> \begin{aligned}
>   f_{D} &=  {\left(  0.79  \cdot  \mathrm{ ln }\left( Re_{D} \right)  - 1.64 \right)}^{-2} \\
>     &= {\left(  0.79  \cdot  \mathrm{ ln }\left( 1.8{\color{gray}{06}}\times 10^{4} \right)  - 1.64 \right)}^{-2} \\
>     &= 0.02{\color{#CC5F14}{68}}{\color{gray}{47}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000071}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.0040_{\mathrm{corr}}}}}
> \end{aligned}
> $$
>
> where $f_{D}$ is the Darcy friction factor. Smooth tubes only; for a rough tube use the Moody friction factor (Colebrook).
>
> Gnielinski (Gnielinski, 1975):<sup>‡</sup>
>
> $$
> \begin{aligned}
>   Nu_{D} &=  \frac{   \frac{ f_{D} }{ 8 }  \cdot  \left(  Re_{D} - 1000  \right)   \cdot  Pr_{w}  }{ 1 +   12.7  \cdot  {\left(\frac{ f_{D} }{ 8 }\right)}^{\frac{ 1 }{ 2 }}   \cdot  \left(  {Pr_{w}}^{\frac{ 2 }{ 3 }} - 1  \right)  } \\
>     &= \frac{   \frac{ 0.02{\color{#CC5F14}{68}}{\color{gray}{47}} }{ 8 }  \cdot  \left(  1.8{\color{gray}{06}}\times 10^{4} - 1000  \right)   \cdot  4.7{\color{gray}{27}}  }{ 1 +   12.7  \cdot  {\left(\frac{ 0.02{\color{#CC5F14}{68}}{\color{gray}{47}} }{ 8 }\right)}^{\frac{ 1 }{ 2 }}   \cdot  \left(  {4.7{\color{gray}{27}}}^{\frac{ 2 }{ 3 }} - 1  \right)  } \\
>     &= 1{\color{#CC5F14}{15}}{\color{gray}{.83}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.92}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 30_{\mathrm{corr}}}}}
> \end{aligned}
> $$
>
> where $Nu_{D}$ is the Nusselt number and $Pr_{w}$ is the Prandtl number. Properties at the mean temperature $T_{m}$; $f$ is the Darcy friction factor, from Petukhov for a smooth tube or from the Moody friction factor (Colebrook) for a rough one.
>
> $$
> \begin{aligned}
>   \overline{h} &=  \frac{  Nu_{D}  \cdot  k_{w}  }{ D } \\
>     &= \frac{  1{\color{#CC5F14}{15}}{\color{gray}{.83}}  \cdot  0.62{\color{gray}{32}}\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}  }{ 25\ \mathrm{mm} } \cdot \left( \frac{ 1000\ \mathrm{mm} }{ 1\ \mathrm{m} } \right) \\
>     &= \left(2{\color{#CC5F14}{8}}{\color{gray}{87}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 29}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 750_{\mathrm{corr}}}}}\right)\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}
> \end{aligned}
> $$
>
> Tube flow, energy balance:
>
> $$
> \begin{aligned}
>   q_{w} &=    \dot{m}  \cdot  c_{p,w}   \cdot  \left(  T_{m,o} - T_{m,i}  \right) \\
>     &= 0.250\ \frac{\mathrm{kg}}{\mathrm{s}}  \cdot  417{\color{gray}{8.7}}\ \frac{\mathrm{J}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{w}}\right)}   \cdot  \left(  57\ \mathrm{{}^{\circ}C} - 15\ \mathrm{{}^{\circ}C}  \right) \cdot \left( \frac{ 1\ \mathrm{W} }{ 1\ \mathrm{J}/\mathrm{s} } \right) \\
>     &= \left(4.3{\color{gray}{88}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.011}}}\right)\times 10^{4}\ \mathrm{W}
> \end{aligned}
> $$
>
> where $q_{w}$ is the heat transfer rate to the fluid, $c_{p,w}$ is the fluid specific heat, $T_{m,o}$ is the mean fluid temperature at the outlet, and $T_{m,i}$ is the mean fluid temperature at the inlet. $T_{m}$ is the mean (bulk) temperature, the one a mixing cup at the section would read; $q$ is positive into the fluid.
>
> Log mean temperature difference, uniform surface temperature:
>
> $$
> \begin{aligned}
>   \Delta{}T_{\mathrm{lm}} &=  \frac{   T_{s} - T_{m,o}  -  \left(  T_{s} - T_{m,i}  \right)  }{ \mathrm{ ln }\left( \frac{  T_{s} - T_{m,o}  }{  T_{s} - T_{m,i}  } \right) } \\
>     &= \frac{   100\ \mathrm{{}^{\circ}C} - 57\ \mathrm{{}^{\circ}C}  - \left(  100\ \mathrm{{}^{\circ}C} - 15\ \mathrm{{}^{\circ}C}  \right)  }{ \mathrm{ ln }\left( \frac{  100\ \mathrm{{}^{\circ}C} - 57\ \mathrm{{}^{\circ}C}  }{  100\ \mathrm{{}^{\circ}C} - 15\ \mathrm{{}^{\circ}C}  } \right) } \\
>     &= 61.633\ \mathrm{K}
> \end{aligned}
> $$
>
> where $\Delta{}T_{\mathrm{lm}}$ is the log mean temperature difference, $T_{s}$ is the surface temperature, $T_{m,o}$ is the fluid outlet temperature, and $T_{m,i}$ is the fluid inlet temperature. $T_{i}$ and $T_{o}$ are the fluid's (mean) temperatures in and out. The heat rate is $q = \overline{h}\thinspace A_{s}\thinspace\Delta T_{\mathrm{lm}}$.
>
> $$
> \begin{aligned}
>   L &=  \frac{ q_{w} }{    \overline{h}  \cdot  \pi   \cdot  D   \cdot  \Delta{}T_{\mathrm{lm}}  } \\
>     &= \frac{ 4.3{\color{gray}{88}}\times 10^{4}\ \mathrm{W} }{    2{\color{#CC5F14}{8}}{\color{gray}{87}}\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}  \cdot   3.1416    \cdot  25\ \mathrm{mm}   \cdot  61.633\ \mathrm{K}  } \cdot \left( \frac{ 1000\ \mathrm{mm} }{ 1\ \mathrm{m} } \right) \\
>     &= \left(3{\color{#CC5F14}{.1}}{\color{gray}{39}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.031}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.82_{\mathrm{corr}}}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> <hr width="25%" align="left">
>
> <small><sup>†</sup> Uncertainty of Petukhov friction factor: ±15 % (White, 2016, Sec. 6.6).</small><br>
> <small><sup>‡</sup> Uncertainty of Gnielinski: ±24 % (Lienhard V and Lienhard IV, 2024, p. 369).</small>
<!-- kj:end -->

The Reynolds number is about 18 000, so the flow is turbulent and Gnielinski's correlation applies. The tube comes out 3.1 m long, which is 126 diameters: far more than the ten or so a turbulent flow needs to develop, so using the fully developed coefficient for the whole length is sound. The length is known only to about a quarter, and nearly all of that is the scatter of the correlation, which is why a design adds a margin. The log mean difference, 61.6 K, is a little below the plain average of the 85 K and 43 K differences at the two ends.

## Where to go from here

- The pressure drop and pumping power of the same flow, from its friction factor: [Flow in pipes and ducts](../../fluids/theory/pipe-flow.md) in fluid mechanics.
- Two fluids exchanging heat through a tube wall: [Heat exchangers](heat-exchangers.md), and the guide to kiloJoule's [heat exchanger tool](../../../../docs/exchangers.md).
- A flow over the outside of a tube: [External forced convection](external-convection.md).
- A fluid that boils or condenses in the tube: [Boiling and condensation](boiling-condensation.md).
