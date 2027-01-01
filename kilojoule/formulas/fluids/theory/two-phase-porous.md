---
title: Two-phase flow and porous media
summary: "Two kinds of flow too intricate to follow in detail, and so described by averages: a liquid sharing a tube with its vapor or with a gas, and a fluid threading the pores of a packed bed, a filter or a wick."
builds_on: [two-phase-flow, porous-media, friction-factor, saturation-and-quality, reynolds-number, hydraulic-diameter]
---

# Two-phase flow and porous media

## Flows described by averages

The two subjects of this page have one thing in common: the path of the fluid is too intricate to follow. Between a liquid and its vapor the surface shifts, breaks up and re-forms. Between the grains of a bed the passages wind in every direction. So neither flow is worked out from first principles. Each is described by averages over the cross-section, and its pressure drop by formulas built on ordinary tube friction and fitted to measurements. The page takes [two-phase flow](../../concepts/two-phase-flow.md) in tubes first, and then flow through [porous media](../../concepts/porous-media.md).

## Two-phase flow: quality and void fraction

Three numbers describe a liquid and its vapor flowing together in a tube. The mass flux $m''$ is the mass flow rate of both over the tube's cross-section. The [quality](../../concepts/saturation-and-quality.md) $X$ is the vapor's share of that mass flow. The void fraction $\alpha$ is the vapor's share of the cross-section. A gas in place of the vapor, as when air flows with water, is described the same way.

![Annular two-phase flow in a tube, a liquid film on the wall around a vapor core, along the tube and across it](../figures/two_phase_tube.svg)

Vapor is far less dense than liquid, so a little of it by mass fills most of the tube, and $\alpha$ is much larger than $X$. How much larger depends on how fast the vapor runs ahead of the liquid. The homogeneous model takes the two at one velocity and gives the largest void fraction. The other models let the vapor slip ahead, which gives less.

## Two-phase friction

A two-phase flow loses far more pressure to friction than its liquid or its vapor would alone: the vapor drives the liquid along at high speed, and the surface between them is rough. Every method starts from a single-phase pressure gradient, which a [friction factor](../../concepts/friction-factor.md) gives, and scales it up. The Lockhart–Martinelli method takes the gradients of the liquid and of the vapor, each as if it flowed alone in the tube, and joins them:

$$
\frac{dp}{dz} = \left( \frac{dp}{dz} \right)_l + C \sqrt{ \left( \frac{dp}{dz} \right)_l \left( \frac{dp}{dz} \right)_v } + \left( \frac{dp}{dz} \right)_v
$$

Chisholm's parameter $C$ stands for the action of one phase on the other. Other methods start from the whole flow taken as liquid, or as one fluid with the mixture's density. All of them give the friction alone. Where the quality changes, the acceleration of the flow adds to it, and in a vertical tube so does gravity.

## Porous media: from Darcy to Ergun

A porous medium is described by its porosity, the share of its volume that is open, and the flow by its superficial velocity $V$, the volume flow rate over the whole cross-section. In slow flow the pressure drop is viscous and in proportion to $V$. That is Darcy's law, and the constant in it, the permeability $K$, belongs to the medium.

![Flow up through a packed bed of particles, with the pressure drop over its depth](../figures/packed_bed_flow.svg)

What decides the formula is the [Reynolds number](../../concepts/reynolds-number.md) built on the particle size. Below about 1, Darcy's law holds. Above it the fluid's inertia adds a loss that goes as $\rho V^2$, and the Ergun equation has both terms, so it covers a packed bed at any speed.

## A bed that lifts

When the flow is upward through loose particles, the pressure drop can't be more than the weight of the bed, less its buoyancy, on each unit of its area. At the velocity where the two are equal, the minimum fluidization velocity, the particles lift and move apart, and the bed starts to flow like a liquid. Below it the bed is a fixed packed bed, and above it a fluidized one, with a pressure drop that stays about the same as the flow rises. Reactors, dryers and furnaces are run fluidized because the moving particles mix so well.

## Choosing a formula

| The flow | Start with | Also |
|---|---|---|
| How much of a tube the vapor fills | [Void fraction](../void_fraction.toml) | the [homogeneous density](../homogeneous_density.toml) |
| Liquid and vapor in a tube of ordinary size | [Müller-Steinhagen and Heck](../muller_steinhagen_heck.toml) | the [Friedel multiplier](../friedel_multiplier.toml) |
| A liquid and a gas, such as water and air, near atmospheric pressure | [Lockhart–Martinelli](../two_phase_friction_gradient.toml) with [Chisholm's parameter](../lockhart_martinelli_parameter.toml) | each phase's gradient [flowing alone](../single_phase_friction_gradient.toml) |
| A channel under about 6 mm across | [Lockhart–Martinelli](../two_phase_friction_gradient.toml) with [Kim and Mudawar's parameter](../kim_mudawar_chisholm_parameter.toml) | its [correction for boiling](../kim_mudawar_boiling_chisholm.toml) |
| Well-mixed phases, at high mass flux and pressure | a single-phase friction factor with the [homogeneous density](../homogeneous_density.toml) and [viscosity](../mcadams_viscosity.toml) | |
| Slow flow through soil, a filter or a wick | [Darcy's law](../darcy_law.toml) | [Kozeny–Carman](../kozeny_carman.toml) for the permeability |
| A packed bed of particles, at any speed | [Ergun equation](../ergun.toml) | |
| Upward flow through loose particles | [Minimum fluidization velocity](../minimum_fluidization_velocity.toml) | |
| A stack of wire screens or a metal felt | [Matrix friction factor](../matrix_friction_factor.toml) | its [hydraulic diameter](../matrix_hydraulic_diameter.toml) |

Two-phase friction correlations are good to about 30 percent at best, and two of them can differ by more than that for the same flow. Each is built on its own single-phase gradient and its own kind of friction factor, so follow the formula's instructions and don't mix them. In a porous medium, $V$ is the superficial velocity and not the speed in the pores, and the pressure drop is very sensitive to the porosity.

## Example: air and water in one pipe

Water and air flow together along a horizontal pipe 25 mm in diameter, at 20 °C and atmospheric pressure. The water's mass flux is 600 kg/s·m² and the air's is 10 kg/s·m², each being that fluid's mass flow rate over the pipe's whole cross-section. What is the frictional pressure gradient, and how much of the pipe does the air fill?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("fluids", T="degC")
-->

```python
water = kj.realfluid.Properties("water")
air = kj.realfluid.Properties("air")
D = Quantity(25, "mm").to("m")
T_1 = Quantity(20, "degC")
p_1 = Quantity(1, "atm")
m_pprime_l = Quantity(600, "kg/s/m^2")
m_pprime_g = Quantity(10, "kg/s/m^2")
```

This is the kind of flow the Lockhart–Martinelli method was made for, with the air in the place of the vapor. Each fluid's gradient flowing alone comes first. The line over each gives the range its Reynolds number is in: both are above 2000, so each fluid alone would be turbulent, which chooses Chisholm's parameter. The air's share of the mass flow then gives the void fraction.

```python
%%kilojoule
rho_l = water.rho(T=T_1, p=p_1)
mu_l = water.mu(T=T_1, p=p_1)
rho_g = air.rho(T=T_1, p=p_1)
mu_g = air.mu(T=T_1, p=p_1)
dpdz_l = kj.formulas.single_phase_friction_gradient(m_flux_k=m_pprime_l, D_h=D, rho=rho_l, mu=mu_l)
dpdz_g = kj.formulas.single_phase_friction_gradient(m_flux_k=m_pprime_g, D_h=D, rho=rho_g, mu=mu_g)
C_tt = kj.formulas.lockhart_martinelli_parameter(regimes="liquid turbulent, vapor turbulent")
dpdz = kj.formulas.two_phase_friction_gradient(dp_dz_l=dpdz_l, dp_dz_v=dpdz_g, C=C_tt)
X_g = m_pprime_g/(m_pprime_l + m_pprime_g)
alpha_g = kj.formulas.void_fraction(X=X_g, rho_l=rho_l, rho_v=rho_g, mu_l=mu_l, mu_v=mu_g, model="Lockhart-Martinelli")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \rho_{l} &=  \underset{ \mathrm{water} }{ \rho }\left( T = T_{1}, p = p_{1} \right)  = \underset{ \mathrm{water} }{ \rho }\left( T = 20\ \mathrm{{}^{\circ}C}, p = 1\ \mathrm{atm} \right) = \left(998.20{\color{gray}{72}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0010}}}\right)\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mu_{l} &=  \underset{ \mathrm{water} }{ \mu }\left( T = T_{1}, p = p_{1} \right)  = \underset{ \mathrm{water} }{ \mu }\left( T = 20\ \mathrm{{}^{\circ}C}, p = 1\ \mathrm{atm} \right) = \left(0.0010{\color{gray}{02}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000010}}}\right)\ \mathrm{Pa} \cdot \mathrm{s}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \rho_{g} &=  \underset{ \mathrm{air} }{ \rho }\left( T = T_{1}, p = p_{1} \right)  = \underset{ \mathrm{air} }{ \rho }\left( T = 20\ \mathrm{{}^{\circ}C}, p = 1\ \mathrm{atm} \right) = \left(1.20{\color{gray}{46}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0012}}}\right)\ \frac{\mathrm{kg}_{\mathrm{a}}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mu_{g} &=  \underset{ \mathrm{air} }{ \mu }\left( T = T_{1}, p = p_{1} \right)  = \underset{ \mathrm{air} }{ \mu }\left( T = 20\ \mathrm{{}^{\circ}C}, p = 1\ \mathrm{atm} \right) = \left(1.8{\color{gray}{21}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.091}}}\right)\times 10^{-5}\ \mathrm{Pa} \cdot \mathrm{s}
> \end{aligned}
> $$
>
> Friction of one phase flowing alone (Kim and Mudawar, 2012, Table 3), for $2000 \le \mathrm{Re}_ k < 2 \times 10^{4}$:
>
> $$
> \begin{aligned}
>   {\left.\frac{\mathrm{dp}}{\mathrm{dz}}\right|}_{l} &=  \frac{   0.316  \cdot  {\left(\frac{  m''_{l}  \cdot  D  }{ \mu_{l} }\right)}^{-0.25}   \cdot  {m''_{l}}^{2}  }{   2  \cdot  \rho_{l}   \cdot  D  } \\
>     &= \frac{   0.316  \cdot  {\left(\frac{  600\ \frac{\mathrm{kg}}{\left(\mathrm{m}^{2} \cdot \mathrm{s}\right)}  \cdot  0.025\ \mathrm{m}  }{ 0.0010{\color{gray}{02}}\ \mathrm{Pa} \cdot \mathrm{s} }\right)}^{-0.25}   \cdot  {\left(600\ \frac{\mathrm{kg}}{\left(\mathrm{m}^{2} \cdot \mathrm{s}\right)} \right)}^{2}  }{   2  \cdot  998.20{\color{gray}{72}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}   \cdot  0.025\ \mathrm{m}  } \cdot \left( \frac{ 1\ \mathrm{Pa}^{0.75} }{ 1\ \mathrm{kg}^{0.75}/\left(\mathrm{m}^{0.75} \cdot \mathrm{s}^{1.5}\right) } \right) \\
>     &= \left(206{\color{gray}{.04}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.52}}}\right)\ \frac{\mathrm{Pa}}{\mathrm{m}}
> \end{aligned}
> $$
>
> where ${\left.\frac{\mathrm{dp}}{\mathrm{dz}}\right|}_ {l}$ is the frictional pressure gradient (a pressure drop per length); $m''_ {l}$ is the mass flux of that phase alone: $m_{\mathrm{flux}}\thinspace (1 - X)$ of the liquid, $m_{\mathrm{flux}}\thinspace X$ of the vapor; $D$ is the hydraulic diameter of the channel; $\mu_{l}$ is the viscosity of that phase; and $\rho_{l}$ is the density of that phase. Call it twice, once for the liquid and once for the vapor, and join the two with `two_phase_friction_gradient`.
>
> Friction of one phase flowing alone (Kim and Mudawar, 2012, Table 3), for $2000 \le \mathrm{Re}_ k < 2 \times 10^{4}$:
>
> $$
> \begin{aligned}
>   {\left.\frac{\mathrm{dp}}{\mathrm{dz}}\right|}_{g} &=  \frac{   0.316  \cdot  {\left(\frac{  m''_{g}  \cdot  D  }{ \mu_{g} }\right)}^{-0.25}   \cdot  {m''_{g}}^{2}  }{   2  \cdot  \rho_{g}   \cdot  D  } \\
>     &= \frac{   0.316  \cdot  {\left(\frac{  10\ \frac{\mathrm{kg}}{\left(\mathrm{m}^{2} \cdot \mathrm{s}\right)}  \cdot  0.025\ \mathrm{m}  }{ 1.8{\color{gray}{21}}\times 10^{-5}\ \mathrm{Pa} \cdot \mathrm{s} }\right)}^{-0.25}   \cdot  {\left(10\ \frac{\mathrm{kg}}{\left(\mathrm{m}^{2} \cdot \mathrm{s}\right)} \right)}^{2}  }{   2  \cdot  1.20{\color{gray}{46}}\ \frac{\mathrm{kg}_{\mathrm{a}}}{\mathrm{m}^{3}}   \cdot  0.025\ \mathrm{m}  } \cdot \left( \frac{ 1\ \mathrm{Pa}^{0.75} }{ 1\ \mathrm{kg}^{0.75}/\left(\mathrm{m}^{0.75} \cdot \mathrm{s}^{1.5}\right) } \right) \\
>     &= \left(48{\color{gray}{.47}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.61}}}\right)\ \frac{\mathrm{Pa}}{\mathrm{m}}
> \end{aligned}
> $$
>
> where ${\left.\frac{\mathrm{dp}}{\mathrm{dz}}\right|}_ {g}$ is the frictional pressure gradient (a pressure drop per length); $m''_ {g}$ is the mass flux of that phase alone: $m_{\mathrm{flux}}\thinspace (1 - X)$ of the liquid, $m_{\mathrm{flux}}\thinspace X$ of the vapor; $\mu_{g}$ is the viscosity of that phase; and $\rho_{g}$ is the density of that phase. Call it twice, once for the liquid and once for the vapor, and join the two with `two_phase_friction_gradient`.
>
> Chisholm's parameter for the Lockhart-Martinelli method (Kim and Mudawar, 2012), for regimes = liquid turbulent, vapor turbulent:
>
> $$
> \begin{aligned}
>   C_{\mathrm{tt}} &=  20 
> \end{aligned}
> $$
>
> where $C_{\mathrm{tt}}$ is Chisholm's parameter, the interaction of the phases. Lockhart and Martinelli plotted the two-phase multiplier against $X^{2} = (\mathrm{d} p/\mathrm{d} z)_ {l}/(\mathrm{d} p/\mathrm{d} z)_ {v}$, the ratio of the gradients of each phase flowing alone in the tube; Chisholm fitted their four curves with $\phi_{l}^{2} = 1 + C/X + 1/X^{2}$, which is `two_phase_friction_gradient`. For air-water and similar flows near atmospheric pressure.
>
> Lockhart–Martinelli, two-phase friction (Kim and Mudawar, 2012):<sup>†</sup>
>
> $$
> \begin{aligned}
>   {\frac{\mathrm{dp}}{\mathrm{dz}}} &=  {\left.\frac{\mathrm{dp}}{\mathrm{dz}}\right|}_{l} +  C_{\mathrm{tt}}  \cdot  {\left( {\left.\frac{\mathrm{dp}}{\mathrm{dz}}\right|}_{l}  \cdot  {\left.\frac{\mathrm{dp}}{\mathrm{dz}}\right|}_{g} \right)}^{\frac{ 1 }{ 2 }}  + {\left.\frac{\mathrm{dp}}{\mathrm{dz}}\right|}_{g} \\
>     &= 206{\color{gray}{.04}}\ \frac{\mathrm{Pa}}{\mathrm{m}} +  20  \cdot  {\left( 206{\color{gray}{.04}}\ \frac{\mathrm{Pa}}{\mathrm{m}}  \cdot  48{\color{gray}{.47}}\ \frac{\mathrm{Pa}}{\mathrm{m}} \right)}^{\frac{ 1 }{ 2 }}  + 48{\color{gray}{.47}}\ \frac{\mathrm{Pa}}{\mathrm{m}} \\
>     &= \left(2{\color{#CC5F14}{2}}{\color{gray}{53}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 13}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 680_{\mathrm{corr}}}}}\right)\ \frac{\mathrm{Pa}}{\mathrm{m}}
> \end{aligned}
> $$
>
> where ${\frac{\mathrm{dp}}{\mathrm{dz}}}$ is the frictional pressure gradient (a pressure drop per length), ${\left.\frac{\mathrm{dp}}{\mathrm{dz}}\right|}_ {l}$ is the frictional pressure gradient of the liquid flowing alone, and ${\left.\frac{\mathrm{dp}}{\mathrm{dz}}\right|}_ {g}$ is the frictional pressure gradient of the vapor flowing alone. The same as $(\mathrm{d} p/\mathrm{d} z)_ {l}\thinspace\phi_{l}^{2}$ with the multiplier $\phi_{l}^{2} = 1 + C/X_{\mathrm{LM}} + 1/X_{\mathrm{LM}}^{2}$, where $X_{\mathrm{LM}}$ is the Martinelli parameter, $X_{\mathrm{LM}}^{2} = \left(dp/dz\right)_ l/\left(dp/dz\right)_ v$.
>
> $$
> \begin{aligned}
>   X_{g} &=  \frac{ m''_{g} }{ m''_{l} + m''_{g} } \\
>     &= \frac{ 10\ \frac{\mathrm{kg}}{\left(\mathrm{m}^{2} \cdot \mathrm{s}\right)} }{ 600\ \frac{\mathrm{kg}}{\left(\mathrm{m}^{2} \cdot \mathrm{s}\right)} + 10\ \frac{\mathrm{kg}}{\left(\mathrm{m}^{2} \cdot \mathrm{s}\right)} } \\
>     &= 0.016393
> \end{aligned}
> $$
>
> Void fraction of a two-phase flow (Butterworth, 1975), for model = Lockhart-Martinelli:<sup>‡</sup>
>
> $$
> \begin{aligned}
>   \alpha_{g} &=  \frac{ 1 }{ 1 +    0.28  \cdot  {\left(\frac{  1 - X_{g}  }{ X_{g} }\right)}^{0.64}   \cdot  {\left(\frac{ \rho_{g} }{ \rho_{l} }\right)}^{0.36}   \cdot  {\left(\frac{ \mu_{l} }{ \mu_{g} }\right)}^{0.07}  } \\
>     &= \frac{ 1 }{ 1 +    0.28  \cdot  {\left(\frac{  1 - 0.016393  }{ 0.016393 }\right)}^{0.64}   \cdot  {\left(\frac{ 1.20{\color{gray}{46}}\ \frac{\mathrm{kg}_{\mathrm{a}}}{\mathrm{m}^{3}} }{ 998.20{\color{gray}{72}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}} }\right)}^{0.36}   \cdot  {\left(\frac{ 0.0010{\color{gray}{02}}\ \mathrm{Pa} \cdot \mathrm{s} }{ 1.8{\color{gray}{21}}\times 10^{-5}\ \mathrm{Pa} \cdot \mathrm{s} }\right)}^{0.07}  } \\
>     &= 0.688{\color{gray}{09}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00077}}}
> \end{aligned}
> $$
>
> where $\alpha_{g}$ is the void fraction: the share of the cross-section that's vapor, $X_{g}$ is the vapor mass fraction (quality), $\rho_{g}$ is the density of the vapor, $\rho_{l}$ is the density of the liquid, $\mu_{l}$ is the viscosity of the liquid, and $\mu_{g}$ is the viscosity of the vapor. The void fraction is far larger than the quality because the vapor is so much less dense: at a quality of 0.1 steam fills most of a tube. The homogeneous model takes both phases at one velocity and is the upper limit; the others let the vapor slip ahead of the liquid, which lowers it. Zivi's is the simplest of those, from minimizing the kinetic energy of annular flow.
>
> <hr width="25%" align="left">
>
> <small><sup>†</sup> Uncertainty of Lockhart–Martinelli, two-phase friction: ±30 % (Lienhard V and Lienhard IV, 2024, p. 520).</small><br>
> <small><sup>‡</sup> No published uncertainty was found for Void fraction of a two-phase flow.</small>
<!-- kj:end -->

Alone, the water would lose 206 Pa in each metre of pipe and the air 48 Pa. Together they lose about 2250 Pa, eleven times the water's own loss, though the air is under 2 percent of the mass flow. That little air fills over two thirds of the pipe, so the water is squeezed into the rest and driven along faster, under a rough and shifting surface. The 680 Pa/m of uncertainty is the 30 percent that the best two-phase friction correlations can claim.

## Where to go from here

- The heat transfer of the same flows, in boiling and in condensation: [Boiling and condensation](../../heat_transfer/theory/boiling-condensation.md).
- The single-phase friction that every two-phase method starts from: [Flow in pipes and ducts](pipe-flow.md).
- Heat transfer between a gas and the particles of a packed bed: [External forced convection](../../heat_transfer/theory/external-convection.md).
- The drag on one particle, and the speed at which it settles: [External flow: drag, lift and boundary layers](external-flow.md).
