---
title: Boiling and condensation
summary: Heat transfer with a change of phase at a surface. Boiling in a pool and in a flow, the critical heat flux, and condensation in films and in drops, outside and inside tubes.
builds_on: [latent-heat, boiling-curve, nucleation-sites, flow-boiling, film-condensation, saturation-and-quality, convection-coefficient, jakob-number, surface-tension]
---

# Boiling and condensation

## Heat transfer with a change of phase

A liquid that boils at a hot surface, or a vapor that condenses on a cold one, exchanges its [latent heat](../../concepts/latent-heat.md) with the surface, and it does so at one temperature: the [saturation temperature](../../concepts/saturation-and-quality.md) $T_\mathrm{sat}$ for the pressure. Two things follow. The [convection coefficients](../../concepts/convection-coefficient.md) are the largest there are, thousands to tens of thousands of W/m²·K, because the change of phase happens right at the surface and a little fluid carries a great deal of energy. And the temperature difference that drives the heat is between the surface and saturation, not the temperature of the fluid far away:

$$
q''_s = h (T_s - T_\mathrm{sat})
$$

for boiling, and $h (T_\mathrm{sat} - T_s)$ for condensation. In a pool, or on a surface in still vapor, nothing outside drives the flow. The difference in density between liquid and vapor does, which is why $g (\rho_l - \rho_v)$ is in nearly every formula on this page, along with the [surface tension](../../concepts/surface-tension.md) $\sigma$ wherever bubbles form or drops hang.

## Boiling in a pool

In pool boiling the surface lies under liquid that is otherwise at rest. What happens depends on the excess temperature $\Delta T_e = T_s - T_\mathrm{sat}$, and the [boiling curve](../../concepts/boiling-curve.md) is the map.

![The boiling curve: heat flux against excess temperature, with the free convection, nucleate, transition and film boiling regimes](../figures/boiling_curve.svg)

In nucleate boiling, bubbles grow from [small cavities](../../concepts/nucleation-sites.md) in the surface and stir the liquid against it. The heat flux rises as about the cube of $\Delta T_e$, and it depends on the liquid and the surface's finish together, which Rohsenow's correlation takes as a measured coefficient $C_{s,f}$. At the critical heat flux, so much vapor is leaving that liquid can't reach the surface: a limit that belongs to the fluid and hardly to the surface. Beyond it is film boiling, where a film of vapor covers the surface and heat crosses it by conduction and, from a very hot surface, by radiation.

Above a large horizontal plate, that film lies under the liquid: a heavy fluid on top of a light one, which is unstable. Gravity pulls the liquid down through the vapor and surface tension holds the surface between them flat, so only long waves grow. This is the Taylor instability. The scale of the waves is the [capillary length](../../concepts/surface-tension.md) $\ell$, and the fastest to grow has the [wavelength](../../fluids/taylor_wavelength.toml) $\lambda$:

$$
\ell = \sqrt{\frac{\sigma}{g (\rho_l - \rho_v)}} \qquad \lambda = 2 \pi \sqrt{3}\thinspace\ell
$$

![Film boiling above a horizontal plate: bubbles leave the vapor film a wavelength apart](../figures/film_boiling_plate.svg)

Bubbles leave from the crests of these waves, about a wavelength apart. For water at 1 atm $\ell$ is 2.5 mm, and the bubbles are about 27 mm apart. Vapor flows to them through the thin film in between, and the heat conducts across that film. So the coefficient depends on $\ell$ and not on the size of the plate.

## Where the bubbles start

A surface at the saturation temperature doesn't boil. [Surface tension](../../concepts/surface-tension.md) squeezes a small bubble, and the liquid has to be superheated for the vapor in it to push back. The start of a bubble is called [nucleation](../../concepts/nucleation.md), and the smaller the bubble is when it starts, the more superheat it takes: about 3 K in water at 1 atm for a radius of 10 μm, and 22 K for 1 μm ([cavity superheat](../cavity_superheat.toml)).

On a real surface bubbles start at [nucleation sites](../../concepts/nucleation-sites.md), pits and scratches that still held a little vapor when the liquid covered them. The radius that counts is that of the pit's mouth.

![Liquid flowing over three cavities in a surface: over a steep cone whose angle is smaller than the contact angle, the liquid traps vapor below it; in a wide cone, a liquid with a small contact angle runs to the bottom and drives the vapor out; and a reentrant cavity, a narrow neck that opens into a wider space, holds its vapor even where the liquid wets the surface](../../concepts/figures/vapor_in_cavities.svg)

A liquid that wets the surface well floods the wide pits, and boiling then starts late and suddenly. A reentrant cavity, narrower at its mouth than inside, keeps its vapor anyway, and tubes made for boiling are covered with them. This is why the finish of the surface matters so much in nucleate boiling, and why Rohsenow's coefficient has to be measured for each liquid and surface.

## Boiling in a flow

In a boiler tube or an evaporator the liquid is pumped through a heated tube and boils on the way: [flow boiling](../../concepts/flow-boiling.md). The regimes follow one another along the tube, from the first bubbles at the wall, through a film of liquid around a core of vapor, to drops carried in the vapor.

![A vertical tube heated evenly along its length, with the wall's and the fluid's temperature and the heat transfer coefficient plotted beside it: liquid alone, subcooled boiling, saturated boiling, a film that evaporates while the coefficient climbs, dryout where the coefficient falls and the wall's temperature jumps, drops in vapor, and vapor alone](../../concepts/figures/flow_boiling_regions.svg)

While the wall is wet, two mechanisms work together. Bubbles form at the wall, as in a pool. And the flow carries heat by forced convection, more strongly along the tube as the vapor, far less dense than the liquid, speeds the flow up. Each correlation has a part for nucleate boiling and a part for convection, both built on the coefficient the liquid would have flowing alone, and they differ in how they join the two. All of them follow the [quality](../../concepts/saturation-and-quality.md) $X$, the fraction of the mass flow that is vapor, and all hold only while the wall stays wet. At dryout the film is gone, the coefficient drops to that of a vapor, and the wall's temperature jumps. At a high heat flux the wall can lose its liquid much earlier, when the bubbles on it join into a layer of vapor: departure from nucleate boiling. [Two-phase flow](../../concepts/two-phase-flow.md) describes the flow itself.

## Condensation

A vapor condenses on a surface colder than $T_\mathrm{sat}$. Most often the liquid wets the surface and drains off it as a film: [film condensation](../../concepts/film-condensation.md). The heat released at the film's outer face must conduct through the film to the wall, so the coefficient is about $k_l/\delta$ for a film of thickness $\delta$, and it falls as the film thickens on its way down.

![Film condensation on a vertical plate: the film of condensate thickens as it runs down](../figures/film_condensation.svg)

Nusselt's analysis of a smooth laminar film gives the coefficient on a vertical plate and, with another constant, on a horizontal tube or a sphere. Lower down a tall surface the film ripples and then turns turbulent, and a film Reynolds number, built on the flow rate of condensate, says where. Inside a tube at high vapor velocity, the vapor's drag thins the film more than gravity does, and the formulas look like those of flow boiling. A liquid that doesn't wet the surface condenses in drops, with a coefficient about ten times higher.

Under a cold horizontal plate, the film has no slope to drain down. It hangs from the plate with the vapor below it, again a heavy fluid above a light one, and the same instability gathers it into drops, which grow until they fall.

![Condensation under a cold plate: drops hang and fall from a level one, and ridges run down a tilted one](../figures/condensation_under_plate.svg)

Nearly all the heat crosses the thin film between the drops, so here too the coefficient depends on the capillary length and not on the size of the plate. Under a plate tilted by a few degrees the condensate gathers into ridges, which carry it down the slope. Drops and ridges are closer together than the bubbles of film boiling: their measured spacing is 21 to 28 % more than that of the shortest waves that grow, $2 \pi \ell$.

## Choosing a formula

| The situation | Start with | Also |
|---|---|---|
| The superheat at which a cavity in the surface starts to make bubbles | [Cavity superheat](../cavity_superheat.toml) | for a [very small cavity](../small_cavity_superheat.toml), and the [sizes that are active](../active_cavity_radius.toml) under a thin warm layer |
| Where boiling starts in a channel | [Onset of nucleate boiling](../onset_of_nucleate_boiling.toml) | for water, [Bergles and Rohsenow](../onset_of_nucleate_boiling_water.toml) |
| Nucleate pool boiling: the heat flux from the surface temperature | [Rohsenow](../rohsenow_nucleate_boiling.toml) with its [surface-fluid coefficient](../rohsenow_surface_fluid_coefficient.toml) | [Cooper](../cooper_pool_boiling.toml), for a pair Rohsenow has no coefficient for |
| The most that nucleate boiling can carry | [Critical heat flux](../critical_heat_flux.toml) | on a [body of finite size](../critical_heat_flux_body.toml), on a [cylinder in cross flow](../lienhard_eichhorn.toml) |
| Film pool boiling | [Film boiling on a cylinder or sphere](../film_boiling.toml) | [with radiation](../film_boiling_radiation.toml), and its lower limit, the [minimum heat flux](../minimum_heat_flux.toml) |
| Film pool boiling above a large horizontal plate | [Film boiling, horizontal plate](../film_boiling_horizontal_plate.toml) | the [temperature difference at the minimum heat flux](../minimum_film_boiling_temperature_difference.toml), the [bubbles' diameter](../film_boiling_bubble_diameter.toml), the [Taylor wavelength](../../fluids/taylor_wavelength.toml) that spaces them |
| Boiling in a tube | [Kandlikar](../kandlikar_flow_boiling.toml) | [Chen](../chen_flow_boiling.toml), [Gungor and Winterton](../gungor_winterton.toml), [Shah](../shah_flow_boiling.toml), and [Kim and Mudawar](../kim_mudawar_flow_boiling.toml) for small channels |
| Condensation on a vertical plate or tube | [Nusselt](../nusselt_film_condensation.toml) for a smooth laminar film | for any film, [laminar to turbulent](../vertical_plate_condensation.toml), or the same [without iterating](../vertical_plate_condensation_p.toml) |
| Condensation on a horizontal tube or a sphere, or inside a tube at low vapor velocity | [Laminar film condensation](../radial_film_condensation.toml) | a [tier of tubes](../tube_tier_condensation.toml), a [tube with fins](../finned_tube_condensation_enhancement.toml) |
| Condensation inside a tube at high vapor velocity | [Dobson–Chato](../dobson_chato.toml) | [Shah](../shah_condensation.toml), and [Kim and Mudawar](../kim_mudawar_condensation.toml) for small channels |
| Condensation on the underside of a plate | [Under a horizontal plate](../condensation_under_horizontal_plate.toml) | [under a plate a few degrees from horizontal](../condensation_under_inclined_plate.toml) |
| Dropwise condensation of steam | [Dropwise condensation](../dropwise_condensation.toml) | |
| How fast vapor condenses | [Condensation rate](../condensation_rate.toml) with the [modified latent heat](../condensation_modified_latent_heat.toml) | |

For nucleate boiling and the critical heat flux, take the properties at the saturation temperature. For film boiling take the vapor's, and for film condensation the liquid's, at the film temperature $(T_\mathrm{sat} + T_s)/2$, with $h_{fg}$ at $T_\mathrm{sat}$. These correlations are rougher than those for a single phase: Rohsenow's heat flux can be off by a factor of 2. Always check a nucleate boiling result against the critical heat flux.

## Example: the base of a kettle

Water boils at 1 atm in an electric kettle. Its base is mechanically polished stainless steel, and the heater holds the wetted surface at 110 °C. What heat flux passes into the water, what convection coefficient is that, and how far is it below the critical heat flux?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("heat transfer", T="degC")
-->

```python
water = kj.realfluid.Properties("water")
p_atm = Quantity(1, "atm")
T_s = Quantity(110, "degC")
```

Boiling formulas take the properties of the saturated liquid and vapor: a quality `x` of 0 is the liquid and 1 the vapor. The latent heat is the difference of the two enthalpies.

```python
%%kilojoule
T_sat = water.T(p=p_atm, x=0)
h_fg = water.h(p=p_atm, x=1) - water.h(p=p_atm, x=0)
rho_l = water.rho(p=p_atm, x=0)
rho_v = water.rho(p=p_atm, x=1)
mu_l = water.mu(p=p_atm, x=0)
c_p_l = water.c_p(p=p_atm, x=0)
Pr_l = water.Pr(p=p_atm, x=0)
sigma = water.sigma(p=p_atm)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   T_{\mathrm{sat}} &=  \underset{ \mathrm{water} }{ T }\left( p = p_{\mathrm{atm}}, x = 0 \right)  = \underset{ \mathrm{water} }{ T }\left( p = 1\ \mathrm{atm}, x = 0 \right) = \left(99.97{\color{gray}{43}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0070}}}\right)\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h_{fg} &=   \underset{ \mathrm{water} }{ h }\left( p = p_{\mathrm{atm}}, x = 1 \right) - \underset{ \mathrm{water} }{ h }\left( p = p_{\mathrm{atm}}, x = 0 \right) \\
>     &=  \underset{ \mathrm{water} }{ h }\left( p = 1\ \mathrm{atm}, x = 1 \right) - \underset{ \mathrm{water} }{ h }\left( p = 1\ \mathrm{atm}, x = 0 \right) \\
>     &= \left(2.25{\color{gray}{65}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0045}}}\right)\times 10^{6}\ \frac{\mathrm{J}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \rho_{l} &=  \underset{ \mathrm{water} }{ \rho }\left( p = p_{\mathrm{atm}}, x = 0 \right)  = \underset{ \mathrm{water} }{ \rho }\left( p = 1\ \mathrm{atm}, x = 0 \right) = \left(958.3{\color{gray}{67}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.029}}}\right)\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \rho_{v} &=  \underset{ \mathrm{water} }{ \rho }\left( p = p_{\mathrm{atm}}, x = 1 \right)  = \underset{ \mathrm{water} }{ \rho }\left( p = 1\ \mathrm{atm}, x = 1 \right) = \left(0.597{\color{gray}{66}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00023}}}\right)\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mu_{l} &=  \underset{ \mathrm{water} }{ \mu }\left( p = p_{\mathrm{atm}}, x = 0 \right)  = \underset{ \mathrm{water} }{ \mu }\left( p = 1\ \mathrm{atm}, x = 0 \right) = \left(0.00028{\color{gray}{17}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0000028}}}\right)\ \mathrm{Pa} \cdot \mathrm{s}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   c_{p,l} &=  \underset{ \mathrm{water} }{ c_{p} }\left( p = p_{\mathrm{atm}}, x = 0 \right)  = \underset{ \mathrm{water} }{ c_{p} }\left( p = 1\ \mathrm{atm}, x = 0 \right) = \left(421{\color{gray}{5.6}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 4.2}}}\right)\ \frac{\mathrm{J}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{w}}\right)}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   Pr_{l} &=  \underset{ \mathrm{water} }{ Pr }\left( p = p_{\mathrm{atm}}, x = 0 \right)  = \underset{ \mathrm{water} }{ Pr }\left( p = 1\ \mathrm{atm}, x = 0 \right) = 1.7{\color{gray}{53}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.032}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \sigma &=  \underset{ \mathrm{water} }{ \sigma }\left( p = p_{\mathrm{atm}} \right)  = \underset{ \mathrm{water} }{ \sigma }\left( p = 1\ \mathrm{atm} \right) = \left(0.058{\color{gray}{93}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00022}}}\right)\ \frac{\mathrm{N}}{\mathrm{m}}
> \end{aligned}
> $$
<!-- kj:end -->

An excess temperature of 10 K is in the nucleate range, so Rohsenow's correlation gives the flux, and the critical heat flux of a large horizontal plate is the limit to compare it with.

```python
%%kilojoule
C_sf = kj.formulas.rohsenow_surface_fluid_coefficient(pair="water, stainless steel, mechanically polished")
q_pprime_s = kj.formulas.rohsenow_nucleate_boiling(mu_l=mu_l, h_fg=h_fg, rho_l=rho_l, rho_v=rho_v, sigma=sigma, c_pl=c_p_l, Delta_T_e=T_s - T_sat, C_sf=C_sf, Pr_l=Pr_l)
h_boil = (q_pprime_s/(T_s - T_sat)).to("W/m^2/K")
q_pprime_max = kj.formulas.critical_heat_flux(h_fg=h_fg, rho_v=rho_v, rho_l=rho_l, sigma=sigma, geometry="horizontal plate")
```

<!-- kj:output -->
> [!example] Output
>
> Rohsenow surface-fluid coefficient (Rohsenow, 1952; Vachon et al., 1968; Collier and Thome, 1996), for pair = water, stainless steel, mechanically polished:
>
> $$
> \begin{aligned}
>   C_{\mathrm{sf}} &=  0.0132 
> \end{aligned}
> $$
>
> where $C_{\mathrm{sf}}$ is the surface-fluid coefficient. Use $n = 1$ with water and $n = 1.7$ with the other liquids in `rohsenow_nucleate_boiling`.
>
> Rohsenow, nucleate pool boiling (Rohsenow, 1952):<sup>†</sup>
>
> $$
> \begin{aligned}
>   q''_{s} &=     \mu_{l}  \cdot  h_{fg}   \cdot  \sqrt{\frac{  g  \cdot  \left(  \rho_{l} - \rho_{v}  \right)  }{ \sigma }}   \cdot  {\left(\frac{  c_{p,l}  \cdot  \left(  T_{s} - T_{\mathrm{sat}}  \right)  }{   C_{\mathrm{sf}}  \cdot  h_{fg}   \cdot  {Pr_{l}}^{1}  }\right)}^{3} \\
>     &= 0.00028{\color{gray}{17}}\ \mathrm{Pa} \cdot \mathrm{s}  \cdot  2.25{\color{gray}{65}}\times 10^{6}\ \frac{\mathrm{J}}{\mathrm{kg}_{\mathrm{w}}}   \cdot  \sqrt{\frac{  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  \cdot  \left(  958.3{\color{gray}{67}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}} - 0.597{\color{gray}{66}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \right)  }{ 0.058{\color{gray}{93}}\ \frac{\mathrm{N}}{\mathrm{m}} }}   \cdot  {\left(\frac{  421{\color{gray}{5.6}}\ \frac{\mathrm{J}}{\left(\mathrm{K} \cdot \mathrm{kg}_{\mathrm{w}}\right)}  \cdot  \left(  110\ \mathrm{{}^{\circ}C} - 99.97{\color{gray}{43}}\ \mathrm{{}^{\circ}C}  \right)  }{   0.0132  \cdot  2.25{\color{gray}{65}}\times 10^{6}\ \frac{\mathrm{J}}{\mathrm{kg}_{\mathrm{w}}}   \cdot  {1.7{\color{gray}{53}}}^{1}  }\right)}^{3} \cdot \left( \frac{ 1\ \mathrm{W}/\mathrm{m}^{1.5} }{ 1\ \mathrm{J} \cdot \mathrm{Pa}/\left(\mathrm{kg}^{0.5} \cdot \mathrm{N}^{0.5}\right) } \right) \\
>     &= \left({\color{#CC5F14}{1.3}}{\color{gray}{45}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.067}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 1.3_{\mathrm{corr}}}}}\right)\times 10^{5}\ \frac{\mathrm{W}}{\mathrm{m}^{2}}
> \end{aligned}
> $$
>
> where $q''_ {s}$ is the surface heat flux, $\mu_{l}$ is the viscosity of the liquid, $h_{fg}$ is the latent heat of vaporization, $\rho_{l}$ is the density of the liquid, $\rho_{v}$ is the density of the vapor, $\sigma$ is the surface tension of the liquid-vapor interface, $c_{p,l}$ is the specific heat of the liquid, $Pr_{l}$ is the Prandtl number of the liquid, $n = 1$ (its default), and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). $\Delta T_e = T_{s} - T_{\mathrm{sat}}$ is the excess temperature. Properties of the liquid at $T_{\mathrm{sat}}$; $C_{s,f}$ and $n$ depend on the surface-fluid combination (`rohsenow_surface_fluid_coefficient`): $n = 1$ for water and 1.7 for other liquids.
>
> $$
> \begin{aligned}
>   h_{\mathrm{boil}} &=  \frac{ q''_{s} }{  T_{s} - T_{\mathrm{sat}}  } \\
>     &= \frac{ {\color{#CC5F14}{1.3}}{\color{gray}{45}}\times 10^{5}\ \frac{\mathrm{W}}{\mathrm{m}^{2}} }{  110\ \mathrm{{}^{\circ}C} - 99.97{\color{gray}{43}}\ \mathrm{{}^{\circ}C}  } \\
>     &= \left({\color{#CC5F14}{1.3}}{\color{gray}{42}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.066}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 1.3_{\mathrm{corr}}}}}\right)\times 10^{4}\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}
> \end{aligned}
> $$
>
> Critical heat flux, pool boiling (Kutateladze, 1948; Zuber, 1958; Lienhard, 1987):<sup>‡</sup>
>
> $$
> \begin{aligned}
>   q''_{\mathrm{max}} &=     0.149  \cdot  h_{fg}   \cdot  \rho_{v}   \cdot  {\left(\frac{   \sigma  \cdot  g   \cdot  \left(  \rho_{l} - \rho_{v}  \right)  }{ {\rho_{v}}^{2} }\right)}^{\frac{ 1 }{ 4 }} \\
>     &= 0.149  \cdot  2.25{\color{gray}{65}}\times 10^{6}\ \frac{\mathrm{J}}{\mathrm{kg}_{\mathrm{w}}}   \cdot  0.597{\color{gray}{66}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}   \cdot  {\left(\frac{   0.058{\color{gray}{93}}\ \frac{\mathrm{N}}{\mathrm{m}}  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}   \cdot  \left(  958.3{\color{gray}{67}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}} - 0.597{\color{gray}{66}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \right)  }{ {\left(0.597{\color{gray}{66}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}} \right)}^{2} }\right)}^{\frac{ 1 }{ 4 }} \cdot \left( \frac{ 1\ \mathrm{kg}^{0.25} \cdot \mathrm{m}^{0.25} \cdot \mathrm{s}^{0.5} \cdot \mathrm{W} }{ 1\ \mathrm{J} \cdot \mathrm{N}^{0.25} } \right) \\
>     &= \left(1{\color{#CC5F14}{.26}}{\color{gray}{07}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0028}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.25_{\mathrm{corr}}}}}\right)\times 10^{6}\ \frac{\mathrm{W}}{\mathrm{m}^{2}}
> \end{aligned}
> $$
>
> where $q''_ {\mathrm{max}}$ is the critical heat flux, $g = 9.80665\ \mathrm{m/s^{2}}$ (its default), and $C = 0.149$ for geometry = horizontal plate. Properties at $T_{\mathrm{sat}}$. $C = \pi/24 = 0.131$ for large horizontal cylinders, spheres and large finite heated surfaces, and 0.149 for large horizontal plates.
>
> <hr width="25%" align="left">
>
> <small><sup>†</sup> Uncertainty of Rohsenow, nucleate pool boiling: ±100 % (Lienhard V and Lienhard IV, 2024, p. 483).</small><br>
> <small><sup>‡</sup> Uncertainty of Critical heat flux, pool boiling: ±20 % (Lienhard V and Lienhard IV, 2024, p. 497).</small>
<!-- kj:end -->

Rohsenow's correlation gives about 135 kW/m², which is a convection coefficient of about 13 000 W/m²·K. Over a base 150 mm across, that flux is 2.4 kW, about what an electric kettle draws, and it's about a tenth of the critical heat flux, 1.26 MW/m². The orange ± is the correlation's own uncertainty, 100 percent, because the flux goes as the cube of the excess temperature: even at twice the value the kettle would be far from the limit.

## Where to go from here

- Condensers and evaporators, where one stream stays at one temperature: [Heat exchangers](heat-exchangers.md).
- Devices that carry heat by evaporating a liquid at one end and condensing it at the other: [Heat pipes and thermoelectric modules](heat-pipes-thermoelectrics.md).
- Flow driven by buoyancy with no change of phase, which a draining film resembles: [Free and mixed convection](free-convection.md).
- The pressure drop of a boiling or condensing flow: [Two-phase flow and porous media](../../fluids/theory/two-phase-porous.md) in fluid mechanics.
