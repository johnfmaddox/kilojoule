---
title: Heat transfer
summary: How fast heat flows when there is a temperature difference, and what temperatures result. Heat moves by conduction, convection and radiation, each with its own rate equation, and an energy balance ties the three together.
builds_on: [modes-of-heat-transfer, conservation-of-energy, heat-rate-and-heat-flux, steady-state, thermal-resistance, dimensionless-groups, laws-models-and-correlations]
---

# Heat transfer

## What the subject is for

Thermodynamics says how much heat a process needs, from the states at its two ends. It doesn't say how long the process takes, or how large a surface it takes to pass that heat. Heat transfer does. It relates a [heat rate](../../concepts/heat-rate-and-heat-flux.md), in watts, to the temperature difference that drives it.

Its questions come in two kinds. Given the sizes and the temperatures, how fast does heat flow? Or given the heat rate that's wanted, how much surface, insulation or flow does it take? Both are answered with the same few equations, solved for different unknowns.

## Three modes

![The three rate laws: conduction through a solid, convection from a surface to a fluid, and radiation between a surface and its surroundings](../figures/rate_laws.svg)

Heat has [three ways to move](../../concepts/modes-of-heat-transfer.md), and each has a rate equation. Conduction carries it through matter that stays in place, at a rate that [Fourier's law](../../concepts/fouriers-law.md) gives from the temperature gradient and the material's conductivity. Convection carries it between a surface and a fluid flowing past, at a rate written with a [convection coefficient](../../concepts/convection-coefficient.md). Radiation carries it as electromagnetic waves between surfaces that can see each other, at a rate that goes as the fourth power of the absolute temperature, by the [Stefan–Boltzmann law](../../concepts/blackbody.md).

## The energy balance

A rate equation alone seldom answers a question, because it has a temperature in it that isn't known yet, usually a surface's. The missing equation is an [energy balance](../../concepts/conservation-of-energy.md). At a surface, the heat that arrives by one mode leaves by the others. For a whole body, what comes in, less what goes out, is what the body stores: nothing at a [steady state](../../concepts/steady-state.md), and a change in its temperature otherwise.

So every problem has the same shape. Choose the system, write its balance, fill in each term from a rate equation, and solve. Where the rate equations are linear in temperature, the balance can be drawn as a circuit of [thermal resistances](../../concepts/thermal-resistance.md).

## Where the numbers come from

Conductivity and emissivity are properties, looked up for a material or a surface. The convection coefficient isn't one: it depends on the flow, and it comes from a correlation among [dimensionless groups](../../concepts/dimensionless-groups.md). That sets the two halves of the subject apart. The conduction and radiation formulas are mostly [laws and models](../../concepts/laws-models-and-correlations.md), worked out from first principles and as good as their assumptions. The convection formulas are mostly correlations, fits to measurements, good to 10 to 40 percent inside a stated range.

## The topics, in reading order

| | Topic | What it adds |
|---|---|---|
| 1 | [Steady conduction](steady-conduction.md) | Fourier's law in walls, the thermal resistance and the circuit, which every later topic uses |
| 2 | [Fins](fins.md) | conduction along a surface while convection cools it |
| 3 | [Conduction in two and three dimensions](multidimensional-conduction.md) | shape factors, spreading resistance and finite-difference nodes |
| 4 | [Transient conduction](transient-conduction.md) | storage: temperatures that change with time |
| 5 | [Convection basics](convection-basics.md) | the convection coefficient and the groups its correlations are written in |
| 6 | [External forced convection](external-convection.md) | flow over plates, cylinders, spheres and tube banks |
| 7 | [Internal forced convection](internal-convection.md) | flow in tubes and ducts |
| 8 | [Free and mixed convection](free-convection.md) | flow that the heating itself drives |
| 9 | [Boiling and condensation](boiling-condensation.md) | convection with a change of phase |
| 10 | [Heat exchangers](heat-exchangers.md) | two streams and the wall between them, as one device |
| 11 | [Radiation](radiation.md) | emission, view factors and enclosures |
| 12 | [Heat pipes and thermoelectric modules](heat-pipes-thermoelectrics.md) | two devices that move heat in ways of their own |

Steady conduction comes first, and Convection basics before the other convection topics. Heat exchangers draw on the resistances of the first topic and on the convection topics. Radiation stands apart and can be read at any point after the first topic.

## What to know first

The subject rests on the energy balance, so it helps to have met the balances of a closed system and of a steady flow in [Thermodynamics](../../thermo/theory/index.md), along with properties such as the specific heat. The convection topics lean on [Fluid mechanics](../../fluids/theory/index.md) for boundary layers and the flow in pipes. The mathematics is mostly algebra, with some calculus where a temperature varies in space or in time.

## Example: a brick wall on a winter night

The inside face of a brick wall 200 mm thick is at 15 °C. Outside, the air and the surroundings are at −5 °C, and the wind gives a convection coefficient of 10 W/m²·K. How cold is the outside face, and how much heat does each square metre of the wall lose?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("heat transfer", T="degC")
-->

```python
k_brick = kj.solid.Properties("clay brick").k(T=Quantity(5, "degC"))
epsilon = kj.solid.Surface("clay brick").emissivity()
A = Quantity(1, "m^2")
L = Quantity(200, "mm")
T_i = Quantity(15, "degC")
T_inf = Quantity(-5, "degC")
T_sur = Quantity(-5, "degC")
h_o = Quantity(10, "W/m^2/K")
```

The temperature of the outside face, $T_s$, is the unknown. Conduction brings heat to that face, and convection and radiation take it away, so the balance on the face has one rate equation on its left and two on its right. Radiation makes it a quartic in $T_s$, and kiloJoule's solver finds the root. The lines after it give each mode's share.

```python
%%kilojoule --solve
kj.formulas.wall_conduction_heat_rate(k=k_brick, A=A, L=L, T_1=T_i, T_2=T_s, geometry="plane wall") == (
    kj.formulas.newton_cooling(h=h_o, A_s=A, T_s=T_s, T_inf=T_inf)
    + kj.formulas.small_surface_radiation_exchange(epsilon=epsilon, A_s=A, T_s=T_s, T_sur=T_sur))   #[show=s]
q_cond = kj.formulas.wall_conduction_heat_rate(k=k_brick, A=A, L=L, T_1=T_i, T_2=T_s, geometry="plane wall")
q_conv = kj.formulas.newton_cooling(h=h_o, A_s=A, T_s=T_s, T_inf=T_inf)
q_rad = q_cond - q_conv
```

<!-- kj:output -->
> [!example] Output
>
> Wall conduction heat rate (Carslaw and Jaeger, 1959), for geometry = plane wall, Newton's law of cooling and Radiation exchange with large surroundings (Siegel and Howell, 1968):
>
> $$
> \begin{aligned}
>   \frac{   k_{\mathrm{brick}}  \cdot  A   \cdot  \left(  T_{i} - T_{s}  \right)  }{ L } &=   h_{o}  \cdot  A   \cdot  \left(  T_{s} - T_{\infty}  \right)  +    \epsilon  \cdot  A   \cdot  \sigma   \cdot  \left(  {T_{s}}^{4} - {T_{\mathrm{sur}}}^{4}  \right) 
> \end{aligned}
> $$
>
> Wall conduction heat rate: $k_{\mathrm{brick}}$ is the thermal conductivity; $A$ is the area of a plane wall, normal to the heat flow; $T_{i}$ is the temperature of surface 1 (the inner surface); $T_{s}$ is the temperature of surface 2 (the outer surface); and $L$ is the thickness of a plane wall; length of a cylindrical wall. $q$ is positive from surface 1 to surface 2 (from $r_{1}$ to $r_{2}$ for a cylinder or sphere).
>
> Newton's law of cooling: $h_{o}$ is the convection heat transfer coefficient, $A$ is the surface area, $T_{s}$ is the surface temperature, and $T_{\infty}$ is the fluid temperature. $h$ is the average coefficient over $A_{s}$; $q$ is positive from the surface to the fluid.
>
> Radiation exchange with large surroundings: $\epsilon$ is the emissivity of the surface and $T_{\mathrm{sur}}$ is the temperature of the surroundings. With convection too, $q = h\thinspace A_{s}\thinspace (T_{s} - T_{\infty}) + q_{\mathrm{rad}}$. `radiation_coefficient` writes $q_{\mathrm{rad}}$ as $h_{r}\thinspace A_{s}\thinspace (T_{s} - T_{\mathrm{sur}})$.
>
> **Solved** line 2 for $T_{s}$, numerically:
>
> $$
> \begin{aligned}
>   T_{s} &= -0{\color{gray}{.95}}\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> Wall conduction heat rate (Carslaw and Jaeger, 1959), for geometry = plane wall, Newton's law of cooling and Radiation exchange with large surroundings (Siegel and Howell, 1968):
>
> $$
> \begin{aligned}
>   \frac{   k_{\mathrm{brick}}  \cdot  A   \cdot  \left(  T_{i} - T_{s}  \right)  }{ L } &=   h_{o}  \cdot  A   \cdot  \left(  T_{s} - T_{\infty}  \right)  +    \epsilon  \cdot  A   \cdot  \sigma   \cdot  \left(  {T_{s}}^{4} - {T_{\mathrm{sur}}}^{4}  \right) 
> \end{aligned}
> $$
>
> Wall conduction heat rate: $k_{\mathrm{brick}}$ is the thermal conductivity; $A$ is the area of a plane wall, normal to the heat flow; $T_{i}$ is the temperature of surface 1 (the inner surface); $T_{s}$ is the temperature of surface 2 (the outer surface); and $L$ is the thickness of a plane wall; length of a cylindrical wall. $q$ is positive from surface 1 to surface 2 (from $r_{1}$ to $r_{2}$ for a cylinder or sphere).
>
> Newton's law of cooling: $h_{o}$ is the convection heat transfer coefficient, $A$ is the surface area, $T_{s}$ is the surface temperature, and $T_{\infty}$ is the fluid temperature. $h$ is the average coefficient over $A_{s}$; $q$ is positive from the surface to the fluid.
>
> Radiation exchange with large surroundings: $\epsilon$ is the emissivity of the surface and $T_{\mathrm{sur}}$ is the temperature of the surroundings. With convection too, $q = h\thinspace A_{s}\thinspace (T_{s} - T_{\infty}) + q_{\mathrm{rad}}$. `radiation_coefficient` writes $q_{\mathrm{rad}}$ as $h_{r}\thinspace A_{s}\thinspace (T_{s} - T_{\mathrm{sur}})$.
>
> Wall conduction heat rate (Carslaw and Jaeger, 1959), for geometry = plane wall:
>
> $$
> \begin{aligned}
>   q_{\mathrm{cond}} &=  \frac{   k_{\mathrm{brick}}  \cdot  A   \cdot  \left(  T_{i} - T_{s}  \right)  }{ L } \\
>     &= \frac{   0.7{\color{gray}{20}}\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}  \cdot  1\ \mathrm{m}^{2}   \cdot  \left(  15\ \mathrm{{}^{\circ}C} - \left( -0{\color{gray}{.95}}\ \mathrm{{}^{\circ}C} \right)  \right)  }{ 200\ \mathrm{mm} } \cdot \left( \frac{ 1000\ \mathrm{mm} }{ 1\ \mathrm{m} } \right) \\
>     &= \left(5{\color{gray}{7.4}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 4.6}}}\right)\ \mathrm{W}
> \end{aligned}
> $$
>
> where $q_{\mathrm{cond}}$ is the heat rate through the wall. $q$ is positive from surface 1 to surface 2 (from $r_{1}$ to $r_{2}$ for a cylinder or sphere).
>
> Newton's law of cooling:
>
> $$
> \begin{aligned}
>   q_{\mathrm{conv}} &=    h_{o}  \cdot  A   \cdot  \left(  T_{s} - T_{\infty}  \right) \\
>     &=   10\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}  \cdot  1\ \mathrm{m}^{2}   \cdot  \left(  -0{\color{gray}{.95}}\ \mathrm{{}^{\circ}C} - \left( -5\ \mathrm{{}^{\circ}C} \right)  \right) \\
>     &= \left(4{\color{gray}{0.5}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 3.3}}}\right)\ \mathrm{W}
> \end{aligned}
> $$
>
> where $q_{\mathrm{conv}}$ is the heat transfer rate. $h$ is the average coefficient over $A_{s}$; $q$ is positive from the surface to the fluid.
>
> $$
> \begin{aligned}
>   q_{\mathrm{rad}} &=   q_{\mathrm{cond}} - q_{\mathrm{conv}} \\
>     &=  5{\color{gray}{7.4}}\ \mathrm{W} - 4{\color{gray}{0.5}}\ \mathrm{W} \\
>     &= \left(1{\color{gray}{6.9}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.5}}}\right)\ \mathrm{W}
> \end{aligned}
> $$
<!-- kj:end -->

The face settles just below freezing, 16 °C colder than the inside and 4 °C warmer than the air, because the brick resists the heat about four times as much as the outside surface does. Each square metre loses 57 W. Convection takes 40 W of that and radiation 17 W, nearly a third, from a wall nobody would call hot. The ± on each result comes mostly from the brick's conductivity, which is known to about 10 percent.

## Where to go from here

- The first topic, which the others build on: [Steady conduction](steady-conduction.md).
- [Mass transfer](../../mass_transfer/theory/index.md) uses the same equations with a concentration in place of the temperature.
- kiloJoule's guides for this subject: [Heat-transfer properties](../../../../docs/heat-transfer-properties.md), [Conduction on a grid](../../../../docs/conduction.md), [Heat exchangers](../../../../docs/exchangers.md) and [Radiation in an enclosure](../../../../docs/radiation.md).
