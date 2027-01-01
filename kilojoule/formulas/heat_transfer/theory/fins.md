---
title: Fins
summary: Fins add surface to a wall to increase the heat it exchanges with a fluid. This page covers straight, pin and annular fins, their temperature, heat rate and efficiency, and whole finned surfaces.
builds_on: [fin-efficiency, thermal-resistance, fouriers-law, convection-coefficient]
---

# Fins

## More surface, at a price

Convection from a wall of area $A$ at $T_s$ to a fluid at $T_\infty$ is $q = hA(T_s - T_\infty)$. When the [convection coefficient](../../concepts/convection-coefficient.md) $h$ is low, as in a gas, and the wall can't run hotter, the only thing left to increase is the area. A fin does that. It's a strip, a pin or a disk of metal that stands out from the wall, which is why a finned wall is also called an extended surface.

![A fin of uniform cross section and length L on a wall at T_b, losing heat by convection from its sides to a fluid at T_inf](../figures/fin_uniform.svg)

The new area comes at a price. Heat reaches the fin's surface only by conduction along the fin, so the temperature falls from the base temperature $T_b$ toward the fluid's, and each part of the fin transfers less than the same area of wall would. Every formula on this page is about that contest between conduction along the fin and convection from its sides.

## One parameter, m

Take a fin of thermal conductivity $k$ whose cross section is the same all along it, with area $A_c$ and perimeter $P$. A slice of it receives heat by conduction from the base side, passes a little less on toward the tip, and loses the difference from its sides. That balance gives an equation for the temperature above the fluid's, $\theta = T - T_\infty$:

$$
\frac{d^2\theta}{dx^2} = m^2\theta \qquad m = \sqrt{\frac{hP}{kA_c}}
$$

Its solutions decay over a distance of about $1/m$, so the product $mL$ says what kind of fin this is. A small $mL$ means a short, thick or conductive fin that is nearly all at $T_b$. A large one means the far end is at the fluid's temperature and does nothing. The heat rate stops growing at $\sqrt{hPkA_c}\thinspace(T_b - T_\infty)$, and a fin reaches 99 percent of that at $mL = 2.65$.

## The tip, and the corrected length

The solution needs a condition at the tip: it convects like the sides, it's insulated, it's held at a known temperature, or it's so far away that it doesn't matter. Each gives its own formula for the temperature and the heat rate. The insulated tip gives the simplest, $q_f = \sqrt{hPkA_c}\thinspace(T_b - T_\infty)\tanh(mL)$. A real tip convects, and the usual shortcut is to use the insulated-tip formula with a slightly longer fin, whose extra side area stands for the tip: the corrected length, $L_c = L + t/2$ for a strip of thickness $t$ and $L + D/4$ for a pin of diameter $D$.

## Efficiency, for any shape

Fins are often tapered to save metal, and the fins on a tube are disks. Their cross section changes along the length, and their temperature profiles are no longer simple exponentials. The [fin efficiency](../../concepts/fin-efficiency.md) $\eta_f$ puts each solution into one number: the fin's heat rate over that of an ideal fin of the same shape whose whole surface $A_f$ is at $T_b$. Then, for any fin, $q_f = \eta_f h A_f (T_b - T_\infty)$.

![Fin profiles: a straight fin of rectangular, triangular or parabolic profile, an annular fin on a tube, and a pin fin](../figures/fin_profiles.svg)

The fin effectiveness is a different measure: the fin's heat rate over that of the bare patch of wall it covers. It says whether the fin is worth having, and it should be well above 1.

## A whole finned surface

A heat sink or a finned tube has many fins, with bare wall showing between them. The bare wall works at full strength and the fins at $\eta_f$, so the whole area $A_t$ has an overall surface efficiency $\eta_o = 1 - (N A_f/A_t)(1 - \eta_f)$ for $N$ fins. The finned surface is then one [thermal resistance](../../concepts/thermal-resistance.md), $1/(\eta_o h A_t)$, from the base to the fluid, ready for a circuit with the wall behind it and the [contact resistance](../../concepts/contact-resistance.md) of fins that are pressed or glued on.

## Choosing a formula

| You want | Start with | Also |
|---|---|---|
| The heat rate or temperature of a strip or pin of uniform cross section | [Fin heat rate](../fin_heat_rate.toml), [Fin temperature](../fin_temperature.toml) | [Fin parameter](../fin_parameter.toml), [Corrected fin length](../corrected_fin_length.toml) |
| The heat rate of a tapered or annular fin | [Fin efficiency](../fin_efficiency.toml), [Fin surface area](../fin_surface_area.toml), then [Fin heat rate from its efficiency](../fin_heat_rate_from_efficiency.toml) | [Fin volume](../fin_volume.toml) |
| The temperature along an annular fin | [Annular fin temperature](../annular_fin_temperature.toml) | [Annular fin heat rate](../annular_fin_heat_rate.toml) |
| To know whether a fin is worth adding | [Fin effectiveness](../fin_effectiveness.toml) | [of an infinitely long fin](../infinite_fin_effectiveness.toml) |
| A fin as a resistance in a circuit | [Fin resistance](../fin_resistance.toml) | [from its efficiency](../fin_resistance_from_efficiency.toml) |
| A surface with many fins | [Finned surface area](../finned_surface_area.toml), [Overall surface efficiency](../overall_surface_efficiency.toml), [Fin array resistance](../fin_array_resistance.toml) | [fins with a contact resistance](../overall_surface_efficiency_contact.toml) |
| The coefficient between the plates of a heat sink | [Plate-fin heat sink, forced convection](../teertstra_heat_sink.toml) | |

All of these take the fin's temperature to be uniform across its thickness, which needs $ht/k$ to be small. The corrected length needs the same, and the formulas that use it check that $ht/k$ is no more than 0.0625. They also take one $h$ over the whole fin, and $h$ itself comes from a convection correlation. It falls when fins are packed closely, so more fins aren't always better. For a fin of uniform thickness, the efficiency and the surface area both include the tip through the corrected length, so take both from the same pair of formulas.

## Example: a heat sink

An aluminum heat sink has a base 100 mm square with 16 straight fins across it, each 1.5 mm thick, 30 mm long and as wide as the base. A fan blows air at 25 °C between the fins, and the convection coefficient is 40 W/m²·K on the fins and on the base between them. The base is at 80 °C. How much heat does the sink remove, and how does that compare with the bare base?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("heat transfer", T="degC")
-->

```python
alloy = kj.solid.Properties("aluminum 6061-T6")
W_b = Quantity(100, "mm")
w_f = Quantity(100, "mm")
L_f = Quantity(30, "mm")
t_f = Quantity(1.5, "mm")
N_f = 16
T_b = Quantity(80, "degC")
T_inf = Quantity(25, "degC")
h_bar = Quantity(40, "W/m^2/K")
```

The fins are strips of uniform thickness, so one fin's parameter $m$, its efficiency and its area come first. The area of all the fins and of the base left bare between them then gives the overall efficiency and the resistance of the whole surface.

```python
%%kilojoule
k_al = alloy.k(T_b)
m_f = kj.formulas.fin_parameter(h=h_bar, P=2*(w_f + t_f), k=k_al, A_c=w_f*t_f).to("1/m")
eta_f = kj.formulas.fin_efficiency(m=m_f, L=L_f, t=t_f, profile="straight rectangular")
A_f = kj.formulas.fin_surface_area(w=w_f, L=L_f, t=t_f, profile="straight rectangular").to("cm^2")
A_b = (w_f*(W_b - N_f*t_f)).to("cm^2")
A_t = kj.formulas.finned_surface_area(N=N_f, A_f=A_f, A_b=A_b).to("cm^2")
eta_o = kj.formulas.overall_surface_efficiency(A_f=N_f*A_f, A=A_t, eta_f=eta_f)
R_to = kj.formulas.fin_array_resistance(eta_o=eta_o, h=h_bar, A_t=A_t).to("K/W")
q_t = kj.formulas.resistance_heat_rate(T_1=T_b, T_2=T_inf, R_tot=R_to).to("W")
q_bare = (h_bar*w_f*W_b*(T_b - T_inf)).to("W")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   k_{\mathrm{al}} &=  \underset{ \mathrm{alloy} }{ k }\left( T_{b} \right)  = \underset{ \mathrm{alloy} }{ k }\left( 80\ \mathrm{{}^{\circ}C} \right) = \left(16{\color{gray}{2.3}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 6.5}}}\right)\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}
> \end{aligned}
> $$
>
> Fin parameter:
>
> $$
> \begin{aligned}
>   m_{f} &=  \sqrt{\frac{  \overline{h}  \cdot   2  \cdot  \left( w_{f} + t_{f} \right)   }{  k_{\mathrm{al}}  \cdot   w_{f}  \cdot  t_{f}   }} \\
>     &= \sqrt{\frac{  40\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}  \cdot   2  \cdot  \left( 100\ \mathrm{mm} + 1.5\ \mathrm{mm} \right)   }{  16{\color{gray}{2.3}}\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}  \cdot   100\ \mathrm{mm}  \cdot  1.5\ \mathrm{mm}   } \cdot \left( \frac{ 1000\ \mathrm{mm} }{ 1\ \mathrm{m} } \right)} \\
>     &= \left(18{\color{gray}{.27}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.50}}}\right)\ \frac{1}{\mathrm{m}}
> \end{aligned}
> $$
>
> where $\overline{h}$ is the convection coefficient and $k_{\mathrm{al}}$ is the thermal conductivity of the fin. For a thin straight fin of thickness $t$ and width $w$, $P \approx 2w$ and $A_{c} = w\thinspace t$, so $m = \sqrt{2\thinspace h/(k\thinspace t)}$; for a pin fin of diameter $D$, $m = \sqrt{4\thinspace h/(k\thinspace D)}$.
>
> Fin efficiency (Gardner, 1945; NACA Report 158, 1922), for profile = straight rectangular:
>
> $$
> \begin{aligned}
>   \eta_{f} &=  \frac{ \mathrm{ tanh }\left(  m_{f}  \cdot  \left( L_{f} + \frac{ t_{f} }{ 2 } \right)  \right) }{  m_{f}  \cdot  \left( L_{f} + \frac{ t_{f} }{ 2 } \right)  } \\
>     &= \frac{ \mathrm{ tanh }\left(  18{\color{gray}{.27}}\ \frac{1}{\mathrm{m}}  \cdot  \left( 30\ \mathrm{mm} + \frac{ 1.5\ \mathrm{mm} }{ 2 } \right)  \right) }{  18{\color{gray}{.27}}\ \frac{1}{\mathrm{m}}  \cdot  \left( 30\ \mathrm{mm} + \frac{ 1.5\ \mathrm{mm} }{ 2 } \right)  } \cdot \left( \frac{ 1000\ \mathrm{mm} }{ 1\ \mathrm{m} } \right) \\
>     &= 0.90{\color{gray}{66}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0044}}}
> \end{aligned}
> $$
>
> where $t_{f}$ is the thickness of the fin (at its base) and $L_{f}$ is the length of the fin. A rectangular profile (uniform thickness or diameter) includes tip convection through its corrected length $L_{c}$ (or radius $r_{2c}$); the triangular and parabolic profiles end in a point.
>
> Fin surface area, for profile = straight rectangular:
>
> $$
> \begin{aligned}
>   A_{f} &=    2  \cdot  w_{f}   \cdot  \left( L_{f} + \frac{ t_{f} }{ 2 } \right) \\
>     &= 2  \cdot  100\ \mathrm{mm}   \cdot  \left( 30\ \mathrm{mm} + \frac{ 1.5\ \mathrm{mm} }{ 2 } \right) \cdot \left( \frac{ 1\ \mathrm{cm}^{2} }{ 100\ \mathrm{mm}^{2} } \right) \\
>     &= \left(61.5{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\right)\ \mathrm{cm}^{2}
> \end{aligned}
> $$
>
> where $A_{f}$ is the surface area of the fin and $w_{f}$ is the width of the straight fin. A rectangular profile's area includes its tip through the corrected length $L_{c}$ (or radius $r_{2c}$), to go with `fin_efficiency`.
>
> $$
> \begin{aligned}
>   A_{b} &=   w_{f}  \cdot  \left(  W_{b} -  N_{f}  \cdot  t_{f}   \right) \\
>     &= 100\ \mathrm{mm}  \cdot  \left(  100\ \mathrm{mm} -   16   \cdot  1.5\ \mathrm{mm}   \right) \cdot \left( \frac{ 1\ \mathrm{cm}^{2} }{ 100\ \mathrm{mm}^{2} } \right) \\
>     &= \left(76{\color{gray}{.00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.91}}}\right)\ \mathrm{cm}^{2}
> \end{aligned}
> $$
>
> Finned surface area:
>
> $$
> \begin{aligned}
>   A_{t} &=   N_{f}  \cdot  A_{f}  + A_{b} \\
>     &=   16   \cdot  61.5\ \mathrm{cm}^{2}  + 76{\color{gray}{.00}}\ \mathrm{cm}^{2} \\
>     &= 1060.0\ \mathrm{cm}^{2}
> \end{aligned}
> $$
>
> where $A_{t}$ is the total surface area, fins and exposed base; $N_{f}$ is the number of fins; $A_{f}$ is the surface area of one fin; and $A_{b}$ is the area of the exposed base (the prime surface).
>
> Overall surface efficiency:
>
> $$
> \begin{aligned}
>   \eta_{o} &=   1 -  \frac{  N_{f}  \cdot  A_{f}  }{ A_{t} }  \cdot  \left(  1 - \eta_{f}  \right) \\
>     &=  1 -  \frac{   16   \cdot  61.5\ \mathrm{cm}^{2}  }{ 1060.0\ \mathrm{cm}^{2} }  \cdot  \left(  1 - 0.90{\color{gray}{66}}  \right) \\
>     &= 0.91{\color{gray}{33}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0041}}}
> \end{aligned}
> $$
>
> $A$ is the whole area, fins plus exposed base, and $A_{f}$ the area of all the fins. $q = \eta_{o}\thinspace h\thinspace A\thinspace (T_{b} - T_{\infty})$.
>
> Fin array resistance:
>
> $$
> \begin{aligned}
>   R_{\mathrm{to}} &=  \frac{ 1 }{   \eta_{o}  \cdot  \overline{h}   \cdot  A_{t}  } \\
>     &= \frac{ 1 }{   0.91{\color{gray}{33}}  \cdot  40\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}   \cdot  1060.0\ \mathrm{cm}^{2}  } \cdot \left( \frac{ 10000\ \mathrm{cm}^{2} }{ 1\ \mathrm{m}^{2} } \right) \\
>     &= \left(0.25{\color{gray}{82}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0011}}}\right)\ \frac{\mathrm{K}}{\mathrm{W}}
> \end{aligned}
> $$
>
> where $R_{\mathrm{to}}$ is the thermal resistance of the finned surface. With fins attached with a contact resistance, use their overall surface efficiency $\eta_{o}(c)$ as $\eta_{o}$.
>
> Heat rate across a thermal resistance:
>
> $$
> \begin{aligned}
>   q_{t} &=  \frac{  T_{b} - T_{\infty}  }{ R_{\mathrm{to}} } \\
>     &= \frac{  80\ \mathrm{{}^{\circ}C} - 25\ \mathrm{{}^{\circ}C}  }{ 0.25{\color{gray}{82}}\ \frac{\mathrm{K}}{\mathrm{W}} } \\
>     &= \left(212{\color{gray}{.98}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.95}}}\right)\ \mathrm{W}
> \end{aligned}
> $$
>
> where $q_{t}$ is the heat rate from $T_{1}$ to $T_{2}$, $T_{b}$ is the temperature at one end of the resistance, $T_{\infty}$ is the temperature at the other end, and $R_{\mathrm{to}}$ is the total thermal resistance between them. For resistances in series $R_\mathrm{tot}$ is their sum; for a wall with fluids on both sides, $T_{1}$ and $T_{2}$ are the fluid temperatures. $1/R_\mathrm{tot} = U\thinspace A$.
>
> $$
> \begin{aligned}
>   q_{\mathrm{bare}} &=     \overline{h}  \cdot  w_{f}   \cdot  W_{b}   \cdot  \left(  T_{b} - T_{\infty}  \right) \\
>     &= 40\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}^{2}\right)}  \cdot  100\ \mathrm{mm}   \cdot  100\ \mathrm{mm}   \cdot  \left(  80\ \mathrm{{}^{\circ}C} - 25\ \mathrm{{}^{\circ}C}  \right) \cdot \left( \frac{ 1\ \mathrm{m}^{2} }{ 10^{6}\ \mathrm{mm}^{2} } \right) \\
>     &= 22.0\ \mathrm{W}
> \end{aligned}
> $$
<!-- kj:end -->

The sink removes 213 W, nearly ten times the 22 W the bare base would. The finned surface has 10.6 times the area of the base, and it works at 91 percent of full strength: $m L_c$ is only 0.56, so each fin stays close to the base temperature along its whole length. The comparison takes the same coefficient with and without fins. In a real sink the air slows and warms between closely spaced fins, and the coefficient should come from a correlation for the channels, such as the one for a [plate-fin heat sink](../teertstra_heat_sink.toml).

## Where to go from here

- The circuits a finned surface goes into: [Steady conduction](steady-conduction.md).
- Where the convection coefficient on the fins comes from: [External forced convection](external-convection.md) and [Free and mixed convection](free-convection.md).
- Finned tubes and the overall surface efficiency at work: [Heat exchangers](heat-exchangers.md).
