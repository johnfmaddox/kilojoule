---
title: Fatigue
summary: Failure under loads that repeat, at stresses far below the strength under a steady load. How a stress cycle is described, the curve of stress against life, what a mean stress and a notch do, and how cycles of different sizes are added up.
builds_on: [fatigue, stress-concentration, strength-and-factor-of-safety]
---

# Fatigue

## Why repeated loads break parts

An axle turns under a steady load, and every point on its surface goes from tension to compression and back with each turn. After some millions of turns the axle breaks in two, though the stress in it was never near the yield strength. This is [fatigue](../../concepts/fatigue.md). It accounts for most failures of machine parts.

A fatigue failure has three stages. A crack starts at a point of high stress, nearly always on the surface and usually at a [stress concentration](../../concepts/stress-concentration.md). The crack grows a tiny step with each cycle. At last the remaining section can't carry the load and it breaks at once. There is no visible yielding first, so the break comes without warning.

The criteria for yielding don't apply. Fatigue has its own strengths, measured by its own tests.

## Describing a cycle

A steady stress is one number. A cycling stress needs two. Between its largest value $\sigma_{max}$ and its smallest $\sigma_{min}$, the part that alternates is the stress amplitude $\sigma_a$, half the range. The part that stays is the mean stress $\sigma_m$, the average of the two. Their ratio $R = \sigma_{min}/\sigma_{max}$ names the kind of cycle: $-1$ for a fully reversed one, as in the rotating axle, and 0 for a load that is applied and taken off.

![A stress that cycles between a largest and a smallest value, with its amplitude and its mean](../figures/stress_cycle.svg)

The amplitude does most of the damage. The mean stress changes how much of it the material can stand.

## Stress against life

Test a set of specimens under fully reversed stress, each at its own amplitude, and count the cycles to failure. Amplitude plotted against life, on logarithmic axes, is the S-N curve. Over most of its length it is close to a straight line, which Basquin's equation describes: a small drop in stress buys a large gain in life.

![A stress-life curve, falling along a straight line on logarithmic axes](../figures/sn_curve.svg)

For steels the curve flattens after about a million cycles. Below that level, the endurance limit $S_e$, a specimen lasts without limit. Aluminum and many other metals have no such level, and their fatigue strength is quoted at a stated life.

The endurance limit of a polished laboratory specimen is not that of a real part. A rough surface, a larger size, corrosion and a wish for high reliability each lower it, and the value used in design has to account for them.

## Mean stress

A tensile mean stress holds a crack open and shortens the life. A compressive one does the opposite, which is why shot peening, which leaves the surface in compression, helps.

Criteria for the effect are drawn on a diagram of amplitude against mean stress. Every one starts at the endurance limit when the mean is zero, and falls to zero amplitude at a strength. The Goodman line is straight to the ultimate strength, and is the usual, somewhat conservative, choice. The Gerber parabola follows test data for ductile metals more closely. The Soderberg line, drawn to the yield strength, is the most conservative.

![Stress amplitude against mean stress: the Goodman line, the Gerber parabola, the Soderberg line and the ASME ellipse](../figures/fatigue_diagram.svg)

## Notches

Cracks start at notches, so the local stress is what counts. But a material isn't as sensitive to a notch in fatigue as the full stress concentration factor $K_t$ would say, and less so when the notch is small and sharp. The fatigue notch factor $K_f$ is the part that applies: it lies between 1 and $K_t$, by the notch sensitivity $q$. It multiplies the stress amplitude.

## Cycles of different sizes, and short lives

Real loads aren't all one size. Miner's rule treats each block of cycles as using up a fraction of the life: the number of cycles applied at that amplitude over the number to failure at that amplitude. Failure is expected when the fractions add up to one. It ignores the order of the loads, and is a rough guide.

When the stress is high enough to yield the material in every cycle, lives are short, thousands of cycles and not millions, and strain describes the loading better than stress. The strain-life relation adds a plastic term to Basquin's elastic one.

## Choosing a formula

| The question | Formula |
|---|---|
| Amplitude, mean and ratio of a cycle | [Stress amplitude](../stress_amplitude.toml), [mean stress](../cycle_mean_stress.toml), [stress ratio](../stress_ratio.toml) |
| Amplitude a part survives for a number of cycles | [Basquin's equation](../basquin_equation.toml) |
| Factor of safety with a mean stress | [Fatigue factor of safety](../fatigue_safety_factor.toml), by Goodman, Gerber, Soderberg or the ASME ellipse |
| Fully reversed stress that does the same damage | [Equivalent fully reversed stress](../goodman_equivalent_stress.toml) |
| Effect of a notch | [Fatigue notch factor](../fatigue_notch_factor.toml), [notch sensitivity](../notch_sensitivity.toml) |
| Blocks of cycles at several amplitudes | [Miner's rule](../miner_rule.toml) |
| Short lives, with yielding in each cycle | [Strain-life relation](../coffin_manson.toml) |

The strengths in these formulas are for the part, not the specimen: lower the endurance limit for surface, size and the rest before using it. Apply $K_f$ to the amplitude. With a ductile material, check yielding on the first cycle as well, with $\sigma_{max}$ against the yield strength. Fatigue lives scatter by a factor of ten or more, so a calculated life is an estimate.

## Example: a bracket under a fluctuating load

At the critical point of a steel bracket the stress cycles between 40 MPa and 240 MPa. The steel has an ultimate strength of 600 MPa, and the endurance limit of the part, after allowing for its surface and size, is 200 MPa. Find the factor of safety against fatigue failure.

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
-->

```python
sigma_max = Quantity(240, "MPa")
sigma_min = Quantity(40, "MPa")
S_ut = Quantity(600, "MPa")
S_e = Quantity(200, "MPa")
```

Split the cycle into its amplitude and its mean, then apply a mean stress criterion. Goodman's and Gerber's are both shown.

```python
%%kilojoule
sigma_a = kj.formulas.stress_amplitude(sigma_max=sigma_max, sigma_min=sigma_min).to("MPa")
sigma_m = kj.formulas.cycle_mean_stress(sigma_max=sigma_max, sigma_min=sigma_min).to("MPa")
R = kj.formulas.stress_ratio(sigma_min=sigma_min, sigma_max=sigma_max)
n_Goodman = kj.formulas.fatigue_safety_factor(criterion="Goodman", sigma_a=sigma_a, sigma_m=sigma_m, S_e=S_e, S_ut=S_ut)
n_Gerber = kj.formulas.fatigue_safety_factor(criterion="Gerber", sigma_a=sigma_a, sigma_m=sigma_m, S_e=S_e, S_ut=S_ut)
```

<!-- kj:output -->
> [!example] Output
>
> Stress amplitude:
>
> $$
> \begin{aligned}
>   \sigma_{a} &=  \frac{  \sigma_{\mathrm{max}} - \sigma_{\mathrm{min}}  }{ 2 } \\
>     &= \frac{  240\ \mathrm{MPa} - 40\ \mathrm{MPa}  }{ 2 } \\
>     &= 100.0\ \mathrm{MPa}
> \end{aligned}
> $$
>
> where $\sigma_{\mathrm{max}}$ is the largest stress of the cycle and $\sigma_{\mathrm{min}}$ is the smallest stress of the cycle.
>
> Mean stress of a cycle:
>
> $$
> \begin{aligned}
>   \sigma_{m} &=  \frac{ \sigma_{\mathrm{max}} + \sigma_{\mathrm{min}} }{ 2 } \\
>     &= \frac{ 240\ \mathrm{MPa} + 40\ \mathrm{MPa} }{ 2 } \\
>     &= 140.0\ \mathrm{MPa}
> \end{aligned}
> $$
>
> where $\sigma_{m}$ is the mean stress. A mean stress in tension shortens the fatigue life at a given amplitude, and one in compression lengthens it.
>
> Stress ratio of a cycle:
>
> $$
> \begin{aligned}
>   R &=  \frac{ \sigma_{\mathrm{min}} }{ \sigma_{\mathrm{max}} } \\
>     &= \frac{ 40\ \mathrm{MPa} }{ 240\ \mathrm{MPa} } \\
>     &= 0.16667
> \end{aligned}
> $$
>
> where $R$ is the stress ratio. -1 for a fully reversed stress, as in a turning shaft in bending, and 0 for a stress that rises from zero and falls back.
>
> Fatigue factor of safety with a mean stress (Goodman, 1899; Gerber, 1874; Soderberg, 1930):
>
> $$
> \begin{aligned}
>   n_{\mathrm{Goodman}} &=  \mathrm{ \underset{ formulas }{ \verb!fatigue_safety_factor! } }\left( \mathrm{ criterion } = Goodman, \mathrm{ \verb!sigma_a! } = \sigma_{a}, \mathrm{ \verb!sigma_m! } = \sigma_{m}, \mathrm{ \verb!S_e! } = S_{e}, \mathrm{ \verb!S_ut! } = S_{\mathrm{ut}} \right)  = \mathrm{ \underset{ formulas }{ \verb!fatigue_safety_factor! } }\left( \mathrm{ criterion } = Goodman, \mathrm{ \verb!sigma_a! } = 100.0\ \mathrm{MPa}, \mathrm{ \verb!sigma_m! } = 140.0\ \mathrm{MPa}, \mathrm{ \verb!S_e! } = 200\ \mathrm{MPa}, \mathrm{ \verb!S_ut! } = 600\ \mathrm{MPa} \right) = 1.3636
> \end{aligned}
> $$
>
> where $n_{\mathrm{Goodman}}$ is the factor of safety; $S_{e}$ is the endurance limit of the part, or its fatigue strength at the life wanted; $S_{\mathrm{ut}}$ is the ultimate tensile strength; and $\frac{ 1 }{ n } = \frac{ \sigma_a }{ S_e } + \frac{ \sigma_m }{ S_{ut} }$ for criterion = Goodman. Each is a curve on the plot of amplitude against mean stress, from the endurance limit at no mean stress to a strength at no amplitude, and the factor scales both stresses out to it. Goodman's line is the usual choice for design; Gerber's parabola runs through the middle of test data for ductile metals; Soderberg's line also guards against yielding.
>
> Fatigue factor of safety with a mean stress (Goodman, 1899; Gerber, 1874; Soderberg, 1930):
>
> $$
> \begin{aligned}
>   n_{\mathrm{Gerber}} &=  \mathrm{ \underset{ formulas }{ \verb!fatigue_safety_factor! } }\left( \mathrm{ criterion } = Gerber, \mathrm{ \verb!sigma_a! } = \sigma_{a}, \mathrm{ \verb!sigma_m! } = \sigma_{m}, \mathrm{ \verb!S_e! } = S_{e}, \mathrm{ \verb!S_ut! } = S_{\mathrm{ut}} \right)  = \mathrm{ \underset{ formulas }{ \verb!fatigue_safety_factor! } }\left( \mathrm{ criterion } = Gerber, \mathrm{ \verb!sigma_a! } = 100.0\ \mathrm{MPa}, \mathrm{ \verb!sigma_m! } = 140.0\ \mathrm{MPa}, \mathrm{ \verb!S_e! } = 200\ \mathrm{MPa}, \mathrm{ \verb!S_ut! } = 600\ \mathrm{MPa} \right) = 1.6893
> \end{aligned}
> $$
>
> where $n_{\mathrm{Gerber}}$ is the factor of safety and $\frac{  n  \cdot  \sigma_a  }{ S_e } + {\left(\frac{  n  \cdot  \sigma_m  }{ S_{ut} }\right)}^{2} = 1$ for criterion = Gerber. Each is a curve on the plot of amplitude against mean stress, from the endurance limit at no mean stress to a strength at no amplitude, and the factor scales both stresses out to it. Goodman's line is the usual choice for design; Gerber's parabola runs through the middle of test data for ductile metals; Soderberg's line also guards against yielding.
<!-- kj:end -->

The amplitude is 100 MPa on a mean of 140 MPa. With no mean stress the factor of safety would be 2, the endurance limit over the amplitude. The mean stress lowers it to 1.4 by Goodman's line and to 1.7 by Gerber's parabola. The largest stress, 240 MPa, is far below the ultimate strength of 600 MPa, and a static check would have passed the part with ease. It is the fatigue check that governs.

## Where to go from here

- The stress concentration factors that $K_f$ starts from, and a crack that is already there, followed cycle by cycle: [Stress concentration and fracture](fracture.md).
- The steady-load criteria that fatigue replaces: [Failure criteria](failure.md).
- A shaft, the part that fatigue most often breaks: [Torsion](torsion.md) and [Bending and shear in beams](bending.md).
