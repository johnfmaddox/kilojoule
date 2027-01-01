---
title: Beams
status: draft
updated: 2026-12-31
---

# Beams

`kj.beams.Beam` is a straight beam on any supports under any forces, distributed loads and couples. It finds the reactions, the shear force and the bending moment along the beam, and, with the beam's stiffness, its slope and its deflection. Beams that statics alone can't solve are found the same way.

<!-- kj:setup
import numpy as np
import matplotlib.pyplot as plt
import kilojoule as kj
from kilojoule.symbols import *
-->

```python
beam = kj.beams.Beam(Quantity(6, 'm'), E=Quantity(200, 'GPa'), I=Quantity(8.64e-6, 'm^4'))
beam.pin(Quantity(0, 'm')).roller(Quantity(4, 'm'))
beam.load(Quantity(5, 'kN/m')).force(Quantity(8, 'kN'), x=Quantity(6, 'm'))
beam.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/beams-1.png)
<!-- kj:end -->

The results are read from the beam. In a [`%%kilojoule` cell](calculations.md) each one shows with its units:

```python
%%kilojoule
R_A = beam.reaction(Quantity(0, 'm'))
R_B = beam.reaction(Quantity(4, 'm'))
M_max = beam.M_max
x_M = beam.x_M_max
delta_end = beam.deflection(Quantity(6, 'm'))
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   R_{A} &=  \mathrm{ \underset{ beam }{ reaction } }\left( 0\ \mathrm{m} \right)  = 3.5\ \mathrm{kN} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   R_{B} &=  \mathrm{ \underset{ beam }{ reaction } }\left( 4\ \mathrm{m} \right)  = 34.5\ \mathrm{kN} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   M_{\mathrm{max}} &=  \underset{ beam }{ \verb!M_max! }  = 26.0\ \mathrm{kN} \cdot \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   x_{M} &=  \underset{ beam }{ \verb!x_M_max! }  = 4.0\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \delta_{\mathrm{end}} &=  \mathrm{ \underset{ beam }{ deflection } }\left( 6\ \mathrm{m} \right)  = \left(-42.8{\color{gray}{24}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.028}}}\right)\ \mathrm{mm} 
> \end{aligned}
> $$
<!-- kj:end -->

## Signs

![A beam's distributed load, shear force and bending moment in their positive senses](../kilojoule/formulas/solids/figures/beam_sign_convention.svg)

| | Positive |
| --- | --- |
| a position, `x` | from the beam's left end |
| a force and a distributed load | downward, as a weight is. An upward one is negative |
| a couple | counterclockwise |
| a reaction, and a built-in support's moment | upward, and counterclockwise |
| the shear force | when the part of the beam to the left of a cut is pushed up |
| the bending moment | where it bends the beam concave upward, stretching its bottom |
| the deflection and the slope | upward, and counterclockwise |

Every value comes with its units. The results are in the units the loads were given in, with deflections in millimeters, or in inches for a beam given in feet or inches.

## Supports and loads

Each of these adds to the beam and gives the beam back, so calls can follow one another on a line.

| Call | What it adds |
| --- | --- |
| `pin(x)`, `roller(x)` | a support that holds the beam's height there and lets it turn. For loads across the beam the two do the same |
| `fixed(x)` | a built-in support, which holds the slope as well |
| `force(F, x)` | a force |
| `load(w)` | a uniform load over the whole beam |
| `load(w, start, end)` | a uniform load over a part of it |
| `load(w, start, end, w_end=)` | a load that changes evenly from `w` at its start to `w_end` at its end |
| `moment(M, x)` | a couple |

`kj.beams.cantilever(L)` is a beam built in at its left end, and `kj.beams.simply_supported(L)` one on a pin at its left end and a roller at its right. Both take the stiffness as `Beam` does.

![A cantilever with a force at its end, a uniform load, a moment at its end, and a load that falls to zero at its end](../kilojoule/formulas/solids/figures/cantilever_beams.svg)

```python
arm = kj.beams.cantilever(Quantity(2, 'm'), E=Quantity(70, 'GPa'), I=Quantity(2.5e-6, 'm^4'))
arm.load(Quantity(6, 'kN/m'), w_end=Quantity(0, 'kN/m')).force(Quantity(1.5, 'kN'), x=Quantity(2, 'm'))
arm.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/beams-3.png)
<!-- kj:end -->

## What a beam gives

| Result | What it is |
| --- | --- |
| `reactions` | the force of each support, in the order they were added |
| `reaction(x)`, `fixing_moment(x)` | the force of the support at `x`, and the moment of a built-in one |
| `V(x)`, `M(x)` | the shear force and the bending moment at a place, or at each of an array of places |
| `slope(x)`, `deflection(x)` | the slope and the deflection there |
| `V_max`, `M_max`, `slope_max`, `deflection_max` | the largest of each in size |
| `x_V_max`, `x_M_max`, `x_deflection_max` | where they are |
| `sigma_max`, `tau_max` | the largest bending stress and the largest shear stress at the neutral axis, for a beam with a section |
| `determinate` | whether equilibrium alone finds the reactions |

The reactions, the shear force and the bending moment need only the supports and the loads. The slope and the deflection need the stiffness: `E=` with `I=`, or with `section=`.

## A beam with a section

With a [section](sections.md) in place of `I`, the beam gives its stresses too:

```python
joist = kj.beams.simply_supported(Quantity(4, 'm'), E=Quantity(12, 'GPa'),
                                  section=kj.sections.rectangle(Quantity(60, 'mm'), Quantity(240, 'mm')))
joist.load(Quantity(2.5, 'kN/m'));
```

```python
%%kilojoule
sigma_max = joist.sigma_max
tau_max = joist.tau_max
delta_max = joist.deflection_max
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \sigma_{\mathrm{max}} &=  \underset{ joist }{ \verb!sigma_max! }  = \left(8{\color{gray}{.68}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.20}}}\right)\ \mathrm{MPa} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \tau_{\mathrm{max}} &=  \underset{ joist }{ \verb!tau_max! }  = \left(0.5{\color{gray}{21}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.012}}}\right)\ \mathrm{MPa} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \delta_{\mathrm{max}} &=  \underset{ joist }{ \verb!deflection_max! }  = \left(10{\color{gray}{.05}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.23}}}\right)\ \mathrm{mm} 
> \end{aligned}
> $$
<!-- kj:end -->

## Beams that statics alone can't solve

A beam with more supports than two unknown forces and moments has more unknowns than equilibrium has equations. The others come from what the supports do to the deflected shape: no deflection at a support, and no slope at a built-in end.

![A beam built in at both ends, and one built in at one end and propped at the other](../kilojoule/formulas/solids/figures/fixed_beams.svg)

```python
propped = kj.beams.Beam(Quantity(4, 'm'), E=Quantity(200, 'GPa'), I=Quantity(8.64e-6, 'm^4'))
propped.fixed(Quantity(0, 'm')).roller(Quantity(4, 'm')).load(Quantity(5, 'kN/m'))
propped.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/beams-5.png)
<!-- kj:end -->

```python
%%kilojoule
R_wall = propped.reaction(Quantity(0, 'm'))
R_prop = propped.reaction(Quantity(4, 'm'))
M_wall = propped.fixing_moment(Quantity(0, 'm'))
delta_max = propped.deflection_max
x_delta = propped.x_deflection_max
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   R_{\mathrm{wall}} &=  \mathrm{ \underset{ propped }{ reaction } }\left( 0\ \mathrm{m} \right)  = 12.5\ \mathrm{kN} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   R_{\mathrm{prop}} &=  \mathrm{ \underset{ propped }{ reaction } }\left( 4\ \mathrm{m} \right)  = 7.5\ \mathrm{kN} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   M_{\mathrm{wall}} &=  \mathrm{ \underset{ propped }{ \verb!fixing_moment! } }\left( 0\ \mathrm{m} \right)  = 10.0\ \mathrm{kN} \cdot \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \delta_{\mathrm{max}} &=  \underset{ propped }{ \verb!deflection_max! }  = \left(4.01{\color{gray}{19}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0026}}}\right)\ \mathrm{mm} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   x_{\delta} &=  \underset{ propped }{ \verb!x_deflection_max! }  = 2.3139\ \mathrm{m} 
> \end{aligned}
> $$
<!-- kj:end -->

The roller takes three eighths of the load, and the largest deflection is at 0.579 of the length from the wall: the closed forms of `kj.formulas.propped_cantilever_deflection`. A beam of uniform section has the same reactions whatever its stiffness, so these need no `E` or `I`.

## Showing the steps

A line of a `%%kilojoule` cell that ends in a beam shows how its results are reached: the reactions from the balance of moments and of forces, the shear force and the bending moment in each stretch between loads, and the deflection from the elastic curve.

```python
%%kilojoule
beam
```

<!-- kj:output -->
> [!example] Output
>
> **Reactions.** Each distributed load acts on the whole beam as its resultant, the area of its diagram, at that area's centroid:
>
> $$
> \begin{aligned}
>   W_{1} &=   w_{1}  \cdot  \left(  b_{1} - a_{1}  \right) \\
>     &=  5\ \frac{\mathrm{kN}}{\mathrm{m}}  \cdot  \left(  6\ \mathrm{m} - 0.0\ \mathrm{m}  \right) \\
>     &= 30.0\ \mathrm{kN}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \overline{x}_{1} &=  \frac{ a_{1} + b_{1} }{ 2 } \\
>     &= \frac{ 0.0\ \mathrm{m} + 6\ \mathrm{m} }{ 2 } \\
>     &= 3.0\ \mathrm{m}
> \end{aligned}
> $$
>
> The moments about A balance, which gives the reaction at B:
>
> $$
> \begin{aligned}
>   R_{B} &=  \frac{  F_{1}  \cdot  \left(  x_{F1} - x_{A}  \right)  +  W_{1}  \cdot  \left(  \overline{x}_{1} - x_{A}  \right)  }{  x_{B} - x_{A}  } \\
>     &= \frac{  8\ \mathrm{kN}  \cdot  \left(  6\ \mathrm{m} - 0\ \mathrm{m}  \right)  +  30.0\ \mathrm{kN}  \cdot  \left(  3.0\ \mathrm{m} - 0\ \mathrm{m}  \right)  }{  4\ \mathrm{m} - 0\ \mathrm{m}  } \\
>     &= 34.5\ \mathrm{kN}
> \end{aligned}
> $$
>
> and the forces balance, which gives the reaction at A:
>
> $$
> \begin{aligned}
>   R_{A} &=   F_{1} + W_{1} - R_{B} \\
>     &=  8\ \mathrm{kN} + 30.0\ \mathrm{kN} - 34.5\ \mathrm{kN} \\
>     &= 3.5\ \mathrm{kN}
> \end{aligned}
> $$
>
> **Shear force and bending moment.** Cutting the beam at x and balancing the part to its left gives the shear force, the sum of the upward forces to the left, and the bending moment, the sum of their moments about the cut. Between one load or support and the next:
>
> | x (m) | V (kN) | M (kN⋅m) |
> | --- | --- | --- |
> | 0 to 4 | $3.5 - 5\thinspace x$ | $3.5\thinspace x - 2.5\thinspace x^2$ |
> | 4 to 6 | $38 - 5\thinspace x$ | $-138 + 38\thinspace x - 2.5\thinspace x^2$ |
>
> The bending moment is largest in size where the shear force passes through zero, or at a support or a load:
>
> | Result | |
> | --- | --- |
> | largest shear force | 18 kN |
> | where | 4 m |
> | largest bending moment | 26 kN⋅m |
> | where | 4 m |
>
> **Deflection.** The curvature of the beam is the bending moment over its flexural rigidity, E I:
>
> Equation of the elastic curve (Timoshenko, 1955):
>
> $$
> \begin{aligned}
>   \frac{   E  \cdot  I  \thinspace\mathrm{d}^{ 2 } v  }{ {\mathrm{d} x}^{2} } &= M
> \end{aligned}
> $$
>
> where $E$ is the modulus of elasticity (Young's modulus); $I$ is the second moment of area of the section about its neutral axis; $v$ is the deflection of the beam, positive upward; $x$ is the position along the beam; and $M$ is the bending moment at the section. Integrating the moment twice gives the slope and then the deflection, with a constant each time that the supports fix: no deflection at a pin or a roller, and no deflection or slope at a built-in end.
>
> Integrating the moment twice gives the deflection, with two constants that the supports fix: no deflection at each support. Between one load or support and the next, the deflection, positive upward, is
>
> | x (m) | v (mm) |
> | --- | --- |
> | 0 to 4 | $2.315\thinspace x + 0.3376\thinspace x^3 - 0.1206\thinspace x^4$ |
> | 4 to 6 | $-213 + 162\thinspace x - 39.93\thinspace x^2 + 3.665\thinspace x^3 - 0.1206\thinspace x^4$ |
>
> | Result | |
> | --- | --- |
> | largest deflection | (42.824 ± 0.028) mm |
> | where | 6 m |
<!-- kj:end -->

`beam.steps()` gives the same anywhere, and `print(beam.steps().source)` the lines themselves. For a beam that statics alone can't solve, the steps say which conditions were solved together and give the reactions they lead to.

## How it is solved

The bending moment is written as a sum of terms, each zero to the left of the load or the support it belongs to: a force contributes its moment about the cut, a uniform load a term in the square of the distance, and a couple a step. The shear force is the moment's derivative, and the slope and the deflection are its integrals, with two constants. The reactions and the two constants are the unknowns of one set of linear equations: the balance of forces, the balance of moments, no deflection at each support, and no slope at each built-in end. Between one load or support and the next, every result is then a polynomial, whose largest value is found exactly.

The beam is an Euler-Bernoulli beam: its sections stay plane and at right angles to its axis, its slopes are small, and the deflection from shear is left out, which is sound for a beam many times longer than it is deep.

## Uncertainty

A load, a length or a stiffness given with an uncertainty is followed into every result:

```python
measured = kj.beams.simply_supported(Quantity(4, 'm'), E=Quantity(200, 'GPa', uncertainty=10), I=Quantity(8.64e-6, 'm^4'))
measured.force(Quantity(10, 'kN', uncertainty=0.5), x=Quantity(1.5, 'm', uncertainty=0.02));
```

```python
%%kilojoule
M_max = measured.M_max
delta_max = measured.deflection_max
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   M_{\mathrm{max}} &=  \underset{ measured }{ \verb!M_max! }  = \left(9{\color{gray}{.38}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.47}}}\right)\ \mathrm{kN} \cdot \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \delta_{\mathrm{max}} &=  \underset{ measured }{ \verb!deflection_max! }  = \left(7{\color{gray}{.10}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.50}}}\right)\ \mathrm{mm} 
> \end{aligned}
> $$
<!-- kj:end -->

## Not here yet

- A beam whose section changes along its length, an internal hinge, a support that settles or gives as a spring, and axial forces.
- The deflection from shear, and beams on an elastic foundation.
- The uncertainty of a result isn't drawn as a band on the diagrams.
- For the usual cases the library has closed forms: `kj.formulas.cantilever_beam_deflection`, `kj.formulas.simply_supported_beam_deflection`, `kj.formulas.fixed_beam_deflection`, `kj.formulas.beam_maximum_deflection` and `kj.formulas.beam_maximum_moment`.
