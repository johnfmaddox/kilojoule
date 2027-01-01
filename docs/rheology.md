---
title: Liquids that aren't Newtonian
status: draft
updated: 2026-12-31
---

# Liquids that aren't Newtonian

`kj.rheology` has two models of a liquid whose viscosity isn't one number, and their flow in a pipe: a power-law fluid, whose shear stress goes as a power of the shear rate, and a Bingham plastic, which flows only above a yield stress.

<!-- kj:setup
import numpy as np
import matplotlib.pyplot as plt
import kilojoule as kj
from kilojoule.symbols import *
kj.setup('fluids')
-->

```python
gel = kj.rheology.PowerLaw(K=Quantity(2.5, 'Pa*s**0.6'), n=0.6, rho=Quantity(1050, 'kg/m^3'))
flow = kj.rheology.PipeFlow(gel, D=Quantity(5, 'cm'), L=Quantity(20, 'm'))
flow.solve(Q=Quantity(2, 'L/s'))
flow.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/rheology-1.png)
<!-- kj:end -->

The results are read from the flow. In a [`%%kilojoule` cell](calculations.md) each one shows with its units:

```python
%%kilojoule
Delta_p = flow.pressure_drop
Re = flow.Re
tau_w = flow.wall_shear_stress
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \Delta{}p &=  \underset{ flow }{ \verb!pressure_drop! }  = \left(9{\color{gray}{3.2}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 2.1}}}\right)\ \mathrm{kPa} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   Re &=  \underset{ flow }{ Re }  = 14{\color{gray}{9.6}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 3.4}}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \tau_{w} &=  \underset{ flow }{ \verb!wall_shear_stress! }  = \left(5{\color{gray}{8.3}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.3}}}\right)\ \mathrm{Pa} 
> \end{aligned}
> $$
<!-- kj:end -->

Every relation these tools use is a formula of [the formula library](formulas.md), with its figure and its source, and `flow.formulas` lists the ones a solution used.

## The two fluids

![Shear stress against shear rate: a Newtonian fluid, a shear-thinning and a shear-thickening power-law fluid, and a Bingham plastic with its yield stress](../kilojoule/formulas/fluids/figures/flow_curves.svg)

| Fluid | What it is |
| --- | --- |
| `kj.rheology.PowerLaw(K, n, rho)` | the shear stress is `K` times the shear rate to the power `n`: it thins as it is sheared where `n` is below 1, as paints, polymer solutions and food pastes do, and thickens where it is above |
| `kj.rheology.Bingham(tau_y, mu_p, rho)` | no shearing below the yield stress `tau_y`, and a viscosity `mu_p` for the stress above it: slurries, drilling mud, toothpaste |

A power-law fluid's consistency index `K` is tabulated in Pa·sⁿ, units that change with `n`. Give it in those, or in Pa, as the shear stress at a shear rate of 1/s, which is the same number.

Each has `stress(rate)` and `apparent_viscosity(rate)`, the viscosity of the Newtonian fluid that would be sheared as hard at that shear rate:

```python
%%kilojoule
tau = gel.stress(Quantity(100, '1/s'))
mu_a = gel.apparent_viscosity(Quantity(100, '1/s'))
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \tau &=  \mathrm{ \underset{ gel }{ stress } }\left( 100\ \frac{1}{\mathrm{s}} \right)  = \left(39{\color{gray}{.62}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.90}}}\right)\ \mathrm{Pa} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mu_{a} &=  \mathrm{ \underset{ gel }{ \verb!apparent_viscosity! } }\left( 100\ \frac{1}{\mathrm{s}} \right)  = \left(0.39{\color{gray}{62}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0090}}}\right)\ \mathrm{Pa} \cdot \mathrm{s} 
> \end{aligned}
> $$
<!-- kj:end -->

## Flow in a pipe

A `PipeFlow` is a fluid in a length of round pipe. `solve` works one of two ways:

| Call | What it finds |
| --- | --- |
| `flow.solve(Q=...)` | the pressure drop of a flow rate |
| `flow.solve(pressure_drop=...)` | the flow rate of a pressure drop |

Results: `Q`, `V`, `pressure_drop`, `head_loss`, `Re`, `f` (the Darcy friction factor), `regime`, `wall_shear_stress` and `wall_shear_rate`. In laminar flow `velocity(r)` is the velocity at a radius, and `plot()` draws it across the pipe beside a Newtonian fluid's parabola at the same flow rate.

![Velocity across a pipe in laminar flow at one flow rate: a Newtonian fluid's parabola, a shear-thinning fluid's flatter profile, and a Bingham plastic's plug](../kilojoule/formulas/fluids/figures/non_newtonian_profiles.svg)

### A power-law fluid

Metzner and Reed's generalized Reynolds number is defined so that the laminar friction factor is 64 over it, as a Newtonian fluid's is. Below 2100 the flow is laminar and has an exact solution. Above it the flow is taken as turbulent, with Dodge and Metzner's friction factor for a smooth pipe, whose own uncertainty is in the results.

A line that ends in the flow shows its steps:

```python
%%kilojoule
flow
```

<!-- kj:output -->
> [!example] Output
>
> **A power-law fluid in a pipe.** Its shear stress goes as a power of the shear rate:
>
> Power-law fluid:
>
> $$
> \begin{aligned}
>   \tau &=  K  \cdot  {\left(\frac{ \dot{\gamma} }{ \gamma_{0} }\right)}^{n} 
> \end{aligned}
> $$
>
> where $\tau$ is the shear stress; $K$ is the consistency index: the shear stress at a shear rate of $1/s$, which is the number tabulated in Pa $s^{n}$; $\dot{\gamma}$ is the shear rate; and $n$ is the flow behavior index. With $n$ below 1 the fluid thins as it is sheared, as paints, polymer solutions and food pastes do; above 1 it thickens; at 1 it is Newtonian, and $K$ is its viscosity. The model fits a range of shear rates and fails at very low and very high ones, where real fluids level off.
>
> $$
> \begin{aligned}
>   V &=  \frac{ \dot{V} }{ \frac{  \pi  \cdot  {D}^{2}  }{ 4 } } \\
>     &= \frac{ 2.0\ \frac{\mathrm{l}}{\mathrm{s}} }{ \frac{   3.1416   \cdot  {\left(5\ \mathrm{cm} \right)}^{2}  }{ 4 } } \cdot \left( \frac{ 10\ \mathrm{cm}^{2} \cdot \mathrm{m} }{ 1\ \mathrm{l} } \right) \\
>     &= 1.0186\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> Metzner and Reed's generalized Reynolds number is the one that puts the laminar friction factor of any power-law fluid on the Newtonian line, 64 over it:
>
> Generalized Reynolds number (Metzner and Reed) (Metzner and Reed, 1955):
>
> $$
> \begin{aligned}
>   Re_{\mathrm{MR}} &=  \frac{   \rho  \cdot  {V}^{2}   \cdot  {\left(\frac{  D  \cdot  \gamma_{0}  }{ V }\right)}^{n}  }{   K  \cdot  {8}^{\left( n - 1 \right)}   \cdot  {\left(\frac{  3  \cdot  n  + 1 }{  4  \cdot  n  }\right)}^{n}  } \\
>     &= \frac{   1050\ \frac{\mathrm{kg}}{\mathrm{m}^{3}}  \cdot  {\left(1.0186\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}   \cdot  {\left(\frac{  5\ \mathrm{cm}  \cdot  1.0\ \frac{1}{\mathrm{s}}  }{ 1.0186\ \frac{\mathrm{m}}{\mathrm{s}} }\right)}^{0.6}  }{   2.5\ \mathrm{Pa}  \cdot  {8}^{\left( 0.6 - 1 \right)}   \cdot  {\left(\frac{  3  \cdot  0.6  + 1 }{  4  \cdot  0.6  }\right)}^{0.6}  } \\
>     &= 14{\color{gray}{9.6}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 3.4}}}
> \end{aligned}
> $$
>
> where $Re_{\mathrm{MR}}$ is the generalized Reynolds number; $\rho$ is the density of the fluid; $V$ is the mean velocity; $D$ is the pipe diameter; $n$ is the flow behavior index; and $K$ is the consistency index: the shear stress at a shear rate of $1/s$, which is the number tabulated in Pa $s^{n}$. At $n = 1$ it is the ordinary Reynolds number. The flow is laminar below about 2100, as for a Newtonian fluid; the limit rises somewhat as $n$ falls.
>
> It is below 2100, so the flow is laminar, and the momentum balance with the power law has an exact solution:
>
> Laminar pipe flow of a power-law fluid:
>
> $$
> \begin{aligned}
>   \Delta{}p &=   \frac{   4  \cdot  K   \cdot  L  }{ D }  \cdot  {\left(\frac{  \frac{  8  \cdot  V  }{  D  \cdot  \gamma_{0}  }  \cdot  \left(  3  \cdot  n  + 1 \right)  }{  4  \cdot  n  }\right)}^{n} \\
>     &=  \frac{   4  \cdot  2.5\ \mathrm{Pa}   \cdot  20\ \mathrm{m}  }{ 5\ \mathrm{cm} }  \cdot  {\left(\frac{  \frac{  8  \cdot  1.0186\ \frac{\mathrm{m}}{\mathrm{s}}  }{  5\ \mathrm{cm}  \cdot  1.0\ \frac{1}{\mathrm{s}}  }  \cdot  \left(  3  \cdot  0.6  + 1 \right)  }{  4  \cdot  0.6  }\right)}^{0.6} \\
>     &= \left(9{\color{gray}{3.2}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 2.1}}}\right)\ \mathrm{kPa}
> \end{aligned}
> $$
>
> where $\Delta{}p$ is the pressure drop and $L$ is the length of the pipe. It is the momentum balance with the power law, solved exactly. The term raised to the power $n$ is the shear rate at the wall, which is above a Newtonian fluid's $8\thinspace V/D$ where $n$ is below 1. At $n = 1$ it is the Hagen-Poiseuille equation.
>
> The shear stress at the wall balances the pressure drop:
>
> $$
> \begin{aligned}
>   \tau_{w} &=  \frac{  D  \cdot  \Delta{}p  }{  4  \cdot  L  } \\
>     &= \frac{  5\ \mathrm{cm}  \cdot  9{\color{gray}{3.2}}\ \mathrm{kPa}  }{  4  \cdot  20\ \mathrm{m}  } \cdot \left( \frac{ 10\ \mathrm{Pa} }{ 1\ \mathrm{cm} \cdot \mathrm{kPa}/\mathrm{m} } \right) \\
>     &= \left(5{\color{gray}{8.3}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.3}}}\right)\ \mathrm{Pa}
> \end{aligned}
> $$
>
> The velocity across the pipe is flatter than a parabola where n is below 1:
>
> Velocity profile of a power-law fluid in a pipe:
>
> $$
> \begin{aligned}
>   u &=  \frac{  V  \cdot  \left(  3  \cdot  n  + 1 \right)  }{ n + 1 }  \cdot  \left(  1 - {\left(\frac{ r }{ R }\right)}^{\frac{ n + 1 }{ n }}  \right) 
> \end{aligned}
> $$
>
> where $u$ is the velocity at the radius, $V$ is the mean velocity, $n$ is the flow behavior index, $r$ is the distance from the pipe's axis, and $R$ is the radius of the pipe. At $n = 1$ it is the parabola, with twice the mean velocity at the axis. As $n$ falls the profile flattens toward a plug, and the velocity at the axis falls toward the mean.
<!-- kj:end -->

The same fluid at ten times the flow rate is turbulent:

```python
%%kilojoule
fast = kj.rheology.PipeFlow(gel, D=Quantity(5, 'cm'), L=Quantity(20, 'm'))
fast.solve(Q=Quantity(20, 'L/s'))
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \mathrm{fast} &=  \mathrm{ \underset{ rheology }{ PipeFlow } }\left( \mathrm{gel}, \mathrm{ D } = 5\ \mathrm{cm}, \mathrm{ L } = 20\ \mathrm{m} \right)  = \mathrm{ \underset{ rheology }{ PipeFlow } }\left(  PowerLaw(K=2.5 Pa⋅s⁰⋅⁶, n=0.6) , \mathrm{ D } = 5\ \mathrm{cm}, \mathrm{ L } = 20\ \mathrm{m} \right) =  PipeFlow(PowerLaw(K=2.5 Pa⋅s⁰⋅⁶, n=0.6), D=5 cm, not solved) 
> \end{aligned}
> $$
>
> **A power-law fluid in a pipe.** Its shear stress goes as a power of the shear rate:
>
> Power-law fluid:
>
> $$
> \begin{aligned}
>   \tau &=  K  \cdot  {\left(\frac{ \dot{\gamma} }{ \gamma_{0} }\right)}^{n} 
> \end{aligned}
> $$
>
> where $\tau$ is the shear stress; $K$ is the consistency index: the shear stress at a shear rate of $1/s$, which is the number tabulated in Pa $s^{n}$; $\dot{\gamma}$ is the shear rate; and $n$ is the flow behavior index. With $n$ below 1 the fluid thins as it is sheared, as paints, polymer solutions and food pastes do; above 1 it thickens; at 1 it is Newtonian, and $K$ is its viscosity. The model fits a range of shear rates and fails at very low and very high ones, where real fluids level off.
>
> $$
> \begin{aligned}
>   V &=  \frac{ \dot{V} }{ \frac{  \pi  \cdot  {D}^{2}  }{ 4 } } \\
>     &= \frac{ 20.0\ \frac{\mathrm{l}}{\mathrm{s}} }{ \frac{   3.1416   \cdot  {\left(5\ \mathrm{cm} \right)}^{2}  }{ 4 } } \cdot \left( \frac{ 10\ \mathrm{cm}^{2} \cdot \mathrm{m} }{ 1\ \mathrm{l} } \right) \\
>     &= 10.186\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> Metzner and Reed's generalized Reynolds number is the one that puts the laminar friction factor of any power-law fluid on the Newtonian line, 64 over it:
>
> Generalized Reynolds number (Metzner and Reed) (Metzner and Reed, 1955):
>
> $$
> \begin{aligned}
>   Re_{\mathrm{MR}} &=  \frac{   \rho  \cdot  {V}^{2}   \cdot  {\left(\frac{  D  \cdot  \gamma_{0}  }{ V }\right)}^{n}  }{   K  \cdot  {8}^{\left( n - 1 \right)}   \cdot  {\left(\frac{  3  \cdot  n  + 1 }{  4  \cdot  n  }\right)}^{n}  } \\
>     &= \frac{   1050\ \frac{\mathrm{kg}}{\mathrm{m}^{3}}  \cdot  {\left(10.186\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}   \cdot  {\left(\frac{  5\ \mathrm{cm}  \cdot  1.0\ \frac{1}{\mathrm{s}}  }{ 10.186\ \frac{\mathrm{m}}{\mathrm{s}} }\right)}^{0.6}  }{   2.5\ \mathrm{Pa}  \cdot  {8}^{\left( 0.6 - 1 \right)}   \cdot  {\left(\frac{  3  \cdot  0.6  + 1 }{  4  \cdot  0.6  }\right)}^{0.6}  } \\
>     &= 37{\color{gray}{58}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 85}}}
> \end{aligned}
> $$
>
> where $Re_{\mathrm{MR}}$ is the generalized Reynolds number; $\rho$ is the density of the fluid; $V$ is the mean velocity; $D$ is the pipe diameter; $n$ is the flow behavior index; and $K$ is the consistency index: the shear stress at a shear rate of $1/s$, which is the number tabulated in Pa $s^{n}$. At $n = 1$ it is the ordinary Reynolds number. The flow is laminar below about 2100, as for a Newtonian fluid; the limit rises somewhat as $n$ falls.
>
> It is above 2100, so the flow is taken as turbulent. Dodge and Metzner's equation gives the Fanning friction factor of a smooth pipe, which is a quarter of the Darcy one:
>
> Turbulent friction factor of a power-law fluid (Dodge and Metzner) (Dodge and Metzner, 1959):<sup>†</sup>
>
> $$
> \begin{aligned}
>   f_{F} &=  \mathrm{ \underset{ formulas }{ \verb!dodge_metzner_friction_factor! } }\left( \mathrm{ \verb!Re_MR! } = Re_{\mathrm{MR}}, \mathrm{ n } = n \right)  = \mathrm{ \underset{ formulas }{ \verb!dodge_metzner_friction_factor! } }\left( \mathrm{ \verb!Re_MR! } = 37{\color{gray}{58}}, \mathrm{ n } = 0.6 \right) = 0.007{\color{#CC5F14}{5}}{\color{gray}{37}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000058}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.00035_{\mathrm{corr}}}}}
> \end{aligned}
> $$
>
> where $f_{F}$ is the Fanning friction factor, a quarter of the Darcy one. It extends von Karman's equation for a Newtonian fluid, which it is at $n = 1$. The Fanning friction factor is a quarter of the Darcy one. It was fitted to polymeric gels and suspensions of solids in smooth tubes, and isn't for fluids that stretch elastically, which lose less pressure than it says.
>
> $$
> \begin{aligned}
>   f &=   4  \cdot  f_{F} \\
>     &=  4  \cdot  0.007{\color{#CC5F14}{5}}{\color{gray}{37}} \\
>     &= 0.03{\color{#CC5F14}{0}}{\color{gray}{15}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00023}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.0014_{\mathrm{corr}}}}}
> \end{aligned}
> $$
>
> Darcy–Weisbach equation (Moody, 1944):
>
> $$
> \begin{aligned}
>   \Delta{}p &=   \frac{   f  \cdot  \rho   \cdot  {V}^{2}  }{  2  \cdot  D  }  \cdot  L \\
>     &= \frac{   0.03{\color{#CC5F14}{0}}{\color{gray}{15}}  \cdot  1050\ \frac{\mathrm{kg}}{\mathrm{m}^{3}}   \cdot  {\left(10.186\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}  }{  2  \cdot  5\ \mathrm{cm}  }  \cdot  20\ \mathrm{m} \cdot \left( \frac{ 1\ \mathrm{kPa} }{ 10\ \mathrm{kg}/\left(\mathrm{cm} \cdot \mathrm{s}^{2}\right) } \right) \\
>     &= \left(6{\color{#CC5F14}{5}}{\color{gray}{6.9}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 5.0}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 31_{\mathrm{corr}}}}}\right)\ \mathrm{kPa}
> \end{aligned}
> $$
>
> where $\Delta{}p$ is the pressure drop, $f$ is the Darcy friction factor, $\rho$ is the fluid density, $D$ is the diameter (hydraulic diameter), and $L$ is the length. $u_m$ is the mean velocity and $D$ the diameter (the hydraulic diameter for a noncircular duct). The pump or fan power to overcome it is $\Delta p$ times the volume flow rate (`pumping_power`).
>
> $$
> \begin{aligned}
>   \tau_{w} &=  \frac{  D  \cdot  \Delta{}p  }{  4  \cdot  L  } \\
>     &= \frac{  5\ \mathrm{cm}  \cdot  6{\color{#CC5F14}{5}}{\color{gray}{6.9}}\ \mathrm{kPa}  }{  4  \cdot  20\ \mathrm{m}  } \cdot \left( \frac{ 10\ \mathrm{Pa} }{ 1\ \mathrm{cm} \cdot \mathrm{kPa}/\mathrm{m} } \right) \\
>     &= \left(4{\color{#CC5F14}{1}}{\color{gray}{0.6}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 3.1}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 19_{\mathrm{corr}}}}}\right)\ \mathrm{Pa}
> \end{aligned}
> $$
>
> <hr width="25%" align="left">
>
> <small><sup>†</sup> Uncertainty of Turbulent friction factor of a power-law fluid (Dodge and Metzner): ±4.7 % (Dodge and Metzner, 1959, abstract).</small>
<!-- kj:end -->

### A Bingham plastic

The shear stress in a pipe rises from nothing at the axis to its largest at the wall, so a core around the axis, the plug, isn't sheared and moves as a solid. The laminar flow rate is the Buckingham-Reiner equation's. A Bingham plastic's flow has `plug_radius`, `plug_velocity`, `hedstrom_number` and `critical_reynolds` too.

```python
mud = kj.rheology.Bingham(tau_y=Quantity(8, 'Pa'), mu_p=Quantity(20, 'mPa*s'), rho=Quantity(1200, 'kg/m^3'))
slurry = kj.rheology.PipeFlow(mud, D=Quantity(5, 'cm'), L=Quantity(20, 'm'))
slurry.solve(pressure_drop=Quantity(20, 'kPa'))
slurry.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/rheology-6.png)
<!-- kj:end -->

```python
%%kilojoule
slurry
```

<!-- kj:output -->
> [!example] Output
>
> **A Bingham plastic in a pipe.** It is sheared only where the shear stress is above its yield stress:
>
> Bingham plastic:
>
> $$
> \begin{aligned}
>   \tau &= \tau_y +  \mu_p  \cdot  \dot{\gamma} 
> \end{aligned}
> $$
>
> where $\tau$ is the shear stress, above the yield stress; $\tau_y$ is the yield stress; $\mu_p$ is the plastic viscosity; and $\dot{\gamma}$ is the shear rate. Below the yield stress the material isn't sheared at all and moves as a solid. Slurries, drilling muds, toothpaste and fresh concrete are treated this way.
>
> The shear stress in a pipe rises from nothing at the axis to its largest at the wall, so a core around the axis, the plug, moves as a solid. With the plug, the laminar flow rate is the Buckingham-Reiner equation's:
>
> Buckingham-Reiner equation (Buckingham, 1921):
>
> $$
> \begin{aligned}
>   \dot{V} &=  \frac{   \pi  \cdot  {D}^{4}   \cdot  \Delta p  }{   128  \cdot  \mu_p   \cdot  L  }  \cdot  \left(  1 -  \frac{ 4 }{ 3 }  \cdot  \frac{ \tau_y }{ \tau_w }   +  \frac{ 1 }{ 3 }  \cdot  {\left(\frac{ \tau_y }{ \tau_w }\right)}^{4}  \right) 
> \end{aligned}
> $$
>
> where $\dot{V}$ is the volume flow rate, $D$ is the pipe diameter, $\Delta p$ is the pressure drop, $\mu_p$ is the plastic viscosity, $L$ is the length of the pipe, $\tau_y$ is the yield stress, and $\tau_w$ is the shear stress at the wall. The factor in front is the Hagen-Poiseuille flow rate of a Newtonian fluid with the plastic viscosity, and the rest is what the plug takes from it. The shear stress at the wall is $D\thinspace\Delta p/(4\thinspace L)$; where it doesn't pass the yield stress there is no flow.
>
> $$
> \begin{aligned}
>   \tau_{w} &=  \frac{  D  \cdot  \Delta{}p  }{  4  \cdot  L  } \\
>     &= \frac{  5\ \mathrm{cm}  \cdot  20.0\ \mathrm{kPa}  }{  4  \cdot  20\ \mathrm{m}  } \cdot \left( \frac{ 10\ \mathrm{Pa} }{ 1\ \mathrm{cm} \cdot \mathrm{kPa}/\mathrm{m} } \right) \\
>     &= 12.5\ \mathrm{Pa}
> \end{aligned}
> $$
>
> Buckingham-Reiner equation (Buckingham, 1921):
>
> $$
> \begin{aligned}
>   \dot{V} &=   \frac{   \pi  \cdot  {D}^{4}   \cdot  \Delta{}p  }{   128  \cdot  \mu_{p}   \cdot  L  }  \cdot  \left(  1 -  \frac{ 4 }{ 3 }  \cdot  \frac{ \tau_{y} }{ \tau_{w} }   +  \frac{ 1 }{ 3 }  \cdot  {\left(\frac{ \tau_{y} }{ \tau_{w} }\right)}^{4}  \right) \\
>     &= \frac{    3.1416   \cdot  {\left(5\ \mathrm{cm} \right)}^{4}   \cdot  20.0\ \mathrm{kPa}  }{   128  \cdot  20\ \mathrm{mPa} \cdot \mathrm{s}   \cdot  20\ \mathrm{m}  }  \cdot  \left(  1 -  \frac{ 4 }{ 3 }  \cdot  \frac{ 8\ \mathrm{Pa} }{ 12.5\ \mathrm{Pa} }   +  \frac{ 1 }{ 3 }  \cdot  {\left(\frac{ 8\ \mathrm{Pa} }{ 12.5\ \mathrm{Pa} }\right)}^{4}  \right) \cdot \left( \frac{ 10\ \mathrm{l} \cdot \mathrm{m} \cdot \mathrm{mPa} }{ 1\ \mathrm{cm}^{4} \cdot \mathrm{kPa} } \right) \\
>     &= 1.5539\ \frac{\mathrm{l}}{\mathrm{s}}
> \end{aligned}
> $$
>
> where $\dot{V}$ is the volume flow rate, $D$ is the pipe diameter, $\Delta{}p$ is the pressure drop, $\mu_{p}$ is the plastic viscosity, $L$ is the length of the pipe, $\tau_{y}$ is the yield stress, and $\tau_{w}$ is the shear stress at the wall. The factor in front is the Hagen-Poiseuille flow rate of a Newtonian fluid with the plastic viscosity, and the rest is what the plug takes from it. The shear stress at the wall is $D\thinspace\Delta p/(4\thinspace L)$; where it doesn't pass the yield stress there is no flow.
>
> The plug reaches to where the shear stress is the yield stress:
>
> Plug radius of a Bingham plastic in a pipe:
>
> $$
> \begin{aligned}
>   r_{p} &=  \frac{   2  \cdot  \tau_{y}   \cdot  L  }{ \Delta{}p } \\
>     &= \frac{   2  \cdot  8\ \mathrm{Pa}   \cdot  20\ \mathrm{m}  }{ 20.0\ \mathrm{kPa} } \cdot \left( \frac{ 1\ \mathrm{kPa} \cdot \mathrm{mm} }{ 1\ \mathrm{m} \cdot \mathrm{Pa} } \right) \\
>     &= 16.0\ \mathrm{mm}
> \end{aligned}
> $$
>
> where $r_{p}$ is the radius of the plug. The shear stress in a pipe is in proportion to the radius, whatever the fluid, so it is below the yield stress inside this radius. A plug as wide as the pipe means no flow.
>
> The Reynolds number on the plastic viscosity, and the Hedstrom number, which compares the yield stress with the viscous stresses:
>
> $$
> \begin{aligned}
>   V &=  \frac{ \dot{V} }{ \frac{  \pi  \cdot  {D}^{2}  }{ 4 } } \\
>     &= \frac{ 1.5539\ \frac{\mathrm{l}}{\mathrm{s}} }{ \frac{   3.1416   \cdot  {\left(5\ \mathrm{cm} \right)}^{2}  }{ 4 } } \cdot \left( \frac{ 10\ \mathrm{cm}^{2} \cdot \mathrm{m} }{ 1\ \mathrm{l} } \right) \\
>     &= 0.79137\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   Re_{B} &=  \frac{   \rho  \cdot  V   \cdot  D  }{ \mu_{p} } \\
>     &= \frac{ 1200\ \frac{\mathrm{kg}}{\mathrm{m}^{3}}  \cdot  0.79137\ \frac{\mathrm{m}}{\mathrm{s}}   \cdot  5\ \mathrm{cm} \cdot \left( \frac{ 10\ \mathrm{mPa} \cdot \mathrm{s} }{ 1\ \mathrm{cm} \cdot \mathrm{kg}/\left(\mathrm{m}^{2} \cdot \mathrm{s}\right) } \right) }{ 20\ \mathrm{mPa} \cdot \mathrm{s} } \\
>     &= 2374.1
> \end{aligned}
> $$
>
> Hedstrom number:
>
> $$
> \begin{aligned}
>   \mathrm{He} &=  \frac{   \rho  \cdot  {D}^{2}   \cdot  \tau_{y}  }{ {\mu_{p}}^{2} } \\
>     &= \frac{   1200\ \frac{\mathrm{kg}}{\mathrm{m}^{3}}  \cdot  {\left(5\ \mathrm{cm} \right)}^{2}   \cdot  8\ \mathrm{Pa}  }{ {\left(20\ \mathrm{mPa} \cdot \mathrm{s} \right)}^{2} } \cdot \left( \frac{ 100\ \mathrm{m}^{3} \cdot \mathrm{mPa}^{2} \cdot \mathrm{s}^{2} }{ 1\ \mathrm{cm}^{2} \cdot \mathrm{kg} \cdot \mathrm{Pa} } \right) \\
>     &= 6\times 10^{4}
> \end{aligned}
> $$
>
> where $\rho$ is the density of the fluid. With the Reynolds number on the plastic viscosity it fixes a Bingham plastic's friction factor. A large value means a wide plug, and a flow that stays laminar to a higher Reynolds number than a Newtonian fluid's.
>
> The flow is laminar up to the Reynolds number of Hanks's criterion, which this one is below:
>
> Laminar limit of a Bingham plastic's pipe flow (Hanks) (Hanks, 1963):
>
> $$
> \begin{aligned}
>   x_{c} &=  \mathrm{ \underset{ formulas }{ \verb!bingham_critical_yield_ratio! } }\left( \mathrm{ He } = \mathrm{He} \right)  = \mathrm{ \underset{ formulas }{ \verb!bingham_critical_yield_ratio! } }\left( \mathrm{ He } = 6\times 10^{4} \right) = 0.48574
> \end{aligned}
> $$
>
> where $x_{c}$ is the yield stress over the wall's shear stress, at the laminar limit. A plug steadies the flow, so a Bingham plastic stays laminar to a higher Reynolds number than a Newtonian fluid, the more so the larger its Hedstrom number. With no yield stress the limit is a Reynolds number of 2100.
>
> Reynolds number of a Bingham plastic's laminar pipe flow:
>
> $$
> \begin{aligned}
>   Re_{c} &=  \frac{  \mathrm{He}  \cdot  \left(  1 - \frac{  4  \cdot  x_{c}  }{ 3 }  + \frac{ {x_{c}}^{4} }{ 3 } \right)  }{  8  \cdot  x_{c}  } \\
>     &= \frac{  6\times 10^{4}  \cdot  \left(  1 - \frac{  4  \cdot  0.48574  }{ 3 }  + \frac{ {0.48574}^{4} }{ 3 } \right)  }{  8  \cdot  0.48574  } \\
>     &= 5727.0
> \end{aligned}
> $$
>
> where $Re_{c}$ is the Reynolds number on the plastic viscosity and $x_{c}$ is the yield stress over the wall's shear stress. It is the Buckingham-Reiner equation written with the Hedstrom number. At the ratio of Hanks's criterion it is the Reynolds number above which the flow is no longer laminar.
<!-- kj:end -->

Two limits are checked. A pressure drop that doesn't bring the wall's shear stress past the yield stress moves nothing, and is refused with the pressure drop that would. And the Buckingham-Reiner equation is for laminar flow: a flow whose Reynolds number is above the plastic's laminar limit in the pipe, by Hanks's criterion, is refused too, since `kj.rheology` has no turbulent solution for a Bingham plastic.

## Not here yet

- Turbulent flow of a Bingham plastic, and rough pipes for a power-law fluid.
- Other models: Herschel-Bulkley, Casson, Carreau.
- Fitting a model's constants to viscometer readings. [`#[fit]`](solver.md) does it for any equation.
- Fittings, and a fluid that isn't Newtonian in [a pipe system](pipes.md).
