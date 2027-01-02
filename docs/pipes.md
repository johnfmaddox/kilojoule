---
title: Pipe systems
status: draft
updated: 2026-12-31
---

# Pipe systems

`kj.pipes` has the tools for liquid in pipes: the head a line of pipes takes, the flow a head drives through it, where a pump runs on it, a pipe sized for a flow, a network of pipes that meet at junctions, and the force of the flow on a bend.

<!-- kj:setup
import numpy as np
import matplotlib.pyplot as plt
import kilojoule as kj
from kilojoule.symbols import *
kj.setup('fluids')
-->

```python
water = kj.realfluid.Properties('Water')
suction = kj.pipes.Pipe(L=Quantity(8, 'm'), D=Quantity(12, 'cm'), roughness=Quantity(45, 'um'), K=1.3)
discharge = kj.pipes.Pipe(L=Quantity(112, 'm'), D=Quantity(10, 'cm'), roughness=Quantity(45, 'um'), K=3.2)
pump = kj.pipes.Pump(Q=Quantity([0, 10, 20, 30], 'L/s'), H=Quantity([40, 37, 28, 13], 'm'),
                     efficiency=[0, 0.62, 0.78, 0.60], NPSH_r=Quantity([1.5, 1.8, 2.6, 4.0], 'm'))
line = kj.pipes.System(suction, discharge, fluid=water, T=Quantity(20, 'degC'), static_head=Quantity(12, 'm'),
                       pump_after=1, z_pump=Quantity(3, 'm'))
line.solve(pump=pump)
line.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/pipes-1.png)
<!-- kj:end -->

The results are read from the system. In a [`%%kilojoule` cell](calculations.md) each one shows with its units:

```python
%%kilojoule
Vdot = line.Q
h = line.head
NPSH = line.NPSH_available
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \dot{V} &=  \underset{ line }{ Q }  = \left(23{\color{#CC5F14}{.58}}{\color{gray}{53}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0031}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.61_{\mathrm{corr}}}}}\right)\ \frac{\mathrm{L}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h &=  \underset{ line }{ head }  = \left(23{\color{#CC5F14}{.31}}{\color{gray}{19}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0044}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.87_{\mathrm{corr}}}}}\right)\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mathrm{NPSH} &=  \underset{ line }{ \verb!NPSH_available! }  = \left(6.5{\color{#CC5F14}{59}}{\color{gray}{69}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00012}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.012_{\mathrm{corr}}}}}\right)\ \mathrm{m} 
> \end{aligned}
> $$
<!-- kj:end -->

Every relation these tools use is a formula of [the formula library](formulas.md), with its figure and its source, and `line.formulas` lists the ones a solution used. The friction factor's own uncertainty, 15 % in turbulent flow, is in every result, as it is when the formula is called in a cell. `print(line.table())` gives the results as text, with a line for each pipe.

## A pipe

A `Pipe` is a length of round pipe with its fittings: its length, its inner diameter, the roughness height of its wall (none for a smooth pipe), and `K`, the loss coefficients of its fittings added up. An exit into a tank is a fitting too, with a coefficient of 1.

The head it loses is its friction and its fittings' losses. The friction factor is from Churchill's equation, which holds in laminar, transitional and turbulent flow, so a pipe can be solved at any flow rate.

```python
%%kilojoule
rho = water.density(T=Quantity(20, 'degC'), p=Quantity(1, 'atm'))
mu = water.dynamic_viscosity(T=Quantity(20, 'degC'), p=Quantity(1, 'atm'))
h_L = discharge.head_loss(Quantity(18, 'L/s'), rho, mu)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \rho &=  \underset{ \mathrm{water} }{ \mathrm{density} }\left( T = 20\ \mathrm{{}^{\circ}C}, p = 1\ \mathrm{atm} \right)  = \underset{ \mathrm{water} }{ \rho }\left( T = 20\ \mathrm{{}^{\circ}C}, p = 1\ \mathrm{atm} \right) = \left(998.20{\color{gray}{72}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0010}}}\right)\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mu &=  \underset{ \mathrm{water} }{ \mathrm{dynamic\ viscosity} }\left( T = 20\ \mathrm{{}^{\circ}C}, p = 1\ \mathrm{atm} \right)  = \underset{ \mathrm{water} }{ \mu }\left( T = 20\ \mathrm{{}^{\circ}C}, p = 1\ \mathrm{atm} \right) = \left(0.0010{\color{gray}{02}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000010}}}\right)\ \mathrm{Pa} \cdot \mathrm{s}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h_{L} &=  \mathrm{ \underset{ discharge }{ \verb!head_loss! } }\left( 18\ \frac{\mathrm{L}}{\mathrm{s}}, \rho, \mu \right)  = \mathrm{ \underset{ discharge }{ \verb!head_loss! } }\left( 18\ \frac{\mathrm{L}}{\mathrm{s}}, 998.20{\color{gray}{72}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}, 0.0010{\color{gray}{02}}\ \mathrm{Pa} \cdot \mathrm{s} \right) = \left(6{\color{#CC5F14}{.38}}{\color{gray}{79}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0049}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.83_{\mathrm{corr}}}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
<!-- kj:end -->

To check a hand calculation, which usually takes $64/\mathrm{Re}$ in laminar flow and Colebrook's equation in turbulent flow, as the Moody chart does, give the pipe `friction='Colebrook'`:

```python
by_hand = kj.pipes.Pipe(L=Quantity(112, 'm'), D=Quantity(10, 'cm'), roughness=Quantity(45, 'um'), K=3.2,
                        friction='Colebrook')
print(by_hand.head_loss(Quantity(18, 'L/s'), rho, mu))
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> (6.3552 ± 0.0049 ± 0.82_corr) m
> ```
<!-- kj:end -->

Above a Reynolds number of 4000 the two differ by about 3 % at most. Between 2300 and 4000 neither of the two equations holds, and a result there warns. At 2300 they don't meet, so the head loss jumps: a head or a pump that would put the flow in the jump is an error that says so. Churchill's equation has no jump, which is why it's the default.

For a duct that isn't round, give its hydraulic diameter. The velocity is then the one of a round pipe of that diameter, so the flow rate is right only for a duct whose area is near that pipe's.

## A line of pipes

A `System` is one or more pipes from one place to another, in the order of the flow, with the fluid and what the flow must overcome besides friction:

| Argument | What it is |
| --- | --- |
| `rho=`, `mu=` | the fluid's density and viscosity |
| `fluid=`, `T=`, `p=` | in place of them, a property object and the state to look them up at |
| `static_head=` | how much higher the surface the liquid is delivered to is than the one it is taken from |
| `pressure_rise=` | the pressure where it ends above the pressure where it begins |
| `pump_after=` | how many of the pipes are ahead of the pump, on its suction side |
| `z_pump=`, `p_source=`, `p_vapor=` | for the suction head: the pump's height above the source, and the pressures there |

The head the flow takes is the system's head: the static head, the pressure rise as a head, and the head lost in the pipes.

![A pump runs where its curve meets the system's: the static head and the head lost](../kilojoule/formulas/fluids/figures/pump_system_curves.svg)

`solve` works one of three ways:

| Call | What it finds |
| --- | --- |
| `line.solve(Q=...)` | the head that flow rate takes |
| `line.solve(head=...)` | the flow rate that head drives |
| `line.solve(pump=...)` | where the pump's curve meets the system's |

Results: `Q`, `head`, `head_loss`, `pressure_drop`, `fluid_power`, and for each pipe in the order given `flow_rates`, `velocities`, `reynolds_numbers`, `friction_factors` and `head_losses`. `line.curve(Q)` is the system's head at each of several flow rates.

### In series and in parallel

![In series the flow is the same and the head losses add; in parallel the head loss is the same and the flows add](../kilojoule/formulas/fluids/figures/pipes_series_parallel.svg)

Pipes given one after another are in series. A `Parallel` is pipes side by side between the same two points, and takes the place of one pipe in the line. A branch of it can be a list of pipes in series.

```python
a = kj.pipes.Pipe(L=Quantity(100, 'm'), D=Quantity(8, 'cm'))
b = kj.pipes.Pipe(L=Quantity(150, 'm'), D=Quantity(5, 'cm'), K=2)
branched = kj.pipes.System(discharge, kj.pipes.Parallel(a, b), rho=rho, mu=mu)
branched.solve(Q=Quantity(20, 'L/s'))
print(branched.table())
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> System(3 pipes, at a flow rate)
> flow rate = 20 L/s
> head = (17.790 ± 0.025 ± 2.5_corr) m
> head lost to friction and fittings = (17.790 ± 0.025 ± 2.5_corr) m
> pipe            Q (L/s)   V (m/s)         Re        f   h_L (m)
> 1                    20     2.546  2.538e+05  0.01827     7.825
> 2                 16.35     3.252  2.593e+05  0.01478     9.966
> 3                 3.652      1.86   9.27e+04  0.01816     9.966
> ```
<!-- kj:end -->

The share of each branch isn't known beforehand. It is found so that the branches lose the same head.

## A pump

A `Pump` is known by its curve, the head it gives at each flow rate. Give points read from the maker's curve, or the two ends of it:

```python
pump = kj.pipes.Pump(Q=Quantity([0, 10, 20, 30], 'L/s'), H=Quantity([40, 37, 28, 13], 'm'),
                     efficiency=[0, 0.62, 0.78, 0.60], NPSH_r=Quantity([1.5, 1.8, 2.6, 4.0], 'm'))
small = kj.pipes.Pump(shutoff_head=Quantity(25, 'm'), max_flow=Quantity(18, 'L/s'))
```

Points are fitted with a parabola by least squares: through three points or more the head is a + b Q + c Q², and through two it is a + c Q². The efficiency is fitted the same way through zero at no flow, and the suction head the pump requires as a + c Q². One number for either is taken at every flow rate. `pump.head(Q)` and `pump.efficiency(Q)` read the fitted curves.

A pump gives another one, whose curve is moved:

| Call | What it is |
| --- | --- |
| `pump.at_speed(0.8)` | the pump at 0.8 of its speed: its flows change as the speed and its heads as the speed squared |
| `pump.in_series(2)` | two of them one after another: their heads add at each flow rate |
| `pump.in_parallel(2)` | two of them side by side: their flow rates add at each head |

![Two like pumps in series give twice the head at each flow rate, and in parallel twice the flow at each head](../kilojoule/formulas/fluids/figures/pumps_combined.svg)

```python
%%kilojoule
Vdot_one = line.solve(pump=pump).Q
Vdot_two = line.solve(pump=pump.in_parallel(2)).Q
Vdot_slow = line.solve(pump=pump.at_speed(0.8)).Q
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \dot{V}_{\mathrm{one}} &=  \underset{ line.solve(pump = pump) }{ Q }  = \left(23{\color{#CC5F14}{.58}}{\color{gray}{53}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0031}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.61_{\mathrm{corr}}}}}\right)\ \frac{\mathrm{L}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \dot{V}_{\mathrm{two}} &=  \underset{ line.solve(pump = pump.\verb!in_parallel!(2)) }{ Q }  = \left(3{\color{#CC5F14}{1.92}}{\color{gray}{03}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0062}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 1.5_{\mathrm{corr}}}}}\right)\ \frac{\mathrm{L}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \dot{V}_{\mathrm{slow}} &=  \underset{ line.solve(pump = pump.\verb!at_speed!(0.8)) }{ Q }  = \left(16{\color{#CC5F14}{.34}}{\color{gray}{98}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0027}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.43_{\mathrm{corr}}}}}\right)\ \frac{\mathrm{L}}{\mathrm{s}} 
> \end{aligned}
> $$
<!-- kj:end -->

Two pumps move more than one, by less than twice: the system takes more head at more flow.

## Where a pump runs

`line.solve(pump=pump)` finds the operating point, the flow rate at which the pump's head is the system's. With the pump's efficiency it gives `efficiency` and `power`, the power to the shaft.

A line that ends in the system shows its steps: the energy balance, each pipe's loss at the flow rate found, and the power. The flow rate itself has no closed form, since both heads and the friction factor change with it, and the steps say how it was found.

```python
%%kilojoule
line.solve(pump=pump)
```

<!-- kj:output -->
> [!example] Output
>
> **A pipe system.** Between the surface the liquid is taken from and the one it is delivered to, the mechanical energy balance gives the head the flow takes, the system's head: the static head, and the head lost on the way.
>
> System head of a pipe line:
>
> $$
> \begin{aligned}
>   h_{sys} &=  z_{2} - z_{1}  + \frac{  p_{2} - p_{1}  }{  \rho  \cdot  g  } + h_L
> \end{aligned}
> $$
>
> where $h_{sys}$ is the system head, $z_{2}$ is the height of the surface it is delivered to, $z_{1}$ is the height of the surface the liquid is taken from, $p_{2}$ is the pressure on the surface it is delivered to, $p_{1}$ is the pressure on the surface it is taken from, $\rho$ is the density of the fluid, $g$ is the gravitational acceleration, and $h_L$ is the head lost in the pipes and fittings. It is the mechanical energy balance between two free surfaces, where the velocities are small. Plotted against the flow rate it is the system curve: it starts at the static head and rises nearly as the flow rate squared, as the head lost does.
>
> The head a pipe loses is its friction and its fittings' losses, with the friction factor from the Reynolds number and the relative roughness:
>
> Head loss of a pipe with fittings:
>
> $$
> \begin{aligned}
>   h_L &= \frac{  \left( \frac{  f  \cdot  L  }{ D } + \Sigma K_L \right)  \cdot  {V}^{2}  }{  2  \cdot  g  }
> \end{aligned}
> $$
>
> where $h_L$ is the head loss, $f$ is the Darcy friction factor, $L$ is the length of the pipe, $D$ is the pipe diameter, $\Sigma K_L$ is the sum of the fittings' loss coefficients, $V$ is the mean velocity in the pipe, and $g$ is the gravitational acceleration. A head is an energy per unit weight of fluid, a height: the pressure drop is $\rho\thinspace g\thinspace h_L$.
>
> A pump runs where the head it gives is the head the system takes:
>
> Operating point of a pump:
>
> $$
> \begin{aligned}
>   h_{pump} &= h_{sys}
> \end{aligned}
> $$
>
> where $h_{pump}$ is the head the pump gives at the flow rate and $h_{sys}$ is the head the system takes at the flow rate. The pump's head falls with the flow rate and the system's rises, so the two curves cross at one point. A pump does best with that point near its best efficiency. Closing a valve steepens the system's curve and moves the point to less flow; changing the pump's speed moves the pump's curve.
>
> Both heads depend on the flow rate, and the friction factor with them, so the flow rate has no closed form. It was found by Brent's method, which closes in on the flow rate where the pump's head less the system's is zero:
>
> | Result | |
> | --- | --- |
> | flow rate | (23.5853 ± 0.0031 ± 0.61_corr) L/s |
>
> At that flow rate, pipe by pipe:
>
> $$
> \begin{aligned}
>   V_{1} &=  \frac{ \dot{V} }{ \frac{  \pi  \cdot  {D_{1}}^{2}  }{ 4 } } \\
>     &= \frac{ 23{\color{#CC5F14}{.58}}{\color{gray}{53}}\ \frac{\mathrm{L}}{\mathrm{s}} }{ \frac{   3.1416   \cdot  {\left(12\ \mathrm{cm} \right)}^{2}  }{ 4 } } \cdot \left( \frac{ 10\ \mathrm{cm}^{2} \cdot \mathrm{m} }{ 1\ \mathrm{L} } \right) \\
>     &= \left(2.0{\color{#CC5F14}{85}}{\color{gray}{40}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00027}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.054_{\mathrm{corr}}}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   Re_{1} &=  \frac{   \rho  \cdot  V_{1}   \cdot  D_{1}  }{ \mu } \\
>     &= \frac{ 998.20{\color{gray}{72}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot  2.0{\color{#CC5F14}{85}}{\color{gray}{40}}\ \frac{\mathrm{m}}{\mathrm{s}}   \cdot  12\ \mathrm{cm} \cdot \left( \frac{ 1\ \mathrm{Pa} \cdot \mathrm{s} }{ 100\ \mathrm{cm} \cdot \mathrm{kg}/\left(\mathrm{m}^{2} \cdot \mathrm{s}\right) } \right) }{ 0.0010{\color{gray}{02}}\ \mathrm{Pa} \cdot \mathrm{s} } \\
>     &= \left(2.4{\color{gray}{94}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.025}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.065_{\mathrm{corr}}}}}\right)\times 10^{5}
> \end{aligned}
> $$
>
> Friction factor for all regimes (Churchill, 1977b):<sup>†</sup>
>
> $$
> \begin{aligned}
>   f_{1} &=   8  \cdot  {\left({\left(\frac{ 8 }{ Re_{1} }\right)}^{12} + {\left({\left( 2.457  \cdot  \mathrm{ ln }\left( \frac{ 1 }{ {\left(\frac{ 7 }{ Re_{1} }\right)}^{0.9} +  0.27  \cdot  \frac{ \epsilon_{1} }{ D_{1} }  } \right) \right)}^{16} + {\left(\frac{ 37530 }{ Re_{1} }\right)}^{16}\right)}^{-1.5}\right)}^{\frac{ 1 }{ 12 }} \\
>     &=  8  \cdot  {\left({\left(\frac{ 8 }{ 2.4{\color{gray}{94}}\times 10^{5} }\right)}^{12} + {\left({\left( 2.457  \cdot  \mathrm{ ln }\left( \frac{ 1 }{ {\left(\frac{ 7 }{ 2.4{\color{gray}{94}}\times 10^{5} }\right)}^{0.9} +  0.27  \cdot  \frac{ 45\ \mathrm{μm} \cdot \left( \frac{ 1\ \mathrm{cm} }{ 10000\ \mathrm{μm} } \right) }{ 12\ \mathrm{cm} }  } \right) \right)}^{16} + {\left(\frac{ 37530 }{ 2.4{\color{gray}{94}}\times 10^{5} }\right)}^{16}\right)}^{-1.5}\right)}^{\frac{ 1 }{ 12 }} \\
>     &= 0.01{\color{#CC5F14}{78}}{\color{gray}{54}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000017}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.0027_{\mathrm{corr}}}}}
> \end{aligned}
> $$
>
> where $f_{1}$ is the Darcy friction factor and $Re_{1}$ is the Reynolds number. It is $64/\mathrm{Re}$ in laminar flow and within a few percent of Colebrook's equation in turbulent flow, with a smooth passage between the two that has no jump, which suits a solver that must cross the transition.
>
> Head loss of a pipe with fittings:
>
> $$
> \begin{aligned}
>   h_{1} &=  \frac{  \left( \frac{  f_{1}  \cdot  L_{1}  }{ D_{1} } + K_{1} \right)  \cdot  {V_{1}}^{2}  }{  2  \cdot  g  } \\
>     &= \frac{  \left( \frac{  0.01{\color{#CC5F14}{78}}{\color{gray}{54}}  \cdot  8\ \mathrm{m}  }{ 12\ \mathrm{cm} } + 1.3 \cdot \left( \frac{ 1\ \mathrm{m} }{ 100\ \mathrm{cm} } \right) \right)  \cdot  {\left(2.0{\color{#CC5F14}{85}}{\color{gray}{40}}\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}  }{  2  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  } \cdot \left( \frac{ 100\ \mathrm{cm} }{ 1\ \mathrm{m} } \right) \\
>     &= \left(0.5{\color{#CC5F14}{52}}{\color{gray}{17}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00010}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.012_{\mathrm{corr}}}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> where $h_{1}$ is the head loss, $L_{1}$ is the length of the pipe, $D_{1}$ is the pipe diameter, $K_{1}$ is the sum of the fittings' loss coefficients, $V_{1}$ is the mean velocity in the pipe, and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). A head is an energy per unit weight of fluid, a height: the pressure drop is $\rho\thinspace g\thinspace h_L$.
>
> $$
> \begin{aligned}
>   V_{2} &=  \frac{ \dot{V} }{ \frac{  \pi  \cdot  {D_{2}}^{2}  }{ 4 } } \\
>     &= \frac{ 23{\color{#CC5F14}{.58}}{\color{gray}{53}}\ \frac{\mathrm{L}}{\mathrm{s}} }{ \frac{   3.1416   \cdot  {\left(10\ \mathrm{cm} \right)}^{2}  }{ 4 } } \cdot \left( \frac{ 10\ \mathrm{cm}^{2} \cdot \mathrm{m} }{ 1\ \mathrm{L} } \right) \\
>     &= \left(3.0{\color{#CC5F14}{02}}{\color{gray}{98}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00039}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.078_{\mathrm{corr}}}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   Re_{2} &=  \frac{   \rho  \cdot  V_{2}   \cdot  D_{2}  }{ \mu } \\
>     &= \frac{ 998.20{\color{gray}{72}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot  3.0{\color{#CC5F14}{02}}{\color{gray}{98}}\ \frac{\mathrm{m}}{\mathrm{s}}   \cdot  10\ \mathrm{cm} \cdot \left( \frac{ 1\ \mathrm{Pa} \cdot \mathrm{s} }{ 100\ \mathrm{cm} \cdot \mathrm{kg}/\left(\mathrm{m}^{2} \cdot \mathrm{s}\right) } \right) }{ 0.0010{\color{gray}{02}}\ \mathrm{Pa} \cdot \mathrm{s} } \\
>     &= \left(2.9{\color{gray}{93}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.030}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.078_{\mathrm{corr}}}}}\right)\times 10^{5}
> \end{aligned}
> $$
>
> Friction factor for all regimes (Churchill, 1977b):<sup>†</sup>
>
> $$
> \begin{aligned}
>   f_{2} &=   8  \cdot  {\left({\left(\frac{ 8 }{ Re_{2} }\right)}^{12} + {\left({\left( 2.457  \cdot  \mathrm{ ln }\left( \frac{ 1 }{ {\left(\frac{ 7 }{ Re_{2} }\right)}^{0.9} +  0.27  \cdot  \frac{ \epsilon_{2} }{ D_{2} }  } \right) \right)}^{16} + {\left(\frac{ 37530 }{ Re_{2} }\right)}^{16}\right)}^{-1.5}\right)}^{\frac{ 1 }{ 12 }} \\
>     &=  8  \cdot  {\left({\left(\frac{ 8 }{ 2.9{\color{gray}{93}}\times 10^{5} }\right)}^{12} + {\left({\left( 2.457  \cdot  \mathrm{ ln }\left( \frac{ 1 }{ {\left(\frac{ 7 }{ 2.9{\color{gray}{93}}\times 10^{5} }\right)}^{0.9} +  0.27  \cdot  \frac{ 45\ \mathrm{μm} \cdot \left( \frac{ 1\ \mathrm{cm} }{ 10000\ \mathrm{μm} } \right) }{ 10\ \mathrm{cm} }  } \right) \right)}^{16} + {\left(\frac{ 37530 }{ 2.9{\color{gray}{93}}\times 10^{5} }\right)}^{16}\right)}^{-1.5}\right)}^{\frac{ 1 }{ 12 }} \\
>     &= 0.01{\color{#CC5F14}{80}}{\color{gray}{37}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000014}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.0027_{\mathrm{corr}}}}}
> \end{aligned}
> $$
>
> where $f_{2}$ is the Darcy friction factor and $Re_{2}$ is the Reynolds number. It is $64/\mathrm{Re}$ in laminar flow and within a few percent of Colebrook's equation in turbulent flow, with a smooth passage between the two that has no jump, which suits a solver that must cross the transition.
>
> Head loss of a pipe with fittings:
>
> $$
> \begin{aligned}
>   h_{2} &=  \frac{  \left( \frac{  f_{2}  \cdot  L_{2}  }{ D_{2} } + K_{2} \right)  \cdot  {V_{2}}^{2}  }{  2  \cdot  g  } \\
>     &= \frac{  \left( \frac{  0.01{\color{#CC5F14}{80}}{\color{gray}{37}}  \cdot  112\ \mathrm{m}  }{ 10\ \mathrm{cm} } + 3.2 \cdot \left( \frac{ 1\ \mathrm{m} }{ 100\ \mathrm{cm} } \right) \right)  \cdot  {\left(3.0{\color{#CC5F14}{02}}{\color{gray}{98}}\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}  }{  2  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  } \cdot \left( \frac{ 100\ \mathrm{cm} }{ 1\ \mathrm{m} } \right) \\
>     &= \left(10{\color{#CC5F14}{.75}}{\color{gray}{98}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0043}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.85_{\mathrm{corr}}}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> where $h_{2}$ is the head loss, $L_{2}$ is the length of the pipe, $D_{2}$ is the pipe diameter, $K_{2}$ is the sum of the fittings' loss coefficients, $V_{2}$ is the mean velocity in the pipe, and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). A head is an energy per unit weight of fluid, a height: the pressure drop is $\rho\thinspace g\thinspace h_L$.
>
> Pipes in series add their head losses:
>
> Pipes in series:
>
> $$
> \begin{aligned}
>   h_L &= h_{L,a} + h_{L,b}
> \end{aligned}
> $$
>
> where $h_L$ is the head lost in the pipes together, $h_{L,a}$ is the head lost in the first pipe, and $h_{L,b}$ is the head lost in the second pipe. More pipes add the same way. Each pipe's loss is at its own velocity, which differs where the diameters do.
>
> $$
> \begin{aligned}
>   h_{L} &=  h_{1} + h_{2} \\
>     &= 0.5{\color{#CC5F14}{52}}{\color{gray}{17}}\ \mathrm{m} + 10{\color{#CC5F14}{.75}}{\color{gray}{98}}\ \mathrm{m} \\
>     &= \left(11{\color{#CC5F14}{.31}}{\color{gray}{19}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0044}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.86_{\mathrm{corr}}}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> System head of a pipe line:
>
> $$
> \begin{aligned}
>   h_{\mathrm{sys}} &=   z_{2} - z_{1}  + \frac{  p_{2} - p_{1}  }{  \rho  \cdot  g  } + h_{L} \\
>     &=  12\ \mathrm{m} - 0\ \mathrm{m}  + \frac{  1.0133\times 10^{5}\ \mathrm{Pa} - 1.0133\times 10^{5}\ \mathrm{Pa}  }{  998.20{\color{gray}{72}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  } \cdot \left( \frac{ 1\ \mathrm{kg} }{ 1\ \mathrm{m} \cdot \mathrm{Pa} \cdot \mathrm{s}^{2} } \right) + 11{\color{#CC5F14}{.31}}{\color{gray}{19}}\ \mathrm{m} \\
>     &= \left(23{\color{#CC5F14}{.31}}{\color{gray}{19}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0044}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.86_{\mathrm{corr}}}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> where $h_{\mathrm{sys}}$ is the system head, $z_{2}$ is the height of the surface it is delivered to, $\rho$ is the density of the fluid, $h_{L}$ is the head lost in the pipes and fittings, $z_{1} = 0\ \mathrm{m}$ (its default), $p_{1} = 101325\ \mathrm{Pa}$ (its default), $p_{2} = 101325\ \mathrm{Pa}$ (its default), and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). It is the mechanical energy balance between two free surfaces, where the velocities are small. Plotted against the flow rate it is the system curve: it starts at the static head and rises nearly as the flow rate squared, as the head lost does.
>
> The pump's head at that flow rate is the same. It is from the parabola fitted by least squares through the points of its curve:
>
> | Result | |
> | --- | --- |
> | pump head | 23.312 m |
>
> The power to the pump's shaft, with its efficiency at that flow rate, from its curve:
>
> Pump power from its head:
>
> $$
> \begin{aligned}
>   \dot{W} &=  \frac{    \rho  \cdot  g   \cdot  \dot{V}   \cdot  h_{\mathrm{sys}}  }{ \eta } \\
>     &= \frac{    998.20{\color{gray}{72}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}   \cdot  23{\color{#CC5F14}{.58}}{\color{gray}{53}}\ \frac{\mathrm{L}}{\mathrm{s}}   \cdot  23{\color{#CC5F14}{.31}}{\color{gray}{19}}\ \mathrm{m}  }{ 0.77{\color{#CC5F14}{17}}{\color{gray}{14}} } \cdot \left( \frac{ 1\ \mathrm{kW} \cdot \mathrm{m} \cdot \mathrm{s}^{3} }{ 10^{6}\ \mathrm{kg} \cdot \mathrm{L} } \right) \\
>     &= \left(6.97{\color{#CC5F14}{43}}{\color{gray}{81}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000020}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.0050_{\mathrm{corr}}}}}\right)\ \mathrm{kW}
> \end{aligned}
> $$
>
> where $\dot{W}$ is the power to the pump's shaft, $\dot{V}$ is the volume flow rate, $h_{\mathrm{sys}}$ is the head supplied by the pump, $\eta$ is the efficiency of the pump, and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). $\rho\thinspace g\thinspace\dot{V}\thinspace h$ is the power given to the fluid. For a turbine the shaft gets $\eta$ times that.
>
> **The suction head.** At the pump's inlet the head above the liquid's vapor pressure is what the source's pressure gives, less the pump's height above the source and the head lost on the way to it:
>
> $$
> \begin{aligned}
>   h_{\mathrm{suction}} &=  h_{1}  = \left(0.5{\color{#CC5F14}{52}}{\color{gray}{17}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00010}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.012_{\mathrm{corr}}}}}\right)\ \mathrm{m} 
> \end{aligned}
> $$
>
> Net positive suction head from a tank:
>
> $$
> \begin{aligned}
>   \mathrm{NPSH} &=    \frac{  p_{\mathrm{source}} - p_{v}  }{  \rho  \cdot  g  } - z_{\mathrm{pump}}  - h_{\mathrm{suction}} \\
>     &= \left( \frac{  1\ \mathrm{atm} - 2339{\color{gray}{.32}}\ \mathrm{Pa} \cdot \left( \frac{ 1\ \mathrm{atm} }{ 101325\ \mathrm{Pa} } \right)  }{  998.20{\color{gray}{72}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  } - 3\ \mathrm{m} \cdot \left( \frac{ 1\ \mathrm{m} \cdot \mathrm{s}^{2} \cdot \mathrm{atm} }{ 101325\ \mathrm{kg} } \right)  - 0.5{\color{#CC5F14}{52}}{\color{gray}{17}}\ \mathrm{m} \cdot \left( \frac{ 1\ \mathrm{m} \cdot \mathrm{s}^{2} \cdot \mathrm{atm} }{ 101325\ \mathrm{kg} } \right) \right) \cdot \left( \frac{ 101325\ \mathrm{kg} }{ 1\ \mathrm{m} \cdot \mathrm{s}^{2} \cdot \mathrm{atm} } \right) \\
>     &= \left(6.5{\color{#CC5F14}{59}}{\color{gray}{69}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00012}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.012_{\mathrm{corr}}}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> where $\mathrm{NPSH}$ is the net positive suction head available, $p_{\mathrm{source}}$ is the absolute pressure on the surface of the liquid drawn from, $p_{v}$ is the vapor pressure of the liquid, $z_{\mathrm{pump}}$ is the height of the pump's inlet above that surface, $h_{\mathrm{suction}}$ is the head lost in the suction line, and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). It is the definition of the suction head with the energy balance from the source's surface to the pump's inlet. A pump above the liquid has a positive height and loses by it; one below gains. It must exceed the suction head the pump requires, or the liquid boils at the inlet.
>
> The pump requires 3.0454 m at that flow rate, which is less than the head available, so the liquid doesn't boil at the inlet.
>
> <hr width="25%" align="left">
>
> <small><sup>†</sup> Uncertainty of Friction factor for all regimes (Churchill): ±15 % (White, 2016, Sec. 6.6).</small>
<!-- kj:end -->

Near its best efficiency a pump's power hardly changes with the flow rate. The friction factor's uncertainty then leaves little in the power, and that little isn't found well by raising and lowering the friction factor, which kiloJoule says ([where the estimate is poor](uncertainty.md#where-the-estimate-is-poor)):

<!-- kj:warns -->
```python
%%kilojoule
Wdot = line.power
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> Cell In[11], line 2: UncertaintyWarning: The uncertainty of Wdot, ± 0.0035 kW, is a poor estimate. It takes Wdot to change evenly over the uncertainties of what it's calculated from, and there it curves or jumps: with those values raised and lowered by their uncertainties, it averages about 6.971 kW, not 6.974. Monte Carlo doesn't take that: kj.setup(..., uncertainty={"monte_carlo": True}).
>   Wdot = line.power
> ```
>
> $$
> \begin{aligned}
>   \dot{W} &=  \underset{ line }{ power }  = \left(6.97{\color{#CC5F14}{43}}{\color{gray}{81}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000021}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.0035_{\mathrm{corr}}}}}\right)\ \mathrm{kW} 
> \end{aligned}
> $$
<!-- kj:end -->

A value given with [an uncertainty](uncertainty.md) is followed into every result, and the plot draws the operating point with its error bars:

```python
worn = kj.pipes.Pipe(L=Quantity(112, 'm'), D=Quantity(10.0, 'cm', uncertainty=0.3),
                     roughness=Quantity(0.15, 'mm', uncertainty=0.1), K=3.2)
unsure = kj.pipes.System(suction, worn, rho=rho, mu=mu, static_head=Quantity(12, 'm'), pump_after=1)
unsure.solve(pump=pump)
unsure.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/pipes-9.png)
<!-- kj:end -->

### The suction head

![A pump drawing from a tank below it: the lift and the suction line's losses take from the head at its inlet](../kilojoule/formulas/fluids/figures/suction_line.svg)

A liquid boils where its pressure falls to its vapor pressure, and a pump whose inlet is there cavitates. With `z_pump=`, the pump's height above the surface it draws from, and the liquid's vapor pressure (looked up when `fluid=` is given), the system has `NPSH_available`: the head at the pump's inlet above the vapor pressure. The pipes ahead of the pump, which `pump_after=` counts, are its suction line.

A pump given `NPSH_r=` has `NPSH_required` at the flow rate it runs at, and `cavitates` says whether the head available is below it.

```python
high = kj.pipes.System(suction, discharge, fluid=water, T=Quantity(60, 'degC'), static_head=Quantity(12, 'm'),
                       pump_after=1, z_pump=Quantity(7, 'm'))
high.solve(pump=pump)
print(high.NPSH_available, high.NPSH_required, high.cavitates)
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> (0.89417 ± 0.00052 ± 0.011_corr) m (3.069 ± 0.033 ± 0.078_corr) m True
> ```
<!-- kj:end -->

### Grade lines

![The energy grade line falls along a pipe by the head lost; the hydraulic grade line is a velocity head below it](../kilojoule/formulas/fluids/figures/grade_lines.svg)

`plot_grade_lines()` draws the energy grade line and the hydraulic grade line against the distance along the pipes. Heads are above the surface the liquid is taken from. A pipe's friction takes its head steadily along it, and its fittings' loss is drawn as one step at its end.

```python
line.solve(pump=pump)
line.plot_grade_lines();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/pipes-11.png)
<!-- kj:end -->

## Sizing a pipe

`Pipe.sized` finds the diameter that carries a flow rate at a head loss. The diameter is in the velocity, the Reynolds number and the relative roughness at once, so it is found numerically. Its steps show Swamee and Jain's explicit formula beside it, which is for a pipe without fittings.

```python
%%kilojoule
kj.pipes.Pipe.sized(Q=Quantity(18, 'L/s'), head_loss=Quantity(5, 'm'), L=Quantity(120, 'm'), rho=rho, mu=mu,
                    roughness=Quantity(45, 'um'), K=2)
```

<!-- kj:output -->
> [!example] Output
>
> **Sizing a pipe.** The head a pipe loses depends on its diameter through the velocity, the Reynolds number and the relative roughness at once:
>
> Head loss of a pipe with fittings:
>
> $$
> \begin{aligned}
>   h_L &= \frac{  \left( \frac{  f  \cdot  L  }{ D } + \Sigma K_L \right)  \cdot  {V}^{2}  }{  2  \cdot  g  }
> \end{aligned}
> $$
>
> where $h_L$ is the head loss, $f$ is the Darcy friction factor, $L$ is the length of the pipe, $D$ is the pipe diameter, $\Sigma K_L$ is the sum of the fittings' loss coefficients, $V$ is the mean velocity in the pipe, and $g$ is the gravitational acceleration. A head is an energy per unit weight of fluid, a height: the pressure drop is $\rho\thinspace g\thinspace h_L$.
>
> Friction factor for all regimes (Churchill, 1977b):<sup>†</sup>
>
> $$
> \begin{aligned}
>   f &=  8  \cdot  {\left({\left(\frac{ 8 }{ \mathrm{Re}_D }\right)}^{12} + {\left(A + B\right)}^{-1.5}\right)}^{\frac{ 1 }{ 12 }} 
> \end{aligned}
> $$
>
> where $f$ is the Darcy friction factor, $\mathrm{Re}_ D$ is the Reynolds number, $A$ is Churchill's turbulent term, $B$ is Churchill's transition term, $A = {\left( 2.457  \cdot  \mathrm{ ln }\left( \frac{ 1 }{ {\left(\frac{ 7 }{ \mathrm{Re}_ D }\right)}^{0.9} +  0.27  \cdot  \varepsilon/D  } \right) \right)}^{16}$, and $B = {\left(\frac{ 37530 }{ \mathrm{Re}_ D }\right)}^{16}$. It is $64/\mathrm{Re}$ in laminar flow and within a few percent of Colebrook's equation in turbulent flow, with a smooth passage between the two that has no jump, which suits a solver that must cross the transition.
>
> so the diameter that loses a given head has no closed form. For a pipe without fittings, Swamee and Jain's explicit formula is within a few percent of it:
>
> $$
> \begin{aligned}
>   \nu &=  \frac{ \mu }{ \rho } \\
>     &= \frac{ 0.0010{\color{gray}{02}}\ \mathrm{Pa} \cdot \mathrm{s} }{ 998.20{\color{gray}{72}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}} } \cdot \left( \frac{ 1\ \mathrm{kg} }{ 1\ \mathrm{m} \cdot \mathrm{Pa} \cdot \mathrm{s}^{2} } \right) \\
>     &= \left(1.0{\color{gray}{03}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.010}}}\right)\times 10^{-6}\ \frac{\mathrm{m}^{2}}{\mathrm{s}}
> \end{aligned}
> $$
>
> Pipe diameter for a flow rate and head loss (Swamee and Jain, 1976):<sup>‡</sup>
>
> $$
> \begin{aligned}
>   D_{\mathrm{estimate}} &=   0.66  \cdot  {\left( {\epsilon}^{1.25}  \cdot  {\left(\frac{  L  \cdot  {\dot{V}}^{2}  }{  g  \cdot  h_{L}  }\right)}^{4.75}  +   \nu  \cdot  {\dot{V}}^{9.4}   \cdot  {\left(\frac{ L }{  g  \cdot  h_{L}  }\right)}^{5.2} \right)}^{0.04} \\
>     &= 0.66  \cdot  {\left( {\left(45\ \mathrm{μm} \right)}^{1.25}  \cdot  {\left(\frac{  120\ \mathrm{m}  \cdot  {\left(18\ \frac{\mathrm{L}}{\mathrm{s}} \right)}^{2}  }{  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  \cdot  5\ \mathrm{m}  }\right)}^{4.75}  + 1.0{\color{gray}{03}}\times 10^{-6}\ \frac{\mathrm{m}^{2}}{\mathrm{s}}  \cdot  {\left(18\ \frac{\mathrm{L}}{\mathrm{s}} \right)}^{9.4}   \cdot  {\left(\frac{ 120\ \mathrm{m} }{  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  \cdot  5\ \mathrm{m}  }\right)}^{5.2} \cdot \left( \frac{ 6.309573 \times 10^{7}\ \mathrm{L}^{0.1} \cdot \mathrm{μm}^{1.25} }{ 1\ \mathrm{m}^{1.55} } \right)\right)}^{0.04} \cdot \left( \frac{ 36.30781\ \mathrm{m}^{0.19} \cdot \mathrm{mm} }{ 1\ \mathrm{L}^{0.38} \cdot \mathrm{μm}^{0.05} } \right) \\
>     &= \left(10{\color{#CC5F14}{5.0}}{\color{gray}{31}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.016}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 3.2_{\mathrm{corr}}}}}\right)\ \mathrm{mm}
> \end{aligned}
> $$
>
> where $D_{\mathrm{estimate}}$ is the pipe diameter, $\epsilon$ is the roughness height, $L$ is the length of the pipe, $\dot{V}$ is the volume flow rate, $h_{L}$ is the head loss, $\nu$ is the kinematic viscosity, and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). For turbulent flow, at Reynolds numbers from 5000 to 3e8, and a pipe without fittings. It is a fit to the Colebrook equation, within 3 % of its diameter over that range.
>
> The diameter itself was found by Brent's method, so that the head loss is the one given:
>
> | Result | |
> | --- | --- |
> | diameter | (105.311 ± 0.018 ± 2.9_corr) mm |
>
> With it, the head loss comes back:
>
> $$
> \begin{aligned}
>   V &=  \frac{ \dot{V} }{ \frac{  \pi  \cdot  {D}^{2}  }{ 4 } } \\
>     &= \frac{ 18\ \frac{\mathrm{L}}{\mathrm{s}} }{ \frac{   3.1416   \cdot  {\left(10{\color{#CC5F14}{5.3}}{\color{gray}{11}}\ \mathrm{mm} \right)}^{2}  }{ 4 } } \cdot \left( \frac{ 1000\ \mathrm{m} \cdot \mathrm{mm}^{2} }{ 1\ \mathrm{L} } \right) \\
>     &= \left(2{\color{#CC5F14}{.066}}{\color{gray}{48}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.00071}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.11_{\mathrm{corr}}}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   Re_{D} &=  \frac{   \rho  \cdot  V   \cdot  D  }{ \mu } \\
>     &= \frac{ 998.20{\color{gray}{72}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot  2{\color{#CC5F14}{.066}}{\color{gray}{48}}\ \frac{\mathrm{m}}{\mathrm{s}}   \cdot  10{\color{#CC5F14}{5.3}}{\color{gray}{11}}\ \mathrm{mm} \cdot \left( \frac{ 1\ \mathrm{Pa} \cdot \mathrm{s} }{ 1000\ \mathrm{kg} \cdot \mathrm{mm}/\left(\mathrm{m}^{2} \cdot \mathrm{s}\right) } \right) }{ 0.0010{\color{gray}{02}}\ \mathrm{Pa} \cdot \mathrm{s} } \\
>     &= \left(2.1{\color{gray}{69}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.022}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.060_{\mathrm{corr}}}}}\right)\times 10^{5}
> \end{aligned}
> $$
>
> Friction factor for all regimes (Churchill, 1977b):<sup>†</sup>
>
> $$
> \begin{aligned}
>   f &=   8  \cdot  {\left({\left(\frac{ 8 }{ Re_{D} }\right)}^{12} + {\left({\left( 2.457  \cdot  \mathrm{ ln }\left( \frac{ 1 }{ {\left(\frac{ 7 }{ Re_{D} }\right)}^{0.9} +  0.27  \cdot  \frac{ \epsilon }{ D }  } \right) \right)}^{16} + {\left(\frac{ 37530 }{ Re_{D} }\right)}^{16}\right)}^{-1.5}\right)}^{\frac{ 1 }{ 12 }} \\
>     &=  8  \cdot  {\left({\left(\frac{ 8 }{ 2.1{\color{gray}{69}}\times 10^{5} }\right)}^{12} + {\left({\left( 2.457  \cdot  \mathrm{ ln }\left( \frac{ 1 }{ {\left(\frac{ 7 }{ 2.1{\color{gray}{69}}\times 10^{5} }\right)}^{0.9} +  0.27  \cdot  \frac{ 45\ \mathrm{μm} \cdot \left( \frac{ 1\ \mathrm{mm} }{ 1000\ \mathrm{μm} } \right) }{ 10{\color{#CC5F14}{5.3}}{\color{gray}{11}}\ \mathrm{mm} }  } \right) \right)}^{16} + {\left(\frac{ 37530 }{ 2.1{\color{gray}{69}}\times 10^{5} }\right)}^{16}\right)}^{-1.5}\right)}^{\frac{ 1 }{ 12 }} \\
>     &= 0.01{\color{#CC5F14}{83}}{\color{gray}{98}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.000017}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.0027_{\mathrm{corr}}}}}
> \end{aligned}
> $$
>
> where $f$ is the Darcy friction factor and $Re_{D}$ is the Reynolds number. It is $64/\mathrm{Re}$ in laminar flow and within a few percent of Colebrook's equation in turbulent flow, with a smooth passage between the two that has no jump, which suits a solver that must cross the transition.
>
> Head loss of a pipe with fittings:
>
> $$
> \begin{aligned}
>   h_{\mathrm{check}} &=  \frac{  \left( \frac{  f  \cdot  L  }{ D } + K_{\mathrm{sum}} \right)  \cdot  {V}^{2}  }{  2  \cdot  g  } \\
>     &= \frac{  \left( \frac{  0.01{\color{#CC5F14}{83}}{\color{gray}{98}}  \cdot  120\ \mathrm{m}  }{ 10{\color{#CC5F14}{5.3}}{\color{gray}{11}}\ \mathrm{mm} } + 2.0 \cdot \left( \frac{ 1\ \mathrm{m} }{ 1000\ \mathrm{mm} } \right) \right)  \cdot  {\left(2{\color{#CC5F14}{.066}}{\color{gray}{48}}\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}  }{  2  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  } \cdot \left( \frac{ 1000\ \mathrm{mm} }{ 1\ \mathrm{m} } \right) \\
>     &= \left(5.00{\color{#CC5F14}{000}}{\color{gray}{00}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0000020}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.0034_{\mathrm{corr}}}}}\right)\ \mathrm{m}
> \end{aligned}
> $$
>
> where $h_{\mathrm{check}}$ is the head loss, $D$ is the pipe diameter, $K_{\mathrm{sum}}$ is the sum of the fittings' loss coefficients, $V$ is the mean velocity in the pipe, and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). A head is an energy per unit weight of fluid, a height: the pressure drop is $\rho\thinspace g\thinspace h_L$.
>
> <hr width="25%" align="left">
>
> <small><sup>†</sup> Uncertainty of Friction factor for all regimes (Churchill): ±15 % (White, 2016, Sec. 6.6).</small><br>
> <small><sup>‡</sup> Uncertainty of Pipe diameter for a flow rate and head loss (Swamee–Jain): ±3 % (White, 2016, Sec. 6.6).</small>
<!-- kj:end -->

The pipe it gives is a `Pipe` like any other, with `D` the diameter found. Pipes are made in standard sizes, so the next size up is the one to use.

## A network

![A network of pipes: the flows balance at each junction, and the head losses around each loop add up to nothing](../kilojoule/formulas/fluids/figures/pipe_network.svg)

A `Network` is pipes that meet at junctions. A reservoir is a place whose head is held, and a junction is a place where pipes meet and a flow may be drawn off. Each takes `at=(x, y)`, where to draw it.

```python
net = kj.pipes.Network(rho=rho, mu=mu)
net.reservoir('A', head=Quantity(60, 'm'), at=(0, 1))
net.junction('B', demand=Quantity(20, 'L/s'), at=(2, 1))
net.junction('C', demand=Quantity(35, 'L/s'), elevation=Quantity(10, 'm'), at=(1, 0))
net.pipe('A', 'B', L=Quantity(600, 'm'), D=Quantity(25, 'cm'))
net.pipe('A', 'C', L=Quantity(800, 'm'), D=Quantity(20, 'cm'))
net.pipe('B', 'C', L=Quantity(500, 'm'), D=Quantity(15.0, 'cm', uncertainty=0.5))
net.solve()
net.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/pipes-13.png)
<!-- kj:end -->

Results, each a dictionary by name: `flows`, `head_losses` and `velocities` by the pipes' names, and `heads` by the places'. A pipe's name is its two places', `'A-B'`, unless it is given one, and its flow is positive from the first place to the second. A junction given an `elevation` has a gage pressure in `pressures`.

```python
%%kilojoule
Vdot_BC = net.flows['B-C']
H_C = net.heads['C']
p_C = net.pressures['C']
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \dot{V}_{\mathrm{BC}} &=  {\underset{ net }{ flows }}_{ {B-C} }  = \left(10{\color{gray}{.90}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.49}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.0020_{\mathrm{corr}}}}}\right)\ \frac{\mathrm{L}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   H_{C} &=  {\underset{ net }{ heads }}_{ C }  = \left(58{\color{#CC5F14}{.0}}{\color{gray}{33}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.072}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 0.30_{\mathrm{corr}}}}}\right)\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   p_{C} &=  {\underset{ net }{ pressures }}_{ C }  = \left(47{\color{#CC5F14}{0}}{\color{gray}{.20}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.70}}}\thinspace {\color{#CC5F14}{{\scriptstyle \pm\thinspace 2.9_{\mathrm{corr}}}}}\right)\ \mathrm{kPa} 
> \end{aligned}
> $$
<!-- kj:end -->

The unknowns are the heads at the junctions. With a head at each of its ends a pipe carries one flow, and the heads are changed together, by Newton's method, until the flows balance at every junction. `net.unbalanced` is what is left, as a part of the largest demand. A line that ends in the network shows this with the flows found and a check of one pipe. The Hardy Cross method, which does the same by hand a loop at a time, is in the formula library as `hardy_cross_correction`.

## A bend

![The fluid in a bend as a control volume: the pressure on its two ends, the momentum the flow brings in and carries out, and the force on the bend](../kilojoule/formulas/fluids/figures/pipe_bend_forces.svg)

A `Bend` is a bend, a reducer or a nozzle, and has the force the flow puts on it. The flow comes in along x and leaves turned through `angle`, counterclockwise, in a horizontal plane. The force is the momentum balance on the fluid inside: the pressure on its two ends, and the momentum the flow brings in and carries out. Pressures are gage pressures.

```python
bend = kj.pipes.Bend(angle=Quantity(90, 'deg'), D_in=Quantity(30, 'cm'), D_out=Quantity(20, 'cm'),
                     Q=Quantity(0.2, 'm^3/s'), rho=rho, p_in=Quantity(150, 'kPa'))
bend.plot();
```

<!-- kj:output -->
> [!example] Output
>
> ![What the cell draws](_static/guides/pipes-15.png)
<!-- kj:end -->

Results: `F_x` and `F_y` (the force of the fluid on the bend, along the way the flow comes in and a quarter turn counterclockwise from it), `force`, `direction`, `V_in`, `V_out` and `p_out`. The bend's supports, or the bolts of its flanges, hold it with the opposite force.

The pressure where the flow leaves is from the energy balance between the two ends, less a loss where `K=` gives the bend a loss coefficient. Give `p_out=` in its place where it is known: `Quantity(0, 'kPa')` for a nozzle that discharges to the atmosphere, which is a bend of no angle.

A line that ends in the bend shows its steps:

```python
%%kilojoule
bend
```

<!-- kj:output -->
> [!example] Output
>
> **The force on a bend.** The fluid in the bend is the control volume. Its ends are pressed on by the fluid outside them, and the flow brings momentum in by one end and carries it out by the other. The force the bend's wall puts on the fluid makes up the balance, and the fluid pushes back on the bend with the opposite force:
>
> Force on a pipe bend, along the inlet:
>
> $$
> \begin{aligned}
>   F_x &=   p_1  \cdot  A_1  +   \rho  \cdot  \dot{V}   \cdot  V_1  -  \left(  p_2  \cdot  A_2  +   \rho  \cdot  \dot{V}   \cdot  V_2  \right)  \cdot  \mathrm{ cos }\left( \theta \right)  
> \end{aligned}
> $$
>
> where $F_x$ is the force of the fluid on the bend, along the direction the flow comes in by; $p_1$ is the gage pressure where the flow comes in; $A_1$ is the area where the flow comes in; $\rho$ is the density of the fluid; $\dot{V}$ is the volume flow rate; $V_1$ is the mean velocity where the flow comes in; $p_2$ is the gage pressure where the flow leaves; $A_2$ is the area where the flow leaves; $V_2$ is the mean velocity where the flow leaves; and $\theta$ is the angle the flow is turned through. Pressures are gage pressures, since the atmosphere presses on the outside of the bend all around. The bend lies in a horizontal plane, so that weight has no part. Its supports, or the bolts of its flanges, hold it with the opposite force. A nozzle or a reducer is a bend that turns the flow through no angle.
>
> Force on a pipe bend, across the inlet:
>
> $$
> \begin{aligned}
>   F_y &=  -\left(  p_2  \cdot  A_2  +   \rho  \cdot  \dot{V}   \cdot  V_2  \right)  \cdot  \mathrm{ sin }\left( \theta \right) 
> \end{aligned}
> $$
>
> where $F_y$ is the force of the fluid on the bend, at right angles to the direction the flow comes in by, toward the side it turns to; $p_2$ is the gage pressure where the flow leaves; $A_2$ is the area where the flow leaves; $\rho$ is the density of the fluid; $\dot{V}$ is the volume flow rate; $V_2$ is the mean velocity where the flow leaves; and $\theta$ is the angle the flow is turned through. It is positive toward the side the flow is turned to, and comes out negative: the fluid pushes the bend away from the turn. Pressures are gage pressures, and the bend lies in a horizontal plane.
>
> The velocities, from the flow rate and the two areas:
>
> $$
> \begin{aligned}
>   A_{1} &=  \frac{  \pi  \cdot  {D_{1}}^{2}  }{ 4 } \\
>     &= \frac{   3.1416   \cdot  {\left(30\ \mathrm{cm} \right)}^{2}  }{ 4 } \cdot \left( \frac{ 1\ \mathrm{m}^{2} }{ 10000\ \mathrm{cm}^{2} } \right) \\
>     &= 0.070686\ \mathrm{m}^{2}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   A_{2} &=  \frac{  \pi  \cdot  {D_{2}}^{2}  }{ 4 } \\
>     &= \frac{   3.1416   \cdot  {\left(20\ \mathrm{cm} \right)}^{2}  }{ 4 } \cdot \left( \frac{ 1\ \mathrm{m}^{2} }{ 10000\ \mathrm{cm}^{2} } \right) \\
>     &= 0.031416\ \mathrm{m}^{2}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   V_{1} &=  \frac{ \dot{V} }{ A_{1} } \\
>     &= \frac{ 0.2\ \frac{\mathrm{m}^{3}}{\mathrm{s}} }{ 0.070686\ \mathrm{m}^{2} } \\
>     &= \left(2{\color{gray}{.83}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.80}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   V_{2} &=  \frac{ \dot{V} }{ A_{2} } \\
>     &= \frac{ 0.2\ \frac{\mathrm{m}^{3}}{\mathrm{s}} }{ 0.031416\ \mathrm{m}^{2} } \\
>     &= \left({\color{gray}{6.4}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.8}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> The pressure where the flow leaves, from the energy balance between the two ends at one height:
>
> Bernoulli's equation:
>
> $$
> \begin{aligned}
>   p_{2} &=  p_{1} + \frac{  \rho  \cdot  \left(  {V_{1}}^{2} - {V_{2}}^{2}  \right)  }{ 2 } +   \rho  \cdot  g   \cdot  \left(  z_{1} - z_{2}  \right) \\
>     &= 150\ \mathrm{kPa} + \frac{  998.20{\color{gray}{72}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot  \left(  {\left(2{\color{gray}{.83}}\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2} - {\left({\color{gray}{6.4}}\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}  \right)  }{ 2 } +   998.20{\color{gray}{72}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}   \cdot  \left(  0\ \mathrm{m} - 0\ \mathrm{m}  \right) \\
>     &= \left(13{\color{gray}{3.8}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 9.2}}}\right)\ \mathrm{kPa}
> \end{aligned}
> $$
>
> where $p_{2}$ is the pressure at point 2, $p_{1}$ is the pressure at point 1, $\rho$ is the density of the fluid, $V_{1}$ is the speed at point 1, $V_{2}$ is the speed at point 2, $z_1 = 0\ \mathrm{m}$ (its default), $z_2 = 0\ \mathrm{m}$ (its default), and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). $p + \rho\thinspace V^{2}/2 + \rho\thinspace g\thinspace z$ stays the same along a streamline: where the flow speeds up or climbs, its pressure falls. It leaves out friction, so it suits short, smooth stretches of flow (nozzles, contractions, the flow around a body outside its boundary layer), not long pipes.
>
> The force of the fluid on the bend:
>
> Force on a pipe bend, along the inlet:
>
> $$
> \begin{aligned}
>   F_{x} &=    p_{1}  \cdot  A_{1}  +   \rho  \cdot  \dot{V}   \cdot  V_{1}  -  \left(  p_{2}  \cdot  A_{2}  +   \rho  \cdot  \dot{V}   \cdot  V_{2}  \right)  \cdot  \mathrm{ cos }\left( \theta \right) \\
>     &=  150\ \mathrm{kPa}  \cdot  0.070686\ \mathrm{m}^{2} \cdot \left( \frac{ 1\ \mathrm{kN} }{ 1\ \mathrm{kPa} \cdot \mathrm{m}^{2} } \right) + 998.20{\color{gray}{72}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot  0.2\ \frac{\mathrm{m}^{3}}{\mathrm{s}}   \cdot  2{\color{gray}{.83}}\ \frac{\mathrm{m}}{\mathrm{s}} \cdot \left( \frac{ 1\ \mathrm{kN} }{ 1000\ \mathrm{kg} \cdot \mathrm{m}/\mathrm{s}^{2} } \right) -  \left(  13{\color{gray}{3.8}}\ \mathrm{kPa}  \cdot  0.031416\ \mathrm{m}^{2}  +   998.20{\color{gray}{72}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot  0.2\ \frac{\mathrm{m}^{3}}{\mathrm{s}}   \cdot  {\color{gray}{6.4}}\ \frac{\mathrm{m}}{\mathrm{s}}  \right)  \cdot  \mathrm{ cos }\left( 90\ \mathrm{deg} \right) \\
>     &= \left(11{\color{gray}{.17}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.32}}}\right)\ \mathrm{kN}
> \end{aligned}
> $$
>
> where $F_{x}$ is the force of the fluid on the bend, along the direction the flow comes in by; $p_{1}$ is the gage pressure where the flow comes in; $A_{1}$ is the area where the flow comes in; $\dot{V}$ is the volume flow rate; $V_{1}$ is the mean velocity where the flow comes in; $p_{2}$ is the gage pressure where the flow leaves; $A_{2}$ is the area where the flow leaves; $V_{2}$ is the mean velocity where the flow leaves; and $\theta$ is the angle the flow is turned through. Pressures are gage pressures, since the atmosphere presses on the outside of the bend all around. The bend lies in a horizontal plane, so that weight has no part. Its supports, or the bolts of its flanges, hold it with the opposite force. A nozzle or a reducer is a bend that turns the flow through no angle.
>
> Force on a pipe bend, across the inlet:
>
> $$
> \begin{aligned}
>   F_{y} &=   -\left(  p_{2}  \cdot  A_{2}  +   \rho  \cdot  \dot{V}   \cdot  V_{2}  \right)  \cdot  \mathrm{ sin }\left( \theta \right) \\
>     &=  -\left(  13{\color{gray}{3.8}}\ \mathrm{kPa}  \cdot  0.031416\ \mathrm{m}^{2}  +   998.20{\color{gray}{72}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}  \cdot  0.2\ \frac{\mathrm{m}^{3}}{\mathrm{s}}   \cdot  {\color{gray}{6.4}}\ \frac{\mathrm{m}}{\mathrm{s}}  \right)  \cdot  \mathrm{ sin }\left( 90\ \mathrm{deg} \right) \\
>     &= \left(-5{\color{gray}{.47}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.43}}}\right)\ \mathrm{kN}
> \end{aligned}
> $$
>
> where $F_{y}$ is the force of the fluid on the bend, at right angles to the direction the flow comes in by, toward the side it turns to. It is positive toward the side the flow is turned to, and comes out negative: the fluid pushes the bend away from the turn. Pressures are gage pressures, and the bend lies in a horizontal plane.
>
> $$
> \begin{aligned}
>   F &=  {\left({F_{x}}^{2} + {F_{y}}^{2}\right)}^{0.5} \\
>     &= {\left({\left(11{\color{gray}{.17}}\ \mathrm{kN} \right)}^{2} + {\left(-5{\color{gray}{.47}}\ \mathrm{kN} \right)}^{2}\right)}^{0.5} \\
>     &= \left(12{\color{gray}{.44}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.48}}}\right)\ \mathrm{kN}
> \end{aligned}
> $$
>
> The supports of the bend, or the bolts of its flanges, hold it with the opposite force.
<!-- kj:end -->

## Not here yet

- Pumps, valves and tanks that fill inside a network. A network's pipes are driven by its reservoirs' heads.
- Flow that changes with time: a tank that drains through a line, and water hammer, which has a formula (`water_hammer`).
- A gas whose density changes along the pipe: see [a duct with friction](compressible.md#a-duct-with-friction).
- A liquid that isn't Newtonian in a pipe system. [`kj.rheology`](rheology.md) has one in a single pipe.
