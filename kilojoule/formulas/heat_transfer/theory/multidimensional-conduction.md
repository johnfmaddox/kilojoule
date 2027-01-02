---
title: Conduction in two and three dimensions
summary: Steady conduction when the heat spreads in more than one direction. Shape factors cover the standard arrangements, spreading resistances a small heat source on a larger body, and the finite-difference equations anything else.
builds_on: [shape-factor, thermal-resistance, finite-difference-method, fouriers-law]
---

# Conduction in two and three dimensions

## When one direction isn't enough

In a plane wall the heat goes straight across, and the surfaces of constant temperature are planes. Around a buried pipe, in the corner of a furnace wall or under a small chip on a large plate, the heat fans out. The temperature depends on two or three coordinates, and the wall formulas of [Steady conduction](steady-conduction.md) don't fit.

The physics is the same. [Fourier's law](../../concepts/fouriers-law.md) holds at every point, with the heat flowing at a right angle to the lines of constant temperature, and in a steady state no energy piles up anywhere. For a constant conductivity and no heat generation, the two together give Laplace's equation for the temperature:

$$
\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} = 0
$$

This page has three ways around solving it yourself: a shape factor, a spreading resistance, and a numerical solution on a grid.

## Shape factors

Two things follow from Laplace's equation. It has no property of the material in it, so between two surfaces at uniform temperatures $T_1$ and $T_2$ the pattern of temperatures depends only on the geometry. And it's satisfied just as well when every temperature difference is doubled, so the heat rate is proportional to $T_1 - T_2$, as it is to the conductivity. What's left is a length, the [conduction shape factor](../../concepts/shape-factor.md) $S$: $q = Sk(T_1 - T_2)$. It has been worked out for many arrangements.

![Standard arrangements with known shape factors: buried spheres and cylinders, cylinders in solids, edges and corners of walls, a square channel](../figures/shape_factors.svg)

A shape factor is a [thermal resistance](../../concepts/thermal-resistance.md) in another form, $R_t = 1/(Sk)$, so a two-dimensional part goes into a circuit with the one-dimensional parts around it.

## Spreading resistance

Heat that enters a body through a small patch of its surface is crowded together near the patch and spreads out as it goes deeper. The crowding costs an extra temperature rise at the source, and the spreading resistance measures it. For a circular source of radius $a$ at one temperature, on a body of conductivity $k$ much larger than the source, it's $1/(4ka)$. The size of the body isn't in it, because most of the temperature drop is within a few radii of the source.

On a plate of finite size that's cooled on its far side, a heat spreader, the spreading resistance adds to the plate's one-dimensional resistance. It depends on the size of the source, the thickness and size of the plate, and the cooling. The same crowding is behind the [contact resistance](../../concepts/contact-resistance.md) between two rough surfaces, where the heat is squeezed through small spots.

## Any other shape: finite differences

When no formula fits, the [finite-difference method](../../concepts/finite-difference-method.md) solves for the temperatures numerically. The solid is covered with a grid of nodes, and an energy balance on the block of material around each node gives an equation that links its temperature to its neighbors'. Inside the solid, on a square grid, each temperature is the average of the four around it. Nodes on a surface have their own equations, with convection or a heat flux in them.

![Five kinds of node on a square grid, each with its neighbors and its block of material](../figures/finite_difference_nodes.svg)

Written for every node, these are a set of linear equations. The node formulas here show them one at a time, and kiloJoule's grid solver builds and solves them for a whole shape.

## Choosing a formula

| Your problem | Start with | Also |
|---|---|---|
| Two surfaces at fixed temperatures in a standard arrangement: a buried pipe, a pipe in a block, a wall's edge | [Conduction shape factor](../conduction_shape_factor.toml), then [Shape factor heat rate](../shape_factor_heat_rate.toml) | its [resistance](../shape_factor_resistance.toml) for a circuit; [two arcs of a circle](../arc_shape_factor.toml) |
| An object at one temperature deep inside a large medium | [Object in an infinite medium](../infinite_medium_conduction.toml) | the [dimensionless conduction heat rate](../dimensionless_conduction_heat_rate.toml) |
| A small heat source on a much larger body | [Circular source on a large body](../half_space_disk_resistance.toml) | an [elliptical](../half_space_ellipse_resistance.toml), [rectangular](../half_space_rectangle_resistance.toml) or [polygonal](../half_space_polygon_resistance.toml) source |
| A source on a plate or disk cooled on the far side | [Rectangular source on a plate](../rectangle_spreading_resistance.toml), [Circular source on a disk](../disk_spreading_resistance.toml) | the [temperature over the plate](../rectangle_spreading_temperature.toml) |
| Any other shape or surface condition | [Finite-difference node](../finite_difference_node.toml) | [Conduction on a grid](../../../../docs/conduction.md) |

A shape factor holds only between two surfaces that are each at one temperature, and only where the dimensions are as its figure shows them: a cylinder much longer than its diameter, an object buried deep enough. The conductivity is that of the medium between the surfaces. All of these are steady-state results, and a large mass such as the ground around a pipe can take a long time to reach a steady state. On a grid, solve again with half the spacing to see whether the answer has settled.

## Example: a brick chimney

A brick chimney is 600 mm square outside, with a square flue 200 mm across down its middle. The hot gas keeps the flue's surface at 200 °C, and the outside surface is at 30 °C. How much heat does each metre of the chimney's height lose?

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("heat transfer", T="degC")
-->

```python
brick = kj.solid.Properties("clay brick")
W_o = Quantity(600, "mm")
w_i = Quantity(200, "mm")
L_ch = Quantity(1, "m")
T_1 = Quantity(200, "degC")
T_2 = Quantity(30, "degC")
```

The walls are as thick as the flue is wide, so the corners carry a good part of the heat, and this is the square channel of the shape factors. The brick's conductivity is taken at the mean of the two surface temperatures. For comparison, the last line treats the four walls as plane walls on the flue's area, with no corners.

```python
%%kilojoule
T_m = T_2 + (T_1 - T_2)/2
k_brick = brick.k(T_m)
S_ch = kj.formulas.conduction_shape_factor(L=L_ch, w=w_i, W=W_o, system="square channel")
q_ch = kj.formulas.shape_factor_heat_rate(S=S_ch, k=k_brick, T_1=T_1, T_2=T_2).to("W")
R_ch = kj.formulas.shape_factor_resistance(S=S_ch, k=k_brick).to("K/W")
q_walls = kj.formulas.wall_conduction_heat_rate(k=k_brick, A=4*w_i*L_ch, L=(W_o - w_i)/2, T_1=T_1, T_2=T_2, geometry="plane wall").to("W")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   T_{m} &=  T_{2} + \frac{  T_{1} - T_{2}  }{ 2 } \\
>     &= 30\ \mathrm{{}^{\circ}C} + \frac{  200\ \mathrm{{}^{\circ}C} - 30\ \mathrm{{}^{\circ}C}  }{ 2 } \\
>     &= 115.0\ \mathrm{{}^{\circ}C}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   k_{\mathrm{brick}} &=  \underset{ \mathrm{brick} }{ k }\left( T_{m} \right)  = \underset{ \mathrm{brick} }{ k }\left( 115.0\ \mathrm{{}^{\circ}C} \right) = \left(0.7{\color{gray}{58}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.076}}}\right)\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}
> \end{aligned}
> $$
>
> Conduction shape factor (Schneider, 1955; Hahne and Grigull, 1975; Yovanovich, 1998), for $\frac{ W }{ w } \ge 1.41$, system = square channel:
>
> $$
> \begin{aligned}
>   S_{\mathrm{ch}} &=  \frac{   2  \cdot  \pi   \cdot  L_{\mathrm{ch}}  }{   0.93  \cdot  \mathrm{ ln }\left( \frac{ W_{o} }{ w_{i} } \right)  - 0.05  } \\
>     &= \frac{   2  \cdot   3.1416    \cdot  1\ \mathrm{m}  }{   0.93  \cdot  \mathrm{ ln }\left( \frac{ 600\ \mathrm{mm} }{ 200\ \mathrm{mm} } \right)  - 0.05  } \\
>     &= 6.4661\ \mathrm{m}
> \end{aligned}
> $$
>
> where $L_{\mathrm{ch}}$ is the length of the cylinder, channel or ellipses; of a spheroid along its axis; for a corner of three walls, the wall thickness; $W_{o}$ is the outer width of the square channel; and $w_{i}$ is the distance between the centers (two cylinders, two spheres, or neighbors in a row); side of the square or triangular solid; width of the hexagonal solid across its flats; inner width of the square channel. Each system holds where its dimensions are as the figure shows them: a buried object's depth $z$ is to its center; a long cylinder's length $L$ is much larger than its diameter (and than $z$ or $w$ where they appear). For a plane, cylindrical or spherical wall, $S = A/L$, $2\thinspace\pi\thinspace L/\ln(r_{2}/r_{1})$ and $4\thinspace\pi\thinspace r_{1}\thinspace r_{2}/(r_{2} - r_{1})$.
>
> Shape factor heat rate:
>
> $$
> \begin{aligned}
>   q_{\mathrm{ch}} &=    S_{\mathrm{ch}}  \cdot  k_{\mathrm{brick}}   \cdot  \left(  T_{1} - T_{2}  \right) \\
>     &=   6.4661\ \mathrm{m}  \cdot  0.7{\color{gray}{58}}\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}   \cdot  \left(  200\ \mathrm{{}^{\circ}C} - 30\ \mathrm{{}^{\circ}C}  \right) \\
>     &= \left(8{\color{gray}{33}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 83}}}\right)\ \mathrm{W}
> \end{aligned}
> $$
>
> where $q_{\mathrm{ch}}$ is the heat rate from boundary 1 to boundary 2, $k_{\mathrm{brick}}$ is the thermal conductivity of the medium, $T_{1}$ is the temperature of boundary 1, and $T_{2}$ is the temperature of boundary 2.
>
> Two-dimensional conduction resistance:
>
> $$
> \begin{aligned}
>   R_{\mathrm{ch}} &=  \frac{ 1 }{  S_{\mathrm{ch}}  \cdot  k_{\mathrm{brick}}  } \\
>     &= \frac{ 1 }{  6.4661\ \mathrm{m}  \cdot  0.7{\color{gray}{58}}\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}  } \\
>     &= \left(0.2{\color{gray}{04}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.021}}}\right)\ \frac{\mathrm{K}}{\mathrm{W}}
> \end{aligned}
> $$
>
> where $R_{\mathrm{ch}}$ is the conduction resistance.
>
> Wall conduction heat rate (Carslaw and Jaeger, 1959), for geometry = plane wall:
>
> $$
> \begin{aligned}
>   q_{\mathrm{walls}} &=  \frac{   k_{\mathrm{brick}}  \cdot    4  \cdot  w_{i}   \cdot  L_{\mathrm{ch}}    \cdot  \left(  T_{1} - T_{2}  \right)  }{ \frac{  W_{o} - w_{i}  }{ 2 } } \\
>     &= \frac{   0.7{\color{gray}{58}}\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}  \cdot    4  \cdot  200\ \mathrm{mm}   \cdot  1\ \mathrm{m}    \cdot  \left(  200\ \mathrm{{}^{\circ}C} - 30\ \mathrm{{}^{\circ}C}  \right)  }{ \frac{  600\ \mathrm{mm} - 200\ \mathrm{mm}  }{ 2 } } \\
>     &= \left(5{\color{gray}{15}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 52}}}\right)\ \mathrm{W}
> \end{aligned}
> $$
>
> where $q_{\mathrm{walls}}$ is the heat rate through the wall, $k_{\mathrm{brick}}$ is the thermal conductivity, $T_{1}$ is the temperature of surface 1 (the inner surface), and $T_{2}$ is the temperature of surface 2 (the outer surface). $q$ is positive from surface 1 to surface 2 (from $r_{1}$ to $r_{2}$ for a cylinder or sphere).
<!-- kj:end -->

The same chimney on a grid, by finite differences, with nodes 12.5 mm apart:

```python
grid = kj.conduction.Grid(width=W_o, height=W_o, dx=Quantity(12.5, "mm"), k=k_brick)
grid.remove(lambda x, y: (abs(x - W_o/2) < w_i/2) & (abs(y - W_o/2) < w_i/2))
flue = grid.fix(T_1, "inside")
outside = grid.fix(T_2, "outside")
T_grid = grid.solve()
```

```python
%%kilojoule
qprime_grid = flue.heat_rate
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   {q}'_{\mathrm{grid}} &=  \underset{ flue }{ \verb!heat_rate! }  = 804.93\ \frac{\mathrm{W}}{\mathrm{m}} 
> \end{aligned}
> $$
<!-- kj:end -->

The shape factor gives 833 W for each metre of height. Four plane walls on the flue's area would give 515 W, 38 percent less, because that picture leaves out the corners. The grid gives 805 W, and a finer grid moves it only a little, toward 800 W. The difference of about 4 percent between the formula and the grid is the accuracy to expect of this shape factor, which is a fitted formula. It's well inside the 10 percent uncertainty of the brick's conductivity, which the first result carries.

## Where to go from here

- The one-dimensional walls and the circuits a shape factor goes into: [Steady conduction](steady-conduction.md).
- The same grid, marching in time: [Transient conduction](transient-conduction.md).
- The grid solver, with other shapes, materials and surface conditions: [Conduction on a grid](../../../../docs/conduction.md).
