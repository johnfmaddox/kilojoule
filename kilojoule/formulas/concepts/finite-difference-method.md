---
title: Finite-difference method
summary: A numerical method for conduction. The solid is divided into a grid of nodes, an energy balance on each node gives one algebraic equation, and solving the equations together gives the temperature at every node.
group: Conduction
terms: [finite difference, finite-difference method]
applies_to: [conduction=numerical]
formulas: [heat_transfer.finite_difference_node, heat_transfer.finite_difference_node_transient]
builds_on: [conservation-of-energy, fouriers-law, fourier-number, biot-number]
---

# Finite-difference method

## A grid in place of a field

Exact solutions exist for simple shapes with simple conditions at their surfaces. For anything else, the temperature is found numerically, and a formula marked `numerical` is a piece of such a method. The finite-difference method replaces the continuous temperature field with its values at the nodes of a grid, a distance $\Delta x$ apart. Each node stands for the small block of material around it.

![Five kinds of node on a square grid, each with its neighbors and its block of material: inside the solid, at an internal corner, on a plane surface and at an external corner with convection, and on a surface with a heat flux](../heat_transfer/figures/finite_difference_nodes.svg)

An [energy balance](conservation-of-energy.md) on a block needs the heat that conducts in from each neighbor. [Fourier's law](fouriers-law.md) gives it, with the gradient taken as the difference of the two nodes' temperatures over $\Delta x$. For a node inside a solid in a steady state, on a square grid and with no heat generation, the four conduction terms sum to zero and leave

$$
T_{m+1,n} + T_{m-1,n} + T_{m,n+1} + T_{m,n-1} - 4T_{m,n} = 0
$$

$T_{m,n}$ is the node's temperature and the other four are its neighbors': each temperature is the average of the four around it.

## Surfaces, and solving

A node on a surface has a smaller block, half or a quarter of a full one, and its balance has a term for convection or for a heat flux at the surface. The [node formulas](../heat_transfer/finite_difference_node.toml) give the common cases. There's one equation for each node whose temperature is unknown, and together they're a set of linear equations, solved all at once as a matrix equation or by sweeping through the nodes again and again until the values settle.

Every equation is an energy balance, so the heat rates through the boundaries always add up, on a coarse grid as on a fine one. That doesn't make the answer right. Halve the spacing and solve again, until the result stops changing.

## Marching in time

When temperatures change with time, each block also stores energy, and the [balance](../heat_transfer/finite_difference_node_transient.toml) links a node's temperature at one time step to the next. The explicit method takes the neighbors' temperatures at the present step, so each new temperature comes straight from known values. It's stable only for short steps: the grid [Fourier number](fourier-number.md) $\alpha \Delta t/\Delta x^2$, with $\Delta t$ the time step, can be no more than 1/4 for an interior node of a two-dimensional grid, and less for a node with convection, by an amount that depends on the grid [Biot number](biot-number.md) $h\Delta x/k$. Beyond the limit the computed temperatures swing more wildly with every step. The implicit method takes the neighbors at the new step. Every step then means solving a set of equations, but any step is stable.

kiloJoule's [grid solver](../../../docs/conduction.md) builds and solves these equations for a whole shape.
