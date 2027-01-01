---
title: Heat and mass transfer analogy
summary: Convection of heat and convection of a species obey equations of the same form. So a heat transfer correlation for a shape is also its mass transfer correlation, and either coefficient gives the other.
group: Mass transfer
terms: [heat and mass transfer analogy, analogy between heat and mass transfer]
formulas: [mass_transfer.heat_mass_transfer_analogy, mass_transfer.chilton_colburn_mass_analogy]
builds_on: [sherwood-number, nusselt-number, schmidt-number, lewis-number]
---

# Heat and mass transfer analogy

## One solution for two problems

In a [boundary layer](boundary-layer.md) the flow carries heat along the surface while conduction spreads it outward, at a rate set by the thermal diffusivity $\alpha$. The flow carries a species along in the same way while [diffusion](ficks-law.md) spreads it outward, at a rate set by the diffusion coefficient $D_{AB}$. The two equations have the same form. So for the same shape, the same flow and the same kind of condition at the surface, they have the same solution once it's written without dimensions:

| Heat transfer | Mass transfer |
|---|---|
| temperature $T$ | concentration $C_A$ or $\rho_A$ |
| thermal diffusivity $\alpha$ | diffusion coefficient $D_{AB}$ |
| [convection coefficient](convection-coefficient.md) $h$ | [mass transfer coefficient](mass-transfer-coefficient.md) $h_m$ |
| [Nusselt number](nusselt-number.md) $hL/k$ | [Sherwood number](sherwood-number.md) $h_m L/D_{AB}$ |
| [Prandtl number](prandtl-number.md) $\nu/\alpha$ | [Schmidt number](schmidt-number.md) $\nu/D_{AB}$ |

![The velocity, thermal and concentration boundary layers on one plate, for a Prandtl number of 3 and a Schmidt number of 0.6: the thermal layer is the thinnest and the concentration layer the thickest](figures/boundary_layers_three.svg)

## Using it

There are two ways. The first is to take the heat transfer correlation for the shape, $\mathrm{Nu} = f(\mathrm{Re}, \mathrm{Pr})$, and read it as $\mathrm{Sh} = f(\mathrm{Re}, \mathrm{Sc})$ with the same $f$.

The second is for a surface whose $h$ is already known. Correlations vary as $\mathrm{Pr}^n$ and as $\mathrm{Sc}^n$, with $n$ usually 1/3, so dividing one by the other [gives](../mass_transfer/heat_mass_transfer_analogy.toml)

$$
\frac{h}{h_m} = \rho c_p \mathrm{Le}^{1-n}
$$

with the fluid's density and specific heat, and $\mathrm{Le} = \alpha/D_{AB}$ the [Lewis number](lewis-number.md). Friction joins in as well: the [Chilton–Colburn analogy](heat-and-momentum-analogy.md) gives [both coefficients from the friction coefficient](../mass_transfer/chilton_colburn_mass_analogy.toml).

## When it holds

The conditions at the surface must match: a uniform surface temperature goes with a uniform surface concentration. The rate of mass transfer must be low, so that the species leaving the surface doesn't push the boundary layer away from it. Fast evaporation breaks this. And nothing may be in one equation that isn't in the other, such as a chemical reaction in the fluid.

In free convection, buoyancy can come from differences of concentration as well as of temperature, so the Grashof number is built on the [difference of density](../mass_transfer/mass_grashof_number.toml).
