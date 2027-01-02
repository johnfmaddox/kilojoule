---
title: Energy methods and impact
summary: The work done in deforming an elastic member is stored in it as strain energy. Keeping account of that energy gives deflections without the deformed shape, and the stresses when a load arrives with a blow.
builds_on: [strain-energy, hookes-law, internal-forces]
---

# Energy methods and impact

## Work stored

Push down slowly on a diving board and it bends. The force does work, and since the board springs back when the force is let go, none of that work was lost. It was stored in the bent board as [strain energy](../../concepts/strain-energy.md).

A load that is applied slowly grows from zero together with the deflection it causes. Its work is the area under the line of force against deflection, which for an elastic member is a triangle: half the final force times the final deflection. So the strain energy of a member is $U = \tfrac12 P\delta$, and since $\delta$ is in proportion to $P$, the energy goes as the square of the load.

## Bars, shafts and beams

Each kind of loading stores energy in the same form: the internal force squared, times the length, over twice the stiffness.

| Loading | Strain energy |
|---|---|
| Axial force $P$ | $P^2 L/(2AE)$ |
| Torque $T$ | $T^2 L/(2GJ)$ |
| Bending moment $M$ | $M^2 L/(2EI)$ |

When the internal force changes along the member, as the bending moment does in most beams, the energy of each short length is added up by an integral. The energies of different kinds of loading in one member add. For each unit of volume, the energy is $\sigma^2/(2E)$, which also says where in a part the energy is: in the most highly stressed material.

## Castigliano's theorem

The strain energy of a member is a function of the loads on it. Castigliano's theorem says that the deflection at a load, in the direction of that load, is the rate at which the strain energy grows as the load grows:

$$
\delta = \frac{\partial U}{\partial P}
$$

![A beam under a force, with the deflection at the force](../figures/castigliano.svg)

So a deflection comes from the [internal forces](../../concepts/internal-forces.md) alone, with no need for the deformed shape. The method handles what the tables of beams don't: frames with corners, curved members such as rings and hooks, and trusses. For the deflection at a point with no load, put an imaginary load there, take the derivative, and then set it to zero. For a support that statics can't find, require that the deflection there be zero.

## Impact

A load that arrives suddenly does more than the same load resting in place. Drop a weight on a beam from a height $h$. At the lowest point of the motion the weight has stopped, and all the potential energy it lost is strain energy in the beam. Setting the two equal gives the impact factor, the ratio of the largest deflection, force and stress to those the weight would cause at rest:

$$
n_i = 1 + \sqrt{1 + \frac{2h}{\delta_{st}}}
$$

where $\delta_{st}$ is the static deflection under the weight.

![A weight dropped onto a beam from a height](../figures/impact.svg)

Two things stand out. A load released from no height at all, just let go in contact, gives a factor of 2: a suddenly applied load doubles the stress. And the factor is smaller when $\delta_{st}$ is larger, so a flexible member suffers less from a blow than a stiff one. Springs, crumple zones and packing foam all work this way, by giving the energy more distance to be absorbed over.

The formula assumes that the member stays elastic, that the weight doesn't bounce, and that the member's own mass is small, so it overestimates. That is the safe side.

## Choosing a formula

| The question | Formula |
|---|---|
| Energy stored in a bar under an axial force | [Strain energy of a bar](../axial_strain_energy.toml) |
| Energy stored in a shaft under a torque | [Strain energy of a shaft](../torsional_strain_energy.toml) |
| Energy stored in a beam under a uniform moment | [Strain energy of a beam](../bending_strain_energy.toml) |
| Energy in each unit of volume | [Strain energy density](../strain_energy_density.toml) |
| Deflection at a load, from the energy | [Castigliano's theorem](../castigliano_theorem.toml) |
| Stress and deflection when a weight is dropped | [Impact factor](../impact_factor.toml) |

The static deflection in the impact factor is the deflection of the member at the point of the blow, under the falling weight resting there. Find it from the tables of beams or from $PL/(AE)$. Strain energies of separate loads on the same member don't add, because the energy goes as the square of the load: find the total internal force first.

## Example: a weight dropped on a beam

A weight of 500 N falls 50 mm onto the middle of a simply supported steel beam that spans 2 m. The beam's section has a second moment of area of 400 cm⁴ and a section modulus of 50 cm³, and the modulus of elasticity is 200 GPa. Find the largest deflection and bending stress.

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
-->

```python
W_drop = Quantity(500, "N")
h_drop = Quantity(50, "mm")
L_beam = Quantity(2, "m")
I_beam = Quantity(400, "cm^4")
S_beam = Quantity(50, "cm^3")
E_steel = Quantity(200, "GPa")
```

First find what the weight would do at rest, then multiply by the impact factor.

```python
%%kilojoule
delta_st = kj.formulas.beam_maximum_deflection(support="simply supported", load="center force", P=W_drop, L=L_beam, E=E_steel, I=I_beam).to("mm")
M_st = kj.formulas.beam_maximum_moment(support="simply supported", load="center force", P=W_drop, L=L_beam).to("N*m")
sigma_st = (M_st/S_beam).to("MPa")
n_i = kj.formulas.impact_factor(h=h_drop, delta_st=delta_st)
delta_max = (n_i*delta_st).to("mm")
sigma_max = (n_i*sigma_st).to("MPa")
```

<!-- kj:output -->
> [!example] Output
>
> Largest deflection of a beam (Timoshenko, 1955), for support = simply supported, load = center force:
>
> $$
> \begin{aligned}
>   \delta_{\mathrm{st}} &=  \frac{  W_{\mathrm{drop}}  \cdot  {L_{\mathrm{beam}}}^{3}  }{   48  \cdot  E_{\mathrm{steel}}   \cdot  I_{\mathrm{beam}}  } \\
>     &= \frac{  500\ \mathrm{N}  \cdot  {\left(2\ \mathrm{m} \right)}^{3}  }{   48  \cdot  200\ \mathrm{GPa}   \cdot  400\ \mathrm{cm}^{4}  } \cdot \left( \frac{ 100\ \mathrm{cm}^{4} \cdot \mathrm{GPa} \cdot \mathrm{mm} }{ 1\ \mathrm{m}^{3} \cdot \mathrm{N} } \right) \\
>     &= 0.10417\ \mathrm{mm}
> \end{aligned}
> $$
>
> where $\delta_{\mathrm{st}}$ is the largest deflection, $W_{\mathrm{drop}}$ is the force on the beam, $L_{\mathrm{beam}}$ is the length of the beam, $E_{\mathrm{steel}}$ is the modulus of elasticity (Young's modulus), and $I_{\mathrm{beam}}$ is the second moment of area of the section about its neutral axis. A cantilever's is at its free end; a simply supported or built-in beam's is at its middle; the propped cantilever's is at 0.579 of its length from the built-in end.
>
> Largest bending moment in a beam (Timoshenko, 1955), for support = simply supported, load = center force:
>
> $$
> \begin{aligned}
>   M_{\mathrm{st}} &=  \frac{  W_{\mathrm{drop}}  \cdot  L_{\mathrm{beam}}  }{ 4 } \\
>     &= \frac{  500\ \mathrm{N}  \cdot  2\ \mathrm{m}  }{ 4 } \\
>     &= 250.0\ \mathrm{m} \cdot \mathrm{N}
> \end{aligned}
> $$
>
> where $M_{\mathrm{st}}$ is the largest bending moment. A cantilever's is at its built-in end; a simply supported beam's is at its middle; a built-in beam's and a propped cantilever's are at the built-in ends.
>
> $$
> \begin{aligned}
>   \sigma_{\mathrm{st}} &=  \frac{ M_{\mathrm{st}} }{ S_{\mathrm{beam}} } \\
>     &= \frac{ 250.0\ \mathrm{m} \cdot \mathrm{N} }{ 50\ \mathrm{cm}^{3} } \cdot \left( \frac{ 1\ \mathrm{MPa} }{ 1\ \mathrm{m} \cdot \mathrm{N}/\mathrm{cm}^{3} } \right) \\
>     &= 5.0\ \mathrm{MPa}
> \end{aligned}
> $$
>
> Impact factor of a falling weight:
>
> $$
> \begin{aligned}
>   n_{i} &=  1 + \sqrt{1 + \frac{  2  \cdot  h_{\mathrm{drop}}  }{ \delta_{\mathrm{st}} }} \\
>     &= 1 + \sqrt{1 + \frac{  2  \cdot  50\ \mathrm{mm}  }{ 0.10417\ \mathrm{mm} }} \\
>     &= 32.0
> \end{aligned}
> $$
>
> where $n_{i}$ is the impact factor, $h_{\mathrm{drop}}$ is the height the weight falls before it touches, and $\delta_{\mathrm{st}}$ is the deflection under the weight at rest. A load put on all at once from no height still gives twice the static deflection. The softer the structure, the smaller the factor.
>
> $$
> \begin{aligned}
>   \delta_{\mathrm{max}} &=   n_{i}  \cdot  \delta_{\mathrm{st}} \\
>     &=  32.0  \cdot  0.10417\ \mathrm{mm} \\
>     &= 3.3333\ \mathrm{mm}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \sigma_{\mathrm{max}} &=   n_{i}  \cdot  \sigma_{\mathrm{st}} \\
>     &=  32.0  \cdot  5.0\ \mathrm{MPa} \\
>     &= 160.0\ \mathrm{MPa}
> \end{aligned}
> $$
<!-- kj:end -->

At rest the weight deflects the beam a tenth of a millimeter and stresses it to 5 MPa, which is nothing. Dropped from 50 mm, it has an impact factor of 32. The beam deflects 3.3 mm and the stress reaches 160 MPa, as if the beam carried 16 kN. The beam is stiff, so it stops the weight in a very short distance, and that takes a large force. A beam of the same section in a material a tenth as stiff would have an impact factor of about 11, and a third of the stress.

## Where to go from here

- The deflections that the tables give directly: [Deflection of beams](deflection.md).
- Energy in each unit of volume as a test for yielding: [Failure criteria](failure.md).
- Energy released by a growing crack: [Stress concentration and fracture](fracture.md).
- A spring, which is a part designed to store strain energy: [Contact, springs and plates](contact-springs-plates.md).
