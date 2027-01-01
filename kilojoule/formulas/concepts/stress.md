---
title: Stress
summary: The force that one part of a body exerts on the part beside it, for each unit of the area between them. A normal stress pulls or pushes straight across that area, and a shear stress acts along it.
group: Solid mechanics
symbol: sigma
terms: [stress, normal stress, shear stress, bearing stress]
formulas: [solids.normal_stress, solids.direct_shear_stress]
builds_on: []
---

# Stress

## Force per unit area

Cut a loaded body in two with an imagined plane. For each half to stay in balance, the other half must push or pull on it across the cut. That force is spread over the cut's area, and the force on each unit of area is the stress there. Its unit is the pascal, one newton per square meter. The stresses in machine parts and structures are millions of pascals, so they are given in megapascals: $1\ \mathrm{MPa} = 1\ \mathrm{N/mm^2}$.

A thick bar carries more force than a thin one of the same material, but both fail at about the same stress. That is why stress, and not force, is compared with a material's [strength](strength-and-factor-of-safety.md).

![A bar in tension with the stress over a section and the stretch of its length](../solids/figures/axial_bar.svg)

## Normal and shear

The force on a cut has a part straight across the cut and a part along it.

- **Normal stress**, $\sigma$, is the part at right angles to the cut. It is tension when it pulls the two halves apart, counted positive, and compression when it presses them together. A bar pulled by a force $P$ along its axis has the [normal stress](../solids/normal_stress.toml) $\sigma = P/A$ over a section of area $A$.
- **Shear stress**, $\tau$, is the part along the cut, which tries to slide one half past the other. A pin that holds two plates together is sheared across the section between them, with the [average shear stress](../solids/direct_shear_stress.toml) $\tau = V/A$.

Where two parts press on each other, the normal stress on the surface between them is called a bearing stress.

## It depends on the plane

The stress at a point isn't one number. Cut the same bar at an angle and the same force gives both a normal stress and a shear stress on the tilted cut. A full account of the stress at a point gives the stresses on three faces of a small cube there, and from those the stresses on any other plane follow. The planes on which the normal stress is largest are found with the [principal stresses](principal-stresses.md).

![A small cube of material with the normal and shear stresses on its faces](../solids/figures/stress_element.svg)

## An average, and the real thing

$P/A$ and $V/A$ are averages over a section. Far from where the load is applied and from any change of shape the real stress is close to the average. Near a hole, a notch or a point of loading it rises well above it: see [stress concentration](stress-concentration.md). In a twisted shaft or a bent beam the stress isn't uniform at all, and its pattern comes from how the member deforms.

## In a fluid

A fluid has stress too. At rest it carries only a normal stress that is the same on every plane, its pressure: see [hydrostatic pressure](hydrostatic-pressure.md). It carries a shear stress only while it flows, in proportion to how fast it is sheared, and the ratio of the two is its [viscosity](viscosity.md). A solid differs in that it holds a shear stress while standing still.
