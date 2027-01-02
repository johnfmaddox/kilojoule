---
title: Solid mechanics
summary: How solid parts carry load. What goes on inside a bar, a shaft or a beam when forces act on it, how much it deforms, and when it yields, breaks, buckles or wears out. Often called mechanics of materials or strength of materials.
builds_on: [stress, strain, hookes-law, strength-and-factor-of-safety, internal-forces]
---

# Solid mechanics

## What it is

Statics finds the forces on a structure by treating every part as rigid. It can say that a rod carries 60 kN. It can't say whether the rod will hold, or how far it will stretch. Those answers depend on what the rod is made of and on the size and shape of its section. Solid mechanics is the study of that: the forces inside a loaded part, the deformation that goes with them, and the ways a part fails.

The subject here is the one usually called mechanics of materials, or strength of materials. It treats the members that machines and structures are built from, bars, shafts, beams, columns, vessels and plates, with formulas simple enough to use by hand.

## Three questions

Nearly every problem asks one of three things about a part.

- **Is it strong enough?** The [stress](../../concepts/stress.md) in it must stay below the material's [strength](../../concepts/strength-and-factor-of-safety.md), by a margin.
- **Is it stiff enough?** Its deflection or twist must stay within what the design allows. A floor can be strong enough and still bounce.
- **Is it stable?** A slender part in compression can [buckle](../../concepts/buckling.md) sideways long before its material is near its strength.

A fourth comes with time. A load that repeats can start a crack and drive it through a part that carries the same load easily once: that is [fatigue](../../concepts/fatigue.md).

## How a problem goes

The steps are the same for every kind of member.

1. **Find the loads and the reactions**, by statics.
2. **Cut the member** where the answer is wanted, and find the [internal forces](../../concepts/internal-forces.md) on the cut: an axial force, a shear force, a bending moment, a torque.
3. **Turn each into a stress.** Each kind of internal force gives its own pattern of stress over the section, which comes from how the member deforms.
4. **Combine the stresses** at the point that matters, and compare with the strength.
5. **Find the deformation**, if stiffness is the question.

Behind step 3 are three ideas that return in every topic: the forces must balance, the deformed pieces must still fit together, and the material ties [stress to strain](../../concepts/hookes-law.md). Where statics alone can't find the forces, the second and third supply the missing equations.

## The topics

1. [Stress, strain and material behavior](basics.md): the two quantities everything else is written in, Hooke's law, and what a tension test tells about a material.
2. [Axial loading](axial.md): bars pulled or pushed along their length, and the stress that a change of temperature causes.
3. [Torsion](torsion.md): shafts that are twisted, and the power they carry.
4. [Bending and shear in beams](bending.md): the stresses in a member loaded across its length.
5. [Deflection of beams](deflection.md): how far a beam moves, and beams with more supports than statics can handle.
6. [Properties of sections](sections.md): the second moment of area and the other numbers that describe a section's shape.
7. [Stress and strain at a point](transformation.md): the same state of stress seen on other planes, principal stresses and Mohr's circle.
8. [Failure criteria](failure.md): when a part under stresses in several directions yields or breaks.
9. [Pressure vessels, cylinders and disks](vessels.md): tanks, pipes, press fits and spinning disks.
10. [Columns and buckling](columns.md): members in compression that fail by bowing sideways.
11. [Energy methods and impact](energy.md): strain energy, Castigliano's theorem and a falling weight.
12. [Fatigue](fatigue.md): failure under loads that repeat.
13. [Stress concentration and fracture](fracture.md): holes, notches and cracks.
14. [Contact, springs and plates](contact-springs-plates.md): curved bodies pressed together, coil springs and round plates.

The first five are the core, in the order to read them, with the sixth beside the two on beams. Topics 7 and 8 are needed as soon as a part carries more than one kind of load. The rest stand on their own and can be read as they are needed.

## What to know first

Statics: free-body diagrams, the equilibrium of forces and moments, and the centroid of an area. A little calculus, for the idea of an integral over an area and for the slope of a curve. No earlier topic of kiloJoule's formulas is needed.

## In kiloJoule

Three tools work whole problems that a single formula can't. [`kj.stress`](../../../../docs/stress.md) takes the stress or the strain at a point and finds the principal values, the largest shear stress and the factor of safety, with Mohr's circle drawn. [`kj.sections`](../../../../docs/sections.md) finds the properties of a section made of simple shapes. [`kj.beams`](../../../../docs/beams.md) finds the reactions, the shear force and bending moment diagrams, the deflection and the stresses of a beam on any supports. Each names the formulas it uses and shows its steps.
