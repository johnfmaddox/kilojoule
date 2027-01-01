---
title: Internal forces in a member
summary: The force and the moment that one part of a member exerts on the rest across a section, found by cutting the member there and balancing one piece. They are an axial force, a shear force, a bending moment and a torque.
group: Solid mechanics
symbol: M
terms: [internal force, axial force, shear force, bending moment]
formulas: [solids.moment_shear_relation, solids.shear_load_relation]
builds_on: [stress]
---

# Internal forces in a member

## Cut, and balance one piece

The loads on a member are applied at a few places, but every section of it carries something. To find what, cut the member at the section in thought, keep one piece, and draw every force on that piece. The other piece acts on it across the cut with a force and a moment, and those are whatever the piece needs to be in equilibrium. This is the method of sections, and it is statics. No property of the material enters.

## Four kinds

For a straight member, the force and the moment on a section are named by their directions.

| On the section | Name | What it does to the member |
|---|---|---|
| Force along the axis | Axial force, $P$ | stretches or shortens it |
| Force across the axis | Shear force, $V$ | slides one section past the next |
| Moment about an axis in the section | Bending moment, $M$ | bends it |
| Moment about the member's own axis | Torque, $T$ | twists it |

Each gives its own pattern of [stress](stress.md) over the section: a uniform normal stress from $P$, a normal stress that changes from tension on one side to compression on the other from $M$, and shear stresses from $V$ and $T$. The topics on axial loading, torsion and bending take them one at a time, and the stresses of several acting together add.

## Diagrams

In a beam the shear force and the bending moment change along the length. A plot of each against position shows where they are largest, which is where to check the stresses. Two relations tie the plots to the loading: the shear force changes along the beam [at the rate of the distributed load](../solids/shear_load_relation.toml), and the bending moment changes [at the rate of the shear force](../solids/moment_shear_relation.toml). So the bending moment is largest where the shear force passes through zero.

![A beam's distributed load, shear force and bending moment in their positive senses](../solids/figures/beam_sign_convention.svg)

A sign convention has to be chosen and kept. In kiloJoule's formulas a bending moment is positive when it bends the beam so that it sags, with its top in compression.

## When statics isn't enough

The method needs the reactions at the supports first. With more supports than equilibrium has equations for, they can't be found by statics alone, and the member is [statically indeterminate](statically-indeterminate.md): how it deforms has to be brought in too.
