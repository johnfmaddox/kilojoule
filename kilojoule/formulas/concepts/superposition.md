---
title: Superposition
summary: When a response is in proportion to what causes it, the effect of several causes acting together is the sum of their separate effects. It lets a hard problem be split into simple ones whose answers are known.
group: Solid mechanics
symbol: delta
terms: [superposition]
builds_on: [hookes-law]
---

# Superposition

## Effects that add

A beam deflects 2 mm under one load and 3 mm at the same point under another. Under both together it deflects 5 mm. That looks too obvious to need a name, but it is true only because the beam's response is linear: each deflection and each stress is in proportion to its load. Then the stress, strain or deflection from several loads is the sum of what each gives alone. This is the principle of superposition.

## When it holds

Two conditions make the response linear.

- **The material follows [Hooke's law](hookes-law.md).** Once any part yields, stress is no longer in proportion to strain, and the effects of two loads don't add.
- **The deformations are small**, so that the loads act on what is nearly the undeformed shape. The exception that matters is a member in compression: an axial force on a column that has already bent a little bends it further, so the axial and the sideways loads don't act separately. That interaction is [buckling](buckling.md).

## What it is used for

- **Combined loading.** A shaft that is bent and twisted, or a bar that is pulled and bent, is handled one load at a time. The [stresses](stress.md) at a point from each are then added, normal with normal and shear with shear, as the formula for a [force with a bending moment](../solids/combined_axial_bending_stress.toml) does.
- **Beam deflections.** The tables of beams give the deflection for one load at a time, as the [simply supported beam](../solids/simply_supported_beam_deflection.toml) formula does. A beam with several loads is the sum of the table's cases.
- **Statically indeterminate members.** Take away the extra support, find the deflection there from the loads, find the deflection from the support's unknown force, and require the two to cancel: see [statically indeterminate members](statically-indeterminate.md).

## A caution

Add quantities of the same kind at the same point and in the same direction. Stresses on the same plane add. Principal stresses from two loadings don't, because their directions differ: add the components first, then find the [principal stresses](principal-stresses.md) of the total. Energy doesn't add either, since [strain energy](strain-energy.md) goes as the square of the load.

The idea isn't special to solids. Any linear problem allows it, and it is how solutions of steady conduction and of potential flow are built from simpler ones.
