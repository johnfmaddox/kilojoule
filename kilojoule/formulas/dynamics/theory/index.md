---
title: Dynamics
summary: How bodies move. This subject starts with kinematics, the description of a motion by its position, velocity and acceleration, for a particle on a line and on a curved path, a projectile, and one particle as seen from another or tied to it by a rope.
---

# Dynamics

## What dynamics is

Statics is about bodies that stay where they are. Dynamics is about bodies whose motion changes. It has two halves. Kinematics describes a motion: where a body is, how fast it moves and how its velocity changes, with no question of why. Kinetics adds the cause, the forces that produce the acceleration. Every kinetics problem has a kinematics problem inside it, since Newton's second law gives an acceleration and the question is usually about a position or a speed. The formulas here are kinematics.

The body in these topics is a particle: a body small enough, for the question asked, that only where it is matters and not which way it faces. A car on a highway is a particle when the question is how far it travels, and is not one when the question is whether it tips over in a curve.

## Three quantities, two derivatives

A motion is described by three quantities. The position says where the particle is. The velocity is the rate at which the position changes, and the acceleration is the rate at which the velocity changes:

$$
v = \frac{\mathrm{d}s}{\mathrm{d}t} \qquad a = \frac{\mathrm{d}v}{\mathrm{d}t}
$$

So any one of the three, known as a function of time, gives the other two: by differentiating to go from position toward acceleration, and by integrating to come back. Integrating needs a value to start from, such as the position and the velocity at the first instant. Most of kinematics is this pair of definitions, applied with care about signs and directions.

![A particle on a line, with its position from an origin, its velocity and its acceleration](../figures/rectilinear_motion.svg)

## Direction matters as much as size

Position, velocity and acceleration are vectors: each has a size and a direction. On a straight line the direction is carried by a sign, and the work is to choose which way is positive and keep to it. On a curved path the direction changes from instant to instant, and a velocity whose direction changes is changing, so a particle that rounds a curve at a steady speed is accelerating. That one idea is behind the acceleration toward the center of a circle, the tension in a string that whirls a stone, and the force a road must supply to a car in a turn.

## The same vector in different components

A vector can be split into components along any pair of directions at right angles, and a good choice makes a problem short. Three choices cover nearly every plane motion.

| Components | Directions | Suits |
|---|---|---|
| Rectangular | fixed $x$ and $y$ axes | motions whose two directions don't affect each other, as a projectile's |
| Normal and tangential | along the path, and across it toward the inside of the curve | a path that is known ahead: a road, a track, a wire |
| Polar | along the line from a fixed point, and across it | a particle on a turning arm, or located by a distance and an angle |

The components differ and the vector is the same: its size comes out the same from any of the three.

## The topics, and an order to read them

Read them in order. Each uses the one before.

| Topic | The question it answers |
|---|---|
| [Motion along a line](line.md) | How are position, velocity and acceleration related when there is one direction? |
| [Motion along a curved path](curved-paths.md) | What changes when the direction of the velocity changes too? |
| [Projectiles](projectiles.md) | Where does a thrown body go? |
| [Relative and constrained motion](relative-constrained.md) | How does one particle move as seen from another, or when a rope ties them together? |

## What to know first

Derivatives and integrals of simple functions, and the chain rule. Vectors in a plane: components, the size of a vector from its components, and adding two vectors tip to tail. Sines, cosines and the solution of a triangle.

In kiloJoule, `kj.setup("dynamics")` gives a notebook the names of this subject: `t`, `s`, `v`, `a` and the rest are time, position, velocity and acceleration, a vector's value is written with unit vectors, and an unknown may come out negative. See [Starting a notebook](../../../../docs/setup.md). The tools that work a motion through, with its plots and steps, are in [Particles in motion](../../../../docs/dynamics.md).

## Where to go from here

- The same two derivatives, applied to the velocity of a fluid at every point of a flow: [Flow fields](../../fluids/theory/kinematics.md).
- Vectors, their derivatives and their display in a notebook: [Matrices, index notation and vector calculus](../../../../docs/matrices.md).
