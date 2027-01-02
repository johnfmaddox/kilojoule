---
title: Projectiles
summary: A body thrown near the ground, with air drag left out, moves at a constant velocity horizontally and at a constant acceleration vertically. The two motions share only the time, and together they trace a parabola.
---

# Projectiles

## Two motions that share a clock

Once a ball leaves the hand, and with air drag left out, the only force on it is its weight, straight down. So it has no horizontal acceleration, and its vertical acceleration is the acceleration of gravity, $g$, downward: 9.81 m/s² near the earth's surface. With $x$ horizontal and $y$ upward:

$$
x = x_0 + v_0 \cos\theta\ t \qquad y = y_0 + v_0 \sin\theta\ t - \tfrac{1}{2} g t^2 \qquad v_y = v_0 \sin\theta - g t
$$

$v_0$ is the launch speed and $\theta$ the launch angle above the horizontal. These are the relations for a constant acceleration from [motion along a line](line.md), used twice. The horizontal velocity stays $v_0 \cos\theta$ for the whole flight. The two directions don't affect each other, and the time is all they share: a ball dropped and a ball thrown level from the same height land together.

## The path is a parabola

Removing the time from the two position equations gives the height at each horizontal distance $x$ from the launch point:

$$
y = y_0 + x \tan\theta - \frac{g x^2}{2 v_0^2 \cos^2\theta}
$$

At the peak the vertical velocity is zero. The velocity there is not zero: the projectile still moves horizontally at $v_0 \cos\theta$. On the way down it passes each height at the speed it had there on the way up.

![The path of a projectile, with its launch speed and angle, its peak height and its range](../figures/projectile_path.svg)

## Over level ground

When the projectile lands at the height it left from, three results come out in closed form: the range $R$, the time of flight $t_f$ and the height $h$ of the peak.

$$
R = \frac{v_0^2 \sin 2\theta}{g} \qquad t_f = \frac{2 v_0 \sin\theta}{g} \qquad h = \frac{v_0^2 \sin^2\theta}{2 g}
$$

The range is greatest at 45°. Two angles equally above and below 45°, such as 30° and 60°, give the same range: one path is low and quick, the other high and slow. These three hold only over level ground. For a launch from a cliff, or a target above or below the launch point, go back to the position equations with the height of the landing.

## What the model leaves out

Air drag. For a dense, slow body such as a shot or a thrown stone the error is small. For a golf ball, a baseball or a shuttlecock it is not: drag shortens the range and steepens the descent, and spin adds a lift force of its own. The model also takes gravity as constant and the ground as flat, which is right for any range that is short beside the size of the earth.

## Choosing a formula

| You want | Formula |
|---|---|
| Where the projectile is at a time | [Projectile: horizontal position](../projectile_horizontal_position.toml), [Projectile: height](../projectile_height.toml) |
| Its vertical velocity at a time | [Projectile: vertical velocity](../projectile_vertical_velocity.toml) |
| Its height at a horizontal distance, with no time: clearing a wall, reaching a target | [Projectile: path](../projectile_trajectory.toml) |
| How far it goes over level ground | [Projectile: range over level ground](../projectile_range.toml) |
| How long it is in the air over level ground | [Projectile: time of flight over level ground](../projectile_time_of_flight.toml) |
| How high it rises above the launch point | [Projectile: height of the peak](../projectile_peak_height.toml) |

Most problems give some of the launch speed, the angle and a point of the path, and ask for the rest. Write the two position equations at the known point and solve the pair: two equations, so two unknowns, usually the time and one more. kiloJoule's [projectile](../../../../docs/dynamics.md) takes any set of givens that fixes the flight and finds the rest, with both angles where there are two.

## Example: a free kick over a wall

A ball is kicked from the ground at 20 m/s, 35° above the horizontal, toward a wall of players 2 m high that stands 9 m away. Does it clear the wall? Where does it come down, how high does it go, and how long is it in the air?

The wall is a point of the path at a known distance, so the path's equation gives the height there with no need for the time. The rest are the three results for level ground. The formulas take standard gravity unless another value is given.

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("dynamics")
-->

```python
%%kilojoule
v_0 = Quantity(20, "m/s")
theta_0 = Quantity(35, "deg")
y_wall = kj.formulas.projectile_trajectory(x=Quantity(9, "m"), v_0=v_0, theta=theta_0)
R = kj.formulas.projectile_range(v_0=v_0, theta=theta_0)
h = kj.formulas.projectile_peak_height(v_0=v_0, theta=theta_0)
t_f = kj.formulas.projectile_time_of_flight(v_0=v_0, theta=theta_0)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   v_{0} &=  20\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \theta_{0} &=  35\ \mathrm{deg} 
> \end{aligned}
> $$
>
> Projectile: path:
>
> $$
> \begin{aligned}
>   y_{\mathrm{wall}} &=   y_{0} +  9\ \mathrm{m}  \cdot  \mathrm{ tan }\left( \theta_{0} \right)  - \frac{  g  \cdot  {9\ \mathrm{m}}^{2}  }{   2  \cdot  {v_{0}}^{2}   \cdot  {\mathrm{ cos }\left( \theta_{0} \right)}^{2}  } \\
>     &=  0\ \mathrm{m} +  9\ \mathrm{m}  \cdot  \mathrm{ tan }\left( 35\ \mathrm{deg} \right)  - \frac{  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  \cdot  {\left(9\ \mathrm{m} \right)}^{2}  }{   2  \cdot  {\left(20\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}   \cdot  {\left(\mathrm{ cos }\left( 35\ \mathrm{deg} \right) \right)}^{2}  } \\
>     &= 4.8221\ \mathrm{m}
> \end{aligned}
> $$
>
> where $y_{\mathrm{wall}}$ is the height at the distance $x$, $\theta_{0}$ is the launch angle above the horizontal, $v_{0}$ is the launch speed, and $y_{0} = 0\ \mathrm{m}$ and $g = 9.80665\ \mathrm{m/s^{2}}$ (their defaults). The path is a parabola. Solved for the launch angle that passes through a given point it has two roots, a low path and a high one, or none if the point is out of reach.
>
> Projectile: range over level ground:
>
> $$
> \begin{aligned}
>   R &=  \frac{  {v_{0}}^{2}  \cdot  \mathrm{ sin }\left(  2  \cdot  \theta_{0}  \right)  }{ g } \\
>     &= \frac{  {\left(20\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}  \cdot  \mathrm{ sin }\left(  2  \cdot  35\ \mathrm{deg}  \right)  }{ 9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}} } \\
>     &= 38.329\ \mathrm{m}
> \end{aligned}
> $$
>
> where $R$ is the range and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). The range is greatest at 45 degrees, and the same for two angles equally above and below it. For a landing higher or lower than the launch, use the path's equation.
>
> Projectile: height of the peak:
>
> $$
> \begin{aligned}
>   h &=  \frac{  {v_{0}}^{2}  \cdot  {\mathrm{ sin }\left( \theta_{0} \right)}^{2}  }{  2  \cdot  g  } \\
>     &= \frac{  {\left(20\ \frac{\mathrm{m}}{\mathrm{s}} \right)}^{2}  \cdot  {\left(\mathrm{ sin }\left( 35\ \mathrm{deg} \right) \right)}^{2}  }{  2  \cdot  9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}}  } \\
>     &= 6.7095\ \mathrm{m}
> \end{aligned}
> $$
>
> where $h$ is the height of the peak above the launch point and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). At the peak the vertical velocity is zero, and the speed is the launch speed times the cosine of the launch angle.
>
> Projectile: time of flight over level ground:
>
> $$
> \begin{aligned}
>   t_{f} &=  \frac{   2  \cdot  v_{0}   \cdot  \mathrm{ sin }\left( \theta_{0} \right)  }{ g } \\
>     &= \frac{   2  \cdot  20\ \frac{\mathrm{m}}{\mathrm{s}}   \cdot  \mathrm{ sin }\left( 35\ \mathrm{deg} \right)  }{ 9.8067\ \frac{\mathrm{m}}{\mathrm{s}^{2}} } \\
>     &= 2.3395\ \mathrm{s}
> \end{aligned}
> $$
>
> where $t_{f}$ is the time of flight and $g = 9.80665\ \mathrm{m/s^{2}}$ (its default). It reaches its peak at half this time.
<!-- kj:end -->

The ball passes the wall 4.8 m above the ground, well clear, reaches 6.7 m and comes down 38 m away after 2.3 s. A second angle sends the ball to the same place at the same speed. The tool finds it from the speed and the range, with `path="high"` for the higher of the two:

```python
lob = kj.dynamics.Projectile(v_0=v_0, range=R, path="high")
```

```python
%%kilojoule
theta_high = lob.angle
h_high = lob.peak_height
t_high = lob.time_of_flight
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \theta_{\mathrm{high}} &=  \underset{ lob }{ angle }  = 55.0\ \mathrm{deg} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h_{\mathrm{high}} &=  \underset{ lob }{ \verb!peak_height! }  = 13.685\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   t_{\mathrm{high}} &=  \underset{ lob }{ \verb!time_of_flight! }  = 3.3412\ \mathrm{s} 
> \end{aligned}
> $$
<!-- kj:end -->

The two angles, 35° and 55°, are equally below and above 45°. The high path rises twice as far and takes longer, which matters to a goalkeeper.

## Where to go from here

- The two components and the speed along a path in general: [Motion along a curved path](curved-paths.md).
- A projectile as seen from a moving car or another projectile: [Relative and constrained motion](relative-constrained.md).
- A launch from a height, a target, both angles, the path drawn and the steps shown: [Particles in motion](../../../../docs/dynamics.md).
