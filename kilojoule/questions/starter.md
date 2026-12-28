---
title: Convection concepts
---

# Convection concepts

<!-- One question of each type. A comment like this one is never shown to students. -->

## 1. Boundary layer growth [2 points] <!--[choice]-->

Air flows over a flat plate at a steady speed. How does the local heat transfer coefficient change along the laminar part of the boundary layer?

- [ ] It increases with distance from the leading edge
- [x] It decreases with distance from the leading edge
- [ ] It stays the same

> [!feedback]
> The layer thickens downstream, so the temperature gradient at the wall falls.

## 2. Raising the coefficient [3 points] <!--[select]-->

Which changes raise the average heat transfer coefficient for laminar flow over a flat plate?

- [x] A higher free-stream speed
- [x] A shorter plate
- [ ] A more viscous fluid with the same conductivity, density and specific heat
- [x] A fluid with a higher conductivity and the same viscosity, density and specific heat

## 3. Transition [3 points] <!--[blank]-->

Near the leading edge the flow is {{laminar; streamline}}. It becomes turbulent at a Reynolds number of about {{5e5 +- 10%}}, where the heat transfer coefficient {{[x] increases; decreases; stays the same}}.

## 4. Dimensionless groups [4 points] <!--[table bank extra="buoyancy to viscous forces"]-->

| Group         | Symbol          | What it compares                             |
| ------------- | --------------- | -------------------------------------------- |
| Reynolds      | $\mathrm{Re}$   | {{inertia to viscous forces}}                |
| Prandtl       | $\mathrm{Pr}$   | {{momentum to thermal diffusivity}}          |
| Nusselt       | $\mathrm{Nu}$   | {{convection to conduction in the fluid}}    |
| Biot          | $\mathrm{Bi}$   | {{conduction to convection resistance}}      |

## 5. Flow and correlation [3 points] <!--[match]-->

Match each flow to the length its Reynolds number is based on.

- Flow along a flat plate => distance from the leading edge
- Flow across a cylinder => outside diameter
- Flow in a rectangular duct => hydraulic diameter
- => wall thickness

## 6. Why fins are thin [3 points] <!--[short lines=4]-->

In two or three sentences, explain why many thin fins usually transfer more heat than a few thick ones of the same total volume.

> [!answer]
> Thin fins have more surface area for the same volume, and metal conducts well enough that they stay close to the base temperature.
> - [2] More surface area for the same volume {{surface area; more area}}
> - [1] The temperature drop along a thin fin is still small {{efficiency; close to the base; small temperature drop}}

## 7. Choosing a cooling method [6 points] <!--[essay words=250]-->

A sealed electronics box overheats in still air. Compare adding fins with adding a fan, and recommend one.

> [!answer]
> - [2] Identifies free convection outside the box as the largest resistance
> - [2] Compares how fins (area) and a fan (coefficient) each change that resistance
> - [2] Recommends one, with a reason that follows from the comparison

## 8. Temperature profile [3 points] <!--[draw x=0..1 y=20..80 xlabel="distance from the wall, y/δ" ylabel="temperature (°C)"]-->

A wall at 80 °C is cooled by air at 20 °C. Draw the air's temperature from the wall to the edge of the thermal boundary layer.

> [!answer]
> - [1] Starts at the wall's temperature {{through (0, 80)}}
> - [1] Falls all the way across, steepest at the wall {{falling 0..0.8; below (0.5, 50)}}
> - [1] Reaches the air's temperature at the edge {{through (1, 20)}}
