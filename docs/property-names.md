---
title: Property names
updated: 2026-12-27
---

# Property names

Every property in kiloJoule's property modules (`realfluid`, `idealgas`, `humidair`, `solid`, `diffusion`, and realfluid's liquids) has a **full name** that says what it is, the same in every module: `specific_enthalpy`, `thermal_conductivity`, `heat_capacity_ratio`. The other guides write lookups with full names. This page is about the shorter names that stand for them.

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("thermo", T="degC", quiet=True)
-->

## A lookup by its full name

```python
water = kj.realfluid.Properties("Water")
```

```python
%%kilojoule
temperature[1] = Quantity(20, "degC")
pressure[1] = Quantity(1, "atm")
density[1] = water.density(temperature=temperature[1], pressure=pressure[1])
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   {T}_{ 1 } &=  20\ \mathrm{{}^{\circ}C} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   {p}_{ 1 } &=  1\ \mathrm{atm}  = 1\ \mathrm{atm} \cdot \left( \frac{ 101.325\ \mathrm{kPa} }{ 1\ \mathrm{atm} } \right) = 101.33\ \mathrm{kPa}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   {\rho}_{ 1 } &=  \underset{ \mathrm{water} }{ \mathrm{density} }\left( T = {T}_{ 1 }, p = {p}_{ 1 } \right)  = \underset{ \mathrm{water} }{ \rho }\left( T = 20.0\ \mathrm{{}^{\circ}C}, p = 101.33\ \mathrm{kPa} \right) = \left(998.20{\color{gray}{72}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0010}}}\right)\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
<!-- kj:end -->

The lookup is shown in two steps. First the property is named in words, over the object it's looked up from, with the symbols of what it's given. Then it's written as its symbol, with the values.

## A lookup by its symbol

Each full name has a symbol in the [nomenclature](nomenclature.md): `rho` for `density`, `h` for `specific_enthalpy`, `k` for `thermal_conductivity`. A property answers to its symbol, and so does a keyword:

```python
%%kilojoule
rho[2] = water.rho(T=T[1], p=p[1])
h[2] = water.h(T=T[1], x=0)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   {\rho}_{ 2 } &=  \underset{ \mathrm{water} }{ \rho }\left( T = {T}_{ 1 }, p = {p}_{ 1 } \right)  = \underset{ \mathrm{water} }{ \rho }\left( T = 20.0\ \mathrm{{}^{\circ}C}, p = 101.33\ \mathrm{kPa} \right) = \left(998.20{\color{gray}{72}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0010}}}\right)\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   {h}_{ 2 } &=  \underset{ \mathrm{water} }{ h }\left( T = {T}_{ 1 }, x = 0 \right)  = \underset{ \mathrm{water} }{ h }\left( T = 20.0\ \mathrm{{}^{\circ}C}, x = 0 \right) = \left(83{\color{gray}{.91}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.17}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
<!-- kj:end -->

- `water.rho(...)` is the same method as `water.density(...)`. Written by its symbol, the lookup is shown as its symbol in both steps.
- A keyword can be a full name or a symbol: `T=` is `temperature=`, and `x=` is `quality=`. Giving the same property twice (`T=` and `temperature=`) is an error.
- Positional values work as before, where their units say what they are: `water.density(temperature[1], pressure[1])`.

A course that writes other symbols changes them in its nomenclature, and the lookups follow. With `heat_capacity_ratio = "k"` and `thermal_conductivity = "kappa"` under `[nomenclature]`, `air.k(...)` is the ratio of specific heats and `air.kappa(...)` the thermal conductivity. See [A course's nomenclature](nomenclature.md#a-courses-nomenclature).

> [!note] `k` in idealgas
>
> By kiloJoule's nomenclature `k` is the thermal conductivity, which the ideal-gas model doesn't give, so `gas.k(T)` raises an error that points to `gamma` and to the nomenclature. `gas.gamma(T=T)` and `gas.heat_capacity_ratio(temperature=T)` are the ratio of specific heats.

## Other spellings

Some properties answer to other spellings too, which always mean the same property: `cp`, `Cp` and `c` for `isobaric_specific_heat`, `d` for `density`, `viscosity` for `dynamic_viscosity`, `heat_ratio` for `heat_capacity_ratio`. The table below lists them. They are kept so older notebooks run; new ones don't need them.

## Shortcuts in words

A shortcut is one more name for a property, which a notebook can set. By default `conductivity` is the thermal conductivity and `emissivity` the total hemispherical emissivity (for a `solid.Surface`, which holds measured surfaces, `emissivity` and `epsilon` are the total normal emissivity).

```python
from kilojoule import aliases

aliases.set(conductivity="electrical_conductivity")   # conductivity means electrical
aliases.set(lam="thermal_conductivity")               # a new shortcut
aliases.set(conductivity=None)                        # no shortcut conductivity
aliases.current()                                     # the shortcuts in effect
aliases.reset()                                       # kiloJoule's defaults
```

or for one object only:

<!-- kj:skip -->
```python
air = kj.idealgas.Properties("Air", aliases={"k": "heat_capacity_ratio"})
air.k(T=T)    # the ratio of specific heats, for this object
```

- `kj.setup(aliases={...})` sets shortcuts for a notebook, and a profile can too: `[profiles.me321.aliases]`.
- A shortcut takes a full name. It can't be a full name, one of the other spellings, or another attribute of property objects (`fluid`, `source`, …): `aliases.set` raises `ValueError` and says why.
- A shortcut for a property a module doesn't have raises `AttributeError` that names the property.

## Which name wins

A name on a property object is looked up in this order:

1. a full name
2. the object's own shortcuts (`aliases=` when it was made)
3. the session's shortcuts (`aliases.set`, `kj.setup(aliases=...)`)
4. the nomenclature's symbols; a symbol that stands for two properties is the one the object has
5. the other spellings

Whatever name the code uses, the lookup is shown with the nomenclature's symbol for the property.

## All the names

The symbols are kiloJoule's defaults. Shortcuts marked * can be changed with `aliases.set`. Specific values in `humidair` are per kg of dry air unless the name says otherwise. `kilojoule.aliases.NAMES` lists the full names and other spellings, and `kj.nomenclature.table()` the symbols in effect.

| Full name | Symbol | Other spellings | Property | In |
| --- | --- | --- | --- | --- |
| `temperature` | `T` | — | temperature | realfluid, idealgas, humidair |
| `pressure` | `p` | — | pressure | realfluid, idealgas, humidair |
| `density` | `rho` | `d` | density | realfluid, idealgas, liquids, solid |
| `specific_volume` | `v` | — | specific volume | realfluid, idealgas, humidair, liquids |
| `specific_internal_energy` | `u` | — | specific internal energy | realfluid, idealgas |
| `specific_enthalpy` | `h` | — | specific enthalpy | realfluid, idealgas, humidair |
| `specific_entropy` | `s` | — | specific entropy | realfluid, idealgas, humidair |
| `specific_gibbs_energy` | `g` | — | specific Gibbs function, h - T s |  |
| `quality` | `x` | — | vapor quality | realfluid |
| `phase` | — | — | phase | realfluid |
| `isobaric_specific_heat` | `c_p` | `cp`, `Cp`, `c` | constant-pressure specific heat | realfluid, idealgas, humidair, liquids, solid |
| `isochoric_specific_heat` | `c_v` | `cv`, `Cv` | constant-volume specific heat | realfluid, idealgas, humidair |
| `heat_capacity_ratio` | `gamma` | `heat_ratio` | ratio of specific heats, c_p/c_v | realfluid, idealgas, humidair |
| `speed_of_sound` | `a` | — | speed of sound | realfluid |
| `compressibility_factor` | `Z` | — | compressibility factor | humidair |
| `isobaric_expansion_coefficient` | `beta` | — | volumetric thermal expansion coefficient | realfluid, liquids |
| `thermal_conductivity` | `k` | `conductivity`* | thermal conductivity | realfluid, humidair, liquids, solid |
| `electrical_conductivity` | `sigma_e` | — | electrical conductivity | none yet |
| `dynamic_viscosity` | `mu` | `viscosity` | dynamic viscosity | realfluid, humidair, liquids |
| `kinematic_viscosity` | `nu` | — | kinematic viscosity | realfluid, humidair, liquids |
| `thermal_diffusivity` | `alpha` | — | thermal diffusivity | realfluid, liquids, solid |
| `prandtl_number` | `Pr` | — | Prandtl number | realfluid, liquids |
| `surface_tension` | `sigma` | — | surface tension of a liquid against its vapor | realfluid |
| `mass_diffusivity` | `D_AB` | — | binary diffusion coefficient of a pair of gases | diffusion |
| `total_hemispherical_emissivity` | `epsilon` | `emissivity`* | total hemispherical emissivity | solid |
| `total_normal_emissivity` | `epsilon_n` | `emissivity`, `epsilon` | total normal emissivity | solid.Surface |
| `solar_absorptivity` | `alpha_s` | — | solar absorptivity | solid.Surface |
| `molar_mass` | `M` | `mm`, `mw` | molar mass | realfluid, idealgas |
| `specific_gas_constant` | `R` | — | specific gas constant | realfluid, idealgas |
| `critical_temperature` | `T_cr` | `T_critical` | critical-point temperature | realfluid |
| `critical_pressure` | `p_cr` | `p_critical` | critical-point pressure | realfluid |
| `triple_point_temperature` | `T_tp` | `T_triple` | triple-point temperature | realfluid |
| `triple_point_pressure` | `p_tp` | `p_triple` | triple-point pressure | realfluid |
| `minimum_temperature` | `T_min` | — | lowest temperature of the data | realfluid, liquids |
| `maximum_temperature` | `T_max` | — | highest temperature of the data | realfluid, liquids |
| `minimum_pressure` | `p_min` | — | lowest pressure of the data | realfluid |
| `maximum_pressure` | `p_max` | — | highest pressure of the data | realfluid |
| `mole_fractions` | `X` | — | mole fractions of a mixture | idealgas |
| `mass_fractions` | `Y` | — | mass fractions of a mixture | idealgas |
| `molar_density` | `rho_molar` | `d_molar` | molar density | realfluid |
| `molar_volume` | `v_molar` | — | molar volume | realfluid |
| `molar_internal_energy` | `u_molar` | — | molar internal energy | realfluid |
| `molar_enthalpy` | `h_molar` | — | molar enthalpy | realfluid |
| `molar_entropy` | `s_molar` | — | molar entropy | realfluid |
| `molar_gibbs_energy` | `g_molar` | — | molar Gibbs function, h - T s |  |
| `molar_isobaric_heat_capacity` | `c_p_molar` | `cp_molar` | molar constant-pressure heat capacity | realfluid |
| `molar_isochoric_heat_capacity` | `c_v_molar` | `cv_molar` | molar constant-volume heat capacity | realfluid |
| `wet_bulb_temperature` | `T_wb` | — | wet-bulb temperature | humidair |
| `dew_point_temperature` | `T_dp` | — | dew-point temperature | humidair |
| `humidity_ratio` | `omega` | `w`, `hum_rat`, `humrat` | humidity ratio | humidair |
| `relative_humidity` | `phi` | `rel_hum`, `relhum` | relative humidity | humidair |
| `water_mole_fraction` | `y` | — | mole fraction of water vapor | humidair |
| `humid_air_specific_volume` | `v_ha` | — | specific volume per kg of humid air | humidair |
| `humid_air_specific_enthalpy` | `h_ha` | — | specific enthalpy per kg of humid air | humidair |
| `humid_air_specific_entropy` | `s_ha` | — | specific entropy per kg of humid air | humidair |
| `humid_air_isobaric_specific_heat` | `c_p_ha` | `cp_ha` | constant-pressure specific heat per kg of humid air | humidair |
| `humid_air_isochoric_specific_heat` | `c_v_ha` | `cv_ha` | constant-volume specific heat per kg of humid air | humidair |
| `water_specific_volume` | `v_w` | — | specific volume of water (deprecated) | humidair |
| `water_specific_enthalpy` | `h_w` | — | specific enthalpy of water (deprecated) | humidair |
| `water_specific_entropy` | `s_w` | — | specific entropy of water (deprecated) | humidair |
