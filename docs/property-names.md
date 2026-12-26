# Property names

Every property in kiloJoule's property modules (`realfluid`, `idealgas`, `humidair`, `solid`, and realfluid's liquids) has a **full name** that says what it is, the same in every module: `specific_enthalpy`, `thermal_conductivity`, `heat_capacity_ratio`. Shorter names stand for them:

- **Fixed short names** always mean the same property: `T`, `p`, `rho`, `h`, `s`, `c_p`, `mu`, `Pr`, `heat_ratio`, … No setting changes them.
- **Shortcuts** have a default that a notebook can change. By default, in every module:
  - `k` and `conductivity` are the thermal conductivity, `thermal_conductivity`
  - `gamma` is the ratio of specific heats, `heat_capacity_ratio`
  - `emissivity` and `epsilon` are the total hemispherical emissivity, `total_hemispherical_emissivity` (for a `solid.Surface`, `total_normal_emissivity`)

```python
from kilojoule import realfluid, idealgas

air = realfluid.Properties("Air")
air.h(T=T, p=p)                                # the same as
air.specific_enthalpy(temperature=T, pressure=p)
air.k(T=T, p=p)                                # thermal conductivity
air.gamma(T=T, p=p)                            # ratio of specific heats

gas = idealgas.Properties("Air")
gas.gamma(T=T)                                 # was gas.k(T=T) before 0.7
```

Keyword arguments take either name: `water.h(T=T, x=0)` is `water.specific_enthalpy(temperature=T, quality=0)`. Giving the same property twice (`T=` and `temperature=`) is an error.

> [!warning] `k` in idealgas
> `k` used to be the ratio of specific heats in `idealgas`. It is now the thermal conductivity in every module, which the ideal-gas model doesn't give, so `gas.k(T)` raises an error that points to `gamma`. Course notebooks were moved to `gamma`.

## Changing the shortcuts

A notebook can change a shortcut, add its own or remove one, for every property object in the session:

```python
from kilojoule import aliases

aliases.set(conductivity="electrical_conductivity")   # conductivity means electrical
aliases.set(lam="thermal_conductivity")               # a new shortcut
aliases.set(k=None)                                   # no shortcut k
aliases.current()                                     # the shortcuts in effect
aliases.reset()                                       # kiloJoule's defaults
```

or for one object only:

```python
air = kj.idealgas.Properties("Air", aliases={"k": "heat_capacity_ratio"})
air.k(T=T)    # the ratio of specific heats, for this object
```

- A shortcut takes a full name. It can't be a full name, a fixed short name, or another attribute of property objects (`fluid`, `source`, …): `aliases.set` raises `ValueError` and says why.
- A shortcut for a property a module doesn't have raises `AttributeError` that names the property. kiloJoule has no electrical conductivity yet, so `aliases.set(conductivity="electrical_conductivity")` makes `cu.conductivity(T)` an error, while `cu.k(T)` is still the thermal conductivity.

> [!note] Shortcuts are set in the notebook
> A shortcut changes which property a line computes, so it is never applied from a file by itself (see the roadmap's feature 12). The planned `kj.setup()` will take shortcuts as an argument or from a profile the notebook names, e.g. `[profiles.me321.aliases]` in a course's `kilojoule.toml`. Until then, `aliases.set(...)` in the notebook's first cell does it. Session shortcuts last until the kernel restarts or `aliases.reset()`; shortcuts given to one object go with that object.

## All the names

Shortcuts marked * are the adjustable defaults. Specific values in `humidair` are per kg of dry air unless the name says otherwise. `kilojoule.aliases.NAMES` lists the same.

| Full name                           | Short names                       | Property                                            | In                                            |
| ----------------------------------- | --------------------------------- | --------------------------------------------------- | --------------------------------------------- |
| `temperature`                       | `T`                               | temperature                                         | realfluid, idealgas, humidair                 |
| `pressure`                          | `p`                               | pressure                                            | realfluid, idealgas, humidair                 |
| `density`                           | `rho`, `d`                        | density                                             | realfluid, idealgas, liquids, solid           |
| `specific_volume`                   | `v`                               | specific volume                                     | realfluid, idealgas, humidair, liquids        |
| `specific_internal_energy`          | `u`                               | specific internal energy                            | realfluid, idealgas                           |
| `specific_enthalpy`                 | `h`                               | specific enthalpy                                   | realfluid, idealgas, humidair                 |
| `specific_entropy`                  | `s`                               | specific entropy                                    | realfluid, idealgas, humidair                 |
| `quality`                           | `x`                               | vapor quality                                       | realfluid                                     |
| `phase`                             | —                                 | phase                                               | realfluid                                     |
| `isobaric_specific_heat`            | `c_p`, `cp`, `Cp`, `c`            | constant-pressure specific heat                     | realfluid, idealgas, humidair, liquids, solid |
| `isochoric_specific_heat`           | `c_v`, `cv`, `Cv`                 | constant-volume specific heat                       | realfluid, idealgas, humidair                 |
| `heat_capacity_ratio`               | `heat_ratio`, `gamma`*            | ratio of specific heats, c_p/c_v                    | realfluid, idealgas, humidair                 |
| `speed_of_sound`                    | `a`                               | speed of sound                                      | realfluid                                     |
| `compressibility_factor`            | `Z`                               | compressibility factor                              | humidair                                      |
| `isobaric_expansion_coefficient`    | `beta`                            | volumetric thermal expansion coefficient            | liquids                                       |
| `thermal_conductivity`              | `k`*, `conductivity`*             | thermal conductivity                                | realfluid, humidair, liquids, solid           |
| `electrical_conductivity`           | —                                 | electrical conductivity                             | none yet                                      |
| `dynamic_viscosity`                 | `mu`, `viscosity`                 | dynamic viscosity                                   | realfluid, humidair, liquids                  |
| `kinematic_viscosity`               | `nu`                              | kinematic viscosity                                 | realfluid, humidair, liquids                  |
| `thermal_diffusivity`               | `alpha`                           | thermal diffusivity                                 | realfluid, liquids, solid                     |
| `prandtl_number`                    | `Pr`                              | Prandtl number                                      | realfluid, liquids                            |
| `surface_tension`                   | `sigma`                           | surface tension of a liquid against its vapor       | realfluid                                     |
| `mass_diffusivity`                  | `D_AB`                            | binary diffusion coefficient of a pair of gases     | diffusion                                     |
| `total_hemispherical_emissivity`    | `emissivity`*, `epsilon`*         | total hemispherical emissivity                      | solid                                         |
| `total_normal_emissivity`           | `emissivity`, `epsilon`           | total normal emissivity                             | solid.Surface                                 |
| `solar_absorptivity`                | `alpha_s`                         | solar absorptivity                                  | solid.Surface                                 |
| `molar_mass`                        | `M`, `mm`, `mw`                   | molar mass                                          | realfluid, idealgas                           |
| `specific_gas_constant`             | `R`                               | specific gas constant                               | realfluid, idealgas                           |
| `critical_temperature`              | `T_critical`                      | critical-point temperature                          | realfluid                                     |
| `critical_pressure`                 | `p_critical`                      | critical-point pressure                             | realfluid                                     |
| `triple_point_temperature`          | `T_triple`                        | triple-point temperature                            | realfluid                                     |
| `triple_point_pressure`             | `p_triple`                        | triple-point pressure                               | realfluid                                     |
| `minimum_temperature`               | `T_min`                           | lowest temperature of the data                      | realfluid, liquids                            |
| `maximum_temperature`               | `T_max`                           | highest temperature of the data                     | realfluid, liquids                            |
| `minimum_pressure`                  | `p_min`                           | lowest pressure of the data                         | realfluid                                     |
| `maximum_pressure`                  | `p_max`                           | highest pressure of the data                        | realfluid                                     |
| `mole_fractions`                    | `X`                               | mole fractions of a mixture                         | idealgas                                      |
| `mass_fractions`                    | `Y`                               | mass fractions of a mixture                         | idealgas                                      |
| `molar_density`                     | `d_molar`                         | molar density                                       | realfluid                                     |
| `molar_volume`                      | `v_molar`                         | molar volume                                        | realfluid                                     |
| `molar_internal_energy`             | `u_molar`                         | molar internal energy                               | realfluid                                     |
| `molar_enthalpy`                    | `h_molar`                         | molar enthalpy                                      | realfluid                                     |
| `molar_entropy`                     | `s_molar`                         | molar entropy                                       | realfluid                                     |
| `molar_isobaric_heat_capacity`      | `cp_molar`                        | molar constant-pressure heat capacity               | realfluid                                     |
| `molar_isochoric_heat_capacity`     | `cv_molar`                        | molar constant-volume heat capacity                 | realfluid                                     |
| `wet_bulb_temperature`              | `T_wb`                            | wet-bulb temperature                                | humidair                                      |
| `dew_point_temperature`             | `T_dp`                            | dew-point temperature                               | humidair                                      |
| `humidity_ratio`                    | `w`, `omega`, `hum_rat`, `humrat` | humidity ratio                                      | humidair                                      |
| `relative_humidity`                 | `phi`, `rel_hum`, `relhum`        | relative humidity                                   | humidair                                      |
| `water_mole_fraction`               | `y`                               | mole fraction of water vapor                        | humidair                                      |
| `humid_air_specific_volume`         | `v_ha`                            | specific volume per kg of humid air                 | humidair                                      |
| `humid_air_specific_enthalpy`       | `h_ha`                            | specific enthalpy per kg of humid air               | humidair                                      |
| `humid_air_specific_entropy`        | `s_ha`                            | specific entropy per kg of humid air                | humidair                                      |
| `humid_air_isobaric_specific_heat`  | `cp_ha`                           | constant-pressure specific heat per kg of humid air | humidair                                      |
| `humid_air_isochoric_specific_heat` | `cv_ha`                           | constant-volume specific heat per kg of humid air   | humidair                                      |
| `water_specific_volume`             | `v_w`                             | specific volume of water (deprecated)               | humidair                                      |
| `water_specific_enthalpy`           | `h_w`                             | specific enthalpy of water (deprecated)             | humidair                                      |
| `water_specific_entropy`            | `s_w`                             | specific entropy of water (deprecated)              | humidair                                      |

`electrical_conductivity` has a name but no data in kiloJoule yet.
