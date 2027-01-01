---
title: Nomenclature
updated: 2026-12-27
---

# Nomenclature

Every quantity kiloJoule defines has a **full name** that says what it is: `temperature`, `specific_enthalpy`, `thermal_conductivity`. The nomenclature gives each full name a **short name**, the symbol a course writes for it: `T`, `h`, `k`.

The short name does three things:

- **It's what a `%%kilojoule` cell shows.** `density[1]` is shown as $\rho_1$, and `specific_enthalpy_in` as $h_{\mathrm{in}}$.
- **It's another name for the same table column.** `kj.rho` is `kj.density`, and `rho[1]` is `density[1]`.
- **It's another name for the same property.** `water.rho(...)` is `water.density(...)`, and the keyword `T=` is `temperature=`.

kiloJoule starts with a symbol for every full name it has. A course changes the ones it writes differently, and the rest keep kiloJoule's.

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
-->

## Full names in, symbols out

The examples in these guides are written with full names, so they read the same in any course:

```python
kj.setup("thermo", T="degC", quiet=True)
water = kj.realfluid.Properties("Water")
```

```python
%%kilojoule
temperature[1] = Quantity(20, "degC")
pressure[1] = Quantity(1, "atm")
density[1] = water.density(temperature=temperature[1], pressure=pressure[1])
mass_flow_rate_in = Quantity(2, "kg/s")
volumetric_flow_rate_in = mass_flow_rate_in/density[1]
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
>
> $$
> \begin{aligned}
>   \dot{m}_{\mathrm{in}} &=  2\ \frac{\mathrm{kg}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \dot{V}_{\mathrm{in}} &=  \frac{ \dot{m}_{\mathrm{in}} }{ {\rho}_{ 1 } } \\
>     &= \frac{ 2\ \frac{\mathrm{kg}}{\mathrm{s}} }{ 998.20{\color{gray}{72}}\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}} } \\
>     &= \left(0.00200359{\color{gray}{21}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0000000020}}}\right)\ \frac{\mathrm{m}^{3}}{\mathrm{s}}
> \end{aligned}
> $$
<!-- kj:end -->

A property lookup written with the full name is shown in two steps: the property by name, over the substance, with the symbols of what it's given; then as its symbol, with the values.

A full name at the start of a longer name is shown as its symbol too: `mass_flow_rate_in` is $\dot{m}_ {\mathrm{in}}$, and `Delta_temperature` is $\Delta T$. The rest of the name follows the usual [rules for names](names.md). A name that starts with a full name but is another quantity is shown in words: `temperature_ratio`, `quality_factor` and `heat_transfer_coefficient`, and any that goes on with *coefficient*, *efficiency*, *exponent*, *factor*, *fraction*, *index*, *number* or *ratio*.

## Short names in code

The short names work wherever the full names do. This cell gives the same values as the one above:

```python
%%kilojoule
T[2] = Quantity(20, "degC")
p[2] = Quantity(1, "atm")
rho[2] = water.rho(T=T[2], p=p[2])
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   {T}_{ 2 } &=  20\ \mathrm{{}^{\circ}C} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   {p}_{ 2 } &=  1\ \mathrm{atm}  = 1\ \mathrm{atm} \cdot \left( \frac{ 101.325\ \mathrm{kPa} }{ 1\ \mathrm{atm} } \right) = 101.33\ \mathrm{kPa}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   {\rho}_{ 2 } &=  \underset{ \mathrm{water} }{ \rho }\left( T = {T}_{ 2 }, p = {p}_{ 2 } \right)  = \underset{ \mathrm{water} }{ \rho }\left( T = 20.0\ \mathrm{{}^{\circ}C}, p = 101.33\ \mathrm{kPa} \right) = \left(998.20{\color{gray}{72}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0010}}}\right)\ \frac{\mathrm{kg}_{\mathrm{w}}}{\mathrm{m}^{3}}
> \end{aligned}
> $$
<!-- kj:end -->

- `from kilojoule.symbols import *` gives every column under its full name and under kiloJoule's default short name.
- `kj.setup()` then binds the short names of the course's nomenclature (see [What setup binds](#what-setup-binds)).
- A keyword can be a full name, its symbol, or the keyword the property modules have always read (`T`, `p`, `x`). Giving one property twice, as `T=` and `temperature=`, is an error.

## kiloJoule's symbols

<!-- kj:setup
from IPython.display import Markdown
from kilojoule import aliases as _aliases, nomenclature as _nomenclature
from kilojoule.display import to_latex as _to_latex
kj.params.reset(user_file=False)
_rows = ["| Full name | Short name | Shown as |", "| --- | --- | --- |"]
for _name, _short, _aliases, _latex, _ in _nomenclature.table():
    _rows.append(f"| `{_name}` | `{_short}` | ${_to_latex(_name)}$ |")
Markdown("\n".join(_rows))
-->
<!-- kj:output plain -->
| Full name | Short name | Shown as |
| --- | --- | --- |
| `temperature` | `T` | $T$ |
| `pressure` | `p` | $p$ |
| `density` | `rho` | $\rho$ |
| `specific_volume` | `v` | $v$ |
| `specific_internal_energy` | `u` | $u$ |
| `specific_enthalpy` | `h` | $h$ |
| `specific_entropy` | `s` | $s$ |
| `specific_gibbs_energy` | `g` | $g$ |
| `quality` | `x` | $x$ |
| `isobaric_specific_heat` | `c_p` | $c_{p}$ |
| `isochoric_specific_heat` | `c_v` | $c_{v}$ |
| `heat_capacity_ratio` | `gamma` | $\gamma$ |
| `speed_of_sound` | `a` | $a$ |
| `compressibility_factor` | `Z` | $Z$ |
| `isobaric_expansion_coefficient` | `beta` | $\beta$ |
| `thermal_conductivity` | `k` | $k$ |
| `electrical_conductivity` | `sigma_e` | $\sigma_{e}$ |
| `dynamic_viscosity` | `mu` | $\mu$ |
| `kinematic_viscosity` | `nu` | $\nu$ |
| `thermal_diffusivity` | `alpha` | $\alpha$ |
| `prandtl_number` | `Pr` | $Pr$ |
| `surface_tension` | `sigma` | $\sigma$ |
| `mass_diffusivity` | `D_AB` | $D_{\mathrm{AB}}$ |
| `total_hemispherical_emissivity` | `epsilon` | $\epsilon$ |
| `total_normal_emissivity` | `epsilon_n` | $\epsilon_{n}$ |
| `solar_absorptivity` | `alpha_s` | $\alpha_{s}$ |
| `modulus_of_elasticity` | `E` | $E$ |
| `shear_modulus` | `G` | $G$ |
| `poisson_ratio` | `nu` | $\nu$ |
| `yield_strength` | `S_y` | $S_{y}$ |
| `ultimate_strength` | `S_ut` | $S_{\mathrm{ut}}$ |
| `shear_strength` | `S_us` | $S_{\mathrm{us}}$ |
| `modulus_of_rupture` | `S_r` | $S_{r}$ |
| `compressive_strength` | `S_uc` | $S_{\mathrm{uc}}$ |
| `molar_mass` | `M` | $M$ |
| `specific_gas_constant` | `R` | $R$ |
| `critical_temperature` | `T_cr` | $T_{\mathrm{cr}}$ |
| `critical_pressure` | `p_cr` | $p_{\mathrm{cr}}$ |
| `triple_point_temperature` | `T_tp` | $T_{\mathrm{tp}}$ |
| `triple_point_pressure` | `p_tp` | $p_{\mathrm{tp}}$ |
| `minimum_temperature` | `T_min` | $T_{\mathrm{min}}$ |
| `maximum_temperature` | `T_max` | $T_{\mathrm{max}}$ |
| `minimum_pressure` | `p_min` | $p_{\mathrm{min}}$ |
| `maximum_pressure` | `p_max` | $p_{\mathrm{max}}$ |
| `mole_fractions` | `X` | $X$ |
| `mass_fractions` | `Y` | $Y$ |
| `molar_density` | `rho_molar` | $\rho_{\mathrm{molar}}$ |
| `molar_volume` | `v_molar` | $\overline{v}$ |
| `molar_internal_energy` | `u_molar` | $\overline{u}$ |
| `molar_enthalpy` | `h_molar` | $\overline{h}$ |
| `molar_entropy` | `s_molar` | $\overline{s}$ |
| `molar_gibbs_energy` | `g_molar` | $\overline{g}$ |
| `molar_isobaric_heat_capacity` | `c_p_molar` | $\overline{c}_ {p}$ |
| `molar_isochoric_heat_capacity` | `c_v_molar` | $\overline{c}_ {v}$ |
| `wet_bulb_temperature` | `T_wb` | $T_{\mathrm{wb}}$ |
| `dew_point_temperature` | `T_dp` | $T_{\mathrm{dp}}$ |
| `humidity_ratio` | `omega` | $\omega$ |
| `relative_humidity` | `phi` | $\phi$ |
| `water_mole_fraction` | `y` | $y$ |
| `water_vapor_pressure` | `p_w` | $p_{w}$ |
| `humid_air_specific_volume` | `v_ha` | $v_{\mathrm{ha}}$ |
| `humid_air_specific_enthalpy` | `h_ha` | $h_{\mathrm{ha}}$ |
| `humid_air_specific_entropy` | `s_ha` | $s_{\mathrm{ha}}$ |
| `humid_air_isobaric_specific_heat` | `c_p_ha` | $c_{p,\mathrm{ha}}$ |
| `humid_air_isochoric_specific_heat` | `c_v_ha` | $c_{v,\mathrm{ha}}$ |
| `water_specific_volume` | `v_w` | $v_{w}$ |
| `water_specific_enthalpy` | `h_w` | $h_{w}$ |
| `water_specific_entropy` | `s_w` | $s_{w}$ |
| `dry_air_mass` | `m_a` | $m_{a}$ |
| `water_mass` | `m_w` | $m_{w}$ |
| `dry_air_mass_flow_rate` | `mdot_a` | $\dot{m}_ {a}$ |
| `water_mass_flow_rate` | `mdot_w` | $\dot{m}_ {w}$ |
| `mass` | `m` | $m$ |
| `mass_flow_rate` | `mdot` | $\dot{m}$ |
| `volume` | `Vol` | $\mathrm{Vol}$ |
| `volumetric_flow_rate` | `Vdot` | $\dot{V}$ |
| `velocity` | `Vel` | $\mathrm{Vel}$ |
| `amount` | `N` | $N$ |
| `mole_fraction` | `y` | $y$ |
| `mass_fraction` | `mf` | $\mathrm{mf}$ |
| `partial_pressure` | `p_i` | $p_{i}$ |
| `exergy` | `X` | $X$ |
| `exergy_rate` | `Xdot` | $\dot{X}$ |
| `specific_exergy` | `phi` | $\phi$ |
| `specific_flow_exergy` | `psi` | $\psi$ |
| `time` | `t` | $t$ |
| `position` | `s` | $s$ |
| `position_vector` | `r` | $r$ |
| `acceleration` | `a` | $a$ |
| `angle` | `theta` | $\theta$ |
| `angular_velocity` | `omega` | $\omega$ |
| `angular_acceleration` | `alpha` | $\alpha$ |
| `specific_heat_transfer` | `q` | $q$ |
| `specific_work` | `w` | $w$ |
| `heat_transfer` | `Q` | $Q$ |
| `work` | `W` | $W$ |
| `heat_transfer_rate` | `Qdot` | $\dot{Q}$ |
| `power` | `Wdot` | $\dot{W}$ |
| `internal_energy` | `U` | $U$ |
| `enthalpy` | `H` | $H$ |
| `entropy` | `S` | $S$ |
| `gibbs_energy` | `G` | $G$ |
| `internal_energy_rate` | `Udot` | $\dot{U}$ |
| `enthalpy_rate` | `Hdot` | $\dot{H}$ |
| `entropy_rate` | `Sdot` | $\dot{S}$ |
| `gibbs_energy_rate` | `Gdot` | $\dot{G}$ |
<!-- kj:end -->

`kj.nomenclature.table()` gives the same list for the nomenclature in effect, and `kj.nomenclature.current()` gives it as a dict.

Two full names can share a symbol where a notebook has only one of them. `phi` is the specific exergy in a thermodynamics notebook and the relative humidity in a humid-air one: the short name goes to the column the notebook's preset shows. The same way, `s`, `v` and `omega` are a position, a velocity and an angular velocity under [the dynamics preset](setup.md#the-dynamics-preset).

## A course's nomenclature

A course writes its own symbols under `[nomenclature]` in its `kilojoule.toml`, the file in the course's folder that also holds its [profiles](settings.md):

```toml
[nomenclature]
heat_capacity_ratio = "k"
thermal_conductivity = "kappa"
specific_volume = "nu"
```

Each entry is `full_name = "short_name"`, or a list of short names ([More than one short name](#more-than-one-short-name)). The short name is a Python name, since it's written in code, and it's shown by the usual rules: `kappa` is $\kappa$, `mdot` is $\dot{m}$, `c_p` is $c_p$.

`kj.setup()` reads the nomenclature from each place below, each one over the one before. A name none of them mentions keeps kiloJoule's symbol.

1. kiloJoule's defaults, the table above
2. `[nomenclature]` in your own `kilojoule.toml`
3. `[nomenclature]` in each `kilojoule.toml` above the notebook, from the farthest folder to the notebook's own
4. `[profiles.<name>.nomenclature]`, for the profile the notebook names
5. the `nomenclature=` argument of `kj.setup()`

This is the order [formula sets](formulas.md) are found in.

```python
kj.setup("thermo", T="degC",
         nomenclature={"heat_capacity_ratio": "k", "thermal_conductivity": "kappa"})
air = kj.realfluid.Properties("Air")
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> kiloJoule set up for thermo: kSI units, T in °C, states and processes tables empty; nomenclature: k = heat_capacity_ratio, kappa = thermal_conductivity.
> ```
<!-- kj:end -->

The line `kj.setup()` prints lists what the course's files, the profile and the argument changed, so a notebook shows which symbols it uses.

```python
%%kilojoule
temperature[1] = Quantity(300, "K")
pressure[1] = Quantity(1, "atm")
heat_capacity_ratio[1] = air.heat_capacity_ratio(temperature=temperature[1], pressure=pressure[1])
kappa_air = air.kappa(T=T[1], p=p[1])
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   {T}_{ 1 } &=  300\ \mathrm{K}  = 26.85\ \mathrm{{}^{\circ}C} 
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
>   {k}_{ 1 } &=  \underset{ \mathrm{air} }{ \mathrm{heat\ capacity\ ratio} }\left( T = {T}_{ 1 }, p = {p}_{ 1 } \right)  = \underset{ \mathrm{air} }{ k }\left( T = 26.85\ \mathrm{{}^{\circ}C}, p = 101.33\ \mathrm{kPa} \right) = 1.4{\color{gray}{02}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.014}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \kappa_{\mathrm{air}} &=  \underset{ \mathrm{air} }{ \kappa }\left( T = {T}_{ 1 }, p = {p}_{ 1 } \right)  = \underset{ \mathrm{air} }{ \kappa }\left( T = 26.85\ \mathrm{{}^{\circ}C}, p = 101.33\ \mathrm{kPa} \right) = \left(0.02{\color{gray}{64}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0013}}}\right)\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}
> \end{aligned}
> $$
<!-- kj:end -->

With this nomenclature `air.k(...)` is the ratio of specific heats, and `air.kappa(...)` is the thermal conductivity.

## More than one short name

A full name can have aliases: more short names for it, beside its symbol. Give a list, the symbol first, or a table with `aliases`:

```toml
[nomenclature]
pressure = ["p", "P", "pres"]
density = { symbol = "rho", aliases = ["d"], latex = "\\varrho" }
thermal_conductivity = { aliases = ["lam"] }
```

- **The symbol is what's shown.** An alias is shown as the symbol, wherever it's written: `pres[2]` and `P_in` are $p_2$ and $p_{\mathrm{in}}$.
- **An alias works wherever the symbol does:** as a name for the column (`pres[1]`, `kj.pres`, `Delta_pres[1, 2]`), for the property (`water.lam(...)`), and as a keyword (`pres=`).
- **An entry with only `aliases` keeps the symbol it had**, so `thermal_conductivity` above is still `k`.
- **An entry replaces the one before it**: a course that writes `pressure = "P"` after the list above has `P` alone.

```python
kj.setup("thermo", T="degC", quiet=True,
         nomenclature={"pressure": ["p", "P", "pres"], "thermal_conductivity": {"aliases": ["lam"]}})
```

```python
%%kilojoule
temperature[1] = Quantity(20, "degC")
pres[1] = Quantity(1, "atm")
lam_water = water.lam(T=T[1], pres=pres[1])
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
>   k_{\mathrm{water}} &=  \underset{ \mathrm{water} }{ k }\left( T = {T}_{ 1 }, p = {p}_{ 1 } \right)  = \underset{ \mathrm{water} }{ k }\left( T = 20.0\ \mathrm{{}^{\circ}C}, p = 101.33\ \mathrm{kPa} \right) = \left(0.59{\color{gray}{80}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0090}}}\right)\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}
> \end{aligned}
> $$
<!-- kj:end -->

`kj.nomenclature.aliases("pressure")` gives a full name's aliases, and `kj.nomenclature.short_names("pressure")` its symbol and aliases together.

> [!note] Aliases and the other spellings
>
> kiloJoule's property objects also answer to a few older spellings, such as `cp` and `d` ([Property names](property-names.md#other-spellings)). Those aren't aliases of the nomenclature: they name a property only, and a notebook's own `d` is shown as $d$. An alias of the nomenclature is shown as its symbol everywhere, so pick one the course doesn't use for something else.

## LaTeX of its own

A symbol that the rules for names can't write gets its own LaTeX. Give the entry as a table with `symbol` and `latex`:

```toml
[nomenclature]
volume = { symbol = "Vol", latex = "\\mathcal{V}" }
specific_enthalpy = { symbol = "h", latex = "\\mathfrak{h}" }
```

The LaTeX is shown for the full name and for the short name, with any subscripts after it:

```python
kj.setup("thermo", quiet=True,
         nomenclature={"volume": {"symbol": "Vol", "latex": r"\mathcal{V}"}})
```

```python
%%kilojoule
#= volume[2] = volume[1] + Vol_added
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   {{\mathcal{V}}}_{ 2 } &= {{\mathcal{V}}}_{ 1 } + {\mathcal{V}}_{\mathrm{added}}
> \end{aligned}
> $$
<!-- kj:end -->

- A name given LaTeX with `set_latex` or under `[names]` keeps it: that table is read first ([Names and symbols](names.md)).
- `kj.setup("fluids")` writes a velocity as $V$ and a volume as $\mathcal{V}$ this way.

## Names of your own

A course can add a full name kiloJoule doesn't have. It's shown as its symbol in `%%kilojoule` cells:

```toml
[nomenclature]
fin_efficiency = "eta_f"
log_mean_temperature_difference = "Delta_T_lm"
```

Such a name has no table column and no property, so it gets no short name in code. The notebook assigns to whichever name it likes.

## What setup binds

After `kj.setup()`, each short name of the nomenclature is a name for its column:

- on the package: `kj.kappa is kj.thermal_conductivity`
- in the tables: `kj.states[1, "kappa"]`
- in the notebook: `kappa[1]`
- in `kilojoule.symbols`, so running the import cell again gives the same names

`kj.setup()` never replaces a value the notebook gave a name. If the notebook has its own `k`, that `k` stays, `kj.k` is still the column, and the printed line says so. A name that is kiloJoule's own, such as `kj.d` or the math constant `e`, stays what it is: the symbol is still shown, and the column is reached by its full name.

The next `kj.setup()` starts from kiloJoule's defaults again, so deleting an entry and running the cell again takes effect.

## Adding an alias in a notebook

`kj.nomenclature.alias()` adds an alias from a notebook, or changes what one stands for. Each argument is `alias="full_name"`; the full name can be given by its symbol.

```python
kj.setup("thermo", T="degC", quiet=True)
kj.nomenclature.alias(pres="pressure", lam="k")
kj.nomenclature.short_names("pressure"), kj.nomenclature.short_names("thermal_conductivity")
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> (('p', 'pres'), ('k', 'lam'))
> ```
<!-- kj:end -->

```python
%%kilojoule
temperature[1] = Quantity(20, "degC")
pres[1] = Quantity(1, "atm")
lam_water = water.lam(T=T[1], pres=pres[1])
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
>   k_{\mathrm{water}} &=  \underset{ \mathrm{water} }{ k }\left( T = {T}_{ 1 }, p = {p}_{ 1 } \right)  = \underset{ \mathrm{water} }{ k }\left( T = 20.0\ \mathrm{{}^{\circ}C}, p = 101.33\ \mathrm{kPa} \right) = \left(0.59{\color{gray}{80}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0090}}}\right)\ \frac{\mathrm{W}}{\left(\mathrm{K} \cdot \mathrm{m}\right)}
> \end{aligned}
> $$
<!-- kj:end -->

- **An alias has one full name.** `kj.nomenclature.alias(pres="power")` afterwards moves `pres` from the pressure to the power.
- **`alias=None` removes it:** `kj.nomenclature.alias(pres=None)`.
- **The notebook's names are bound as `kj.setup()` binds them.** A name the notebook gave its own value keeps it, and a printed line says which.
- **It lasts until the next `kj.setup()`**, which starts from the course's nomenclature again. So the call goes after `kj.setup()`, and running the cell again gives the same result.
- **A symbol isn't changed this way.** Give a full name another symbol with `kj.setup(nomenclature={...})`, or in the course's file.

A course's own aliases belong in its `kilojoule.toml`, so every notebook has them. The command is for one notebook's own.

## Changing it through the settings

The nomenclature is a section of [kiloJoule's settings](setup.md), so it can be read and changed there too:

```python
kj.params["nomenclature.density"] = "varrho"
kj.nomenclature.symbol("density")
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> 'varrho'
> ```
<!-- kj:end -->

```python
kj.params.reset(user_file=False)
kj.nomenclature.full_names("phi")
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> ('relative_humidity', 'specific_exergy')
> ```
<!-- kj:end -->

Property objects and `%%kilojoule` cells follow a change at once. The notebook's own bare names are bound by `kj.setup()`, so a course's symbols belong in its `kilojoule.toml` or in the `kj.setup()` call.
