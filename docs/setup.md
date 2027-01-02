---
title: Setting up a notebook
updated: 2026-12-30
---

# Setting up a notebook

A kiloJoule notebook starts with three lines:

```python
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("thermo", units="kSI", T="degC")
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> kiloJoule set up for thermo: kSI units, T in °C, states and processes tables empty.
> ```
<!-- kj:end -->

- **`import kilojoule as kj`** brings in the package. Everything you call is reached through it: `kj.setup`, `kj.states`, `kj.realfluid`, `kj.formulas`.
- **`from kilojoule.symbols import *`** brings in the names you write inside calculations: `Quantity` and `qty`, `Unknown`, the derivative `d`, the math functions (`sqrt`, `exp`, `ln`, `sin`, `pi` and the rest), and the columns of the states and processes tables (`T`, `p`, `h`, `s`, `q`, `w` and the rest).
- **`kj.setup(...)`** says what the notebook works with: the subject, the units, and any settings. It prints one line saying what it set up.

Property objects are made after it, so they answer in the notebook's units:

```python
water = kj.realfluid.Properties("water")
air = kj.idealgas.Properties("air")
```

## Presets

The first argument is a preset. It chooses the columns of the [states table](tables.md) and the units used when you don't name them.

| Preset | For | Units | Temperatures | The table also has |
| --- | --- | --- | --- | --- |
| `"thermo"` | thermodynamics: states of real fluids and ideal gases | kSI | K | the processes table: `q`, `w`, `Q`, `W`, `Qdot`, `Wdot` |
| `"humid air"` | psychrometrics: humid air and water | kSI | °C | `omega`, `rel_hum`, `T_wb`, `T_dp`, `m_a`, `m_w` ([Humid air](humid-air.md)) |
| `"fluids"` | fluid mechanics | SI | K | `density` |
| `"heat transfer"` | heat transfer: solids and fluid properties | SI | K | `density` |
| `"dynamics"` | dynamics: the motion of particles, bodies and machines | SI | | only its own columns, below |

Every preset's table but the last has `T`, `p`, `v`, `h`, `s`, `x`, `Vel`, `Vol`, `Vdot`, `c_p` and `c_v`. `kj.states.add_property("Alt", "ft")` adds a column of your own.

### The dynamics preset

`kj.setup("dynamics")` is for the motion of particles, rigid bodies and machines. Its table has a row for an instant (`1`, `2`), a point (`"A"`, `"B"`) or a link, and these columns:

| Column | Symbol | SI | USCS |
| --- | --- | --- | --- |
| `time` | `t` | s | s |
| `position` | `s` | m | ft |
| `position_vector` | `r` | m | ft |
| `velocity` | `v` | m/s | ft/s |
| `acceleration` | `a` | m/s² | ft/s² |
| `angle` | `theta` | rad | rad |
| `angular_velocity` | `omega` | rad/s | rad/s |
| `angular_acceleration` | `alpha` | rad/s² | rad/s² |

```python
kj.setup("dynamics")
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> kiloJoule set up for dynamics: SI units, states and processes tables empty.
> ```
<!-- kj:end -->

```python
%%kilojoule
t[1] = Quantity(0, "s")
s[1] = Quantity(2.0, "m")
t[2] = Quantity(4.0, "s")
s[2] = Quantity(-1.0, "m")
v_avg = Delta_s[1, 2]/Delta_t[1, 2]
r_A = kj.vector([0.3, -0.4, 0], "m")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   {t}_{ 1 } &=  0\ \mathrm{s} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   {s}_{ 1 } &=  \left(2.0{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\right)\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   {t}_{ 2 } &=  \left(4.0{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\right)\ \mathrm{s} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   {s}_{ 2 } &=  \left(-1.0{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.06}}}\right)\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   v_{\mathrm{avg}} &=  \frac{ {\Delta{}s}_{ 1\to{}2 } }{ {\Delta{}t}_{ 1\to{}2 } } \\
>     &= \frac{ -3.0{\color{gray}{00}}\ \mathrm{m} }{ 4.0\ \mathrm{s} } \\
>     &= \left(-0.7{\color{gray}{50}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.023}}}\right)\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \boldsymbol{r}_{A} &=  \left\lbrace 0.3\thinspace\mathbf{i} - 0.4\thinspace\mathbf{j} \right\rbrace\ \mathrm{m} 
> \end{aligned}
> $$
<!-- kj:end -->

- **The symbols mean motion here.** `v` is a velocity, `s` a position and `omega` an angular velocity, where the other presets have a specific volume, a specific entropy and a humidity ratio. `t`, `a`, `theta` and `alpha` are columns only under this preset: in any other notebook they stay names of your own, for a time, a thermal diffusivity or a fin's temperature.
- **The other presets' names are yours.** `x`, `y`, `h`, `T`, `m`, `rho` and the rest name no column here, so each can be a value or an unknown of your own: a coordinate, a height, a radius of curvature. `kj.x` is still the quality's column, and setting up another preset gives the names back.
- **The change between two instants** is the [processes table's](tables.md#changes-in-state-properties) `Delta_` column: `Delta_s[1, 2]` is `s[2] - s[1]`, a displacement, and `Delta_t[1, 2]` the time it took.
- **A point's entry can be a vector:** `r["A"] = kj.vector([0, 0.3, 0], "m")`. A radius goes in the same column, or in a name of its own such as `r_w`.
- **A second index is the point the first is seen from:** `v["B", "A"]` is the velocity of B as seen from A, shown as $v_{B/A}$. It is `v["B"] - v["A"]` when the table has both, and otherwise what you give it, so the relation between two points of a body is written as it is by hand:

```python
%%kilojoule --solve
r["B", "A"] = kj.vector([0.4, -0.3, 0], "m")
v["A"] = kj.vector([0, -3.0, 0], "m/s")
v["B"] = kj.vector([v_Bx, 0, 0])
v["B"] == v["A"] + kj.cross(kj.vector([0, 0, omega_AB]), r["B", "A"])
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \boldsymbol{{r}}_{ B/A } &=  \left\lbrace 0.4\thinspace\mathbf{i} - 0.3\thinspace\mathbf{j} \right\rbrace\ \mathrm{m} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \boldsymbol{{v}}_{ A } &=  -3.0\thinspace\mathbf{j}\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \boldsymbol{{v}}_{ B } &=  v_{\mathrm{Bx}}\thinspace\mathbf{i} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \boldsymbol{{v}}_{ B } &= \boldsymbol{{v}}_{ A } +  \omega_{\mathrm{AB}}\thinspace\mathbf{k} \times \boldsymbol{{r}}_{ B/A } 
> \end{aligned}
> $$
>
> **Solved** lines 4 and 5 for $\omega_{\mathrm{AB}}$, $\boldsymbol{{ v }}_ { B }$, $v_{\mathrm{Bx}}$, symbolically:
>
> $$
> \begin{aligned}
>   \omega_{\mathrm{AB}} &= 7.5\ \frac{\mathrm{rad}}{\mathrm{s}} \\
>   \boldsymbol{{ v }}_{ B } &= 2.25\thinspace\mathbf{i}\ \frac{\mathrm{m}}{\mathrm{s}} \\
>   v_{\mathrm{Bx}} &= 2.25\ \frac{\mathrm{m}}{\mathrm{s}}
> \end{aligned}
> $$
>
> **Worked out** line 4 with the solution:
>
> $$
> \begin{aligned}
>   \boldsymbol{{v}}_{ B } &=  v_{\mathrm{Bx}}\thinspace\mathbf{i}  = 2.25\thinspace\mathbf{i}\ \frac{\mathrm{m}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> **Checked** line 5 by putting the solution back in. Each side is worked out by itself, and $\checkmark$ means they agree:
>
> $$
> \begin{aligned}
>   \boldsymbol{{v}}_{ B } &= \boldsymbol{{v}}_{ A } +  \omega_{\mathrm{AB}}\thinspace\mathbf{k} \times \boldsymbol{{r}}_{ B/A } \\
>   2.25\thinspace\mathbf{i}\ \frac{\mathrm{m}}{\mathrm{s}} &= -3.0\thinspace\mathbf{j}\ \frac{\mathrm{m}}{\mathrm{s}} +  7.5\thinspace\mathbf{k}\ \frac{\mathrm{rad}}{\mathrm{s}} \times \left\lbrace 0.4\thinspace\mathbf{i} - 0.3\thinspace\mathbf{j} \right\rbrace\ \mathrm{m} \\
>   2.25\thinspace\mathbf{i}\ \frac{\mathrm{m}}{\mathrm{s}} &= 2.25\thinspace\mathbf{i}\ \frac{\mathrm{m}}{\mathrm{s}} \quad \checkmark
> \end{aligned}
> $$
<!-- kj:end -->

- **An undefined name takes its units from how it starts:** `v_0` is in m/s, `alpha_2` in rad/s², and `x`, `y_B` and `z_B` are lengths, since `x` is a coordinate here and not a quality. So are names that start with `h`, `d`, `L`, `R` and `rho`: a height, a diameter, a length, a radius and a radius of curvature. Any other name has no units until you declare them: `k_s = Unknown("N/m")`.
- **An unknown length may be negative**, as a coordinate can be (`solver.positive_lengths` is off). Elsewhere [a length is positive](solver.md#more-than-one-solution) unless you declare it otherwise.
- **A vector is written with unit vectors**, $\left\lbrace 0.3\thinspace\mathbf{i} - 0.4\thinspace\mathbf{j} \right\rbrace\ \mathrm{m}$ ([Unit vectors](matrices.md#unit-vectors)).
- **An angle is kept in radians**, and an angular speed in rad/s, whatever they were typed in. `theta.set_units("deg")` shows the column in degrees.

## Units and temperature

`units=` names the unit system, and `T=` the unit temperatures are shown in.

| `units=` | Pressure | Energy | Specific energy | `T=` |
| --- | --- | --- | --- | --- |
| `"SI"` | Pa | J | J/kg | `"K"` or `"degC"` |
| `"kSI"` | kPa | kJ | kJ/kg | `"K"` or `"degC"` |
| `"USCS"` | psi | Btu | Btu/lb | `"degR"` or `"degF"` |

```python
kj.setup("humid air", units="USCS")
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> kiloJoule set up for humid air: USCS units, T in °F, states and processes tables empty.
> ```
<!-- kj:end -->

The unit system is what the tables store and what property lookups answer in. It doesn't limit what you type: a value in any units goes into any calculation ([Units and quantities](units.md)). Temperatures are stored as absolute values and shown in the unit you name, so `temperature[2]/temperature[1]` works with `T="degC"` ([Temperatures](units.md#temperatures)).

## Running it again

`kj.setup()` starts from kiloJoule's defaults every time it runs, then applies what it's given. So:

- **Deleting an argument and running the cell again takes effect.** Nothing is left over from the run before.
- **The states and processes tables are emptied**, and so is the record of sources that `kj.Sources()` lists. Run the cells below it again.
- **A notebook run from the top gives the same result every time**, whatever was run before in the same session.

`quiet=True` leaves out the line it prints.

## A course's settings

A course keeps its choices in a file named `kilojoule.toml`, as a *profile*, and a notebook takes them by name:

<!-- kj:skip -->
```python
kj.setup("heat transfer", profile="me325")
```

kiloJoule looks for the profile in the notebook's folder and the folders above it, so one file serves a whole course. An argument given to `setup()` replaces the profile's value. If no file defines the profile, `setup()` warns, says where it looked, and goes on with the preset's defaults, so a notebook copied away from its course still runs. [Settings files](settings.md) describes the file.

## More arguments

| Argument | What it sets | Example |
| --- | --- | --- |
| `convention=` | where enthalpy and entropy are zero ([Property conventions](conventions.md)) | `convention="formation"` |
| `textbook=` | the textbook whose equation numbers formulas cite ([Formulas](formulas.md#textbooks)) | `textbook="bergman7"` |
| `nomenclature=` | the symbol a full name is shown and written as ([Nomenclature](nomenclature.md)) | `nomenclature={"heat_capacity_ratio": "k"}` |
| `aliases=` | shortcuts for properties, in words ([Property names](property-names.md)) | `aliases={"lam": "thermal_conductivity"}` |
| `display=` | how values and equations are shown | `display={"significant_figures": 4}` |
| `styles=` | how unknowns and found values are marked ([Styles by role](styles.md)) | `styles={"mark_resolved": True}` |
| `names=` | the symbol a name is shown as ([Names and symbols](names.md)) | `names={"eff": r"\varepsilon"}` |
| `solver=` | the solver's settings ([Solving equations](solver.md)) | `solver={"enabled": True}` |
| `optimize=` | the optimizer's settings ([Optimizing a design](optimizer.md)) | `optimize={"grid_points": 41}` |
| `devices=` | how the devices of `kj.devices` work ([Compressors, turbines, pumps and other devices](devices.md)) | `devices={"incompressible": True}` |
| `matplotlib=` | Matplotlib's `rcParams`, for the notebook's plots | `matplotlib={"figure.dpi": 150}` |
| `config=` | a settings file to look in for the profile | `config="../kilojoule.toml"` |

```python
kj.setup("thermo", T="degC", display={"significant_figures": 4}, solver={"enabled": True})
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> kiloJoule set up for thermo: kSI units, T in °C, states and processes tables empty.
> ```
<!-- kj:end -->

## Mistakes it catches

`setup()` checks everything before it changes anything. A preset, unit or setting it doesn't know is an error that names the choices, and the notebook is left as it was:

<!-- kj:raises -->
```python
kj.setup("thermo", units="metric")
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> ParameterError: 'metric' isn't a unit system. The choices are 'SI', 'kSI', 'USCS'.
> ```
<!-- kj:end -->

<!-- kj:raises -->
```python
kj.setup("thermo", T="degF")
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> ParameterError: T='degF' doesn't go with kSI units; use 'K' or 'degC'.
> ```
<!-- kj:end -->

<!-- kj:raises -->
```python
kj.setup("thermo", display={"sig_figs": 4})
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> UnknownParameterError: kiloJoule has no setting 'display.sig_figs'. Did you mean 'display.significant_figures' or 'display.digit_style' or 'display.strict'?
> ```
<!-- kj:end -->

## Settings

Each argument above fills a section of `kj.params`, kiloJoule's settings. A setting's name is its section, a dot, and its key: `display={"significant_figures": 4}` sets `display.significant_figures`.

```python
kj.params["display.significant_figures"]
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> 4
> ```
<!-- kj:end -->

```python
print(kj.params.describe("solver.time_limit"))
```

<!-- kj:output -->
> [!example] Output
>
> ```text
> solver.time_limit: how long, in seconds, the solver tries for a symbolic solution of a group of equations before it solves them numerically ('auto') or gives up ('symbolic') (now 5.0, default 5.0)
> ```
<!-- kj:end -->

- **Set them in `kj.setup()`**, so the notebook's first cell says everything about how it's shown. `kj.params["display.significant_figures"] = 3` changes one later, until `setup()` runs again.
- **For a few lines only**, use `with kj.params.context(display={"significant_figures": 3}):`. The setting goes back when the block ends.
- **For every notebook you open**, put display settings in your own `kilojoule.toml` ([Settings files](settings.md#what-goes-in-your-own)).

Every setting, with its default:

<!-- kj:setup
from IPython.display import Markdown
kj.params.reset(user_file=False)
_rows = ["| Setting | What it's for | Default |", "| --- | --- | --- |"]
for _line in kj.params.describe().split("\n"):
    _key, _, _doc = _line.partition(": ")
    if "." not in _key or _key.endswith("*"):
        continue
    _default = kj.params[_key]
    if isinstance(_default, (frozenset, set, dict)) and len(_default) > 4:
        _shown = f"{len(_default)} entries"
    elif isinstance(_default, (frozenset, set)):
        _shown = "`" + ", ".join(sorted(_default)) + "`" if _default else "none"
    elif hasattr(_default, "mark"):
        _parts = [f"{k} {getattr(_default, k)}" for k in ("mark", "color", "decoration") if getattr(_default, k)]
        _shown = ", ".join(_parts) or "plain"
    elif _default in (None, (), {}):
        _shown = "none"
    else:
        _shown = f"`{_default!r}`"
    _doc = _doc.replace("|", "\\|").replace("%%", "`%%").replace("`%%kilojoule", "`%%kilojoule`")
    _doc = _doc.replace("(c_{p,\\mathrm{air}})", "(`c_{p,\\mathrm{air}}`)")
    _rows.append(f"| `{_key}` | {_doc} | {_shown} |")
display(Markdown("\n".join(_rows)))
-->

<!-- kj:output plain -->
| Setting | What it's for | Default |
| --- | --- | --- |
| `properties.aliases` | shortcuts for property names, shortcut: full name (kilojoule.aliases) | `{'conductivity': 'thermal_conductivity', 'emissivity': 'total_hemispherical_emissivity'}` |
| `properties.convention` | where h and s are zero: 'standard', 'formation', 'legacy', or a convention defined in a kilojoule.toml (kilojoule.conventions) | `'standard'` |
| `properties.warn_ambiguous` | warn when a formula several substances share is taken as its default (kilojoule.substances) | `True` |
| `units.system` | unit system of setup()'s states table and property objects: 'SI', 'kSI' or 'USCS' | none |
| `units.T` | temperature unit of setup()'s states table: 'K', 'degC', 'degF' or 'degR' | none |
| `uncertainty.track` | whether values carry an uncertainty through calculations; off, every value is exact; a cell's --uncertainty or --no-uncertainty and a line's #[uncertainty=on] or #[uncertainty=off] say otherwise | `True` |
| `uncertainty.typed` | the uncertainty of a number typed with a decimal point in Quantity(...) and no uncertainty given: 'GUM' (2.5 is ±0.057: 1.96 times the standard uncertainty of a rounded number, a digit over √12), 'last digit' (±0.1), 'half digit' (±0.05) or 'exact' (none); a number typed without a decimal point is always exact | `'GUM'` |
| `uncertainty.properties` | whether a property value has the uncertainty its source reports, or kiloJoule's estimate where the source gives none | `True` |
| `uncertainty.correlations` | the uncertainty of a correlation of the formula library, how far its source says it is from measurements: 'separate' (a second ±, after that of the values put in it, which alone rounds the value), 'combined' (one ± for both) or 'off' (what a correlation gives is uncertain only as its inputs are); a cell's --correlations and a line's #[correlations=...] say otherwise | `'separate'` |
| `uncertainty.check` | what's done where an uncertainty that's shown is a poor estimate, since the result curves or jumps over the uncertainties of what it's calculated from: 'warn' says so, once, and 'off' doesn't check; a cell's --check-uncertainty and a line's #[check_uncertainty=...] say otherwise | `'warn'` |
| `uncertainty.monte_carlo` | whether uncertainties are found by Monte Carlo: everything calculated with each value drawn at random from its uncertainty, uncertainty.trials times, and not to first order; a cell's --uncertainty monte-carlo or --uncertainty first-order and a line's #[uncertainty=...] say otherwise | `False` |
| `uncertainty.trials` | how many times uncertainty.monte_carlo draws each value: more give a steadier second digit, and take longer | `10000` |
| `uncertainty.level` | the part of its distribution that a ± holds: a standard uncertainty, a covariance and a typed number's digits are converted to this interval of a normal distribution, as are the figures of a property's source and a correlation's, which are for 95 %, and with uncertainty.monte_carlo a value's ± is drawn as this interval of one, and a result's is the same interval of its trials | `0.95` |
| `uncertainty.slow` | whether the uncertainties that take solving again are found: those of a differential equation's solution, and of a function a formula gives; off, those are exact; a cell's --uncertainty on or --uncertainty quick and a line's #[uncertainty=...] say otherwise | `True` |
| `display.significant_figures` | significant figures of values in `%%kilojoule` output and Summary: 'auto' rounds a value with an uncertainty where that is rounded, whether or not the uncertainty is shown, and shows an exact one with 5; a number, 1 to 15, shows every value with that many; a line's #[sigfigs=...] says otherwise | `'auto'` |
| `display.uncertainty_form` | how an uncertainty is written: 'absolute', (2.50 ± 0.01) m, or 'relative', 2.50 m ± 0.4 %; a temperature in °C or °F and a value of zero are always absolute; a cell's --uncertainty relative and a line's #[uncertainty=relative] say otherwise | `'absolute'` |
| `display.uncertainty_digits` | significant digits an uncertainty is rounded to, 1 or 2; the value is rounded to the same place (a number as it was typed keeps its digits) | `2` |
| `display.correlation_label` | what's written under a correlation's uncertainty where it's a ± of its own (uncertainty.correlations = 'separate'): letters, digits, spaces and . , - ; '' for nothing | `'corr'` |
| `display.digit_style` | how a value's uncertain digits and its ± are styled: 'matched' (each ± and the digits it reaches in one color), 'correlation' (a correlation's alone), 'plus-minus' (each ±, not the digits), 'fade', 'underline' or 'plain'; two colors after it, the inputs' then a correlation's, replace gray and orange, as in 'matched,blue,#CC5F14'; a cell's --digit-style and a line's #[digit_style=...] say otherwise | `'matched'` |
| `display.no_color` | whether everything kiloJoule draws is in black and grays, for a reader who can't tell colors apart or a grayscale print: what a color alone told apart is underlined instead, and the lines of a plot differ by their dashes. A color your own code gives a plot stays | `False` |
| `display.table_significant_figures` | significant figures of the smallest value in each column of a states table | `4` |
| `display.table_max_decimals` | most decimal places in a table column before it switches to scientific notation | `6` |
| `display.table_uncertainty` | whether each value in a table of states or processes has its ± after it, written as display.uncertainty_form says; a table's own display(uncertainty=...) says otherwise | `False` |
| `display.table_caption` | caption above a displayed states table | `'State Properties'` |
| `display.loop_passes` | passes of a for loop `%%kilojoule` shows; a loop's #[passes=...] says otherwise | `5` |
| `display.show` | the stages a `%%kilojoule` calculation shows: s (symbolic), n (numbers substituted), r (result); a capital S shows the symbolic steps of a differential equation's solution or an integral, and a capital N unit conversions as factors equal to one, (1 kJ / 1 kPa*m^3); a u after n or r shows that stage's values with their uncertainty (nu: the values substituted, ru: the result, and a value printed or typed in), and U how the result's uncertainty is calculated from its inputs', as in 'SNruU'; a cell's --show or a line's #[show=...] says otherwise, and a line's #[factors=off] or #[factors=on] for its conversions | `'SNru'` |
| `display.symbolic` | what a calculation shows of its symbolic stage, the s of display.show in words: 'hide', 'line' (as written) or 'steps' (with the steps of a differential equation's solution or an integral); a cell's --symbolic and a line's #[symbolic=...] say otherwise | `'steps'` |
| `display.numeric` | what a calculation shows of the numbers substituted, the n of display.show in words: 'hide', 'values' or 'factors' (with unit conversions as factors); a cell's --numeric, --progression or --no-progression and a line's #[numeric=...] say otherwise | `'factors'` |
| `display.result` | whether a calculation shows its result, the r of display.show in words: 'hide' or 'show'; a cell's --result and a line's #[result=...] say otherwise | `'show'` |
| `display.uncertainty` | where uncertainties are shown, the u and U of display.show in words: 'hide', or any of 'terms' (the values substituted), 'result' (and a value printed or typed in) and 'details' (how the result's is calculated), as in 'result,details'; a cell's --uncertainty and a line's #[uncertainty=...] say otherwise | `'result'` |
| `display.error_bars` | how a plot shows the uncertainty of its points: 'leaning' bars, which lean where one value of a point follows the other (along the saturation line, for a saturated state), a 'cross' of a level and an upright bar, an 'ellipse', or 'hide', which leaves out a curve's band too; error_bars= says otherwise for one plot | `'leaning'` |
| `display.error_bar_style` | how a plot's error bars look, as Matplotlib keywords: color, linewidth, linestyle and alpha; the color 'match' is the points' own; error_bar_style= says otherwise for one plot | `{'color': 'gray', 'linewidth': 1.25}` |
| `display.unknown_show` | how a `%%kilojoule` line that uses an unknown is shown (s, n, r letters), unless its #[show=...] says otherwise; None shows it as the cell's other lines | `'s'` |
| `display.equation_show` | how a shown equation (a `%%kilojoule` #= line, or Equation(...)) is shown (s, n letters), unless its #[show=...] or show= says otherwise | `'s'` |
| `display.differential` | how the d of a differential on a `%%kilojoule` #= line (d(T)) is set: 'upright' (ISO 80000-2) or 'italic' | `'upright'` |
| `display.imaginary_unit` | the letter of the imaginary unit, 1j in the code: 'i', or 'j' as in electrical engineering; it's upright (ISO 80000-2), unlike a variable of that name | `'i'` |
| `display.inverse_functions` | how an inverse trigonometric or hyperbolic function is written, whatever the code calls it: 'power' (sin⁻¹, sinh⁻¹) or 'arc' (arcsin, arcsinh) | `'power'` |
| `display.equation_numbers` | what has an equation number, in VS Code and in a PDF: 'calculation' (one for each calculation, on its first line, however many lines it's shown on), 'line' (every line) or 'labeled' (only an equation with a label, #[eq:name]) | `'calculation'` |
| `display.note_marks` | the marks of footnotes, a line's (#[note=...]) and those in text: 'symbols' († ‡ § ¶ ‖ †† and on, then letters), 'letters' or 'numbers' | `'symbols'` |
| `display.export_style` | how export_html() and export_pdf() make the notebook look: 'current' (as it is), 'report' (in black, with each ± at its value's size) or 'publication' (a report with no boxes or double underlines around results); or any of 'black', 'full-size' and 'unboxed', separated by commas; their style= says otherwise | `'current'` |
| `display.vectors` | how the symbol of a vector or a matrix is written: 'bold', 'arrow' (an arrow over a vector, a matrix in bold) or 'plain'. An element's symbol is plain in any of them | `'bold'` |
| `display.vector_form` | how the value of a vector of two or three elements is written: as a 'column', or along the unit vectors, 'ijk', {3 i + 4 j} kN, as statics and dynamics have it. A line with a matrix product keeps its columns; a cell's --unit-vectors or --no-unit-vectors says otherwise | `'column'` |
| `display.index_start` | the first index shown for an element of an array: 0, as in the code (d[0]), or 1, as most textbooks have it. Only the display changes | `0` |
| `display.check_tolerance` | how closely the sides of a `%%kilojoule` `lhs == rhs` statement must agree to be checked: the largest fraction of the largest term on any side they may differ by | `1e-06` |
| `display.rubric` | how marked calculations appear in the rubric (s, n, r letters), or None to match each cell; a cell's --rubric and a line's own letters (#[3 sr]) say otherwise | none |
| `display.strict` | whether a `%%kilojoule` cell stops at the first undefined name, as Python does; off, the name is an unknown: the lines that use it are shown with it marked, and the solver can find it; a cell's --strict or --no-strict says otherwise, and so does its --solve, which needs unknowns | `False` |
| `display.traceback` | whether an error in a `%%kilojoule` cell is shown with its full traceback, every call it came through in kiloJoule and the libraries it uses too; off, only the notebook's own lines are; a cell's --traceback or --no-traceback says otherwise | `False` |
| `display.verbose` | whether kiloJoule's debugging messages are shown under each `%%kilojoule` cell; a cell's --verbose or --no-verbose says otherwise | `False` |
| `display.multiplication_symbol` | LaTeX between the factors of a product | `' \\cdot '` |
| `display.upright_multichar_names` | set words in names upright (`c_{p,\mathrm{air}}`) | `True` |
| `display.italic_multichar_exceptions` | letter groups kept italic in names (fg, xy, ...) | 14 entries |
| `display.dimensionless_group_names` | dimensionless groups set in italics outside subscripts (Re, Nu, ...) | 52 entries |
| `display.latex_pre_rules` | regex rules applied to a name before it's written as a symbol (set_latex(..., pre=True)) | none |
| `display.latex_post_rules` | regex rules applied to a name's LaTeX (set_latex(..., post=True)) | none |
| `formulas.out_of_range` | what a value outside a formula's stated range does: 'warn' (default), 'error' or 'ignore' (kilojoule.formulas) | `'warn'` |
| `formulas.docs_url` | where kiloJoule's docs are, for the links from search results and formulas to the built-in formulas' pages (kilojoule.formulas) | `'https://kilojoule.readthedocs.io/en/latest/'` |
| `formulas.textbooks` | the textbooks whose equation numbers formulas cite, by their subsets of the formula set textbooks, e.g. ['bergman7']; none by default (kj.setup(..., textbook=...)) | none |
| `formulas.thumbnails` | show small copies of formulas' figures in a search result's table in a notebook (kilojoule.formulas) | `True` |
| `solver.enabled` | solve the equations of `%%kilojoule` cells for their unknowns, unless a cell's --solve or --no-solve says otherwise | `False` |
| `solver.method` | how the solver works: 'auto' tries a symbolic solution first and solves numerically if there isn't one, 'symbolic' only symbolically, 'numeric' only numerically; `%%kilojoule` --solve METHOD says otherwise for one cell, a #[solve=METHOD] marker for the equations solved with its line | `'auto'` |
| `solver.fit` | whether a solved cell fits its unknowns to each equation that holds a list of measured values, Nu_m == C*Re_m**n, without a #[fit] marker on it, and takes the others as exact; a cell's --fit or --no-fit says otherwise | `False` |
| `solver.positive_lengths` | whether an unknown length is taken as positive unless it's declared with bounds of its own. Off, a length may be negative, as a coordinate can be: the dynamics preset turns it off | `True` |
| `solver.solved_lines` | where the solution goes once the solver, or the optimizer, has given a line's unknowns values: 'in report' writes it out after the note of which lines were solved, and leaves the line in symbols where it is, its unknowns no longer marked; 'in place' draws the line again where it is, with the values, in an earlier cell's output too | `'in report'` |
| `solver.variables` | the names that are independent variables where a cell uses them as one (d(h)/d(t), Integral(f, (x, a, b)), of=t), without being declared, and their units; also the units of one a call form makes (T(t), q(r=R_o)) when the cell takes it at no value with units. name: units; t in s and x, y, z, r in m by default | 5 entries |
| `solver.time_limit` | how long, in seconds, the solver tries for a symbolic solution of a group of equations before it solves them numerically ('auto') or gives up ('symbolic') | `5.0` |
| `solver.steps_time_limit` | how long, in seconds, the symbolic steps of a differential equation's solution may take before the report leaves them out and says so | `30.0` |
| `solver.intervals` | how many intervals the solver divides the range across into, x in T(t, x), or both in a steady T(x, y), for a partial differential equation with no exact solution: twice as many take about twice as long, or four times for a steady one, and leave a quarter of the error | `100` |
| `optimize.grid_points` | how many points across a design variable's range the optimizer evaluates before it refines the best: this many for one variable, fewer each for more | `21` |
| `optimize.method` | how the optimizer searches: 'auto' symbolically where the objective works out to a formula in the design variables (no property calls) over at most three ranges, and numerically otherwise; 'symbolic' only symbolically; 'numeric' only numerically; method= says otherwise for one call | `'auto'` |
| `optimize.max_combinations` | the most combinations of listed design values (Design(..., values=[...])) the optimizer tries one by one, each with a search over the ranges; past it, maximize and minimize search by differential evolution, and target and tradeoff stop | `1000` |
| `devices.incompressible` | whether a pump of kj.devices takes its liquid as incompressible, its isentropic work being the specific volume times the pressure rise; off, the isentropic outlet is looked up from the liquid's properties, at the outlet pressure and the inlet entropy; a pump's incompressible= and a cell's --incompressible or --no-incompressible say otherwise | `False` |
| `styles.unknown` | how a name or table entry with no value yet, in `%%kilojoule` output is highlighted: a Style, or a dict with mark, mark_color, mark_position, color, decoration and size (kilojoule.styles) | mark filled circle, color gray |
| `styles.design` | how a design variable (Design(...)) the optimizer hasn't picked yet, in `%%kilojoule` output is highlighted: a Style, or a dict with mark, mark_color, mark_position, color, decoration and size (kilojoule.styles) | mark filled diamond, color gray |
| `styles.known` | how a name or table entry with a value, in a calculation's symbolic form is highlighted: a Style, or a dict with mark, mark_color, mark_position, color, decoration and size (kilojoule.styles) | plain |
| `styles.solved` | how a name or table entry whose value the solver found, in `%%kilojoule` output is highlighted: a Style, or a dict with mark, mark_color, mark_position, color, decoration and size (kilojoule.styles) | plain |
| `styles.optimized` | how a design variable the optimizer has picked a value for, in `%%kilojoule` output is highlighted: a Style, or a dict with mark, mark_color, mark_position, color, decoration and size (kilojoule.styles) | plain |
| `styles.result` | how a calculation's result (the r stage) is highlighted: a Style, or a dict with mark, mark_color, mark_position, color, decoration and size (kilojoule.styles) | plain |
| `styles.emphasis` | how a line marked #[emph] (or Equation(..., emph=True)): what #[box] would box is highlighted: a Style, or a dict with mark, mark_color, mark_position, color, decoration and size (kilojoule.styles) | decoration double underline |
| `styles.uncertainty` | how the ± and the uncertainty after a value shown with one is highlighted: a Style, or a dict with mark, mark_color, mark_position, color, decoration and size (kilojoule.styles); 'auto', as display.digit_style has it | `'auto'` |
| `styles.correlation_uncertainty` | how a correlation's own ±, where it's written apart is highlighted: a Style, or a dict with mark, mark_color, mark_position, color, decoration and size (kilojoule.styles); 'auto', as display.digit_style has it | `'auto'` |
| `styles.uncertain_digits` | how the part of a value from the first digit its uncertainty reaches is highlighted: a Style, or a dict with mark, mark_color, mark_position, color, decoration and size (kilojoule.styles); 'auto', as display.digit_style has it | `'auto'` |
| `styles.correlation_digits` | how the part of a value that only a correlation's own uncertainty reaches is highlighted: a Style, or a dict with mark, mark_color, mark_position, color, decoration and size (kilojoule.styles); 'auto', as display.digit_style has it | `'auto'` |
| `styles.mark_resolved` | whether a value that was found is marked where styles.solved or styles.optimized gives it no style: a check under what the solver found, a filled diamond under what the optimizer picked | `False` |
<!-- kj:end -->

Four more sections take entries of your own: `names` (a name's symbol), `nomenclature` (the symbol a full name is shown and written as), `abbreviations` (the letter a substance's units show, `kg_w` for water) and `matplotlib`.

## From here

- [Calculations with `%%kilojoule`](calculations.md): what a cell shows.
- [Settings files](settings.md): a course's profile and your own settings.
- [State and process tables](tables.md): the tables `setup()` makes.
