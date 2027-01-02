---
title: Formulas
status: draft
updated: 2026-12-29
---

# Formulas

`kilojoule.formulas` holds ready-made equations: laws, definitions and correlations. Each keeps its source, assumptions, range, notes and any coefficients that depend on the conditions. A formula can be shown, used to calculate any of its symbols, rearranged, checked against its range, and copied out as plain Python. After `import kilojoule as kj` they are `kj.formulas` and `kj.Formula`.

```python
kj.formulas.dittus_boelter                                   # everything about it
kj.formulas.dittus_boelter(Re_D=Re_D, Pr=Pr, process="cooling")      # its output, Nu_D
kj.formulas.dittus_boelter.evaluate("Re_D", Nu_D=150, Pr=0.7, process="heating")
kj.formulas.dittus_boelter.solved_for("Re_D")                # a formula, rearranged
kj.formulas.dittus_boelter.check(Re_D=Re_D, Pr=Pr)           # which conditions hold
print(kj.formulas.hilpert.code())                            # Python to paste
kj.formulas.heat_transfer                                    # a set, its formulas listed
kj.formulas.search("Nusselt").where(flow="external", Re_D=2e4)   # find one
```

Every built-in formula is listed, with everything about it, in [Formulas and theory](formulas/index.md): a page for each topic, which opens with an introduction to its physics and a worked example, and a page for each [concept](formulas/concepts/index.md) the formulas share.

## Finding a formula

```python
kj.formulas.search("Nusselt")
kj.formulas.search("Nusselt").where(flow="external", geometry="circular cylinder")
kj.formulas.search("Nusselt").where(Re_D=Re_D, Pr=Pr)
```

- **`kj.formulas.search(words)`** finds the formulas that have every word, in any order, in their name, aliases, ID, output, description, `applies_to` values or assumptions. Case, accents and the kind of dash don't matter. Those that match by name come first, and `kj.formulas.search()` lists every formula.
- **The result is a table** of each formula's name and ID, what it gives, what it applies to, its range and its source. Under the table it lists what's left to narrow by, with counts:

  ```text
  6 formulas for "Nusselt"
  Narrow with .where(…):
    flow: internal (4), external (2)
    regime: laminar (2), transition (1), turbulent (2)
    geometry: circular tube (4), circular cylinder (2)
    surface: isothermal (5), isoflux (3)
    ranges: Re_D, Pr, e.g. .where(Re_D=…)
  ```

- **`.where(key=value)`**, for a key of `applies_to` (`flow`, `geometry`), keeps the formulas that apply to that value, and a list of values keeps those with any of them. A value the sets don't have is an error that suggests the closest one.
- **`.where(symbol=value)`** keeps the formulas whose range admits the value, in their own units (a quantity converts). A column "Here" says which case applies, and marks a range the source doesn't state or a condition that needs another value. A formula outside its range is listed under "Left out", saying why. One that doesn't use the symbol is dropped.
- **Each name links to the formula's section in the docs.** The built-in formulas link to kiloJoule's docs (`kj.params["formulas.docs_url"]` says where those are); a set of your own links when its `set.toml` gives `docs`.
- **The result is a list:** index it (`found[0]`), loop over it, or reach a formula by ID (`found.hilpert`). A set narrows the same way: `kj.formulas.heat_transfer.where(geometry="circular tube")`.
- **Write the search in the notebook.** It re-runs with the notebook, and its table prints in the PDF. In a `%%kilojoule` cell it shows as the table.

### Browsing with widgets

```python
kj.formulas.browse()
kj.formulas.browse("Nusselt", flow="external")
```

**`kj.formulas.browse()`** searches the same way with widgets:

- **A search box** that narrows the list as you type.
- **A drop-down for each `applies_to` key** that would narrow the list. Each value shows how many formulas it leaves; "any" takes the choice away. A key shows up once it would narrow what's found.
- **Values for the symbols with ranges:** pick a symbol, type its value and units (the formula's own units are filled in), and **Add value**. Click a value's button to take it away.
- **The list of formulas found.** Pick one to see everything about it under **Formula**, and a call to paste under **Use it**, as `.template()` gives. **Table** shows the search's table.
- **Narrow by its value of:** a button for each symbol the formula picked states a range for. Click one to put it in the value box, then type its value.
- **Find them** is the search as a line of code, such as `kj.formulas.search("nusselt", flow="external", Re_D=20000)`. **Find them** and **Use it** each have a **Copy** button.

> [!tip] Keep the search as code
>
> Widgets don't print in a PDF, and they don't re-run with the notebook. Once you've found the formula, paste the **Find them** line or the **Use it** call into a cell in place of `browse()`.

The browser needs ipywidgets: `pip install "kilojoule[widgets]"`, or `uv add ipywidgets` in a course folder. Without it, `browse()` warns and shows the search's table instead. A notebook exported to HTML keeps the widgets as they were, but not the formula under **Formula**; where widgets can't show at all, as in a PDF, the browser's output is its **Find them** line.

`kj.problems.browse()` does the same for the problem banks: see [Problem banks](problems.md#browsing-with-widgets).

## Using a formula

`kj.formulas.dittus_boelter.template()` gives a call to paste into a cell, with a placeholder for every argument, and each formula's docs section has it:

```python
# Dittus–Boelter, from Dittus and Boelter (1930); Winterton (1998)
Nu_D = kj.formulas.dittus_boelter(
    Re_D=...,     # Reynolds number
    Pr=...,       # Prandtl number
    process=...,  # "heating" or "cooling"
    # D=...,      # tube diameter (m); optional: checks L/D >= 10
    # L=...,      # tube length (m); optional: checks L/D >= 10
)
```

Replace each `...` with a value or a name. An argument that's commented out is optional: a symbol with a default (the default is written in), or one only the range check uses. A symbol only some cases use says when it's needed. `template(geometry="sphere")` writes an option in and leaves out the arguments only its other choices use. `template("Re_D")` finds another symbol with `evaluate`, as does the template of a formula with no single output, such as the ideal gas law. A `...` left in is an error that says to replace it.

- **Its output.** Call it with the other symbols: `kj.formulas.hilpert(Re_D=2e4, Pr=0.7)`. The result is a quantity in the output's units.
- **Any other symbol.** `evaluate("Re_D", …)` finds the value numerically, or directly when the symbol is a side by itself. If more than one value fits, it says so; give `bounds=(low, high)`. An implicit equation such as Colebrook's works the same way.
- **Every symbol given** gives a check rather than a value: ✓, or the residual where the sides don't agree, as a `==` statement does.
- **Units.** A symbol with units takes a quantity in anything that converts (`Quantity(27, "degC")` for a temperature in K). A plain number is refused, so a value in the wrong units can't slip through. A dimensionless symbol takes a number.
- **Cases.** Coefficients that depend on a value are chosen from it: Hilpert's `C` and `m` from `Re_D`, and solving for `Re_D` tries each case. Coefficients that depend on something no value gives need an option: Dittus–Boelter's `process="heating"` or `"cooling"`. Leaving the option out is an error that lists the choices. `f.case(Re_D=2e4)` shows the case that applies.
- **A case with its own equation.** The Moody friction factor is 64/Re_D up to Re_D = 2300 and Colebrook above (`formulas.laminar_friction_factor` and `formulas.colebrook` are aliases for it), so `kj.formulas.moody_friction_factor(Re_D=1000)` needs no roughness, while a turbulent Re_D needs `epsilon` and `D`. Finding `Re_D` from `f` tries each case it has the symbols for.
- **Arrays.** Give any symbol an array and the others single values, and the result is an array: the formula at each element, the others held. Arrays given together broadcast as NumPy's do (a 2 × 1 array and 3 values give 2 × 3), each element gets its own case, and a list of quantities, `L=[qty(10, "mm"), qty(20, "mm")]`, is an array of them.
- **Intermediates.** Some formulas work out a group of symbols before the equation: the fin formulas' fin parameter `m = sqrt(h*P/(k*A_c))` and excess temperature `theta_b = T_b - T_inf`. They're worked out from their inputs unless the call gives them: `fin_heat_rate(m=m, M=M, L=L, tip="adiabatic")` uses your `m` and needs no `h`, `P`, `k` or `A_c`. Solving for a symbol inside one, `evaluate("h", …)`, writes the intermediate out in full first.
- **A function of position.** A formula with a position, such as the fin's temperature `T` at `x`, gives a function when the call leaves the position out: `T_fin = kj.formulas.fin_temperature(…, tip="adiabatic")`. `T_fin(qty(20, "mm"))` is the temperature there, and `T_fin(x_values)` gives one for each point of an array. In a `%%kilojoule` cell it's shown in closed form, `(59.432 cosh(14.178 x − 0.70888) + 25) °C`, in the units the base temperature was given in. `kj.d(T_fin)/kj.d(x)` and `kj.Integral(T_fin, x)` take it, with `x` an independent variable of that name: `x = kj.Variable("m", name="x")`. When other arguments are arrays (three conductivities), the result holds a function for each, and calling it with 100 points gives a 3 × 100 array. Giving any symbol as `kj.Variable("m", name="x")` makes the result a function of it, for any formula.
- **Range.** A value outside the range the source states warns (`FormulaRangeWarning`), at the notebook's line. `kj.params["formulas.out_of_range"] = "ignore"` turns that off, and `"error"` makes it an error. Your own `kilojoule.toml` can set it for every notebook in a `[formulas]` section.

## Showing a formula

The formula itself, as a cell's last line, shows everything about it: the general form, its note, its cases, its figures, range, assumptions, symbols, instructions, sources and a link to its docs (`f.docs_url`). When its cases have equations of their own, the general form is each case's equation beside when it applies, in a brace (`\begin{cases}`); once the values decide the case, that case's equation is shown.

**Charts.** A formula can have charts drawn from its own equation, such as the fin efficiency against $L_c^{3/2}(h/kA_p)^{1/2}$, a curve for each profile, which redraws a textbook's chart from its equations. `f.charts`, as a cell's last line, draws them, and `f.charts.figure(1)` is the first as a matplotlib figure. `f.plot(...)` draws a chart for your own values: one symbol given as `(low, high)` is the x axis, and a symbol or option given as a list gives a curve for each value:

```python
kj.formulas.fin_heat_rate.plot(L=(qty(1, "mm"), qty(100, "mm")), tip=["adiabatic", "convection"],
                               h=h, P=P, k=k, A_c=A_c, T_b=T_b, T_inf=T_inf)
```

**Figures.** A formula can have figures, most often a schematic that shows what its symbols measure: the diameter `D` and roughness `epsilon` of a tube, `x` and `x_c` along a flat plate. `f.figures`, as a cell's last line, shows them with their captions, and the formula itself shows them under its general form. Its symbol table says which figure shows each symbol, "Rayleigh number based on L = A_s/P (Figure 2)", and on the docs pages that's a link to the figure. In a notebook, a search result's table has a column of thumbnails of each formula's figures (hover over one for its caption; `params["formulas.thumbnails"] = False` leaves them out). Its `.figures` shows them full size, each once, headed by the formulas that use it. They're for working out a solution, so a `%%kilojoule` cell never shows them. The docs show them in each formula's section.

`f.show(...)`, or `kj.Equation(f, ...)`, shows the equation in a solution, with its name, source, the case used and its note underneath. Each keyword names one of its symbols:

- **a string** is your expression for it, read from the notebook: `Re_D="Re_D_air"`, `h_i="h[1]"`;
- **a number or quantity** is its value;
- **an option** picks a case: `process="cooling"`.

```python
kj.Equation(kj.formulas.hilpert, Nubar_D="Nubar_D_water", Re_D="Re_D_water", Pr="Pr_water", show="sn")
```

`show=`, `box=`, `emph=`, `label=` and `hide=` work as they do for any `Equation`, and `note=False` leaves out the text around the equation. A symbol you don't name stays the formula's own: a `C` in your notebook is never substituted for Hilpert's `C`.

## In a `%%kilojoule` cell

A `#=` line shows a formula, and a calculation uses it. That's the rule for every equation: `#=` lines never run, and code does.

```python
%%kilojoule
#= formulas.dittus_boelter                                              # the general form, its symbols and cases
#= formulas.dittus_boelter(Nu_D=Nu_D_air, Re_D=Re_D_air, Pr=Pr_air)     #[show=sn] with this problem's names
#= formulas.carnot_efficiency.solved_for("T_L")                          #[box]
Nu_D_air = kj.formulas.dittus_boelter(Re_D=Re_D_air, Pr=Pr_air, process="cooling")
Nubar_D_water == kj.formulas.hilpert(Re_D=Re_D_water, Pr=Pr_water)
kj.formulas.steady_flow_energy(Qdot=Qdot, Wdot=Wdot, mdot=mdot, h_i=specific_enthalpy[1], h_e=specific_enthalpy[2],
                            Vel_i=velocity[1], Vel_e=velocity[2], z_i=z[1], z_e=z[2])
```

- **`#= formulas.NAME`** shows the formula, with or without arguments, or solved for a symbol. An argument is your expression for that symbol, read from the notebook, and nothing on the line runs. `formulas` (or `kj.formulas`) here is always the library, whatever the notebook calls `formulas`. Markers work as on any `#=` line: `show=`, `box`, `emph`, labels and `tex.*`.
- **A calculation** shows the formula written out with your names in place of its symbols and the coefficients for the case as numbers, `Nu_D_air = 0.023 Re_D_air^{4/5} Pr_air^{0.3}`. Then come the substituted values and the result, as for any calculation. The result is the formula's own, from the line as written. A formula's constants, such as `g`, appear as symbols and then their values. One solved for another of its symbols works the same way, `Vdot = kj.formulas.pumping_power.solved_for("Vdot")(Pdot=Pdot, Delta_p=Delta_p)`, with `[0]` or `[1]` after `solved_for(...)` to pick one of several roots.
- **A temperature typed in °C** is shown in K where the equation multiplies or divides it or raises it to a power, since the formula takes it as an absolute temperature: $1 - 298.15\ \mathrm{K}/773.15\ \mathrm{K}$ for a Carnot efficiency between 25 °C and 500 °C. In a difference and in an average, where °C reads right, it stays as typed. When every temperature is in °F, they're shown in °R.
- **The text around it** is what a report would write. The formula's name and its source introduce the equation, with the case when the formula has an equation for each ("Moody friction factor (Moody, 1944; Colebrook, 1939), for Re_D ≤ Re_cr:"). After the equation, a sentence that begins "where" lists what each variable is, the defaults used, and the coefficients of the case used ("Pr is the Prandtl number, C = 0.193, and m = 0.618 for 4000 ≤ Re_D < 4 × 10⁴"). The formula's note follows. When no case is chosen yet, the cases table comes last.
- **What "where" names** are your own variables, as the equation shows them: the name the result is given, and each argument that is a name (`Re_D_air`, `T[1]`). An argument that is a number or a longer expression has nothing to name, and a variable that a line above in the cell has named isn't named again. A `#=` line names the formula's own symbols.
- **A correlation's uncertainty is a footnote**, with its source. Its mark follows the line that introduces the equation, and the note is at the end of the cell's output, with the cell's other [footnotes](equations.md#footnotes). A correlation used twice in a cell has one footnote. [Uncertainty](uncertainty.md) has more about these figures.
- **Outside its range**, a line under the text says so, rather than a warning. A hidden line (`#[hide]`) and a line in a loop still warn.
- **`==`** compares a value with the formula, written out, and checks it (✓, or the residual).
- **A bare call that gives every symbol** is an equation. Its two sides are written out and checked with the values the call gives. This is how a law with no single output is used, such as the steady-flow energy equation.
- **Unknowns.** A calculation with a name the cell hasn't defined is shown with that name highlighted, and the formula written out is kept for the solver. When the case depends on that name (Hilpert's `Re_D`), it's shown as the call, with the cases table underneath, until the value is known.
- **Shown as the call.** A formula whose output isn't a side by itself, such as Colebrook's `f`, is shown as the call, with the same text around it. Use a `#=` line to show its equation.

## Copying a formula out

`f.code()` writes Python that runs without kiloJoule: comments with the source, range, notes and units, the cases as `if`/`elif`, then the equation. Cases with equations of their own compute the target in each branch. Options:

- `target="Re_D"` computes another symbol: from a closed form if there is one, otherwise with `scipy.optimize.brentq`. When the case depends on that symbol (Hilpert's on `Re_D`), code can't choose it, and `code()` says to use `evaluate`.
- `names={"Re_D": "Re"}` renames symbols.
- `process="cooling"` fixes an option's coefficients.
- `style="kilojoule"` writes for a `%%kilojoule` cell.

When an option isn't given, the code has `process = ...` for you to fill in, so it can't run with a choice you didn't make.

## Adding formulas

A formula is one TOML file, named for its ID (a Python name), in a **set** folder. Put your sets where kiloJoule upgrades never touch them:

| Where | For |
| --- | --- |
| `formulas/` in your kiloJoule config folder (`%APPDATA%\kilojoule` on Windows, `~/.config/kilojoule` elsewhere) | your own formulas, in every notebook |
| `formulas/` next to a `kilojoule.toml` in the notebook's folder or a folder above it | formulas for the notebooks under that folder: `Courses/formulas/` |
| a package with a `kilojoule.formulas` entry point | sets shared with `pip install` |

A `formulas/` folder holds set folders (`formulas/me325/…`), or is a set itself when it has a `set.toml`. Formula files directly in it make the set `user` (your config folder) or `local` (a course folder).

A set's folder can hold folders of its own, its **subsets**. A subset's name is its parent's, a dot, and its own (`textbooks.bergman7`), and it reads the `applies_to` values and references in its parent's `set.toml` as well as its own. A folder that holds only subsets needs no `set.toml`, and if a set of that name is already loaded, its subsets join that set: `Courses/formulas/textbooks/cengel6/` adds `textbooks.cengel6` to the built-in `textbooks`.

After adding or editing a file, run `kj.formulas.reload()`. A file with a mistake is skipped with a warning that names it, and the other formulas still load.

### A formula file

```toml
schema = 1
name = "Hilpert"
kind = "correlation"
description = "Average Nusselt number for a circular cylinder in cross flow"
equation = "Nubar_D = C*Re_D**m*Pr**(1/3)"
output = "Nubar_D"
note = "Properties at the film temperature, T_f = (T_s + T_inf)/2."
assumptions = ["smooth circular cylinder", "uniform surface temperature"]
range = ["0.4 <= Re_D <= 4e5", "Pr >= 0.7"]
references = [{ key = "Hilpert1933" }, { key = "Knudsen1958" }]

cases = [
  { when = "0.4 <= Re_D < 4",    C = 0.989, m = 0.330 },
  { when = "4 <= Re_D < 40",     C = 0.911, m = 0.385 },
  { when = "40 <= Re_D < 4000",  C = 0.683, m = 0.466 },
  { when = "4000 <= Re_D < 4e4", C = 0.193, m = 0.618 },
  { when = "4e4 <= Re_D <= 4e5", C = 0.027, m = 0.805 },
]

examples = [
  { given = { Re_D = 2e4, Pr = 0.7 }, expect = { Nubar_D = 77.976 } },
]

[applies_to]
flow = "external"
convection = "forced"
geometry = "circular cylinder"

[symbols]
Nubar_D = { quantity = "average Nusselt number", latex = '\overline{\mathrm{Nu}}_D', positive = true }
Re_D = { quantity = "Reynolds number", latex = '\mathrm{Re}_D', positive = true }
Pr = { quantity = "Prandtl number", latex = '\mathrm{Pr}', positive = true }
```

In TOML, keys written after a `[table]` header belong to that table, so put `cases` and `examples` before the first `[...]` header, as here.

| Field | Required | What it is |
| --- | --- | --- |
| `schema` | yes | `1`, the format the file is written in |
| `name` | yes | its name as people write it |
| `kind` | yes | `"law"`, `"definition"`, `"correlation"` or `"model"` |
| `equation` | yes, unless `display` | `"lhs = rhs"`, Python on each side: names, numbers, arithmetic, and `log`, `ln`, `log10`, `exp`, `sqrt`, the trig and hyperbolic functions, `abs`, `pi`, the modified Bessel functions `I_0`, `I_1`, `I_2`, `K_0`, `K_1`, the Bessel functions `J_0`, `J_1`, `Y_0`, `Y_1`, the error functions `erf`, `erfc`, `erfinv`, `ierfc` and `erfcx` (exp(x²) erfc(x), finite where exp(x²) overflows), the gamma function `Gamma`, the exponential integral `exp1`, `blackbody_fraction(lambda*T)`, the fraction of a blackbody's emission below a wavelength, and the exact series of transient conduction: `plane_wall_theta(Bi, Fo, x/L)`, `cylinder_theta(Bi, Fo, r/r_o)` and `sphere_theta(Bi, Fo, r/r_o)`, each (T - T_inf)/(T_i - T_inf), and `plane_wall_Q_ratio(Bi, Fo)`, `cylinder_Q_ratio` and `sphere_Q_ratio`, each Q/Q_o (`Bi` can be `inf`); the series of thermal spreading resistance, `rectangle_spreading(c/a, d/a, b/a, x_c/a, y_c/a, h*a/k_1, t_1/a, k_2/k_1, t_2/a)`, k_1 a R_s of a rectangular source on a plate, `rectangle_spreading_at(..., x/a, y/a)`, the same at a point of its surface, and `disk_spreading(r_s/r_o, h*r_o/k_1, t_1/r_o, k_2/k_1, t_2/r_o)`, 4 k_1 r_s R_s of a circular one on a disk; the complete elliptic integrals `ellipk(m)` and `ellipe(m)`, of the parameter m = k²; the view factors between rectangles of any size and offset, `parallel_rectangles(x_1, x_2, y_1, y_2, xi_1, xi_2, eta_1, eta_2, z)` and `perpendicular_rectangles(x_1, x_2, y_1, y_2, xi_1, xi_2, eta_1, eta_2)`, of lengths over any one length; and for heat exchangers `cross_flow_unmixed(NTU, C_r)`, the effectiveness of cross flow with neither fluid mixed, from its series, `one_pass_shell(NTU_1, R_1, N)` and `divided_flow_shell(NTU_1, R_1, N)`, the shell fluid's temperature effectiveness with `N` tube passes, `regenerator(NTU_o, C_r, C_ratio, hA_ratio)` and `conducting_wall(NTU, C_ratio, conduction, hA_ratio)`, each solved numerically; and the charts of a tube bank's pressure drop, `aligned_bank_friction(Re_D_max, S_L/D)`, `staggered_bank_friction(Re_D_max, S_T/D)` and `staggered_bank_correction(Re_D_max, S_T/S_L)`, interpolated between points read from them. The series, `erfcx`, the elliptic integrals, the rectangles' view factors, the heat exchanger functions and the charts are for formula files only: `from kilojoule.symbols import *` doesn't give them |
| `intermediates` | no | name = expression: groups worked out from other symbols before the equation, unless a call gives them (`m = "sqrt(h*P/(k*A_c))"`). Each is declared under `[symbols]` too, for its units. A case can have its own, `intermediates = { … }` in its table |
| `function_of` | no | the symbol, a position such as `x`, that leaving out of a call makes the output a function of |
| `uncertainty` | correlations | how far the measurements are from it: see [A correlation's uncertainty](#a-correlations-uncertainty) |
| `charts` | no | charts worked out from the equation, each a `[[charts]]` table: see "Intermediates, positions and charts" below |
| `output` | no | the symbol it's usually used for; without one, use `evaluate("symbol", …)` |
| `symbols` | yes | every symbol: `quantity`, `description`, `units` (none means dimensionless), `latex`, `positive` (lets rearranging drop negative roots), `default` (its value when a call leaves it out: a number in its units, or a string with units) |
| `description` | no | what it gives, in a sentence |
| `note` | no | shown every time it's shown: what a user mustn't miss. What a symbol is goes in `symbols`, which the sentence before the note already says |
| `instructions` | no | how to use it, what to use instead |
| `assumptions` | no | short phrases |
| `range` | no | conditions it holds under; numbers are in each symbol's declared units, so `"T_s <= 400"` means 400 K when `T_s` is declared in K |
| `references` | correlations | keys from kiloJoule's bibliography or the set's `set.toml`, with `where` for the equation or table (`{ key = "Dittus1930", where = "Eq. (2)" }`) |
| `applies_to` | no | what it applies to, for filtering: key = value or list of values (`flow = "external"`) |
| `constants` | no | name = number, or a string with units (`g = "9.80665 m/s^2"`) |
| `options` | no | name = list of choices, for cases no value decides |
| `cases` | no | each with `when`, its coefficients, and optionally an `equation` of its own. `when` is a condition, a table of options (`when = { process = "heating" }`), or both (`when = { orientation = "hot facing up", condition = "1e4 <= Ra_L < 1e7" }`). Cases without an `equation` use the formula's and give the same coefficients; a case with one gives the coefficients its equation uses. When every case has one, leave the formula's `equation` out |
| `examples` | no, but recommended | `given`, `expect` and optionally `tolerance` (relative, default 0.001); numbers are in the declared units. Use values the source prints where you can |
| `aliases`, `see_also` | no | other names; IDs of related formulas (other forms of it, what to use instead), an ID in the same set or `set.id`. Shown with links, and `validate` checks that each is found |
| `display` | no | the general form as shown, written as a `#=` line is, when it differs from `equation`. A formula with a `display` and no `equation` is shown and can't be called: a definition with a derivative in it, such as `u = partial(psi)/partial(y)`. Its symbols are the names its display shows |
| `figures` | no | images of it, each a `[[figures]]` table with `file` (an SVG, PNG or JPEG in the set's folder, relative to the formula file) and optionally `caption`, `alt` (for someone who can't see it; default the caption), `credit`, and `symbols`, the symbols and options it shows, which the symbol table refers to it for |

A field kiloJoule doesn't know is an error, so a misspelling isn't silently ignored. Schema 1 only gains fields: a file that uses one added in a later kiloJoule needs that kiloJoule, and an older one says so. In a course's set, use only fields the students' kiloJoule has.

A condition is a comparison, which can be a chain (`"0.6 <= Pr <= 160"`), or comparisons joined with `and` or with `or`, not both. It can test one of the formula's own intermediates, worked out from the values given: Table 5.2's approximations split at `"Fo < 0.2"`, `Fo = "alpha*t/L_c**2"`, and so does a solve for `t`. The formula's `range` can test a case's intermediates too, once it's known which case applies. Zukauskas's cases are written `"40 <= Re_D < 1000 and Pr <= 10"`, and the Moody friction factor's range `"Re_D <= Re_cr or Re_D >= 4000"`, leaving out the transitional flow between. A symbol used only in a condition (`L` and `D` in `"L/D >= 10"`) is checked when it's given and otherwise listed as not checked. A condition can compare two symbols declared in the same units (`"Re_D <= Re_cr"`).

A symbol with a `default` needn't be given. The Moody friction factor changes from laminar to Colebrook at a critical Reynolds number, 2300 unless a call gives another:

```toml
[symbols]
Re_cr = { quantity = "critical Reynolds number", latex = '\mathrm{Re}_{cr}', positive = true, default = 2300 }

[[cases]]
when = "Re_D <= Re_cr"
equation = "f = 64/Re_D"
```

`moody_friction_factor(Re_D=2200, Re_cr=2000, …)` uses Colebrook. The sentence after a calculation says which defaults it used ("Re_cr = 2300 (its default)").

A case can have an equation of its own, as the Moody friction factor's two do; with no coefficients, a case is a table of `when` and `equation`:

```toml
output = "f"

[[cases]]
when = "Re_D <= Re_cr"
equation = "f = 64/Re_D"

[[cases]]
when = "Re_D > Re_cr"
equation = "1/sqrt(f) = -2.0*log10(epsilon/D/3.7 + 2.51/(Re_D*sqrt(f)))"
```

The output must be in every case's equation.

Figures go in the set's folder, a `figures` folder by convention, and several formulas can share one. A formula can have more than one; each is a `[[figures]]` table:

```toml
[[figures]]
file = "figures/cylinder_crossflow.svg"
caption = "A circular cylinder of diameter D at surface temperature T_s in a cross flow of velocity V and temperature T_inf"
credit = "Drawn for kiloJoule, MIT license"
symbols = ["Re_D", "Nubar_D"]
```

`symbols` lists what the figure shows: a symbol it draws (`D`, `epsilon`), one whose length it draws (`Re_D` and `Nubar_D` for a figure of the diameter), or an option it pictures (`orientation`). Each must be one of the formula's symbols or options.

SVG keeps lines sharp at any size. Give it a white background, since a notebook in a dark theme shows a transparent one dark, and give each `id` inside it a prefix of its own (`kj-tube-arrow`), since a notebook page holds every figure shown. A figure from a textbook needs the publisher's permission to share; a figure of your own doesn't.

A search table's thumbnail holds the whole file, once for each formula that shows it, which is nothing for a hand-written SVG of a few kilobytes. For a larger file, put a small PNG of the same name in a `thumbnails` folder beside it (`figures/thumbnails/cylinder_crossflow.png`, 144 pixels high for the 72 it's shown at), and the table shows that in its place. The figure itself is still what `f.figures` and the docs show.

The library's own figures are all drawn with [`kj.figures`](figures.md), the course figure style, by `tools/build_formula_figures.py` in the repository: one function per figure, whose docstring is the caption. It writes each figure's SVG, with lettering as outlines so that it looks the same on any computer, and its small copy. `python tools/build_formula_figures.py nozzle` redraws one, and without a name all of them.

### Math in the texts

A formula's texts (its name, description, note, instructions, assumptions, captions, and what its symbols are) are plain text, with the math in them written as in a message to a colleague:

```toml
note = "Properties at the film temperature, T_f = (T_s + T_inf)/2. The fin's heat rate is q_f = eta_f h A_f (T_b - T_inf)."
```

Where they're shown, the variables, expressions and units in them are set as math: "Properties at the film temperature, $T_f = (T_s + T_\infty)/2$. The fin's heat rate is $q_f = \eta_f\thinspace h\thinspace A_f\thinspace (T_b - T_\infty)$." In a comment of copied code, a tooltip or a terminal they stay as written.

- **A variable** is one of the formula's own symbols, with the LaTeX it has there, a name with a subscript (`T_f`), a Greek letter's name, a dimensionless group (`Re`, `Nu`) or a single letter. "a", "A" and "I" are words unless the formula has the symbol, or an expression has it, and a symbol named as a word (`ratio`) is one only in an expression.
- **An expression** is Python's (`h*A_s`, `Pr**0.4`), or has a space for a product and `^` for a power (`h A_s`, `Pr^0.4`). It's shown as it's written, so put parentheses around a denominator with two factors: `h/(k t)`.
- **Units** are set upright after a number in an expression (`T_s = 300 K`), or where they have a power or a slash (`W/m^2/K`).
- **Another formula's ID**, `fin_surface_area`, is set as code.
- **For anything it reads another way than you mean**, put LaTeX between dollar signs, or code between backticks. A TOML string in single quotes, `'$\dot{m}$'`, takes a backslash as it is.

### A correlation's uncertainty

A correlation's `uncertainty` says how closely the measurements it was fitted to follow it, in the source's own terms. Each statement is an `[[uncertainty]]` table, with one of these:

| Field | What it states |
| --- | --- |
| `within` | the data are within this percentage; with `covers`, only that percentage of them are |
| `mean` | the mean absolute deviation, percent |
| `rms` | the standard deviation, percent |
| `unstated` | why there's no figure, in words: none was found, and nothing is added |
| `none` | why it adds none, in words: it's an exact solution there, or part of another correlation that counts it |

and any of these:

| Field | What it is |
| --- | --- |
| `when` | where it's stated for, written as a case's `when` is; without it, everywhere. The first that holds is used |
| `source`, `where` | who states it, a reference's key, and the place in it |
| `note` | what else to know about it |

```toml
[[uncertainty]]
none = "in laminar flow, the exact 64/Re_D"
when = "Re_D <= 2300"

[[uncertainty]]
within = 20
covers = 90
source = "Gnielinski1975"
```

`uncertainty = 15`, above the first `[...]` header, is short for one statement of ±15 % everywhere. What a statement adds to a result, and how `mean`, `rms` and `covers` are brought to one level, are in [Uncertainty](uncertainty.md#correlations) and its [theory](uncertainty-theory.md#correlations). A law or a definition is exact and can't have the field.

### Intermediates, positions and charts

The fin formulas use all three. The temperature along a fin works out the fin parameter and the excess temperature at the base first, and is a function of `x` when a call leaves `x` out:

```toml
output = "T"
function_of = "x"
range = ["0 <= x <= L"]

[intermediates]
theta_b = "T_b - T_inf"
m = "sqrt(h*P/(k*A_c))"

[options]
tip = ["convection", "adiabatic", "prescribed", "infinite"]

[[cases]]
when = { tip = "adiabatic" }
equation = "T = T_inf + theta_b*cosh(m*(L - x))/cosh(m*L)"
```

An intermediate can use another declared before it. One only some cases use goes in those cases' tables: the fin efficiency's `m` is `sqrt(2*h/(k*t))` for a straight fin and `sqrt(4*h/(k*D))` for a pin.

```toml
[[cases]]
when = { profile = "annular rectangular" }
equation = "eta_f = C_2*(K_1(m*r_1)*I_1(m*r_2c) - I_1(m*r_1)*K_1(m*r_2c))/(I_0(m*r_1)*K_1(m*r_2c) + K_0(m*r_1)*I_1(m*r_2c))"
intermediates = { m = "sqrt(2*h/(k*t))", r_2c = "r_2 + t/2", C_2 = "2*r_1/m/(r_2c**2 - r_1**2)" }
```

A chart sweeps one symbol over a range and plots an expression of the symbols and intermediates against it, a curve for each set of values in `curves`:

```toml
[[charts]]
caption = "Efficiency of straight fins"
x = "L_c*sqrt(h/(k*t))"                   # the axis, worked out at each point
xlabel = "$L_c^{3/2}\\,(h/kA_p)^{1/2}$"
ylabel = "$\\eta_f$ (%)"
sweep = { h = ["0.01 W/m^2/K", "1e5 W/m^2/K"] }
given = { k = "200 W/m/K", t = "1 mm", L = "20 mm" }
xlim = [0, 2.5]
ylim = [0, 100]
percent = true                            # y times 100
curves = [
    { label = "rectangular", profile = "straight rectangular" },
    { label = "triangular", profile = "straight triangular", x = "L*sqrt(2*h/(k*t))" },
]
```

`y` (default: the output) is the plotted symbol, and a curve's `x` replaces the chart's. The sweep is log-spaced when its range spans a factor of 100 or more (`scale = "linear"` or `"log"` says otherwise), at `points` values (default 400). `validate` works out each chart, and the docs pages show them as images.

### A set's `set.toml`

```toml
schema = 1
name = "cengel6"            # default: the folder's name
title = "Çengel and Ghajar, Heat and Mass Transfer, 6th ed."
description = "Where kiloJoule's formulas are in the textbook."
version = "2027.01"
docs = "https://example.edu/formulas/textbooks.cengel6.html"  # its page, if it has one: search results link to it

[applies_to]                # values its formulas may use; validate checks them
flow = ["internal", "external"]

[[references]]              # sources kiloJoule's bibliography doesn't have
key = "Cengel2020"
authors = ["Y. A. Çengel", "A. J. Ghajar"]
year = 2020
title = "Heat and Mass Transfer: Fundamentals and Applications, 6th ed."
publication = "McGraw-Hill, New York"
```

### Pages by topic

A large set's docs can be split into a page for each topic. List the pages in the set's `set.toml`, in the order the docs show them, then the rules that say which page a formula goes on:

```toml
[[pages]]
name = "fins"                    # lower-case letters, digits and hyphens: its file is <set>-fins.md
title = "Fins"
description = "Straight, pin and annular fins, and finned surfaces."
ids = ["overall_surface_efficiency"]     # these go here, whatever they apply to

[[pages]]
name = "boiling-condensation"
title = "Boiling and condensation"

[[page_rules]]                   # tried in order: the first one a formula fits says its page
page = "boiling-condensation"
where = { phase = true }         # any value for phase

[[page_rules]]
page = "fins"
where = { geometry = ["straight fin", "pin fin", "annular fin"] }    # any of these
```

- **A formula goes on the page that lists its ID.** Otherwise it goes on the page of the first rule it fits.
- **A rule's `where` names what the formula must apply to:** a value, a list of values of which any will do, or `true` for any value at all. With several keys, the formula must fit every one.
- **A formula that fits no rule stays on the set's own page,** which lists the pages and every formula, each linked to its section.
- **Links follow.** `f.docs_url`, search results and the editor's views go to the page a formula is on. The page's address is the set's with a hyphen and the page's name before `.html`: `.../heat_transfer-fins.html`.
- **`kilojoule formulas validate` checks the pages:** a rule that names a page, a key or a value the set doesn't have is an error, and so is an ID that isn't one of the set's formulas or is listed on two pages.

The built-in set `heat_transfer` has twelve pages, from steady conduction to heat pipes; `fluids` has ten, from basic relations to two-phase flow; `solids` has fourteen, from stress and strain to contact, springs and plates; `thermo` has eight, `dynamics` four and `mass_transfer` two.

### Theory pages

A set's docs can teach as well as list. Markdown files beside the formula files become part of the pages:

```text
formulas/
├── concepts/                      a page for each concept the formulas share
│   ├── index.md                   the list's own opening, and the order of its groups
│   ├── reynolds-number.md
│   └── boundary-layer.md
└── heat_transfer/
    ├── set.toml
    ├── churchill_bernstein.toml
    └── theory/
        ├── index.md               the subject's overview, on the set's own page
        └── external-convection.md the introduction of the page named external-convection
```

**An introduction** opens its topic's page, above the formulas: the physics in a few short sections, a table that leads from a situation to a formula, and a worked example. Its front matter gives the page's lead and the concepts to know first:

```markdown
---
title: External forced convection
summary: Heat transfer between a surface and a fluid driven past its outside.
builds_on: [convection-coefficient, boundary-layer, reynolds-number]
---

# External forced convection

## What sets the heat transfer

All of the change happens in a thin [boundary layer](../../concepts/boundary-layer.md) ...
```

**A concept** is a page of its own, which every formula that uses it links to:

```markdown
---
title: Reynolds number
summary: The ratio of inertia to viscous forces in a flow.
group: Dimensionless groups
symbol: Re
terms: [Reynolds number]
applies_to: [regime=laminar, regime=turbulent]
formulas: [fluids.reynolds_number]
builds_on: [viscosity, dimensionless-groups]
---
```

- **`summary`** is the page's lead, the concept's line in the list of concepts, and what a link to it shows when pointed at. Plain text.
- **`terms`** are the words that link to the concept, its title when left out. A plural `s` and a hyphen in place of a space are matched too. Wherever a formula's description, note, assumptions, figure caption or a symbol's description has one, it becomes a link, and the formula's section lists its concepts. Keep a term to words that always mean the concept.
- **`applies_to`** gives the `key=value` pairs of a formula's `applies_to` that link to it: `regime=turbulent`; `kind=correlation` for a formula's kind; `heat_transfer.mode=convection` for a key of one set only.
- **`formulas`** names the formulas that define it, with their sets.
- **`builds_on`** names the concepts to know first, by their files' names. A concept's page shows them, and the concepts that build on it in turn.
- **`group`** is the heading it's listed under. `concepts/index.md` gives the groups' order, `groups: [Foundations, Fluid flow]`, and the text that opens the list.

**Links.** A theory page reads as it is in Obsidian and on GitHub: it links other files by their relative paths, another concept's file, an introduction, a formula's `.toml` file, a figure, a page of the docs. The build turns each into a link to the page that file becomes. In the other direction the pages link themselves: every page starts with the path down to it, each formula's section says which topic it's on, and a concept's page lists every formula that uses it, by topic.

**A worked example** shows the code and what kiloJoule gives for it. The examples of kiloJoule's own theory pages are run, not typed: after a ```` ```python ```` block come the two comments a guide's examples have, which mark where the cell's output goes, and `python tools/build_guides.py --theory` in kiloJoule's repository runs every theory page's examples and writes the outputs in (a file's path builds that one). In a set of your own, paste in what the cell shows, as a quote or a picture.

**Figures.** A theory page shows a picture with an ordinary picture link on a line of its own, `![What it shows](figures/moody_chart.svg)`: a formula's figure from its set's `figures` folder, or one of the page's own, kept in `concepts/figures` or in the set's `theory/figures`. kiloJoule's own are drawn by `tools/build_theory_figures.py`, a function each, and a chart's curves are checked against the formulas they plot.

**Slides.** Write each `## ` section as one idea, with at most one picture on a line of its own, and the page plays as slides: the build makes a [walkthrough](walkthroughs.md) of every theory page with two sections or more, a step for each, and the page links it. Nothing in it is run: an example is shown with its code and its output as written. To narrate one, give the page's file to [the recorder](walkthroughs.md#recording-it), with `-o` and a folder for the page it builds to try the result: it keeps the clips in a folder named for the page, beside it, and adds an `![narration](…)` line under each section it records, which the slides play and the page leaves out.

**Checking.** `kilojoule formulas validate` also checks the theory pages: a link to a file that isn't there, a `builds_on` or `formulas` name that nothing answers to, a term two concepts share.

### Adding to another set's formula

A file with `extends` adds references, a note, instructions or figures to a formula from another set, such as the textbook's equation number for a built-in correlation, without copying it. It can't change the equation, coefficients or range; a changed formula needs its own name.

```toml
schema = 1
extends = "heat_transfer.hilpert"
references = [{ key = "Bergman2011", where = "Eq. (7.52)" }]
```

The line that introduces a calculation then cites the source too. A course's own advice ("in homework, take n = 0.4") can go in a note in a course set's `extends` file.

### Textbooks

A notebook can cite the course's textbook. Name the book in `kj.setup`:

```python
kj.setup("heat transfer", textbook="bergman7")
```

Then the line that introduces a Hilpert calculation reads "Hilpert (Hilpert, 1933; Knudsen and Katz, 1958; Bergman et al., 2011, Eq. (7.52)):", and `setup` says "equation numbers from bergman7". Without `textbook=`, formulas cite no textbook, so a course using another book never sees Bergman's numbers. A list names more than one book (`textbook=["bergman7", "bergman8"]`, for a class with both editions), and deleting the argument and re-running the cell takes the book away again.

A course profile can name the book instead, so its notebooks don't each repeat it:

```toml
# Courses/ME325/kilojoule.toml
[profiles.me325]
units = { system = "kSI", T = "degC" }
textbook = "bergman7"            # or a list, ["bergman7", "bergman8"]
```

Then `kj.setup("heat transfer", profile="me325")` cites Bergman, and `textbook=` in a notebook replaces the profile's choice for that notebook. A notebook copied away from the course's `kilojoule.toml` loses the profile, and with it the book (`setup` warns that the profile wasn't found); a notebook that must cite the book wherever it goes names it with `textbook=`.

The books are the subsets of the built-in set `textbooks`, one for each book and edition, so instructors don't write them: `textbooks.bergman7` (Bergman, Lavine, Incropera and DeWitt, 7th ed., 2011) and `textbooks.bergman8` (the 8th ed., 2017). Each holds an `extends` file for each formula the book has, adding its equation number. A new edition is a new subset beside the old one, since some of its numbers differ (the 8th edition's Grashof number is Eq. 9.10, the 7th's Eq. 9.12); copy the files whose numbers didn't change. `kj.formulas.textbooks` lists the books, and the docs pages give every book's number under each formula ("In textbooks"), whichever the notebook names.

Until a book ships with kiloJoule, put it in a course's `formulas/textbooks/` folder, named for the book and edition (a `set.toml` as above, with `extends` files beside it). It joins the built-in set, and a notebook names it the same way. Please send it in, so the next course using the book has it too.

### Names that clash

A formula's full ID is `set.id` (`textbooks.text2.doubling` in a subset). `formulas.hilpert` works while one set has a `hilpert`. Once two do, it's an error that lists both, and you write `formulas.heat_transfer.hilpert` or `formulas.mine.hilpert`. No set silently replaces another's formula.

### Pages for a set

`kilojoule formulas docs OUT [PATH ...]` writes a Markdown page for each set, with its overview, what its formulas apply to, a table of its formulas and a section for each, plus a first page that lists the sets that aren't subsets, into the folder `OUT`. The concepts in a `concepts` folder beside the sets' folders get a page each in `OUT/concepts`, and the [theory pages](#theory-pages) their slides in `OUT/_slides`. A set's page lists its subsets, and a page for a set of `extends` files (a textbook's) lists the formulas it adds to and what it adds. With no `PATH` it documents every set kiloJoule finds, otherwise the sets in each folder: a course's formulas, say. Running it again rewrites only the pages that changed. A set with [pages by topic](#pages-by-topic) gets a file for each, `SET-PAGE.md`, beside its own. Each formula's section has the anchor `formula-SET-ID` (`f.anchor`), so where the pages are put on the web, `docs` in `set.toml` makes search results link to them. The built-in sets' pages are written the same way each time kiloJoule's docs are built.

### Checking a set

```bash
kilojoule formulas validate Courses/formulas
```

This reads every file and checks that symbols are declared, units convert, both sides of each equation have the same dimensions, references are found, `applies_to` values are ones the set declares, and every example gives the value it expects. `kj.formulas.validate(path)` does the same in a notebook, and `kj.formulas.validate()` checks every set found.

### In a notebook

`kj.Formula(...)` takes the same fields as keyword arguments, with the ID first, and `kj.formulas.add(f)` makes it available for the session. Adding it again with the same ID replaces it, so re-running the cell is safe.

```python
f = kj.formulas.add(kj.Formula("fin_efficiency", name="Fin efficiency, adiabatic tip", kind="model",
                         equation="eta_f = tanh(m*L)/(m*L)", output="eta_f",
                         symbols={"eta_f": {}, "m": {"units": "1/m"}, "L": {"units": "m"}},
                         set="mine"))
```
