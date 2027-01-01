---
title: Calculations with %%kilojoule
updated: 2026-12-31
---

# Calculations with `%%kilojoule`

A cell that starts with `%%kilojoule` is read by kiloJoule. Each calculation in it is shown the way you'd write it out by hand: the equation in symbols, the same equation with its numbers and units, and the result. The code is ordinary Python, and the names it assigns are ordinary variables that later cells use.

A notebook starts with three lines ([Setting up a notebook](setup.md)), and then says what's known:

```python
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("thermo", T="degC")

mdot = Quantity(2.5, "kg/s")
c_p = Quantity(1.005, "kJ/kg/K")
T_1 = Quantity(25, "degC")
T_2 = Quantity(180, "degC")
```

Then a `%%kilojoule` cell calculates with it:

```python
%%kilojoule
Qdot = mdot*c_p*(T_2 - T_1)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \dot{Q} &=    \dot{m}  \cdot  c_{p}   \cdot  \left(  T_{2} - T_{1}  \right) \\
>     &=   2.5\ \frac{\mathrm{kg}}{\mathrm{s}}  \cdot  1.005\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)}   \cdot  \left(  180\ \mathrm{{}^{\circ}C} - 25\ \mathrm{{}^{\circ}C}  \right) \\
>     &= \left(38{\color{gray}{9.4}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 8.8}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{s}}
> \end{aligned}
> $$
<!-- kj:end -->

`%%kj` is a short form of the same thing, as `kj` is for the package. A line that starts with `%kilojoule` (or `%kj`) shows that one line, in a cell that is otherwise plain Python:

```python
%kj A_c = (pi*Quantity(50, "mm")**2/4).to("cm^2")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   A_{c} &=  \frac{  \pi  \cdot  {50\ \mathrm{mm}}^{2}  }{ 4 } \\
>     &= \frac{   3.1416   \cdot  {\left(50\ \mathrm{mm} \right)}^{2}  }{ 4 } \cdot \left( \frac{ 1\ \mathrm{cm}^{2} }{ 100\ \mathrm{mm}^{2} } \right) \\
>     &= 19.635\ \mathrm{cm}^{2}
> \end{aligned}
> $$
<!-- kj:end -->

> [!note]
> The cell magic was named `%%showcalc` until kiloJoule 0.7.0. The old name still works, with a warning, until 1.0. [Migrating notebooks](migrating.md) renames it. Two of its flags are deprecated the same way: `--comments` (`-c`), whose text a string in the cell shows, and `--passes N`, which a loop's own `#[passes=N]` replaces. The same tool rewrites both.

## What a calculation shows

An assignment is shown in up to three stages:

1. **In symbols.** The line as written, with each name as its symbol: `mdot` is $\dot{m}$ and `T_1` is $T_1$ ([Names and symbols](names.md)).
2. **With values.** The same line with each name's value and units in its place.
3. **The result,** in the units the calculation gives, or the ones you ask for with `.to(...)`.

A stage that would repeat the one before it is left out, so `x = y` is one line. Three more things show in the stages:

- **A unit conversion is a factor.** `.to("kW")` shows as the factor equal to one that does it, so the reader sees where the number changed.
- **A property lookup shows what it was asked.** The substance is under the property, and the state is in the parentheses ([Substances](substances.md)).
- **A temperature shows as the calculation used it.** A difference is in °C here, because that's what was subtracted. A ratio needs absolute temperatures, so it's written with `.to("K")` and shown in K ([Units and quantities](units.md#temperatures)).

```python
water = kj.realfluid.Properties("water")
p_1 = Quantity(200, "kPa")
```

```python
%%kilojoule
h_1 = water.specific_enthalpy(temperature=T_1, pressure=p_1)
Qdot_MW = Qdot.to("MW")
ratio = T_2.to("K")/T_1.to("K")
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   h_{1} &=  \underset{ \mathrm{water} }{ \mathrm{specific\ enthalpy} }\left( T = T_{1}, p = p_{1} \right)  = \underset{ \mathrm{water} }{ h }\left( T = 25\ \mathrm{{}^{\circ}C}, p = 200\ \mathrm{kPa} \right) = \left(105{\color{gray}{.01}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.21}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \dot{Q}_{\mathrm{MW}} &=  \dot{Q}  = 38{\color{gray}{9.4}}\ \frac{\mathrm{kJ}}{\mathrm{s}} \cdot \left( \frac{ 1\ \mathrm{MW} }{ 1000\ \mathrm{kJ}/\mathrm{s} } \right) = \left(0.38{\color{gray}{94}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0088}}}\right)\ \mathrm{MW}
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \mathrm{ratio} &=  \frac{ T_{2} }{ T_{1} } \\
>     &= \frac{ 453.15\ \mathrm{K} }{ 298.15\ \mathrm{K} } \\
>     &= 1.5199
> \end{aligned}
> $$
<!-- kj:end -->

## Lines of a cell

Each kind of line has its own way of being shown.

| Line | What the cell shows |
| --- | --- |
| `x = ...` | the calculation, in its stages |
| `"text"` | the text, as Markdown: a heading, a sentence, a list |
| `t"text {x}"` | text with values in it ([Equations and text](equations.md#text-with-live-values)) |
| `#= lhs = rhs` | an equation that is shown and never run ([Shown equations](equations.md#shown-equations)) |
| `lhs == rhs` | an equation that is checked, or solved ([Checked equations](equations.md#checked-equations)) |
| `if`, `for`, `while` | the branch that ran, or the passes of the loop ([below](#decisions-and-loops)) |
| `# a comment` | nothing: a comment is for whoever reads the code |
| anything else (`import`, `def`, a call) | nothing: it runs as it would in any cell |

Text is a string on a line of its own. It's Markdown, so it can be a heading or hold math between `$` signs, and a string in triple quotes runs over several lines. Write `r"..."` when the text has a backslash in it, as LaTeX does.

```python
%%kilojoule
"#### Heat added"
r"The air is heated at constant pressure, so $\dot{Q} = \dot{m}\,\Delta h$."
# kJ/s is kW; this comment isn't shown
Qdot = mdot*c_p*(T_2 - T_1)
```

<!-- kj:output -->
> [!example] Output
>
> **Heat added**
>
> The air is heated at constant pressure, so $\dot{Q} = \dot{m}\thinspace\Delta h$.
>
> $$
> \begin{aligned}
>   \dot{Q} &=    \dot{m}  \cdot  c_{p}   \cdot  \left(  T_{2} - T_{1}  \right) \\
>     &=   2.5\ \frac{\mathrm{kg}}{\mathrm{s}}  \cdot  1.005\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)}   \cdot  \left(  180\ \mathrm{{}^{\circ}C} - 25\ \mathrm{{}^{\circ}C}  \right) \\
>     &= \left(38{\color{gray}{9.4}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 8.8}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{s}}
> \end{aligned}
> $$
<!-- kj:end -->

## Names with no value yet

A name the notebook hasn't given a value is an *unknown*, not an error. The line is shown in symbols with the unknown marked, and the cell ends with a list of its unknowns and where each was used. That lets you write a solution in the order you think of it and fill in values as you find them. Running the cell again once the value exists shows the line in full.

```python
%%kilojoule
Wdot_c = mdot*c_p*(T_3 - T_1)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   {\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu \dot{W}_{c}}}} &=    \dot{m}  \cdot  c_{p}   \cdot  \left(  {\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu T_{3}}}} - T_{1}  \right)  
> \end{aligned}
> $$
>
> **Unknowns**
>
> - ${\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu T_{3}}}}$ isn't defined; used on line 2; units °C from its name
> - ${\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu \dot{W}_ {c}}}}$ (line 2) depends on ${\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu T_{3}}}}$; units kW
<!-- kj:end -->

- An unknown is gray, with a raised orange dot ahead of it. [Styles by role](styles.md) changes that.
- With the solver on, a cell's equations are solved for its unknowns ([Solving equations](solver.md)).
- `--strict` turns this off for a cell: an undefined name stops it, as it does in Python. The `display.strict` setting turns it off for every cell but those with `--no-strict` or `--solve`.

<!-- kj:raises -->
```python
%%kilojoule --strict
Wdot_c = mdot*c_p*(T_3 - T_1)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \dot{W}_{c} &=    \dot{m}  \cdot  c_{p}   \cdot  \left(  T_{3} - T_{1}  \right) \\
>     &=   2.5\ \frac{\mathrm{kg}}{\mathrm{s}}  \cdot  1.005\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)}   \cdot  \left(  T_3 - 25\ \mathrm{{}^{\circ}C}  \right) \\
>     &= ??
> \end{aligned}
> $$
>
> ```text
> Traceback, your own code only: %%kilojoule --strict --traceback shows all of it
>
> Cell In[9], line 2
> ----> 2 Wdot_c = mdot*c_p*(T_3 - T_1)
>                            ^^^
>
> NameError: name 'T_3' is not defined
> ```
<!-- kj:end -->

## Decisions and loops

An `if` statement shows the condition that held, with its values, and then the lines of the branch that ran. A `for` loop shows each equation once and then a line for each pass.

```python
%%kilojoule
if T_2 > Quantity(100, "degC"):
    c_p_air = Quantity(1.02, "kJ/kg/K")
else:
    c_p_air = Quantity(1.005, "kJ/kg/K")
for n in [1, 2, 3]:
    Qdot_n = n*mdot*c_p_air*(T_2 - T_1)
```

<!-- kj:output -->
> [!example] Output
>
> Since $T_{2} = 180\ \mathrm{{}^{\circ}C} > 100\ \mathrm{{}^{\circ}C}$:
>
> $$
> \begin{aligned}
>   c_{p,\mathrm{air}} &=  \left(1.02{\color{gray}{0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.006}}}\right)\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \dot{Q}_{n} &=    n  \cdot  \dot{m}   \cdot  c_{p,\mathrm{air}}   \cdot  \left(  T_{2} - T_{1}  \right)  \qquad n \in \left[ 1, 2, 3 \right] \\
>   \dot{Q}_{n} &= 1   \cdot  2.5\ \frac{\mathrm{kg}}{\mathrm{s}}   \cdot  1.02\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)}   \cdot  \left(  180\ \mathrm{{}^{\circ}C} - 25\ \mathrm{{}^{\circ}C}  \right) = \left(39{\color{gray}{5.3}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 9.2}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{s}} \\
>   \dot{Q}_{n} &= 2   \cdot  2.5\ \frac{\mathrm{kg}}{\mathrm{s}}   \cdot  1.02\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)}   \cdot  \left(  180\ \mathrm{{}^{\circ}C} - 25\ \mathrm{{}^{\circ}C}  \right) = \left(7{\color{gray}{91}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 18}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{s}} \\
>   \dot{Q}_{n} &= 3   \cdot  2.5\ \frac{\mathrm{kg}}{\mathrm{s}}   \cdot  1.02\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)}   \cdot  \left(  180\ \mathrm{{}^{\circ}C} - 25\ \mathrm{{}^{\circ}C}  \right) = \left(11{\color{gray}{86}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 28}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{s}}
> \end{aligned}
> $$
<!-- kj:end -->

- A `for` loop shows up to 5 passes. A longer one shows the first 4, a vertical ellipsis and the last.
- A `while` loop shows its last pass, with the number of passes it took.
- `#[passes=8]` on the loop's line shows that many, and `#[passes=all]` shows every one. The `display.loop_passes` setting changes the 5.
- A loop inside a loop is shown with it, and each is shortened on its own.

## When a line fails

A cell stops at the first line that raises an error, after showing the lines before it. The error shows that line, with the part that failed underlined, and ends with what went wrong. If the line called a function of your own, the line that failed inside it is shown as well.

<!-- kj:raises -->
```python
%%kilojoule
def per_pass(Q, passes):
    return Q/passes

Q_pass = per_pass(Quantity(12, "kJ"), 0)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   {\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu Q_{\mathrm{pass}}}}} &=  \mathrm{ \verb!per_pass! }\left( 12\ \mathrm{kJ}, 0 \right)  = ?? 
> \end{aligned}
> $$
>
> ```text
> Traceback, your own code only: %%kilojoule --traceback shows all of it
>
> Cell In[11], line 5
> ----> 5 Q_pass = per_pass(Quantity(12, "kJ"), 0)
>                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
> Cell In[11], line 3, in per_pass
> ----> 3     return Q/passes
>                    ^^^^^^^^
>
> ZeroDivisionError: division by zero
> ```
<!-- kj:end -->

What's left out are the calls inside kiloJoule and the libraries it uses, about a hundred lines. To see them, add `--traceback` to the cell's first line, as the top of the error says, and run the cell again. Running `%tb` in the next cell shows them too, without running the cell again. To see them for every error, set `display.traceback`: `kj.setup(..., display={"traceback": True})`. A cell with `--no-traceback` still shows only your lines.

A cell with a syntax error, such as a parenthesis that's never closed, doesn't run at all. The error names the line the same way.

A warning names its line in the same way: `Cell In[5], line 3: OutOfRangeWarning`, for steam hotter than its properties cover. It's shown once, even though a line is worked out more than once to show it. The solver and the optimizer try many values on the way to an answer, and only the answer warns.

## Flags

Flags go after the magic's name and apply to the whole cell. Each has a setting that says the same for every cell ([Settings for the whole notebook](#settings-for-the-whole-notebook)), and a cell's flag wins over it.

| Flag | What it does | Its setting |
| --- | --- | --- |
| `--solve`, `--no-solve` | solve this cell's equations for its unknowns, or don't | `solver.enabled` |
| `--solve numeric` | solve them that way: `auto`, `symbolic` or `numeric` ([How it solves](solver.md#how-it-solves)) | `solver.method` |
| `--fit`, `--no-fit` | fit this cell's unknowns to its lists of measured values, or only to lines marked `#[fit]` ([Fitting unknowns to measurements](solver.md#fitting-unknowns-to-measurements)) | `solver.fit` |
| `--strict`, `--no-strict` | stop at the first undefined name, as Python does, or take it as an unknown | `display.strict` |
| `--show SNru` | the stages this cell's calculations show, and what of each ([Stages in detail](#stages-in-detail)) | `display.show` |
| `--symbolic steps` | what it shows of the symbolic stage, in words ([In words](#in-words)) | `display.symbolic` |
| `--numeric values` | what it shows of the numbers substituted | `display.numeric` |
| `--result hide` | whether it shows results | `display.result` |
| `-p`, `--progression`, `-P`, `--no-progression` | show the numbers substituted, or only *symbols = result* | `display.numeric` |
| `--uncertainty`, `--no-uncertainty` | calculate this cell's uncertainties, or don't: what it calculates is then exact ([Turning it off](uncertainty.md#turning-it-off)) | `uncertainty.track` |
| `--uncertainty quick` | calculate all but the slow ones, such as a differential equation's | `uncertainty.slow` |
| `--uncertainty monte-carlo` | how they're calculated, `monte-carlo` or `first-order` ([Monte Carlo](uncertainty.md#monte-carlo)) | `uncertainty.monte_carlo` |
| `--uncertainty result,details` | where they're shown ([In words](#in-words)) | `display.uncertainty` |
| `--uncertainty relative` | how they're written, `absolute` or `relative` ([Uncertainty](uncertainty.md#showing-it)) | `display.uncertainty_form` |
| `--correlations combined` | what a correlation's own uncertainty adds in this cell: `separate`, `combined` or `off` ([Correlations](uncertainty.md#showing-them-together-or-leaving-them-out)) | `uncertainty.correlations` |
| `--check-uncertainty off` | whether this cell says where an uncertainty it shows is a poor estimate, `warn` or `off` ([Uncertainty](uncertainty.md#where-the-estimate-is-poor)) | `uncertainty.check` |
| `--digit-style plain` | how this cell's uncertain digits and ± are colored ([Coloring the digits](uncertainty.md#coloring-the-digits)) | `display.digit_style` |
| `--rubric sr` | how this cell's marked lines appear in the rubric ([Grading rubrics](rubrics.md#equations)) | `display.rubric` |
| `--traceback`, `--no-traceback` | show an error with its full traceback, or with only your own lines ([When a line fails](#when-a-line-fails)) | `display.traceback` |
| `-v`, `--verbose`, `-V`, `--no-verbose` | show kiloJoule's debugging messages under this cell, or don't | `display.verbose` |
| `--unit-vectors`, `--no-unit-vectors` | write the value of a vector of two or three elements with unit vectors, or as a column ([Unit vectors](matrices.md#unit-vectors)) | `display.vector_values` |
| `--incompressible`, `--no-incompressible` | take the liquid in this cell's pumps as incompressible, or look their isentropic outlets up ([A pump](devices.md#a-pump)) | `devices.incompressible` |

```python
%%kilojoule --no-progression
Qdot = mdot*c_p*(T_2 - T_1)
h_2 = water.specific_enthalpy(temperature=T_2, pressure=p_1)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \dot{Q} &=    \dot{m}  \cdot  c_{p}   \cdot  \left(  T_{2} - T_{1}  \right)   = \left(38{\color{gray}{9.4}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 8.8}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{s}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   h_{2} &=  \underset{ \mathrm{water} }{ \mathrm{specific\ enthalpy} }\left( T = T_{2}, p = p_{1} \right)  = \left(283{\color{gray}{0.4}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 5.7}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{kg}_{\mathrm{w}}} 
> \end{aligned}
> $$
<!-- kj:end -->

## Markers

A marker is a comment that starts with a bracket, `#[...]`. It changes how one line is shown. It goes at the end of the line, or on a line of its own just above it.

| Marker | What it does |
| --- | --- |
| `#[hide]` | run the line and don't show it |
| `#[show=sr]` | the stages shown: `s` symbols, `n` numbers, `r` result; capitals and `u` show more of a stage ([Stages in detail](#stages-in-detail)), as in `#[show=SNruU]` |
| `#[box]` | box the last stage |
| `#[emph]` | put the last stage in the emphasis style ([Styles by role](styles.md)) |
| `#[passes=8]`, `#[passes=all]` | on a `for` or `while` line: how many passes are shown |
| `#[symbolic=steps]`, `#[numeric=values]`, `#[result=hide]` | what's shown of one stage, in words, leaving the others as they are ([In words](#in-words)) |
| `#[factors=off]`, `#[factors=on]` | whether this line's unit conversions are shown as factors, whatever else it says |
| `#[uncertainty=hide]`, `#[uncertainty=result,details]` | where this line's uncertainties are shown: nowhere, or any of `terms`, `result` and `details` ([In words](#in-words)) |
| `#[uncertainty=relative]`, `#[uncertainty=absolute]` | the ± as a percentage, or in the value's units ([Uncertainty](uncertainty.md#showing-it)) |
| `#[uncertainty=off]`, `#[uncertainty=quick]`, `#[uncertainty=on]` | whether this line's uncertainties are calculated: none of them, all but the slow ones, or all ([Turning it off](uncertainty.md#turning-it-off)) |
| `#[uncertainty=monte-carlo]`, `#[uncertainty=first-order]` | how this line's uncertainties are calculated ([Monte Carlo](uncertainty.md#monte-carlo)) |
| `#[sigfigs=4]`, `#[sigfigs=auto]` | the significant figures of this line's values: a number, or each value's own from its uncertainty |
| `#[correlations=combined]` | what a correlation's own uncertainty adds to this line's: `separate`, `combined` or `off` ([Correlations](uncertainty.md#showing-them-together-or-leaving-them-out)) |
| `#[check_uncertainty=off]` | whether this line says that its uncertainty is a poor estimate, `warn` or `off` ([Uncertainty](uncertainty.md#where-the-estimate-is-poor)) |
| `#[digit_style=plain]` | how this line's uncertain digits and ± are colored ([Coloring the digits](uncertainty.md#coloring-the-digits)) |
| `#[eq:first-law]` | label the equation, which numbers it ([Equation labels](equations.md#equation-labels)) |
| `#[note="..."]` | a footnote to the line ([Footnotes](equations.md#footnotes)) |
| `#[tex.before="..."]`, `#[tex.after="..."]`, `#[tex.symbolic="..."]` | LaTeX of your own in the equation ([Raw LaTeX](equations.md#raw-latex)) |
| `#[solve=numeric]` | solve the equations solved with this line that way ([How it solves](solver.md#how-it-solves)) |
| `#[condition="..."]` | what this line, a condition of a differential equation, says in the solver's steps, in your words ([What a condition says](solver.md#what-a-condition-says)) |
| `#[fit]` | this line has measurements: the solver fits its unknowns to all the lines marked so, which hold as nearly as they can ([Fitting unknowns to measurements](solver.md#fitting-unknowns-to-measurements)) |
| `#[expand]` | write out the elements of a line in index notation or vector calculus ([Matrices and vectors](matrices.md)) |
| `#[plot]`, `#[table]` | on an optimizer's line: plot the search, or list it ([Optimizing a design](optimizer.md)) |

```python
%%kilojoule
Delta_T = T_2 - T_1               #[hide]
q = c_p*Delta_T                   #[show=sr]
Qdot = mdot*q                     #[box]
Qdot_kW = Qdot.to("kW")           #[factors=off emph]
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   q &=   c_{p}  \cdot  \Delta{}T   = 155.7{\color{gray}{75}}\ \frac{\mathrm{kJ}}{\mathrm{kg}} 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \dot{Q} &=   \dot{m}  \cdot  q \\
>     &=  2.5\ \frac{\mathrm{kg}}{\mathrm{s}}  \cdot  155.7{\color{gray}{75}}\ \frac{\mathrm{kJ}}{\mathrm{kg}} \\
>     &= \boxed{ \left(38{\color{gray}{9.4}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 8.8}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{s}} }
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \dot{Q}_{\mathrm{kW}} &=  \dot{Q}  = 38{\color{gray}{9.4}}\ \frac{\mathrm{kJ}}{\mathrm{s}} = \underline{\underline{\left(38{\color{gray}{9.4}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 8.8}}}\right)\ \mathrm{kW}}}
> \end{aligned}
> $$
<!-- kj:end -->

- **Markers combine** in one bracket, separated by spaces: `#[show=sr box]`.
- **On a line of its own**, a marker applies to the statement below it, unless a blank line comes first.
- **`hide` works on any statement.** `box`, `emph`, `show=` and `tex.` work on calculations and equations, and `passes=` on a loop. kiloJoule warns when a marker can't apply, and when it's in a cell without `%%kilojoule`.
- **`show=` replaces the cell's display for its line,** with or without `--no-progression` or `--show`.
- **A unit in brackets isn't a marker.** `# [kPa]` and `# [1/s]` are ordinary comments. A bracket with a word kiloJoule doesn't know, such as `#[bxo]`, is an ordinary comment too, with a warning.

### Stages in detail

The show letters say which stages a calculation shows, and how much of each.

| Letters | What's shown |
| --- | --- |
| `s` | the symbolic line as written |
| `S` | the symbolic steps behind a result that has them: a differential equation's solution in the solver's report ([The steps](solver.md#the-steps)), an integral's antiderivative between its limits ([An integral's steps](solver.md#an-integrals-steps)) |
| `n` | the numbers substituted, each value shown converted to the units it's used in |
| `N` | the numbers with each unit conversion as a factor equal to one, $\left(\frac{1\ \mathrm{kJ}}{1\ \mathrm{kPa \cdot m^3}}\right)$ ([Units](units.md)) |
| `nu`, `Nu` | the numbers, each with its uncertainty ([Uncertainty](uncertainty.md#showing-it)) |
| `r` | the result |
| `ru` | the result with its uncertainty |
| `U` | after the result, how its uncertainty is calculated from the uncertainties of the values on its line ([How it's propagated](uncertainty.md#how-its-propagated)) |

A capital is a stage with what's behind it. A `u` goes right after the stage whose values it marks, so `SNuruU` reads: steps, numbers with factors and uncertainties, result with its uncertainty, then the uncertainty's calculation.

The letters come from three places. The nearest one decides:

1. a line's marker, `#[show=snru]`;
2. its cell's flag, `%%kilojoule --show SNru`;
3. the `display.show` setting, `SNru` unless you change it: `kj.setup(..., display={"show": "SNr"})`, which leaves the ± off results, or `show = "SNr"` in the `[display]` section of a `kilojoule.toml`.

- **A line's letters replace the cell's and the setting's whole,** so `#[show=sr]` shows a result with no ±: write `#[show=sru]`.
- **A differential equation's steps are in the solver's report,** not on a line. A lowercase `s` on the equation's line, or on one of its conditions' lines, leaves them out of the report, and a capital `S` on one puts them in where the cell or the setting leaves them out.
- **`#[factors=off]` and `#[factors=on]`** decide a line's conversions whatever its letters or its `numeric=` say.
- **Where there's nothing more to show,** a capital shows what the lowercase letter does, and a `u` or `U` adds nothing: an exact result has no uncertainty, and most lines have no symbolic steps.
- **The setting's `ru` also shows the ±** on a value typed in and on one printed with `print`.

#### In words

Four keywords say the same things in words, one for each thing the letters control:

| Keyword | Its words | The letters |
| --- | --- | --- |
| `symbolic` | `hide`, `line`, `steps` | no `s`, `s`, `S` |
| `numeric` | `hide`, `values`, `factors` | no `n`, `n`, `N` |
| `result` | `hide`, `show` | no `r`, `r` |
| `uncertainty` | `hide`, or any of `terms`, `result` and `details`, separated by commas | no `u` or `U`; `nu`, `ru`, `U` |

`#[show=SNruU]` and `#[symbolic=steps numeric=factors result=show uncertainty=result,details]` are the same.

The difference is what's left unsaid. Letters say everything the line shows. A keyword says one thing and leaves the rest as the cell or the setting has it, so `#[uncertainty=hide]` takes the ± off one line and changes nothing else of it.

They go in the same three places:

1. a line's marker, `#[uncertainty=result]`. With letters on the same line, the keyword decides its own part: `#[show=sr uncertainty=result]` is `#[show=sru]`;
2. its cell's flag, `%%kilojoule --numeric values --uncertainty result,details`;
3. a setting, `display.symbolic`, `display.numeric`, `display.result` or `display.uncertainty`: `kj.setup(..., display={"uncertainty": "hide"})`. These and `display.show` are one setting written two ways: changing either changes the other, and the last one set counts.

- **`uncertainty=` also says how and whether:** `relative` or `absolute`, `monte-carlo` or `first-order`, and `on`, `quick` or `off` ([Uncertainty](uncertainty.md#showing-it)), in the same list or in one of its own: `#[uncertainty=result,relative]`.
- **A line shows one stage at least.** `#[hide]` shows nothing of it.

The same brackets carry what a course needs: a number makes the line a rubric item, `#[3] Compressor work` ([Grading rubrics](rubrics.md)), `#[student]` and `#[find]` say what the student version keeps and asks for ([Student versions](assignments.md)), and `#[walkthrough=2]` says which step of the solution's [walkthrough](walkthroughs.md#from-a-notebook) the line comes in. They combine with the markers above: `#[3 show=r box] Compressor work`.

## Settings for the whole notebook

`kj.setup()` takes the settings that change how every cell shows its work. The ones used most:

| Setting | What it changes | Default |
| --- | --- | --- |
| `display.significant_figures` | significant figures of the values shown: a number, or each value's own from its uncertainty | `"auto"` |
| `display.show` | the stages a calculation shows, and what of each ([Stages in detail](#stages-in-detail)) | `SNru` |
| `display.loop_passes` | passes of a `for` loop shown | 5 |
| `display.unknown_show` | stages of a line that has an unknown | `s` |
| `display.multiplication_symbol` | what's written between the factors of a product | a centered dot |
| `solver.enabled` | solve each cell's equations for its unknowns | off |

```python
kj.setup("thermo", T="degC", display={"significant_figures": 4}, quiet=True)
```

```python
%%kilojoule
Qdot = mdot*c_p*(T_2 - T_1)
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \dot{Q} &=    \dot{m}  \cdot  c_{p}   \cdot  \left(  T_{2} - T_{1}  \right) \\
>     &=   2.5\ \frac{\mathrm{kg}}{\mathrm{s}}  \cdot  1.005\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)}   \cdot  \left(  180\ \mathrm{{}^{\circ}C} - 25\ \mathrm{{}^{\circ}C}  \right) \\
>     &= \left(38{\color{gray}{9.4}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 8.8}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{s}}
> \end{aligned}
> $$
<!-- kj:end -->

[Setting up a notebook](setup.md#settings) lists every setting.

## From here

- [Units and quantities](units.md): values with units, conversions and temperatures.
- [Names and symbols](names.md): how a Python name becomes a symbol.
- [Equations and text](equations.md): shown equations, checked equations, labels and text with values.
- [State and process tables](tables.md): the states of a problem in one table.
- [Solving equations](solver.md) and [Optimizing a design](optimizer.md).
