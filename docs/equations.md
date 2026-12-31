---
title: Equations and text
updated: 2026-12-31
---

# Equations and text

A `%%kilojoule` cell shows more than calculations. An equation can be shown without being run, an equation can be checked against its values, either can be numbered and referred to, and text can quote values the notebook worked out. [Calculations with `%%kilojoule`](calculations.md) covers the cell itself: its flags, and the markers these sections use.

<!-- kj:setup
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("thermo", T="degC", quiet=True)
mdot = Quantity(2.5, "kg/s")
c_p = Quantity(1.005, "kJ/kg/K")
T_1 = Quantity(25, "degC")
T_2 = Quantity(180, "degC")
Qdot = (mdot*c_p*(T_2 - T_1)).to("kW")
-->

## Shown equations

A `#=` line in a `%%kilojoule` cell is an equation that's shown and never run: a governing equation, a rearrangement or an intermediate form. Each side of each `=` is a Python expression, so `specific_enthalpy[2] - specific_enthalpy[1] = q - w` can be written, which Python can't run.

<!-- kj:skip -->
```python
%%kilojoule
#= Qdot - Wdot = mdot*(specific_enthalpy[2] - specific_enthalpy[1] + (velocity[2]**2 - velocity[1]**2)/2)   #[3] Energy balance
#= eta_th = Wdot_net/Qdot_in = 1 - Qdot_out/Qdot_in
#= Wdot = mdot*(specific_enthalpy[1] - specific_enthalpy[2])                                       #[show=sn]
Wdot = mdot*(specific_enthalpy[1] - specific_enthalpy[2])
```

For example, with `mdot`, `c_p`, `T_1` and `T_2` known and `Wdot` not:

```python
%%kilojoule
#= Qdot - Wdot = mdot*c_p*(T_2 - T_1)
#= Qdot - Wdot = mdot*c_p*(T_2 - T_1)         #[show=sn]
#= eta_th = Wdot_net/Qdot_in = 1 - Qdot_out/Qdot_in
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>    \dot{Q} - \dot{W}  &=   \dot{m}  \cdot  c_{p}   \cdot  \left(  T_{2} - T_{1}  \right) 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>    \dot{Q} - \dot{W}  &=   \dot{m}  \cdot  c_{p}   \cdot  \left(  T_{2} - T_{1}  \right) \\
>    38{\color{gray}{9.4}}\ \mathrm{kW} - {\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu \dot{W}}}}  &=   2.5\ \frac{\mathrm{kg}}{\mathrm{s}}  \cdot  1.005\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)}   \cdot  \left(  180\ \mathrm{{}^{\circ}C} - 25\ \mathrm{{}^{\circ}C}  \right) 
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \eta_{\mathrm{th}} &= \frac{ \dot{W}_{\mathrm{net}} }{ \dot{Q}_{\mathrm{in}} } =  1 - \frac{ \dot{Q}_{\mathrm{out}} }{ \dot{Q}_{\mathrm{in}} } 
> \end{aligned}
> $$
<!-- kj:end -->

- A `#=` line shows its symbolic form. With `show=sn`, a second line has the known values substituted and everything else as a symbol, highlighted as an unknown. `show=` takes only `s` and `n`, because an equation has no result. The `display.equation_show` setting changes the default.
- Markers attach to a `#=` line as to a statement: at its end, or on their own line above it. `box` boxes its last line, and `hide` leaves it out. A label (`#[eq:energy]`) numbers it.
- A rubric marker puts the equation in the rubric, in the stages the marker's letters give (`#[3 sn]`), else the cell's `--rubric`, `set_rubric_display()`, or how the notebook shows it.
- Showing it runs nothing that could change anything. A name nothing defines is a symbol, and so is a `states` column's name used alone (`m` in `#= m = rho*volume[1]`). A function call that might do more than calculate isn't evaluated (`??`). The cell's list of unknowns doesn't hear about the symbols.
- An equation with a bracket left open goes on to the next `#=` line. A line of equals signs (`#=====`) is an ordinary comment.
- In the body of an `if`, `for` or `while` statement, a `#=` line's indentation places it, as it would a statement: one indented after a body's last statement is still in the body. It's shown with the branch that ran, after the "Since …" line. Directly in a loop's body, its symbolic form goes on the loop's first lines once, as an assignment's equation does, and with `show=sn` each pass shown has a line with that pass's values substituted. In an `if` inside a loop it's shown in full in each pass, with the pass's index values in its subscripts (`h_2 - h_1`). Markers apply to it as at the top level: ending it, or on their own line directly above it.

  <!-- kj:skip -->
  ```python
  %%kilojoule
  for i in range(1, 4):
      #= Qdot[i] = mdot*(h[i+1] - h[i])   #[show=sn]
      heat_transfer_rate[i] = mdot*(specific_enthalpy[i+1] - specific_enthalpy[i])
  ```

- A `#=` comment that ends a line of code, that's in any other statement (a `def`, a `with`, a `try`), or that's where no statement could be written (unindented between an `if`'s body and its `else`) isn't shown, and kilojoule warns.

### Display forms

A `#=` line is never run, so it can show what Python can't write: a canceled term, a sum over inlets, an integral, a derivative. These calls are shown, never looked up, so `d` or `Sum` can still be a variable elsewhere:

<!-- kj:skip -->
```python
%%kilojoule
#= cancel(d(E_cv)/d(t), 0) = Qdot - cancel(Wdot) + mdot*(specific_enthalpy[1] - specific_enthalpy[2] + cancel((velocity[1]**2 - velocity[2]**2)/2))
#= eta_c = cancel(mdot)*(specific_enthalpy['2s'] - specific_enthalpy[1])/(cancel(mdot)*(specific_enthalpy[2] - specific_enthalpy[1]))
#= cancel(d(S_cv)/d(t), 0, "steady") = Sum(heat_transfer_rate[j]/temperature[j], j) + Sum(mass_flow_rate[i]*specific_entropy[i], i) - Sum(mass_flow_rate[e]*specific_entropy[e], e) + Sdot_gen
#= specific_entropy[2] - specific_entropy[1] = Integral(c_p/T, (T, temperature[1], temperature[2])) - R*log(pressure[2]/pressure[1])
#= h_fg = T*v_fg*(partial(p)/partial(T))["sat"]
#= Integral(delta(Q)/T, closed=True) <= 0
#= Wdot ~= mdot*c_p*(temperature[1] - temperature[2])
```

| Written                                                    | Shown                                                                        | With values substituted (`show=n`)                 |
| ---------------------------------------------------------- | ---------------------------------------------------------------------------- | -------------------------------------------------- |
| `cancel(x)`                                                | `x` struck through                                                           | left out: as 0 in a sum, as 1 in a product         |
| `cancel(x, 0)`                                             | struck through, the value above it                                           | the value                                          |
| `cancel(x, 0, "steady")`, `cancel(x, "adiabatic")`         | the same, with the reason under it                                           | the value, or left out                             |
| `d(x)`, `delta(x)`, `partial(x)`                           | dx, δx, ∂x; `d(E_cv)/d(t)` is the fraction dE/dt                             | as written                                         |
| `d(T, 2)/d(x)**2`, `partial(T, 2)/(partial(x)*partial(y))` | d²T/dx², ∂²T/∂x∂y                                                            | as written                                         |
| `partial(k*r*(partial(T)/partial(r)))/partial(r)`          | ∂/∂r (k r ∂T/∂r): the derivative of an operation is an operator              | as written                                         |
| `P*d(V)`                                                   | P dV, with a thin space before the differential                             | `P`'s value                                        |
| `(expr)[T]`, `(expr)[T, n]`, `(expr)["sat"]`               | `(expr)` with a subscript: a property held constant                          | `expr`'s values                                    |
| `at(f, x=a)`, `at(f, "forward")`                           | `f` evaluated at x = a, or with the label under the bar                      | `a`'s value                                        |
| `at(F, (x, a, b))`                                         | `F` between `a` and `b`                                                      | `a`'s and `b`'s values                             |
| `Sum(f, i)`, `Sum(f, (i, 1, n))`, `Sum(f, "in")`           | ∑ over `i`, from `i = 1` to `n`, or with the text under it                   | the bounds' and `f`'s values, not `i`              |
| `Product(…)`                                               | the same, with ∏                                                             | as `Sum`                                           |
| `Integral(f, x)`, `Integral(f, (x, a, b))`                 | ∫ f dx, with the bounds                                                      | the bounds' and `f`'s values, not `x`              |
| `Integral(f)`, `closed=True`                               | no dx (`f` has its own differential, `delta(Q)/T`); ∮ for a closed path      | `f`'s values                                       |
| `Limit(f, x, a)`, `Limit(f, x, a, "+")` or `"-"`           | lim as x → a, or from above or below (also `dir="+"`); `oo` is ∞             | `a`'s and `f`'s values, not `x`                    |
| `underbrace(x, "label")`, `overbrace(x, label)`            | a brace under or over `x`, with text, or an expression's symbol              | `x`'s values; the label as written                 |
| `tex.NAME(a, b)`                                           | the LaTeX command `\NAME{a}{b}`: `tex.vec(V)`, `tex.bar(x)`, `tex.hat(n)`    | as written (an accent over a number means nothing) |
| `a ~= b`                                                   | a ≈ b; `~=` splits the sides as `=` does                                     | ≈                                                  |

- A string in a display form is text, so a reason or a label can have spaces.
- A form's variables (a sum's index, an integral's or a limit's variable, what a differential applies to, what `at` evaluates at) stay symbols when values are substituted, even if the notebook has a value under that name. Outside the form the same name is a value as usual.
- The d of a differential is upright (ISO 80000-2, `\mathrm{d}`). The `display.differential` setting, `"italic"`, gives the italic d many textbooks use.
- An inverse trigonometric or hyperbolic function is written with a −1, $\sin^{-1}(x)$ or $\sinh^{-1}(x)$, whatever the code calls it (`arcsin(x)`, `np.arcsin(x)`, `math.asin(x)`). The `display.inverse_functions` setting, `"arc"`, gives $\arcsin(x)$ and $\operatorname{arcsinh}(x)$. `arctan2(y, x)`, a function of two arguments, keeps its name.
- `Sum`, `Product`, `Integral` and `Limit` take sympy's arguments, in sympy's order.
- A side that's a comparison (`#= Integral(delta(Q)/T, closed=True) <= 0`) has no parentheses around it.
- A form written another way (`cancel()`, `Limit(f, x)`) is an error that shows how it's written.
- Display forms work only on `#=` lines and in `kj.Equation("…")`, except `cancel`, which works in calculations too (below). On a calculation or a `==` statement the others are ordinary calls: plain Python raises `NameError`, and `%%kilojoule` lists the name as undefined, with a note to write it on a `#=` line.

**Canceled terms in a calculation.** `cancel(…)` is written the same way in an assignment or a `==` statement. The term is struck through in the symbolic form, and the line runs without it:

<!-- kj:skip -->
```python
%%kilojoule
Q_in = m*(specific_internal_energy[2] - specific_internal_energy[1]) + cancel(Delta_KE) + cancel(W_out, 0, "rigid tank")
cancel(d(E_cv)/d(t)) == Qdot - Wdot     # the solver has 0 == Qdot - Wdot
```

- `cancel(x)` counts as 0 in a sum and 1 in a product, and `cancel(x, v)` as `v`, as on a `#=` line. `x` isn't read, so `Delta_KE` doesn't have to be defined, and a misspelled name inside `cancel` isn't reported.
- A right side that's canceled whole is 0: `W = cancel(m*w)` is the same as `W = cancel(m*w, 0)`, a plain 0 with no units, since `m*w` isn't read. If what's left should be another value, give it: `eta = cancel(W_a/W_s, 1)`.
- `cancel` is also a function in plain Python (`kj.cancel`, and `from kilojoule.symbols import *` has it), with the same value: `5*kW + cancel(b)` is 5 kW. There `b` has to be defined, as in any call. An `if`'s condition and a function's body in a `%%kilojoule` cell use it this way.
- If a notebook uses the name `cancel` for something else, that's what it means there; `kj.cancel(…)` still works.

**Raw LaTeX in an equation.** `$…$` inside a side is shown as written, on both lines: `#= q = $-k\nabla T$`. A whole line of it, `#= $\oint \frac{\delta Q}{T} \le 0$`, takes markers (`box`, labels, rubric points, `tex.*`), which a raw string can't. It has no values to substitute, so `show=n` on it shows it as written, with a warning. An `=` or a `#` inside `$…$` is part of the LaTeX. A `$…$` that's an argument of `tex.NAME` is passed as written: `tex.textcolor($gray$, x)`. The LaTeX has to work in KaTeX (VS Code) and in LaTeX (the PDF), as for [raw LaTeX options](#raw-latex).

`kj.Equation("…")` shows the same equations from any cell, a plain cell or a script as well as `%%kilojoule`, display forms and `~=` included:

<!-- kj:skip -->
```python
kj.Equation("Qdot - Wdot = mdot*(specific_enthalpy[2] - specific_enthalpy[1] + (velocity[2]**2 - velocity[1]**2)/2)")
kj.Equation("Wdot = mdot*(specific_enthalpy[1] - specific_enthalpy[2])", show="sn", box=True)
```

- The marker options are arguments: `show=` (`"s"`, `"n"` or `"sn"`; `"r"` is an error), `box=True`, `emph=True`, `hide=True`, `label="eq:…"`, and `tex_before=`, `tex_after=` and `tex_symbolic=` (see [Raw LaTeX](#raw-latex)). The text may run over several lines inside brackets. Text that isn't an equation raises `SyntaxError`, and a comment in it raises `ValueError`.
- It reads its values when it's created, from where it's created: the notebook, or a function's local variables.
- It's only shown, unless you give it to the solver: `kj.solve(eq)`, or `solve=True` to keep it for `kj.solve()` ([Equation objects](solver.md#equation-objects)).
- In a plain cell it's shown where it's written, and a cell that ends with it shows it once. `display(eq)` or `eq.display()` shows it again, including one created with `hide=True`. Outside IPython it prints its Markdown.
- In a `%%kilojoule` cell it's part of the cell's output, in its place. Markers apply to it as to a `#=` line: `kj.Equation("…")  #[3 sn] Energy balance` is a rubric item. `eq = kj.Equation("…")` shows the equation, not a calculation.

## Checked equations

A statement `lhs == rhs` in a `%%kilojoule` cell is an equation that's evaluated. It's valid Python (in a plain cell it compares the sides and throws the answer away), so unlike a `#=` line it can be checked:

<!-- kj:skip -->
```python
%%kilojoule
specific_enthalpy[2] - specific_enthalpy[1] == q_in - w_out           #[3] Energy balance
Qdot_in - Wdot_out - mdot*(specific_enthalpy[2] - specific_enthalpy[1]) == 0
```

For example:

```python
%%kilojoule
Qdot == mdot*c_p*(T_2 - T_1)
Qdot == mdot*c_p*(T_2 - Quantity(30, "degC"))
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \dot{Q} &=   \dot{m}  \cdot  c_{p}   \cdot  \left(  T_{2} - T_{1}  \right) \\
>   38{\color{gray}{9.4}}\ \mathrm{kW} &=   2.5\ \frac{\mathrm{kg}}{\mathrm{s}}  \cdot  1.005\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)}   \cdot  \left(  180\ \mathrm{{}^{\circ}C} - 25\ \mathrm{{}^{\circ}C}  \right) \\
>   \left(38{\color{gray}{9.4}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 8.8}}}\right)\ \mathrm{kW} &= \left(38{\color{gray}{9.4}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 8.8}}}\right)\ \mathrm{kW} \quad \checkmark
> \end{aligned}
> $$
>
> $$
> \begin{aligned}
>   \dot{Q} &=   \dot{m}  \cdot  c_{p}   \cdot  \left(  T_{2} - 30\ \mathrm{{}^{\circ}C}  \right) \\
>   38{\color{gray}{9.4}}\ \mathrm{kW} &=   2.5\ \frac{\mathrm{kg}}{\mathrm{s}}  \cdot  1.005\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)}   \cdot  \left(  180\ \mathrm{{}^{\circ}C} - 30\ \mathrm{{}^{\circ}C}  \right) \\
>   \left(38{\color{gray}{9.4}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 8.8}}}\right)\ \mathrm{kW} &\neq \left(37{\color{gray}{6.9}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 8.5}}}\right)\ \mathrm{kW} \qquad \left( \text{residual } \left(12{\color{gray}{.56}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.28}}}\right)\ \mathrm{kW},\ 3.2\thinspace\verb!%! \right)
> \end{aligned}
> $$
<!-- kj:end -->

- It shows like a calculation, with `=` for `==`: the symbolic form, the values substituted, and the check: each side's value, then ✓ if they agree, or ≠ and the residual (the first side less the second) where they don't, as a percentage of the larger side (of the largest term, for a balance written `… == 0`). A stage that repeats the one before is left out. Nothing is assigned.
- The sides agree when they differ by no more than `display.check_tolerance` (default `1e-6`) times the largest term on either side, so a balance written `… == 0` is checked against its energies, not the zero. Sides with different dimensions don't agree, and say so.
- With an unknown (a name nothing defines), it's shown with the unknowns highlighted, by default in its symbolic form only (`display.unknown_show`), and isn't checked; the unknowns are in the list at the end of the cell. With the solver on, it's one of the solver's equations ([Solving equations](solver.md)).
- `show=` takes `s`, `n` and `r`, and `box` boxes the last line. A rubric marker puts it in the rubric in the stages its letters give, as for a calculation.
- A chain, `a == b == c`, is checked pair by pair. Other comparisons (`x < 3`, `a == b < c`) are ordinary expressions, shown as their value.
- In plain Python a `==` statement does nothing, so a `==` written for `=` raises no error (linters flag it: flake8-bugbear B015). In `%%kilojoule` the slip shows: the output has a check and no value assigned.

## Equation labels

A label numbers an equation so text can refer to it. It's a marker option, `eq:` and a name of letters, digits, hyphens, dots or colons (no underscores):

<!-- kj:skip -->
```python
%%kilojoule
"The compressor follows the isentropic relation \eqref{eq:isentropic}."
temperature[2] = temperature[1]*(pressure[2]/pressure[1])**((k-1)/k)                  #[eq:isentropic box]
#= Qdot - Wdot = mdot*(specific_enthalpy[2] - specific_enthalpy[1])                 #[3 eq:first-law] Energy balance
```

For example:

```python
%%kilojoule
r"The heat rate follows from the energy balance, \eqref{eq:energy}."
Qdot_in = mdot*c_p*(T_2 - T_1)                #[eq:energy box]
```

<!-- kj:output -->
> [!example] Output
>
> The heat rate follows from the energy balance, (1).
>
> $$
> \begin{aligned}
>   \dot{Q}_{\mathrm{in}} &=    \dot{m}  \cdot  c_{p}   \cdot  \left(  T_{2} - T_{1}  \right) \\
>     &=   2.5\ \frac{\mathrm{kg}}{\mathrm{s}}  \cdot  1.005\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)}   \cdot  \left(  180\ \mathrm{{}^{\circ}C} - 25\ \mathrm{{}^{\circ}C}  \right) \\
>     &= \boxed{ \left(38{\color{gray}{9.4}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 8.8}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{s}} } \qquad (1)
> \end{aligned}
> $$
<!-- kj:end -->

- A label goes on a calculation, a `#=` line (in an `if`'s body too), a `==` statement or a `kj.Equation(…)` statement; `kj.Equation("…", label="eq:first-law")` labels one from any cell. On anything else, or in a loop's body, where the equation is shown more than once, it isn't numbered, and kilojoule warns. A label used twice in a cell numbers only the first.
- In the notebook kilojoule numbers labels itself, in the order it first sees them, and shows the number at the end of the equation's last line, `(2)`. A cell's labels are numbered before it runs, so text can refer to an equation further down the cell. Running a cell again keeps its numbers, and `kj.setup()` starts again from 1, so running the notebook from the top numbers its equations in order. Run out of order, they're numbered in the order they ran.
- [kiloJoule's VS Code extension](editor.md#equation-numbers) numbers a labeled equation by its place in the notebook instead, in one sequence with the equations that have no label.
- In the PDF, LaTeX numbers the equation by its place in the document, in one sequence with those that have no label, and references find it. The number can differ from the notebook's.
- The solver's and the optimizer's reports name a labeled equation by its number, and one without a label, or with `hide`, by its line. An equation they show again with its values keeps its number.
- A reference is `\eqref{eq:first-law}`, "(2)", or `\ref{eq:first-law}`, "2". In text a `%%kilojoule` cell shows (a string) kilojoule writes the number in its place, outside `$…$` only. In a Markdown cell a reference works in the PDF, and in VS Code with the extension. Without it, VS Code shows the reference as written, because its math renderer, KaTeX, knows no references; inside `$…$` it's an error either way.

## Equation numbers

VS Code and the PDF number equations with no label too (JupyterLab numbers only those with one). A calculation has one number, on its last line, however many lines it's shown on, and so does a block of equations shown together, such as a loop's lines or a solver's solution. The `display.equation_numbers` setting changes that:

| `display.equation_numbers` | What has a number |
|---|---|
| `"calculation"` (default) | each calculation, on its last line |
| `"line"` | every line of it, and every step of a solver's solution |
| `"labeled"` | only an equation with a [label](#equation-labels) |

<!-- kj:skip -->
```python
kj.setup("thermo", display={"equation_numbers": "labeled"})
```

A setting applies to what's shown after it, so run the notebook again to number the calculations already in it the new way. Equations you write yourself in LaTeX, in a Markdown cell or in a cell's text, are numbered as you write them: add `\notag` to a line that should have no number.

In VS Code each block starts again from (1) unless [kiloJoule's extension](editor.md#equation-numbers) is installed, which numbers them through the notebook.

## Footnotes

`#[note="..."]` puts a footnote on a line: a calculation, an equation or a string. In text, a footnote is written as Markdown writes one, `[^name]` where its mark goes and `[^name]: the note` in text of the same cell:

```python
%%kilojoule
Qdot_loss = 0.02*mdot*c_p*(T_2 - T_1)   #[note="Losses to the room are taken as 2 % of the heat added."]
"The specific heat is taken as constant.[^cp]"
"[^cp]: At the average temperature, $(T_1 + T_2)/2$."
```

<!-- kj:output -->
> [!example] Output
>
> $$
> \begin{aligned}
>   \dot{Q}_{\mathrm{loss}} &=     0.02  \cdot  \dot{m}   \cdot  c_{p}   \cdot  \left(  T_{2} - T_{1}  \right) \\
>     &=    0.02  \cdot  2.5\ \frac{\mathrm{kg}}{\mathrm{s}}   \cdot  1.005\ \frac{\mathrm{kJ}}{\left(\mathrm{K} \cdot \mathrm{kg}\right)}   \cdot  \left(  180\ \mathrm{{}^{\circ}C} - 25\ \mathrm{{}^{\circ}C}  \right) \\
>     &= \left(7{\color{gray}{.79}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.18}}}\right)\ \frac{\mathrm{kJ}}{\mathrm{s}} \thinspace {}^{\dagger}
> \end{aligned}
> $$
>
> The specific heat is taken as constant.<sup>‡</sup>
>
> <hr width="25%" align="left">
>
> <small><sup>†</sup> Losses to the room are taken as 2 % of the heat added.</small><br>
> <small><sup>‡</sup> At the average temperature, $(T_1 + T_2)/2$.</small>
<!-- kj:end -->

- In the notebook a cell's notes are listed at the end of its output, in the order their marks appear. The marks start again in each cell, so running a cell again never changes them.
- In the PDF they're real footnotes, at the bottom of the page the mark is on. The symbols start again on each page, so a note's mark can differ from the notebook's.
- The marks are † ‡ § ¶ ‖ †† ‡‡ §§ ¶¶, and after those a, b, c. `kj.setup(display={"note_marks": "letters"})` uses letters throughout, and `"numbers"` uses numbers, which can be read as an exponent after a unit.
- A note is Markdown, with `$…$` math and `\eqref{eq:…}` references. In a marker it's taken literally, with no escapes; one holding a `"` goes in single quotes, `note='…'`.
- The same `[^name]` can be used more than once in a cell. The PDF repeats the note for each.
- A `[^name]` with no note stays as written. A note nothing in its cell refers to isn't shown, and kiloJoule warns about it, as it does about a `note=` on a line that can't have one, such as a loop.

### In Markdown cells

Footnotes are written the same way in a Markdown cell, and a note in a Markdown cell is there for the whole notebook: its marks can be in other Markdown cells, and in the text of a `%%kilojoule` cell. So the notes can go together in one cell:

```markdown
The wall is thin.[^bi]
```

```markdown
[^bi]: The Biot number is below 0.1, $Bi = hL/k$.

[^k]: At the average temperature.
```

- Each note is listed at the end of every cell with its mark, and in the PDF at the bottom of the page.
- A mark uses the note in its own cell. If that has none by the name, it uses the next one below, or else the nearest one above. So `[^1]` can be used again in each section.
- A note starts on a line of its own, after a blank line or another note. To give it more than one paragraph, indent the others by four spaces.
- [`export_html()` and `export_pdf()`](exporting.md) leave out a note that nothing refers to, and a cell with only notes in it. A heading over the notes is still shown.
- In the notebook, they're drawn by kiloJoule's extension for [VS Code](editor.md#footnotes), or the one for [JupyterLab and Jupyter Notebook](jupyterlab.md#footnotes) that comes with kiloJoule. Without it, `[^name]` is shown as written, or as a broken link if the note's first line is one word. The exports don't need an extension.
- A note in a `%%kilojoule` cell is for that cell alone.

## Raw LaTeX

When the generated LaTeX isn't what you want, three options take LaTeX in quotes. They're rarely needed, so they're longer to write:

<!-- kj:skip -->
```python
%%kilojoule
eta = Wdot_net/Qdot_in                    #[tex.after="\quad\text{(cycle)}"]
Q = m*c*(temperature[2] - temperature[1])                     #[3 tex.symbolic="m\,c\,\Delta T"] Heat added
#= eta_C = 1 - T_L/T_H                    #[tex.before="\text{Carnot:}\quad"]
```

| Option             | Effect                                                                                       |
| ------------------ | -------------------------------------------------------------------------------------------- |
| `tex.before="…"`   | added at the start of the equation's first line                                              |
| `tex.after="…"`    | added at the end of its last line, after a box and before its number                         |
| `tex.symbolic="…"` | replaces the symbolic form of the right side: everything after the first `=`                 |

- The value is taken literally, in math mode: spaces, commas, brackets and backslashes included, with no escapes. One holding a `"` goes in single quotes, `tex.after='…'`. A value can't hold the quote it's written in.
- Only `tex.` options, `note=` and `condition=` take quoted values. Grammar errors make the comment an ordinary comment, with a warning: a quote left open, text right after the closing quote, a value with no quotes (`tex.after=\quad`), an empty value, an unknown key (`tex.middle="…"`), or a key given twice in one marker. `# [tex]` (a pint unit) stays an ordinary comment; only `tex.` with a dot starts a marker.
- On a calculation, `tex.symbolic` replaces the `s` stage. The target, the numbers substituted and the result are still generated, so the `n` and `r` lines stay as they were. With `show=` leaving out `s`, it isn't shown.
- On a `#=` line, a `==` statement or a `kj.Equation(…)` statement, `tex.symbolic` replaces every side after the first on the symbolic line (`#= eta = W/Q = 1 - Q_L/Q` with `tex.symbolic="1 - T_L/T_H"` shows `\eta = 1 - T_L/T_H`). The line with values substituted, and a `==` statement's check, are still generated. `kj.Equation("…", tex_before=…, tex_after=…, tex_symbolic=…)` takes them as arguments. A marker on a `kj.Equation(…)` statement replaces the argument with the same key and keeps the others.
- Directly in a loop's body, a `#=` line's options apply to the form shown on the loop's first lines. With `show=n`, which has no such form, they apply to each pass's line instead. In an `if`'s body, they apply as at the top level.
- The rubric item gets the same LaTeX. On a calculation, `tex.before` and `tex.after` frame whatever stages the rubric shows, and `tex.symbolic` is its `s` stage.
- Options from several markers on one line combine. A later marker's value replaces an earlier one with the same key, with a warning.
- kilojoule doesn't check the LaTeX. It has to work in KaTeX (VS Code) and in LaTeX (the PDF): avoid `\label`, `\eqref`, `\Aboxed` and `\intertext`, which KaTeX doesn't have, and `&` or `\\`, which would break the line's alignment.

## Text with live values

A template string, `t"…"` (Python 3.14), is text that quotes computed values without retyping them. In a `%%kilojoule` cell it's shown as Markdown, as a plain string is:

<!-- kj:skip -->
```python
%%kilojoule
t"The exit temperature {temperature[2]=} is below the limit {T_max}."
t"The pressure is {p:.3 kPa}."
```

For example:

```python
%%kilojoule
t"The heat rate is {Qdot=}, for a rise of {T_2 - T_1}."
t"In other units it is {Qdot:hp}."
```

<!-- kj:output -->
> [!example] Output
>
> The heat rate is $\dot{Q} = \left(38{\color{gray}{9.4}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 8.8}}}\right)\ \mathrm{kW}$, for a rise of $155\ \mathrm{\Delta {}^{\circ}C}$.
>
> In other units it is $\left(5{\color{gray}{22}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 12}}}\right)\ \mathrm{hp}$.
<!-- kj:end -->

The first line shows as: The exit temperature $T_2 = 549.12\ \mathrm{K}$ is below the limit $600\ \mathrm{K}$.

- `{x}` is the value, as a calculation shows its result: a temperature in its display unit, an undefined name as a highlighted unknown (listed at the end of the cell). Text values go in as they are.
- `{x=}` is the symbol and the value. Text that ends with the expression and `=` reads the same (`t"p = {p}"`).
- After a `:`, `.3` gives 3 significant figures, without the ±, and a unit converts to it: `{p:kPa}`, `{p:.3 kPa}`. `!s` and `!r` give Python's own text for the value.
- A multi-line one is indented like a docstring. A reference to an equation label needs its braces doubled, as in an f-string, and `rt"…"` saves doubling the backslash: `rt"From \eqref{{eq:first-law}}, …"`.
- In a loop, a template string can name each pass: `t"Gas {c}:"`. A rubric marker on one makes an item with its text.
- From any other cell, `kj.Text(t"…")` shows it, where it's written; `str()` gives its Markdown. In plain Python a template string isn't a `str`: `print(t"…")` shows its parts, and `t"…" + "text"` raises `TypeError`.

## From here

- [Calculations with `%%kilojoule`](calculations.md): the cell, its flags and its markers.
- [Solving equations](solver.md): `==` statements with unknowns, solved.
- [Grading rubrics](rubrics.md): equations and text as rubric items.
- [Styles by role](styles.md): how unknowns in an equation are marked.
