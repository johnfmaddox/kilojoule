# Grading rubrics from notebooks

Write a problem's grading rubric into its solution notebook, then generate the rubric file from it: no copying LaTeX out of cell outputs.

```python
from kilojoule.export import export_rubric
export_rubric(pdf=True)   # writes <notebook>-Rubric.md (and .pdf) next to the notebook
```

`export_rubric()` reads the notebook **as saved on disk**, like `export_pdf()`, so save first. It prints the parts and total, plus anything to check: points that don't add up, duplicate or skipped part letters, and cells edited since they last ran.

## Markers

A marker is a bracket at the start of a comment.

| Marker   | Meaning                                                         |
| -------- | --------------------------------------------------------------- |
| `[3]`    | a 3-point item (`[1.5]` and `[3 pts]` work too)                 |
| `[-]`    | listed in the rubric with no points                             |
| `[+]`    | added to the previous item instead of starting a new one        |
| `[3 sr]` | how this line's equation appears in the rubric (letters below)  |
| `[3 @c]` | filed under part (c), wherever the cell is                      |
| `[student]` | kept in the student version, not a rubric item ([Student versions](assignments.md)) |
| `[5 find]`, `[find]` | the line calculates one of its part's answers: the student version asks for it ([Student versions](assignments.md#answers-and-scaffolds)) |
| `[15 pages=2]` | on a part heading: the part gets 2 work pages on the worksheet ([The worksheet](assignments.md#the-worksheet)) |
| `[3 manual]` | never scored automatically: its points are for the method, which a value can't show |
| `[3 tol=5%]` | a value within 5% of the solution's counts as correct when scoring automatically, for one read from a chart |

Options combine, e.g. `[2 r @c]`. Text after the bracket is the item's label, or a note.

Ordinary comments are never mistaken for markers: unit comments such as `# [kPa]`, `# [1/s]` and `# []` are not markers. A comment that starts like a marker but has a word kilojoule doesn't know, such as `#[3 bxo]`, is an ordinary comment too, and kilojoule warns about it when the cell runs and when the rubric is exported.

### Display options

More options change how a line looks in the notebook. They work in `%%kilojoule` cells.

| Option     | Effect                                                                                         |
| ---------- | ---------------------------------------------------------------------------------------------- |
| `hide`     | run the line but don't show it                                                                 |
| `box`      | box the last stage of the equation                                                             |
| `emph`     | put the last stage of the equation in the emphasis style (see [Styles by role](styles.md))     |
| `show=sr`  | the stages of the equation shown: `s` symbolic, `n` numbers substituted, `r` result            |
| `passes=8` | on a `for` or `while` line: how many passes of the loop are shown (`passes=all` for every one) |
| `factors=off` | show this line's unit conversions as converted values, not factors (`factors=on` shows them where `display.conversion_factors` is off) |
| `solve=numeric` | solve the equations solved with this line's numerically (or `symbolic`, `auto`), whatever the cell's method (see [Solving equations](solver.md#how-it-solves)) |
| `expand` | write out each element of a line in index notation, with its sums, or ∇T, ∇·q, ∇×V and ∇²T in their coordinates (see [Index notation](matrices.md#writing-the-sums-out) and [Vector calculus](matrices.md#written-out)) |
| `eq:first-law` | label the equation, which numbers it (see [Equation labels](#equation-labels))              |
| `tex.before="…"`, `tex.after="…"` | raw LaTeX at the start or end of the equation (see [Raw LaTeX](#raw-latex)) |
| `tex.symbolic="…"` | raw LaTeX in place of the generated symbolic form (see [Raw LaTeX](#raw-latex))         |

A marker can hold display options alone, or after a rubric item's options. Options alone make no rubric item.

```python
%%kilojoule
#[show=sr]
T[2] = T[1]*(p[2]/p[1])**((k-1)/k)
Wdot_c = mdot*c_p*(T[2] - T[1])   #[3 show=r box] Compressor power
check = helper(T[2])              #[hide]
```

- They attach like rubric markers: at the end of a line, to that statement; on their own line, to the statement below, unless a blank line comes first.
- `box`, `emph` and `show=` apply to calculations (`x = …`) and shown equations (`#=` lines and `kj.Equation(…)`, see [Shown equations](#shown-equations)), and `passes=` to a loop. A `for` loop otherwise shows up to 5 passes: past that, the first 4, ⋮ and the last. A `while` loop shows its last pass, with the number of passes, and `passes=3` adds the first 2. `%%kilojoule --passes 8` sets the number for the cell.
- A loop inside a loop is shown with it, each equation once and a line per inner pass, and each loop is shortened on its own. `passes=` or `hide` on the inner loop's line (or on its own line just above it) applies to that loop; on the outer loop's line it applies to every loop in it. A rubric marker on the inner loop's line still makes an item of the whole statement. `hide` applies to any statement. A hidden calculation with a rubric marker still puts its equation in the rubric.
- `show=` replaces the cell's display for that line, with or without `--no-progression`. It also sets how the line appears in the rubric, unless something more specific does (see [Equations](#equations)).
- kilojoule warns if options can't apply: options with no statement to attach to, `box`, `emph` or `tex.` on a line that isn't a calculation or an equation, `passes=` on a line that isn't a loop, `expand` on a line with neither index notation nor vector calculus, or display options in Markdown or in a cell without `%%kilojoule`.

#### Raw LaTeX

When the generated LaTeX isn't what you want, three options take LaTeX in quotes. They're rarely needed, so they're longer to write:

```python
%%kilojoule
eta = Wdot_net/Qdot_in                    #[tex.after="\quad\text{(cycle)}"]
Q = m*c*(T[2] - T[1])                     #[3 tex.symbolic="m\,c\,\Delta T"] Heat added
#= eta_C = 1 - T_L/T_H                    #[tex.before="\text{Carnot:}\quad"]
```

| Option             | Effect                                                                                       |
| ------------------ | -------------------------------------------------------------------------------------------- |
| `tex.before="…"`   | added at the start of the equation's first line                                              |
| `tex.after="…"`    | added at the end of its last line, after a box and before its number                         |
| `tex.symbolic="…"` | replaces the symbolic form of the right side: everything after the first `=`                 |

- The value is taken literally, in math mode: spaces, commas, brackets and backslashes included, with no escapes. One holding a `"` goes in single quotes, `tex.after='…'`. A value can't hold the quote it's written in.
- Only `tex.` options take quoted values. Grammar errors make the comment an ordinary comment, with a warning: a quote left open, text right after the closing quote, a value with no quotes (`tex.after=\quad`), an empty value, an unknown key (`tex.middle="…"`), or a key given twice in one marker. `# [tex]` (a pint unit) stays an ordinary comment; only `tex.` with a dot starts a marker.
- On a calculation, `tex.symbolic` replaces the `s` stage. The target, the numbers substituted and the result are still generated, so the `n` and `r` lines stay as they were. With `show=` leaving out `s`, it isn't shown.
- On a `#=` line, a `==` statement or a `kj.Equation(…)` statement, `tex.symbolic` replaces every side after the first on the symbolic line (`#= eta = W/Q = 1 - Q_L/Q` with `tex.symbolic="1 - T_L/T_H"` shows `\eta = 1 - T_L/T_H`). The line with values substituted, and a `==` statement's check, are generated as before. `kj.Equation("…", tex_before=…, tex_after=…, tex_symbolic=…)` takes them as arguments. A marker on a `kj.Equation(…)` statement replaces the argument with the same key and keeps the others.
- Directly in a loop's body, a `#=` line's options apply to the form shown on the loop's first lines. With `show=n`, which has no such form, they apply to each pass's line instead. In an `if`'s body, they apply as at the top level.
- The rubric item gets the same LaTeX. On a calculation, `tex.before` and `tex.after` frame whatever stages the rubric shows, and `tex.symbolic` is its `s` stage.
- Options from several markers on one line combine. A later marker's value replaces an earlier one with the same key, with a warning.
- kilojoule doesn't check the LaTeX. It has to work in KaTeX (VS Code) and in LaTeX (the PDF): avoid `\label`, `\eqref`, `\Aboxed` and `\intertext`, which KaTeX doesn't have, and `&` or `\\`, which would break the line's alignment.

### Equation labels

A label numbers an equation so text can refer to it. It's a marker option, `eq:` and a name of letters, digits, hyphens, dots or colons (no underscores):

```python
%%kilojoule
"The compressor follows the isentropic relation \eqref{eq:isentropic}."
T[2] = T[1]*(p[2]/p[1])**((k-1)/k)                  #[eq:isentropic box]
#= Qdot - Wdot = mdot*(h[2] - h[1])                 #[3 eq:first-law] Energy balance
```

- A label goes on a calculation, a `#=` line (in an `if`'s body too), a `==` statement or a `kj.Equation(…)` statement; `kj.Equation("…", label="eq:first-law")` labels one from any cell. On anything else, or in a loop's body, where the equation is shown more than once, it isn't numbered, and kilojoule warns. A label used twice in a cell numbers only the first.
- In the notebook kilojoule numbers labels itself, in the order it first sees them, and shows the number at the end of the equation's last line, `(2)`. A cell's labels are numbered before it runs, so text can refer to an equation further down the cell. Running a cell again keeps its numbers, and `kj.setup()` starts again from 1, so running the notebook from the top numbers its equations in order. Run out of order, they're numbered in the order they ran.
- In the PDF, LaTeX numbers the equation by its place in the document, as it numbers every other line (so the number can differ from the notebook's), and references find it.
- A reference is `\eqref{eq:first-law}`, "(2)", or `\ref{eq:first-law}`, "2". In text a `%%kilojoule` cell shows (a string, or a comment with `--comments`) kilojoule writes the number in its place, outside `$…$` only. In a Markdown cell a reference works only in the PDF: VS Code shows it as written (and as an error inside `$…$`), because its math renderer, KaTeX, knows no references.

### Shown equations

A `#=` line in a `%%kilojoule` cell is an equation that's shown and never run: a governing equation, a rearrangement or an intermediate form. Each side of each `=` is a Python expression, so `h[2] - h[1] = q - w` can be written, which Python can't run.

```python
%%kilojoule
#= Qdot - Wdot = mdot*(h[2] - h[1] + (Vel[2]**2 - Vel[1]**2)/2)   #[3] Energy balance
#= eta_th = Wdot_net/Qdot_in = 1 - Qdot_out/Qdot_in
#= Wdot = mdot*(h[1] - h[2])                                       #[show=sn]
Wdot = mdot*(h[1] - h[2])
```

- A `#=` line shows its symbolic form. With `show=sn`, a second line has the known values substituted and everything else as a symbol, highlighted as an unknown. `show=` takes only `s` and `n`, because an equation has no result. The `display.equation_show` setting changes the default.
- Markers attach to a `#=` line as to a statement: at its end, or on their own line above it. `box` boxes its last line, and `hide` leaves it out. A label (`#[eq:energy]`) numbers it.
- A rubric marker puts the equation in the rubric, in the stages the marker's letters give (`#[3 sn]`), else the cell's `--rubric`, `set_rubric_display()`, or how the notebook shows it.
- Showing it runs nothing that could change anything. A name nothing defines is a symbol, and so is a `states` column's name used alone (`m` in `#= m = rho*Vol[1]`). A function call that might do more than calculate isn't evaluated (`??`). The cell's list of unknowns doesn't hear about the symbols.
- An equation with a bracket left open goes on to the next `#=` line. A line of equals signs (`#=====`) is an ordinary comment.
- In the body of an `if`, `for` or `while` statement, a `#=` line's indentation places it, as it would a statement: one indented after a body's last statement is still in the body. It's shown with the branch that ran, after the "Since …" line. Directly in a loop's body, its symbolic form goes on the loop's first lines once, as an assignment's equation does, and with `show=sn` each pass shown has a line with that pass's values substituted. In an `if` inside a loop it's shown in full in each pass, with the pass's index values in its subscripts (`h_2 - h_1`). Markers apply to it as at the top level: ending it, or on their own line directly above it.

  ```python
  %%kilojoule
  for i in range(1, 4):
      #= Qdot[i] = mdot*(h[i+1] - h[i])   #[show=sn]
      Qdot[i] = mdot*(h[i+1] - h[i])
  ```

- A `#=` comment that ends a line of code, that's in any other statement (a `def`, a `with`, a `try`), or that's where no statement could be written (unindented between an `if`'s body and its `else`) isn't shown, and kilojoule warns.

#### Display forms

A `#=` line is never run, so it can show what Python can't write: a canceled term, a sum over inlets, an integral, a derivative. These calls are shown, never looked up, so `d` or `Sum` can still be a variable elsewhere:

```python
%%kilojoule
#= cancel(d(E_cv)/d(t), 0) = Qdot - cancel(Wdot) + mdot*(h[1] - h[2] + cancel((Vel[1]**2 - Vel[2]**2)/2))
#= eta_c = cancel(mdot)*(h['2s'] - h[1])/(cancel(mdot)*(h[2] - h[1]))
#= cancel(d(S_cv)/d(t), 0, "steady") = Sum(Qdot[j]/T[j], j) + Sum(mdot[i]*s[i], i) - Sum(mdot[e]*s[e], e) + Sdot_gen
#= s[2] - s[1] = Integral(c_p/T, (T, T[1], T[2])) - R*log(p[2]/p[1])
#= h_fg = T*v_fg*(partial(p)/partial(T))["sat"]
#= Integral(delta(Q)/T, closed=True) <= 0
#= Wdot ~= mdot*c_p*(T[1] - T[2])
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
- `Sum`, `Product`, `Integral` and `Limit` take sympy's arguments, in sympy's order.
- A side that's a comparison (`#= Integral(delta(Q)/T, closed=True) <= 0`) has no parentheses around it.
- A form written another way (`cancel()`, `Limit(f, x)`) is an error that shows how it's written.
- Display forms work only on `#=` lines and in `kj.Equation("…")`, except `cancel`, which works in calculations too (below). On a calculation or a `==` statement the others are ordinary calls: plain Python raises `NameError`, and `%%kilojoule` lists the name as undefined, with a note to write it on a `#=` line.

**Canceled terms in a calculation.** `cancel(…)` is written the same way in an assignment or a `==` statement. The term is struck through in the symbolic form, and the line runs without it:

```python
%%kilojoule
Q_in = m*(u[2] - u[1]) + cancel(Delta_KE) + cancel(W_out, 0, "rigid tank")
cancel(d(E_cv)/d(t)) == Qdot - Wdot     # the solver has 0 == Qdot - Wdot
```

- `cancel(x)` counts as 0 in a sum and 1 in a product, and `cancel(x, v)` as `v`, as on a `#=` line. `x` isn't read, so `Delta_KE` doesn't have to be defined, and a misspelled name inside `cancel` isn't reported.
- A right side that's canceled whole has no value to give: `W = cancel(m*w)` is an error, and `W = cancel(m*w, 0)` is 0.
- `cancel` is also a function in plain Python (`kj.cancel`, and `from kilojoule.symbols import *` has it), with the same value: `5*kW + cancel(b)` is 5 kW. There `b` has to be defined, as in any call. An `if`'s condition and a function's body in a `%%kilojoule` cell use it this way.
- If a notebook uses the name `cancel` for something else, that's what it means there; `kj.cancel(…)` still works.

**Raw LaTeX in an equation.** `$…$` inside a side is shown as written, on both lines: `#= q = $-k\nabla T$`. A whole line of it, `#= $\oint \frac{\delta Q}{T} \le 0$`, takes markers (`box`, labels, rubric points, `tex.*`), which a raw string can't. It has no values to substitute, so `show=n` on it shows it as written, with a warning. An `=` or a `#` inside `$…$` is part of the LaTeX. A `$…$` that's an argument of `tex.NAME` is passed as written: `tex.textcolor($gray$, x)`. The LaTeX has to work in KaTeX (VS Code) and in LaTeX (the PDF), as for [raw LaTeX options](#raw-latex).

`kj.Equation("…")` shows the same equations from any cell, a plain cell or a script as well as `%%kilojoule`, display forms and `~=` included:

```python
kj.Equation("Qdot - Wdot = mdot*(h[2] - h[1] + (Vel[2]**2 - Vel[1]**2)/2)")
kj.Equation("Wdot = mdot*(h[1] - h[2])", show="sn", box=True)
```

- The marker options are arguments: `show=` (`"s"`, `"n"` or `"sn"`; `"r"` is an error), `box=True`, `emph=True`, `hide=True`, `label="eq:…"`, and `tex_before=`, `tex_after=` and `tex_symbolic=` (see [Raw LaTeX](#raw-latex)). The text may run over several lines inside brackets. Text that isn't an equation raises `SyntaxError`, and a comment in it raises `ValueError`.
- It reads its values when it's created, from where it's created: the notebook, or a function's local variables.
- It's only shown, unless you give it to the solver: `kj.solve(eq)`, or `solve=True` to keep it for `kj.solve()` ([Equation objects](solver.md#equation-objects)).
- In a plain cell it's shown where it's written, and a cell that ends with it shows it once. `display(eq)` or `eq.display()` shows it again, including one created with `hide=True`. Outside IPython it prints its Markdown.
- In a `%%kilojoule` cell it's part of the cell's output, in its place. Markers apply to it as to a `#=` line: `kj.Equation("…")  #[3 sn] Energy balance` is a rubric item. `eq = kj.Equation("…")` shows the equation, not a calculation.

### Checked equations

A statement `lhs == rhs` in a `%%kilojoule` cell is an equation that's evaluated. It's valid Python (in a plain cell it compares the sides and throws the answer away), so unlike a `#=` line it can be checked:

```python
%%kilojoule
h[2] - h[1] == q_in - w_out           #[3] Energy balance
Qdot_in - Wdot_out - mdot*(h[2] - h[1]) == 0
```

- It shows like a calculation, with `=` for `==`: the symbolic form, the values substituted, and the check: each side's value, then ✓ if they agree, or ≠ and the residual (the first side less the second) where they don't, as a percentage of the larger side (of the largest term, for a balance written `… == 0`). A stage that repeats the one before is left out. Nothing is assigned.
- The sides agree when they differ by no more than `display.check_tolerance` (default `1e-6`) times the largest term on either side, so a balance written `… == 0` is checked against its energies, not the zero. Sides with different dimensions don't agree, and say so.
- With an unknown (a name nothing defines), it's shown with the unknowns highlighted, by default in its symbolic form only (`display.unknown_show`), and isn't checked; the unknowns are in the list at the end of the cell. With the solver on, it's one of the solver's equations ([Solving equations](solver.md)).
- `show=` takes `s`, `n` and `r`, and `box` boxes the last line. A rubric marker puts it in the rubric in the stages its letters give, as for a calculation.
- A chain, `a == b == c`, is checked pair by pair. Other comparisons (`x < 3`, `a == b < c`) are ordinary expressions, shown as their value.
- In plain Python a `==` statement does nothing, so a `==` written for `=` raises no error (linters flag it: flake8-bugbear B015). In `%%kilojoule` the slip shows: the output has a check and no value assigned.

### Text with live values

A template string, `t"…"` (Python 3.14), is text that quotes computed values without retyping them. In a `%%kilojoule` cell it's shown as Markdown, as a plain string is:

```python
%%kilojoule
t"The exit temperature {T[2]=} is below the limit {T_max}."
t"The pressure is {p:.3 kPa}."
```

The first line shows as: The exit temperature $T_2 = 549.12\ \mathrm{K}$ is below the limit $600\ \mathrm{K}$.

- `{x}` is the value, as a calculation shows its result: a temperature in its display unit, an undefined name as a highlighted unknown (listed at the end of the cell). Text values go in as they are.
- `{x=}` is the symbol and the value. Text that ends with the expression and `=` reads the same (`t"p = {p}"`).
- After a `:`, `.3` gives 3 significant figures and a unit converts to it: `{p:kPa}`, `{p:.3 kPa}`. `!s` and `!r` give Python's own text for the value.
- A multi-line one is indented like a docstring. A reference to an equation label needs its braces doubled, as in an f-string, and `rt"…"` saves doubling the backslash: `rt"From \eqref{{eq:first-law}}, …"`.
- In a loop, a template string can name each pass: `t"Gas {c}:"`. A rubric marker on one makes an item with its text.
- From any other cell, `kj.Text(t"…")` shows it, where it's written; `str()` gives its Markdown. In plain Python a template string isn't a `str`: `print(t"…")` shows its parts, and `t"…" + "text"` raises `TypeError`.

## Where markers go

Markers never show in the notebook. What a marker is attached to decides where its content appears:

| Marker placement                                    | Notebook shows    | Rubric gets   |
| --------------------------------------------------- | ----------------- | ------------- |
| end of a calculation line `x = …  #[3]`             | the calculation   | the equation  |
| end of a `#=` line, or on its own line above one    | the equation      | the equation  |
| end of a `kj.Equation(…)` line                        | the equation      | the equation  |
| end of a string line `"text"  #[2]`                 | the text          | the text      |
| end of a `kj.Summary(…)` or `Quantities(…)` line       | the values        | the values    |
| end of a Markdown line `text <!--[2]-->`            | the text          | the text      |
| its own line `#[2] text` or `<!--[2] text-->`       | nothing           | the text      |
| no marker                                           | as always         | nothing       |

Calculations without a marker are left out of the rubric.

### Code cells

```python
%%kilojoule --no-progression
"### Diffuser\n"
#[3] Diffuser exit temperature
T[1] = T[0].to('K') + V_aircraft**2/(2*c_p_air)
p[1] = p[0]*(T[1].to('K')/T[0].to('K'))**(k_air/(k_air-1))   #[2 r]
p[2] = p[1]*r_p
T['2s'] = T[1].to('K')*(p[2]/p[1])**((k_air-1)/k_air)        #[4] Compressor exit temperature
T[2] = T[1].to('K') + (T['2s']-T[1].to('K'))/eta_compressor  #[+]
#[+] Accept $T_2$ between 600 and 605 K
```

- A marker at the end of a line applies to that statement.
- A marker on its own line applies to the statement directly below it. Plain comment lines in between are fine.
- An own-line marker stands alone, as a rubric-only item, if a blank line, another marker line or the end of the cell comes first. It also stands alone if the statement below has its own marker.
- `[+]` on its own line never attaches forward: its text is added to the previous item. Use it for grader notes.
- Only `%%kilojoule` cells can put equations in the rubric. In other code cells a marker contributes just its text.
- A marker on an `if` line puts what the statement showed in the rubric, on one line: the condition that decided the branch ("Since $Re = 27483 \ge 2300$:") and the branch's equations and text. A marker on a line inside the `if` does the same.
- A marker on a `for` or `while` line puts the loop's lines in the rubric, below the item's label: each equation once with the loop variable's range, then the lines of the passes shown in the notebook.

A marked `kj.Summary(…)` or `Quantities(…)` line in a `%%kilojoule` cell puts its `symbol = value` block in the rubric, in the same columns. Boxes from `style="box"` are left out, and so are the state tables a `kj.Summary()` with no list of variables includes.

```python
%%kilojoule
kj.Summary([f'T[{i}]' for i in range(1, 6)], n_col=6)  #[-] Engine temperatures
kj.Summary(['F_net', 'mdot_fuel', 'AF'])  #[-]
```

### Markdown cells

```markdown
## (h) [10 points] Draw the process for states 7–11 on the psychrometric chart.
<!--
[3] 7→8 at constant ω
[3] Mixing line 8–11 with state 9 on it
[4] All states labeled
-->
- Use the balanced reaction <!--[2]-->
```

- Each marker line inside a comment is a rubric-only item. Other lines in the comment are ignored.
- A marker at the end of a line puts that line's text in the rubric. Any text in the marker itself is added as a rubric-only note.
- Markdown markers never attach to the next line.

> [!NOTE]
> The student version made by `export_student()` removes every Markdown comment from the cells it keeps, so hidden points and grader notes don't reach students ([Student versions](assignments.md)). A copy made another way, such as CoCalc's, keeps them.

## Equations

By default a rubric equation looks the way its `%%kilojoule` cell displays it. `--no-progression` shows *symbolic = result*. The default shows *symbolic = numbers substituted = result*, with any repeated step skipped. Expressions long enough that `%%kilojoule` splits them over several lines are split the same way in the rubric.

To change it, use letters for the stages: `s` (symbolic), `n` (numbers substituted), `r` (result).

- `#[3 s]` shows the equation only, for "correct equation" credit.
- `#[2 r]` shows the result only.
- `%%kilojoule --rubric sr` sets the default for every marked line in that cell.
- `set_rubric_display("sr")` sets the default for the whole notebook:

  ```python
  from kilojoule.rubric import set_rubric_display
  set_rubric_display("sr")
  ```

  Put it in an early cell. It applies to `%%kilojoule` cells run after it, so re-run them before `export_rubric()`. `set_rubric_display()` with no letters goes back to matching each cell.

The most specific setting wins: a marker's letters, then the cell's `--rubric`, then `set_rubric_display()`, then the line's own display (its `show=` letters, else the cell's). The letters affect only the rubric, never the notebook; `show=` affects both.

## Structure and points

The rubric follows the notebook's Markdown headings:

- The first heading is the problem title. Override it with `export_rubric(title=...)`.
- A heading that starts with a label like `(a)` starts a part.
  - Its points come from `[20 points]` (or `[20]`) right after the label, which students see.
  - Or from a hidden `<!--[20]-->` at the end of the heading, which students don't. Text in that marker, as in `<!--[20] Temperatures and pressures-->`, replaces the question text as the part's rubric title.
  - If the heading gives no points, the part is worth the sum of its items.
- Other headings start sections. A section with no parts, like `# Summary`, is dropped. Items in it are listed at the top of the rubric, before the first part, which suits an answer summary. Use `@a` to file them under a part instead. A heading below a part's level (a `###` under a `##` part) stays inside the part.
- Items belong to the most recent part heading, so a part can span any number of cells. Use `@c` to file an item somewhere else.

## Files

`export_rubric()` writes `<notebook>-Rubric.md` next to the notebook, or in `Instructor/Rubric/` for a source in a [problem folder](assignments.md#problem-folders). Each problem gets its own rubric:

- **It's self-contained.** Its front matter holds the problem title and source notebook, with no course, term or problem number. It renders on its own and moves with the problem when you copy it to another assignment.
- **The notebook is the source of truth.** Regenerate the rubric rather than editing it. `export_rubric()` won't replace a rubric it didn't write, or one with scores typed into it, unless you pass `overwrite=True`.
- **It's a blank template.** To grade, copy it and type scores into the copy, e.g. `[1.5 / 2]` or `( 18 / 20 )` on a part. The totals add up when the copy renders. To score a part as a whole, put `-` in its items' slots (`[- / 4]`); to score a whole problem, put a score line such as `( 83 / 90 )` above its first part, and `-` in its parts' and items' slots.

### Assignment rubric

An assignment's rubric comes from its [assignment file](assignments.md#an-assignment), which lists the problems' notebooks:

```markdown
---
title: ME321 - Fall 2026 - Final Exam
author: student_name
problems:
  - ME321-26Fa-FinalExam-P1/ME321-26Fa-FinalExam-P1.ipynb
  - ME321-26Fa-FinalExam-P2/ME321-26Fa-FinalExam-P2.ipynb
---
```

Paths are relative to this file. A notebook's rubric is `<notebook>-Rubric.md` beside it (in `Instructor/Rubric/` for a problem folder's source), as `export_rubric()` writes it (`python -m kilojoule.assignments build` writes them all). Each problem becomes `## Problem N: <title>`, numbered in list order, with a score table and total on the first page. Any text below the front matter goes before the problems. A problem without a notebook can have a hand-written rubric in the same format, listed by its `.md` path.

> [!note]
> Before 2026-12-23 the list was `rubrics:`, of rubric files. A file that still has it gets an error saying how to convert it: rename the key to `problems:`, and list each notebook in place of the `-Rubric.md` beside it.

- **Render it** with `render_rubric("Exam-Rubric.md")`. The problems are read as it renders, so the result is always current.
- **Combine it** into one self-contained file to copy per student with `combine_rubrics("Exam-Rubric.md", output="Exam-Rubric-Combined.md")`. Pass `author="Smith, Pat"` to write a student's copy with their name in place of `student_name`.

## Rendering

kilojoule ships the pandoc filter and LaTeX template (`kilojoule/rubric/pandoc/`), so there's nothing to set up beyond having `pandoc` and `pdflatex` installed.

```python
from kilojoule.rubric import render_rubric, combine_rubrics
render_rubric("ME321-26Fa-FinalExam-P1-Rubric.md")
render_rubric("Grading/Smith-P1.md", author="Smith, Pat")   # a copy with scores typed in
```

From a terminal:

```
python -m kilojoule.rubric export  ME321-26Fa-FinalExam-P1.ipynb --pdf
python -m kilojoule.rubric render  ME321-26Fa-FinalExam-P1-Rubric.md --author "Smith, Pat"
python -m kilojoule.rubric combine ME321-26Fa-FinalExam-Rubric.md -o Combined.md
python -m kilojoule.rubric combine ME321-26Fa-FinalExam-Rubric.md -o Grading/Smith.md --author "Smith, Pat"
python -m kilojoule.rubric sheet   ME321-26Fa-FinalExam-Rubric.md --students names.txt -o Scores.xlsx --codes Codes.csv
python -m kilojoule.rubric fill    ME321-26Fa-FinalExam-Rubric.md Scores.xlsx -o "Graded/{student}-Rubric.md" --codes Codes.csv --pdf --totals Totals.csv
```

## Grading a class

Grade one problem at a time for the whole class, enter scores in one spreadsheet, and let kilojoule write each student's rubric and the PDF to return.

[Grading from a folder](grading.md) does all of this a step at a time, with a command or a button for each. The functions it uses are below, for a class whose files are arranged another way.

```python
from kilojoule.rubric import (build_grading_packets, write_score_sheet,
                              fill_rubrics, split_grading_packets)

# 1. one PDF per problem with every student's work on it, to mark on a tablet
build_grading_packets(students, ["P1", "P2"], "Packets",
                      paper="Paper_Submissions/{student}*.pdf",
                      code="Code_PDFs/{student}-{problem}-code.pdf",
                      title_pages=1, paper_pages=[4, 5])

# 2. a score sheet and a mistake-codes file to fill in while marking
write_score_sheet("Exam-Rubric.md", students, "Scores.xlsx",
                  codes="Codes.csv", key="Scores-Key.pdf")

# 3. each student's scored rubric, and a gradebook file
result = fill_rubrics("Exam-Rubric.md", "Scores.xlsx", "Rubrics_Graded/{student}-Rubric.md",
                      codes="Codes.csv", pdf=True, totals="Totals.csv")
print(result.report())

# 4. each student's PDF to return: scored rubric, then their marked work
split_grading_packets("Packets", "Return/{student}.pdf", marked_dir="Packets_Marked",
                      prepend="Rubrics_Graded/{student}-Rubric.pdf")
```

`students` is a list of names, such as `["Doe, Jane", "Roe, Rick"]`. File patterns use `{student}` and `{problem}`, and may use wildcards.

For an assignment built with its worksheet (`python -m kilojoule.assignments build`), put each student's hand work beside their code first, and build the packets from those PDFs:

```python
from kilojoule.rubric import combine_handwork, build_grading_packets

# each student's notebook for each problem, exported with their scan's pages before each part
combine_handwork(students, ["P1", "P2"], notebook="Submissions/{student}/{problem}.ipynb",
                 handwork="Paper_Submissions/{student}*.pdf", output="Combined/{student}-{problem}.pdf")
build_grading_packets(students, ["P1", "P2"], "Packets", combined="Combined/{student}-{problem}.pdf")
```

Several are exported at once, one for every two of the computer's processors, up to 6; `jobs=2` does fewer. See [hand work](assignments.md#hand-work) for how the scan's pages are matched to parts.

### Grading numbered copies

An exam printed as [numbered copies](assignments.md#numbered-copies) is graded by number, so whoever grades doesn't see names. Everything above works with the copy numbers in place of the names:

```python
from kilojoule.assignments import sort_scans
from kilojoule.rubric import (read_covers, combine_handwork, build_grading_packets, write_score_sheet,
                              fill_rubrics, split_grading_packets, link_scores)

# 1. sort the class's stack by copy: Sorted/<number>.pdf, Sorted/covers.pdf and covers.csv
sort_scans("Scans/", maps="Exam-Worksheet.json", output="Sorted")
# 2. type each student's name into covers.csv from covers.pdf
copies = read_covers("Sorted/covers.csv")            # {"11254": "Doe, Jane", ...}

# 3. grade by number: {student} is the copy number from here on
combine_handwork(None, ["P1", "P2"], notebook="Submissions/{name}*{problem}*.ipynb",
                 handwork="Sorted/{student}.pdf", output="Combined/{student}-{problem}.pdf", copies=copies)
build_grading_packets(list(copies), ["P1", "P2"], "Packets", combined="Combined/{student}-{problem}.pdf")
write_score_sheet("Exam-Rubric.md", list(copies), "Scores.xlsx", codes="Codes.csv")
fill_rubrics("Exam-Rubric.md", "Scores.xlsx", "Rubrics_Graded/{student}-Rubric.md", pdf=True, totals="Totals.csv")
split_grading_packets("Packets", "Return/{student}.pdf", marked_dir="Packets_Marked",
                      prepend="Rubrics_Graded/{student}-Rubric.pdf")

# 4. join the numbers to the names
link_scores(copies, totals="Totals.csv", output="Totals-Names.csv",
            files={"Return/{student}.pdf": "Return_Named/{name}.pdf"}, covers_pdf="Sorted/covers.pdf")
```

- **The covers stay out.** `sort_scans()` leaves each copy's cover, where the student wrote their name, out of `<number>.pdf` and puts it in `covers.pdf`. Type the names into `covers.csv` (a `copy` and a `name` column) from it. `read_covers()` checks the list: each number's check digit, no copy listed twice, no name given to two copies, and (unless `require_names=False`) a name for every copy. Keep both files with the course's FERPA files.
- **The notebook loses the name.** A student's notebook names them, in its `Name = '...'` cell and what that cell shows. With `copies=`, `combine_handwork()` finds each notebook by `{name}` and exports a copy of it with the name replaced by `Copy 11254`, in every cell's text and output (as typed in the notebook, and as on the cover, also as `First Last` for `Last, First`). The copy is written beside the notebook under a name without theirs and deleted after. A cell where a part of the name is still found (`by J. Doe`) is listed, to check before the packets go to a grader.
- **The number the student typed** (`Copy = 48217`, which a numbered exam's notebook asks for) is checked against the cover's: a notebook with no number typed in, or another copy's number, is listed. A notebook the pattern doesn't find by name (a student filed under another name) is found by the number typed in it, and listed. The combined PDF, the packets, the score sheet and the rubrics are all by number.
- **Linking** comes after grading: `link_scores()` writes the totals by name (a `name` column, then `copy`, the problems and the total, sorted by name, for the gradebook), and copies each file to return to one named for the student, with their cover first when `covers_pdf=` is given. It lists copies with scores and no name, and students with no scores.
- **Sorting again keeps the names** already typed into `covers.csv`.
- From a terminal: `python -m kilojoule.rubric sheet Exam-Rubric.md --students Sorted/covers.csv -o Scores.xlsx` (the copy numbers, names typed in or not), and `python -m kilojoule.rubric link Sorted/covers.csv --totals Totals.csv -o Totals-Names.csv --file "Return/{student}.pdf=Return_Named/{name}.pdf" --covers-pdf Sorted/covers.pdf`.

#### Copies with different versions

When an assignment [deals versions or draws problems](assignments.md#versions-and-drawn-problems), each copy is graded by its own rubric. The functions are the same; the packets and the hand work need to know what was dealt:

```python
combine_handwork(None, ["P1", "P2"], notebook="Submissions/{name}*{problem}*.ipynb", handwork="Sorted/{student}.pdf",
                 output="Combined/{student}-{problem}.pdf", copies=copies, dealt="Exam-Rubric.md")
build_grading_packets(list(copies), ["P1", "P2"], "Packets", combined="Combined/{student}-{problem}.pdf",
                      dealt="Exam-Rubric.md")
```

- **`dealt=`** takes the assignment file or its page map. `"P1"` is whichever problem 1 a copy has; a problem's ID or name gives a packet of only the copies dealt it.
- **Packets are ordered by version**, with the version in each page's header, so all of version B is marked against one page of `<name>-Key.pdf`. `by_version=False` keeps the order of the list. With `versions: unique`, the key's tables at the front have a row for each copy.
- **The score sheet** has one set of rows for a problem's versions, since only the values differ. A number drawn from several problems has each one's rows, `P1-1`, `P1-2` …, and a copy is scored on the rows of the one it got; a score anywhere else is an error.
- **`fill_rubrics()`** fills in each copy's own rubric, with its version's values. The totals' "possible" row is blank where the copies' points differ.
- **`combine_rubrics("Exam-Rubric.md", copy="48217")`** gives one copy's rubric. Without `copy=`, a number drawn from several has them all, as `## Problem 1 (2 of 3): <title>`.
- **A notebook of the wrong version** (a student opened a neighbor's) is listed when the hand work is combined.
- **Correct answers are scored** against each copy's own version. Check the notebooks with `dealt=`, then score as usual:

  ```python
  check_submissions(None, notebook="Submissions/{name}*{problem}*.ipynb", copies=copies, dealt="Exam-Rubric.md")
  score_checks("Exam-Rubric.md", "Scores.xlsx")
  ```

  - **Only the problems a copy was dealt are checked,** with its version's `Student/` files. `problems` may be left out (every problem dealt, each by its notebook's name), or give names, IDs or `"P1"`. With `dealt=`, `build_grading_packets(checks="Checks/{student}-{problem}-Checks.pdf")` finds the Checks pages whichever of these names the packets use.
  - **Points go in the rows of the problem the copy has** (`P1-2.a.1`). The report and the Checks pages name the version, and a Checks page's items show that version's values. The score sheet's and the summary's item text has the first version's.
  - **A notebook of the wrong version** is still compared with the copy's own version, so most of it stays blank. It's listed, and noted on its Checks page and on the problem's row in the sheet.
  - **`summary.csv`** has a `by version` column (`A 6/7, B 0/6, C 7/7`). An item everyone with one version misses usually means an error in that version's solution.

### Checking the notebooks

`check_submissions()` runs each student's notebook for each problem and collects the values it ends with, so the answers it got right can be scored without a person (roadmap feature 23): `score_checks()` then puts their points in the score sheet ([Scoring correct answers](#scoring-correct-answers)).

```python
from kilojoule.rubric import check_submissions

result = check_submissions(students, ["Fin/"], notebook="Submissions/{student}/{problem}.ipynb", output="Checks")
print(result.report())
```

- **Each notebook runs from the top** in a kernel of its own (the notebook's, or `kernel_name=`), in a temporary copy of its folder, and goes on past errors. A cell that takes longer than `timeout=` seconds (60) is stopped, and the run goes on. Cells that export the notebook (`export_html`, `export_pdf`) aren't run.
- **A problem given by its folder** gives its name for `{problem}`, and its `Student/` files (data files, `.solution_hashes`) are copied in beside each notebook first. A problem given by name is used as it is.
- **What's collected:** each name bound to a quantity, a number or an array of numbers, and each entry of the states, processes and other quantity tables, named as code writes it (`T[2]`, `T['2s']`, `q[2, 3]`), with its value in base units and the units it was shown in. Names starting with `_`, modules, functions and what `from kilojoule.symbols import *` gave unchanged are left out.
- **`Checks/<student>-<problem>.json`** holds them, with the errors each cell raised (a cell stopped at the time limit as `Timeout`) and the cells not run. Values a cell after an error would have set are missing, so look at that work.
- **Checking again** runs only notebooks that are new or changed since their check was written; `again=True` runs them all.
- **Numbered copies:** give the copy numbers as `students`. When the notebooks are named for the students, give `copies=read_covers("Sorted/covers.csv")` and use `{name}` in the pattern. Each notebook is found and its typed number checked as [`combine_handwork()` does](#grading-numbered-copies), and the check and its Checks page are by number: the student's name is replaced in the errors, and the page leaves out the notebook's file name. (The check's `.json` still says which file it read.)
- **Copies with different versions:** `dealt=` gives each copy's own problems ([above](#copies-with-different-versions)).
- This runs students' code on your computer, as nbgrader does, in its own process. The kernel needs this kiloJoule (the last cell imports `kilojoule.rubric._collect`).
- From a terminal: `python -m kilojoule.rubric check --students names.txt --problem Fin/ --notebook "Submissions/{student}/{problem}.ipynb" -o Checks` (`--timeout`, `--kernel`, `--again`). For numbered copies, `--copies covers.csv --dealt Exam-Rubric.md` in place of `--students` and `--problem`.

### Scoring correct answers

`score_checks()` compares each student's check with the problem's answers (`Instructor/<name>-Answers.toml`, written by the build from the rubric items' values) and puts the points of every item answered correctly into the [score sheet](#score-sheet). Make the sheet first, from the same rubric.

```python
from kilojoule.rubric import score_checks

result = score_checks("Fin/Instructor/Rubric/Fin-Rubric.md", "Scores.xlsx", checks="Checks")
print(result.report())
```

Each value an item records is compared with the student's:

| Result | When |
| --- | --- |
| correct | The student's value of the same name (`hbar_i`, `T[2]`, however the index is written) agrees at the answers' 3 significant figures, rounded in base units as `check_solution()` rounds, with the same dimensions. Any units do: 0.00729 kW/(m²·K) is 7.29 W/(m²·K). `tol=5%` on the item's marker widens this. |
| renamed | Not correct under its name, but a value of the same dimensions under another name agrees. |
| close | The value of the same name is within 2%, or agrees apart from a slip: its sign, a factor of 1000, 273.15 (°C for K), or its units dropped (a plain number equal to the value in the solution's units or in base units). |
| wrong, missing | Something else, or no such name. |

- **An item is correct when all its values are**, and only an item correct under its own names is scored: its full points, green, with a comment saying what matched. Renamed and close values are never scored; [the grader's note](#the-graders-note) lists them. An item marked `manual` is never scored, and items with no values (`#=` lines, text, Markdown items) are graded by hand as before.
- **Nothing loses points automatically.** An item that isn't correct stays blank, and [a blank is not full credit](#entering-scores): once a problem has scores, `fill_rubrics()` lists every item still to score.
- **Only blank item cells are filled,** and none under a part or problem you've scored. Parts and problems aren't filled; they add up from their items.
- **Your number wins.** Type over an automatic score to change it. For a mistake code to take points off an item scored automatically, clear its cell: `fill_rubrics()` lists a code whose items all have numbers.
- **Checking again** refreshes the cells it filled: one no longer correct is cleared, and so is one under a part or problem you've scored since. A cell you typed a number in is left alone.
- **The rubric's problems:** a problem's rubric in its folder (`Instructor/Rubric/`) or an assignment file listing the problems' notebooks names them. Otherwise give `problems=[folder, ...]` in the rubric's order.
- **Close** is 2% unless `close="5%"` or a `kilojoule.toml` says otherwise:

  ```toml
  [grading]
  close = "5%"
  ```

- Close the sheet in Excel first. From a terminal: `python -m kilojoule.rubric score Fin/Instructor/Rubric/Fin-Rubric.md Scores.xlsx --checks Checks` (`--problem`, repeatable; `--close`; `--no-notes`).

#### The grader's note

What checking found, for the grader to read before marking, in three places:

- **A Checks page** per student and problem, `Checks/<student>-<problem>-Checks.pdf`. By part, it lists the items scored with the student's values, items correct but marked `manual`, values found under another name, close values with what's off, values not matched or not found, each beside the solution's; and at the top, the cells that raised errors, since what they would have set is missing. `build_grading_packets(..., checks="Checks/{student}-{problem}-Checks.pdf")` puts it first in each student's section, and `split_grading_packets()` leaves it out of what goes back to them.
- **The score sheet's comments.** Every item checked gets one on its cell: what matched for a score, what was found for a blank. A problem whose notebook raised errors gets one on its row listing them. A comment you wrote on a blank cell is kept, and that cell is left for you.
- **`Checks/summary.csv`**: an item per row, a student per column (`correct`, `manual`, `renamed`, `close`, `wrong` or `missing`), and how many students got each item. An item nearly everyone misses usually means an error in the rubric or the problem, not the class.

`notes=False` (`--no-notes`) writes the comments only.

### Grading packets

`build_grading_packets()` writes `<problem>-Grading.pdf` for each problem. Each one holds every student's paper pages for that problem, then their notebook PDF for it.

- Each packet starts with a contents page: a section per student, with Paper and Code under it and their page numbers. Every line links to its pages, and the bookmarks (the PDF reader's contents panel) have the same sections.
- With `combined=` in place of `paper=` and `code=`, each student's section lists their combined PDF's parts, from its bookmarks: `Hand work`, `Notebook`, `Hand work (a)`, `(a) …`, `Hand work (b)`, and so on.
- Every page is stamped at the top with the student's name and the problem.
- `paper_pages` gives the pages each problem takes in the printed exam. A scan with a different page count is flagged, and all its pages go in every problem's packet.
- A student with nothing for a problem gets a page saying so.
- `checks="Checks/{student}-{problem}-Checks.pdf"` puts each student's Checks page first in their section ([the grader's note](#the-graders-note)), stamped "for the grader"; it isn't returned to them.

Mark the packets, then export them with the marks into a folder. `split_grading_packets()` finds each marked copy by name (`P1-Grading.pdf`, or a name starting with it, such as `P1-Grading_annotated.pdf`). It refuses a copy with pages added or removed, since those pages can't be matched to students.

### Score sheet

The sheet is an Excel workbook with a row for each problem, part and item, and a column for each student:

| id         | points | item                                                               | Doe, Jane | Roe, Rick | Poe, Ann |
| ---------- | ------ | ------------------------------------------------------------------ | --------- | --------- | -------- |
| `P1`       | 90     | **Problem 1: …**                                                   |           | 83        |          |
| `P1 codes` |        | *Mistake codes*                                                    | C         |           |          |
| `P1.a`     | 20     | **(a) Determine temperature and pressure…**                        |           |           | 18       |
| `P1.a.1`   | 4      | State 1:                                                           | 3         |           |          |
|            |        | *Diffuser Exit Temperature: T₁ = T₀+V_aircraft²/(2·c_p,air) = 308.13 K* |           |           |          |
|            |        | *Diffuser Exit Pressure: p₁ = p₀·(T₁/T₀)^(k_air/(k_air-1)) = 105.86 kPa* |           |           |          |
| `P1.a.2`   | 3      | State 2                                                            | 3         |           | -        |
| `P1.a.3`   | 4      | State 3                                                            |           |           |          |
| …          |        |                                                                    |           |           |          |
| `P1.h`     | 10     | **(h) Draw the process…**                                          | 7         |           | 10       |

- **Problems and parts stand out.** A problem is a dark band and a part a light one, in bold, as are their scores; items are indented below their part. Student names are turned 90° so the columns stay narrow, and the id, points and item columns and the names stay in view as you scroll.
- **White cells are the ones to fill in.** The shaded cells, on the further lines of an item's text, take no entries.
- **The item column is plain text.** A spreadsheet can't show LaTeX, so math is written out (`T₁ = T₀+V²/(2·c_p) = 308.13 K`). An item's first line is on its row, and each further line is in smaller italics on a row of its own below, with no id. `key="Scores-Key.pdf"` also renders the full rubric with each row's id next to its item.
- **Save the sheet before running `fill_rubrics()`**, which reads it as last saved.
- **Leave the `id`, `points` and `item` columns as they are.** `fill_rubrics()` refuses a sheet whose rows or points no longer match the rubric, so scores can't land on the wrong items.

#### Entering scores

Score each student at whatever level suits their work:

- **Item by item**, like Doe above. A part or problem left blank is the sum of the scores under it.
- **A part or a whole problem at once**, like Poe's part (a) or Roe's problem. A score with nothing else entered under it stands for everything under it. Those items get `-` in the rubric, a dash in the PDF. Typing `-` in their cells, as for Poe's `P1.a.2`, is optional.
- **Both.** A score entered along with scores under it is checked against them: they have to add up to it, with none left out.
- **With mistake codes.** An item left blank that a code in the problem's `codes` row takes points off gets full credit less the code's points, like Doe's `P1.a.3` with code C below. A number entered for the item, or for a part or problem above it, is its score whatever the codes say, but the code's comment is still listed.

**A blank is not full credit.** Once anything is entered for a problem, every item in it needs a score in one of these ways. `fill_rubrics()` lists every blank, every score that doesn't add up and every entry it can't use, for all students at once, and writes nothing until they're fixed.

**A problem with nothing entered isn't graded yet.** Its part of the student's rubric is left blank, and their total in the report and the totals file waits for it. So you can grade one problem at a time across the class, and a student with no submission causes no errors.

### Mistake codes

Each code in `Codes.csv` takes points off and adds a comment to the student's rubric:

| code | item   | points | comment                                   |
| ---- | ------ | ------ | ----------------------------------------- |
| A    | P1.b.2 | -1     | Used the inlet mass flow for exit momentum |
| C    | P1.a.3 | -2     | Wrong sign on $Q_{out}$                    |
| C    | P1.a.4 | -1     |                                           |
| Z    | P1.k   | all    | No attempt                                |

- Write the code on the student's work as you mark it, and in their `codes` cell. Leave blank the items it takes points off, so their scores come from the code.
- `points` is what the code adds to the item's score, starting from full credit; scores stay between 0 and the item's points. `all` means no credit, and can name a whole part or problem.
- Several lines with the same code apply it to several items. The comment is listed once, under the first.
- Codes belong to the problem their items are in, so each problem can have its own `A`.

The sheet is the record of the grades. To change a grade, fix it there and run `fill_rubrics()` again. It replaces the rubrics it wrote, but not one written or edited some other way.

Grading packets need the `pypdf` package and score sheets need `openpyxl`: `pip install kilojoule[grading]` installs both.

## How it works

When a `%%kilojoule` cell with markers runs, it stores each marked item, including every stage of its equation's LaTeX, in its output's metadata. That data is saved with the notebook. `export_rubric()` reads it back in cell order, along with the markers and headings in Markdown cells.

Each item also stores what its line assigned: each target as the solution writes it (`T[2]`, `Wdot_T`) and its value, in base units and in the units it's shown in. An `if`'s item stores what its branch assigned, a marked `kj.Summary([...])` the quantities it lists, and a `[+]` line adds its values to the item before it. Text, `#=` lines, `==` checks and loops store none: their items are graded by hand. A value is the one the line left, even if the cell assigns the name again later. The build writes them in plain text, as [the answers](assignments.md#the-answers-and-their-hashes) in `Instructor/<name>-Answers.toml`, and hashes the `find` answers for students.

Run inside the notebook, `export_rubric()` also uses this session's results for cells whose saved source matches. That way a cell you ran but haven't saved yet still contributes current values.
