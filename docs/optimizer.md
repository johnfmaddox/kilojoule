---
title: Optimizing a design
status: draft
updated: 2026-12-25
---

# Optimizing a design

A `%%kilojoule` cell can choose the values of design variables that make a quantity it calculates as large or as small as possible: the pressure ratio for the best cycle efficiency, the intercooler pressure for the least compressor work, or the temperature at which water is densest. It can also bring a quantity as close as possible to a value, such as the pipe size for a 50 kPa pressure drop ([Aiming at a target](#aiming-at-a-target)), or lay out the trade-off between two goals that pull against each other, such as a cycle's efficiency and its net work ([Trading off objectives](#trading-off-objectives)).

```python
%%kilojoule
T = Design('degC', bounds=(0.01, 10))
rho = water.density(T=T, p=Quantity(1, 'atm'))
kj.maximize(rho)
```

> [!example] Output
>
> ${\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu T}}} = {??}\ \mathrm{^\circ C}$
>
> $\rho = \mathrm{density}(T = T,\ p = 1\ \mathrm{atm})$
>
> **Maximized** $\rho$ over ${\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu T}}} \in [0.01\ \mathrm{^\circ C},\ 10.0\ \mathrm{^\circ C}]$: a grid of 21 points, then Brent's method; 39 points evaluated.
>
> $\rho = \left(999.97{\color{gray}{49}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0010}}}\right)\ \mathrm{kg/m^3}$, $T = 3.9782\ \mathrm{^\circ C}$
>
> $\rho = \mathrm{density}(T = T,\ p = 1\ \mathrm{atm}) = \mathrm{density}(T = 3.9782\ \mathrm{^\circ C},\ p = 1\ \mathrm{atm}) = \left(999.97{\color{gray}{49}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.0010}}}\right)\ \mathrm{kg/m^3}$

The line for $\rho$ stays in symbols where it is, and is drawn with the optimum after the report. With `solver.solved_lines` set to `"in place"`, it's drawn again where it is instead, as the solver's lines are ([Where the solution goes](solver.md#where-the-solution-goes)).

## Design variables

`Design(units, bounds=(low, high))` declares a design variable that can take any value in a range. `Design(units, values=[...])` declares one that takes one of a list of values:

```python
r_p = Design(bounds=(2, 30))                  # a range, no units
D = Design('in', values=[0.5, 0.75, 1, 1.5])  # standard sizes
refrigerant = Design(values=['R134a', 'R1234yf', 'R290'])
```

- A range needs both ends. `guess=` gives a starting point within it.
- A list takes numbers in the declared units, quantities, a `range` or a numpy array. With no units, the values can be names, such as refrigerants, or `False` and `True`.
- A table entry is declared the same way: `pressure[1] = Design('kPa', bounds=(2000, 15000))`.

Until the search runs, a design variable is an unknown, shown in gray with a small blue diamond ahead of it (the `design` style). Once the optimizer has picked its value, it's an ordinary value and looks like one. With `styles.mark_resolved` on, it has a filled diamond under it wherever its value is shown (the `optimized` style), so "the optimizer picked this" reads differently from "the solver found this", which gets a check mark ([Styles by role](styles.md#marking-found-values)).

A design variable is one the equations leave free. An equation that also determines it is an error, since there would be nothing left to choose: make it an `Unknown(...)` for the solver instead.

## The objective

`kj.maximize(expr)` and `kj.minimize(expr)` take any quantity the cell works out from the design variables: a name, a table entry, or an expression such as `kj.minimize(w_1 + w_2)`.

The search covers every design variable the objective depends on that isn't optimized yet, through the equations of this cell and earlier cells. `over=[r_p]` names the variables to search instead. Each is an error, with the line it came from:

- an unknown that the objective depends on but that nothing determines ("the objective depends on z, which nothing determines"),
- a design variable that `over=` names but the objective doesn't depend on,
- a design variable the objective depends on that `over=` leaves out,
- an objective with a value already, such as one optimized on an earlier line.

## Aiming at a target

`kj.target(expr, value)` looks for the design that brings `expr` to `value`, or as close to it as the ranges and lists allow:

```python
%%kilojoule
D = Design('in', values=[0.5, 0.75, 1, 1.25, 1.5])
dp = Quantity(1.5, 'kPa*in**5')/D**5
kj.target(dp, Quantity(10, 'kPa'))
```

> [!example] Output
>
> **Closest to the target** $\mathrm{dp} = 10\ \mathrm{kPa}$ over ${\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu D}}} \in \lbrace 0.5\ \mathrm{in}, 0.75\ \mathrm{in}, 1\ \mathrm{in}, 1.25\ \mathrm{in}, 1.5\ \mathrm{in}\rbrace$: each of the 5 values tried; 5 points evaluated.
>
> $\mathrm{dp} = \left(6{\color{gray}{.32}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.24}}}\right)\ \mathrm{kPa}$, $D = 0.75\ \mathrm{in}$
>
> $\mathrm{dp}$ is $\left(3{\color{gray}{.68}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 0.24}}}\right)\ \mathrm{kPa}$ (37 %) below the target; the nearest result above it is $\left(4{\color{gray}{8.0}}\thinspace {\color{gray}{{\scriptstyle \pm\thinspace 1.8}}}\right)\ \mathrm{kPa}$, at $D = 0.5\ \mathrm{in}$.

- **Met.** Over a range, the target is usually met exactly: the report says "**Met the target**", with a ✓ by the value. The search scans the grid for the places where `expr` crosses the target and refines each with Brent's method.
- **Missed.** Otherwise the closest design is chosen. The report says how far it misses and on which side, and gives the nearest result on the other side, if the search found one. A closest design at the end of a range is warned about: the target may be met outside it.
- **Only one design.** If the target is met at more than one design ("met at r = 1 and r = 2"), or two designs come equally close from either side, it's an error, never a quiet choice: narrow the range or the list. Over two ranges or more, a target is usually met along a curve, which is an error too: fix all but one design variable, or add a second goal with `kj.tradeoff` ([Trading off objectives](#trading-off-objectives)).
- **Units.** The miss is in the target's units: aim at `Quantity(150, 'degC')` and the miss is a temperature difference, with no percentage (°C has no true zero). The target must convert to the objective's units, which may be known only once the search works out a value, as for a property call.
- **How near is met.** Within `display.check_tolerance` of the target (a millionth), as `==` checks are. `tol=` changes it for one call: a number is a fraction of the target (`tol=0.01`), a quantity an amount in the objective's units (`tol=Quantity(0.5, 'kPa')`). For a temperature, give the degrees (`tol=Quantity(1, 'degC')`): a plain number is an error, since 1 % of 20 °C isn't 1 % of the same 293.15 K.
- **Not over the target.** The closest pressure drop that's still under 50 kPa is a limit and `kj.maximize`: `dp <= Quantity(50, 'kPa')`, then `kj.maximize(dp)`.

Design variables, limits, `over=`, `#[plot]` and `#[table]` work as for `kj.maximize`. The plot has the target as a dashed line, and the table a column for the miss.

## Trading off objectives

When two goals pull against each other, no single design is best: a gas turbine's efficiency keeps rising with the pressure ratio, while its net work per kilogram peaks and falls. `kj.tradeoff` finds the designs where neither can get better without the other getting worse, the Pareto front, and leaves the choice to you:

```python
%%kilojoule
r_p = Design(bounds=(2, 30))
eta_th = 1 - r_p**(-0.2857)
w_net = c_p*T_3*eta_th - c_p*T_1*(r_p**0.2857 - 1)
front = kj.tradeoff(maximize=[eta_th, w_net], points=5)  #[plot]
```

> [!example] Output
>
> **Trade-off** between $\eta_{\mathrm{th}}$ (maximized) and $w_{\mathrm{net}}$ (maximized) over ${\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu r_p}}} \in [2.0,\ 30.0]$: each objective optimized alone, then `eta_th` with `w_net` held to each of 3 levels between those optima (the ε-constraint method), each by a grid of 21 points, then Brent's method; 92 points evaluated, 5 on the front.
>
> *The trade-off between eta_th and w_net over r_p: the 5 designs on its front*
>
> | $r_p$ | $\eta_{\mathrm{th}}$ | $w_{\mathrm{net}}$ [kJ/kg] |
> | :--- | --- | --- |
> | 11.3 | 0.5000 | 301.5 |
> | 18.4 | 0.5652 | 289.7 |
> | 22.6 | 0.5895 | 278.0 |
> | 26.3 | 0.6073 | 266.2 |
> | 30.0 | 0.6216 | 254.4 |
>
> - The front reaches the upper end of the range of $r_p$: it may go on outside it
>
> (the plot: $w_{\mathrm{net}}$ against $\eta_{\mathrm{th}}$, the front as a line from the best net work at $r_p = 11.3$ to the best efficiency at $r_p = 30$)

- **Goals.** `maximize=` and `minimize=` each take one quantity or a list; `target=` takes a pair, `(dp, Quantity(50, 'kPa'))`, or a list of pairs, and counts a design's miss. Two goals at least. Write them in the call, not as a list made earlier: the cell works each one out at every design.
- **How it searches.** Over lists alone, every combination is tried and those another beats on every goal are dropped. Over ranges, the ε-constraint method: each goal is optimized alone, then the first goal is optimized with the others held no worse than each of a series of levels between those optima. `points=` sets how many points the front gets (11 by default), counting both ends. With listed values too, this runs for each combination, and the front is drawn from all of them.
- **Three goals or more.** Each goal after the first gets its levels, so `points=5` with three goals is 5² = 25 searches. More than `optimize.max_combinations` is an error. The plot has a panel for each pair of goals.
- **Nothing written back.** No design is chosen, so the design variables stay design variables, and the closing list says they were explored. To use a design from the front, pick it and declare it, or add a limit and run `kj.maximize` on one goal.
- **The `Front`.** `front = kj.tradeoff(...)` gives a table of the front: `front["w_net"]` is a column (a quantity array, or a list for values that aren't numbers), `front[0]` a row as a dict, `len(front)` the number of designs, `front.columns` the names, and `front.to_pandas()` a DataFrame with the units in the column names. A target adds a miss column, `"dp miss"`.

`#[plot]` draws the goals against each other: the front, the other designs evaluated in gray, each goal's best alone, and a dashed line at a target. The front is joined by a line only when it's one curve, two goals over ranges alone. `#[table]` lists every point evaluated, the front's in bold.

## Limits

A `<`, `<=`, `>` or `>=` statement is a limit, as a `==` statement is an equation. With every value known, it's checked and shown with ✓, or with the margin it fails by. With unknowns, it's shown with them highlighted, and it limits every search over the design variables it depends on:

```python
%%kilojoule
temperature[1] = Quantity(500, 'degC')
pressure[1] = Design('kPa', bounds=(2000, 15000))
specific_enthalpy[1] = water.specific_enthalpy(temperature=temperature[1], pressure=pressure[1])
specific_entropy[1] = water.specific_entropy(temperature=temperature[1], pressure=pressure[1])
pressure[2] = Quantity(10, 'kPa')
specific_entropy[2] = specific_entropy[1]
specific_enthalpy[2] = water.specific_enthalpy(pressure=pressure[2], specific_entropy=specific_entropy[2])
quality[2] = water.quality(pressure=pressure[2], specific_entropy=specific_entropy[2])
w_t = specific_enthalpy[1] - specific_enthalpy[2]
quality[2] >= 0.88
kj.maximize(w_t)
```

> [!example] Output (the report)
>
> **Maximized** $w_t$ over ${\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu p_1}}} \in [2000\ \mathrm{kPa},\ 1.5 \times 10^4\ \mathrm{kPa}]$, within the limit on line 11: a grid of 21 points, then SLSQP; 30 points evaluated.
>
> $w_t = 1161.3\ \mathrm{kJ/kg}$, $p_1 = 2922.0\ \mathrm{kPa}$, then the values solved on the way: $h_1$, $s_1$, $s_2$, $h_2$, $x_2 = 0.88$
>
> - the limit `x[2] >= 0.88` (line 11) holds with equality: it sets the optimum

The best design that meets every limit is chosen. If no point tried meets them, nothing is written, and the report says which limit the closest point misses.

## How it searches

**Symbolically first.** When the objective works out to a formula in the design variables, with no property calls, the optimizer finds where its derivative is zero with sympy and compares those points with the ends of the range. Over two or three ranges, it compares where the gradient is zero inside with the same on each edge and face, down to the corners. Each candidate is then worked out the way any trial point is, so the values written back are the model's own. The optimal intercooler pressure comes out this way, in three evaluations:

```python
%%kilojoule
p_x = Design('kPa', bounds=(Quantity(110, 'kPa'), Quantity(1500, 'kPa')))
w_1 = c_p*T_1*((p_x/p_1)**k - 1)
w_2 = c_p*T_1*((p_2/p_x)**k - 1)
w = w_1 + w_2
kj.minimize(w)
```

> [!example] Output
>
> **Minimized** $w$ over ${\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu p_x}}} \in [110\ \mathrm{kPa},\ 1500\ \mathrm{kPa}]$: symbolically, where its derivative is zero and at the ends of the range; 3 points evaluated.
>
> $$w = \frac{2481}{{\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu p_x}}}^{0.2857}} + 80.89\thinspace {\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu p_x}}}^{0.2857} - 603$$
>
> $$\frac{dw}{d{\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu p_x}}}} = -\frac{708.9}{{\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu p_x}}}^{1.2857}} + \frac{23.11}{{\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu p_x}}}^{0.7143}} = 0$$
>
> It's zero at ${\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu p_x}}} = 400.0\ \mathrm{kPa}$. The formula has $w$ in kJ/kg and ${\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu p_x}}}$ in kPa. Compared with the ends of the range, where $w = 354.68\ \mathrm{kJ/kg}$ at ${\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu p_x}}} = 110.0\ \mathrm{kPa}$ and $w = 357.69\ \mathrm{kJ/kg}$ at ${\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu p_x}}} = 1500.0\ \mathrm{kPa}$, it's the smallest.
>
> $w = 293.04\ \mathrm{kJ/kg}$, $p_x = 400.0\ \mathrm{kPa}$

The report shows the work, as a hand solution would: the objective as a formula in the design variable, with the equations it depends on put in and the known values substituted, its derivative set to zero, where that holds (and where it holds outside the range), and the candidates it was compared with. Over two or three ranges, each partial derivative is set to zero. With listed values, it's the best combination's ("With $n = 2$:"). Numbers are shown to 4 significant figures, exponents to 6.

A target is solved the same way: where the objective equals the target, shown as the formula set equal to it, or, if it never does in the range, where the miss is least. A temperature is solved in K or °R, even with a target in °C or °F, so the formula is a power law without an offset: $T_b = \sqrt[4]{81 + 2.502 \times 10^{9}/{\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu \varepsilon}}}} = 293.15\ \mathrm{K}$ for a target of 20 °C.

The numeric search below takes over, with no note, when:

- an equation or the objective calls a function sympy can't follow (a property lookup), or has a corner (an absolute value, a minimum),
- the equations have no single symbolic solution, or the formula is too involved to differentiate in time (`solver.time_limit`, 5 s; a cubic's roots are skipped at once),
- the objective isn't finite everywhere in the range, which a check of the formula across the range finds,
- the symbolic optimum misses a limit: the best within the limits is then found numerically,
- there are more than three ranges.

**Numerically.** At each point tried, the design variables are given trial values, the equations that the objective and the limits need are worked out in order, and the objective is evaluated. An assignment's right side is just evaluated. A group of equations that must be solved together is solved numerically, starting from the last point's solution, as the solver would ([How it solves](solver.md#how-it-solves)).

| Design variables | Search |
| --- | --- |
| Lists only | Every combination of values, up to `optimize.max_combinations` (1000). Past it, differential evolution (below). |
| One range | A grid of `optimize.grid_points` (21) across it, then Brent's method between the best grid point's neighbors. |
| More ranges | A grid with fewer points each (11 for two, 6 for three), then L-BFGS-B from the best grid point. |
| Any ranges, with limits | The grid, then SLSQP with the limits as constraints. |
| Lists and ranges | The search over the ranges for each combination of listed values. |

The grid keeps a second local peak from being taken for the best one. Every method is deterministic, so running the cell again gives the same result.

**Past `optimize.max_combinations`.** `kj.maximize` and `kj.minimize` treat each list's position as a whole number and search the lists and the ranges together with differential evolution (`scipy.optimize.differential_evolution`), seeded so a re-run gives the same design, then search the ranges again for the best combination it found. It's a heuristic: the report says how many combinations it tried, and that a better one may be among the rest. `kj.target` and `kj.tradeoff` stop with an error instead, since a target must be shown to be met by one design only and a front needs every combination.

**`tol=`.** How near the best value counts as the optimum, as for `kj.target`: a number is a fraction of the optimum (`tol=1e-4`), a quantity an amount in the objective's units (`tol=Quantity(0.01, 'kg/m^3')`, a temperature as a difference). The local search stops once the objective changes by less than it, which saves evaluations when each is a slow property call, and designs within it of the best are reported as ties. The report says so: "then Brent's method, to within 0.001 kg/m³". Without it, the search goes as close as it gets, and ties are within `display.check_tolerance`.

**`method=`.** `"auto"` (the default, the `optimize.method` setting) works as above. `"symbolic"` never falls back: with no symbolic optimum, the report says why and nothing is written. `"numeric"` skips the symbolic attempt. `kj.tradeoff` is always numeric.

A point where a property call or an equation fails, such as a state outside a property's range, is skipped. The report counts the skipped points and gives the first one's error.

## The report

The report says what was searched, the best value and the design that gives it, how it was found, and how many points were evaluated. Then it lists the values solved on the way. It warns:

- when a design variable is at the end of its range ("the optimum may be outside it"),
- when a limit holds with equality ("it sets the optimum"),
- when points were skipped,
- when another combination of listed values gives the same value, within the tolerance of a `==` check.

## Plot and table

`#[plot]` and `#[table]` on the call's line show how the objective varies, after the report. Either can be used alone, or both together: `#[plot table]`. After a symbolic search, which evaluates only its candidates, the grid a numeric search starts from is evaluated too, to draw the curve; the report counts those points apart ("3 points evaluated, and 19 more for the plot").

```python
%%kilojoule
T = Design('degC', bounds=(0.01, 10))
rho = water.density(T=T, p=Quantity(1, 'atm'))
kj.maximize(rho)    #[plot table]
```

`#[plot]` draws the objective against one design variable, in the units it was declared in:

- **The curve** goes through every point the search evaluated. The grid's points are dots, and the optimum is a star, with its design in the legend.
- **Listed values.** Over a range and a list, such as `r_p` and `N_reheat = Design(values=[0, 1, 2])`, each listed value gets a curve of its own, against the range. With lists alone, the first design variable listed is the axis, and its values are points. Values that aren't numbers, such as `['steel', 'copper']`, are categories along the axis.
- **Infeasible points.** Points outside a limit are open circles. With one curve, stretches where points miss a limit (red) or couldn't be evaluated (gray) are shaded.
- **What has no plot.** A search over two ranges or more, or one with more than 10 curves, has no plot: the report says so, and `#[table]` lists the points instead.

`#[table]` lists the points evaluated, in order of the design variables' values, with a column for each design variable and one for the objective:

- Every listed value, or combination of values, has a row. Over a range, the grid's points have rows, and so does the optimum, in bold. The local search's other points, which crowd round the optimum, are counted in the caption, not listed.
- The last column says which row is the optimum, which limit a point misses ("misses the limit on line 4"), or why a point couldn't be evaluated.
- The objective's column has enough decimals to tell its values apart near the optimum (999.844 to 999.975 kg/m³, rather than 999.8 to 1000.0).

Both go into the PDF export: the plot as a numbered figure with its caption, and the table as a numbered table.

`#[plot]` and `#[table]` on any other line do nothing, with a warning.

## Values written

The design variables and every value solved on the way are written to the namespace or their table, as the solver writes its values. Later lines and cells use them as ordinary values. The design variables are exact, as choices are, and what's calculated at them has the [uncertainty](uncertainty.md) of the values it's calculated from. They're tagged with the call. Running its cell again, or the cell with the equations, clears them, and the design variables are design variables again before the search runs again.

To compare designs, copy the cell and change the copy: a limit, a range, a price. The copy declares its design variables again, so it uses its own equations and limits, and the first cell's output stays as it was. A note under the copy names the earlier equations and limits it doesn't use. Copy the equations too, not only the declarations. A quantity the first search worked out is a number afterwards, and doesn't change with the copy's design variables: the report warns about one that the copy uses, and an objective that's such a number is an error.

## When it runs

The solver is off by default until kiloJoule 1.0, but a call to `kj.maximize`, `kj.minimize`, `kj.target` or `kj.tradeoff` asks for a search by itself. So it runs whatever `solver.enabled` says, solving only the equations its search needs. `%%kilojoule --no-solve` skips the search, with a note.

In a script, a function or an ordinary cell, give the objective as text or as a function ([In plain Python](#in-plain-python)). Given a quantity there, the call only checks its arguments and warns, since the equations behind the quantity weren't kept.

## In plain Python

Outside `%%kilojoule`, give the objective as text, with its equations and limits after it:

```python
r = kj.Design("mm", bounds=(1, 50))
best = kj.minimize("C", "C = a*r**2 + b/r", "r >= r_min")
best["r"], best.objective
```

or as a function:

```python
def cost(r, L):
    return a*r**2*L + b/r

best = kj.minimize(cost)
```

- A function is called with the values that its arguments' names have where you make the call: here `r` is the design variable, and `L` a value. Arguments with a default keep it. A function is always searched numerically, with a real value of each design variable, so it can hold an `if` or any other Python.
- Text means what it means in `kj.solve` ([Solving equations](solver.md#in-plain-python)), and may be searched symbolically.
- `kj.maximize`, `kj.minimize` and `kj.target("dp", Quantity(50, "kPa"), "dp = ...")` give the values found: `best["r"]`, `best.objective`, and `best.notes` for what the report would warn about. `print(best)` lists them all. `kj.tradeoff("A = ...", minimize=["A", cost])` gives its table, as in a cell.
- A search that finds nothing, and a target that isn't met, give a warning.
- The design found is written to its names, as in a `%%kilojoule` cell. In a function, only `best` has it. To search again with another objective, declare the design variables again first.

## Settings

For a notebook, `kj.setup(..., optimize={"grid_points": 41})`. In `kilojoule.toml` they go in a profile, since they can change results:

```toml
[profiles.me325.optimize]
grid_points = 41
```

| Setting | Default | What it does |
| --- | --- | --- |
| `optimize.method` | `"auto"` | `"auto"`: symbolically where the objective is a formula in the design variables, else numerically; `"symbolic"` or `"numeric"` only. `method=` changes it for one call. |
| `optimize.grid_points` | 21 | Grid points across one range before refining; fewer each for more ranges. |
| `optimize.max_combinations` | 1000 | The most combinations of listed values tried one by one; past it, `kj.maximize` and `kj.minimize` use differential evolution, and the others stop with an error. Also the most searches a trade-off's levels make for three goals or more. |

## Not here yet

