---
title: Solving equations
status: draft
updated: 2026-12-31
---

# Solving equations

A `%%kilojoule` cell can solve its equations for its unknowns. Write what you know in any order. When the equations with unknowns include a set that can be solved, kiloJoule solves it and shows what it combined and the values it found.

The solver is off by default until kiloJoule 1.0. Turn it on for a notebook, or for one cell:

```python
kj.setup("thermo", solver={"enabled": True})
```

```python
%%kilojoule --solve
h = c_p*(T_2 - T_1)
h = Quantity(100, 'kJ/kg')
```

> [!example] Output
>
> $h = c_p\thinspace (T_2 - T_1)$
>
> $h = 100\ \mathrm{kJ/kg}$
>
> **Solved** lines 2 and 3 for $T_2$, symbolically:
> $T_2 = \dfrac{h}{c_p} + T_1 = \dfrac{100\ \mathrm{kJ/kg}}{1.005\ \mathrm{kJ/kg\thinspace K}} + 300\ \mathrm{K} = 126.35\ \mathrm{^\circ C}$

Line 2 has $T_2$ as an unknown. Once line 3 gives the solver what it needs, the solution follows, after the note of which lines it combined ([Where the solution goes](#where-the-solution-goes)).

## Equations

The solver's equations are:

- `lhs == rhs` statements with an unknown: `Qdot_in - Wdot_out - mdot*(specific_enthalpy[2] - specific_enthalpy[1]) == 0`.
- Assignments whose right side uses an unknown: `h = c_p*(T_2 - T_1)` is the equation $h - c_p(T_2 - T_1) = 0$, in $h$ and $T_2$. A table entry works the same way: `h[2] = water.h(T=T[2], x=0)`.
- An assignment of a value to a name that is an unknown from an earlier line. In the example above, line 3 doesn't replace line 2: both are equations, and together they give $T_2$. The report lists every line it combined, so a name reused for something else shows up there.

A [matrix equation](matrices.md#matrix-equations), `K @ d == F`, is solved for the elements of its vectors, and so is one in [index notation](matrices.md#index-notation), `K[i, j]*d[j] == F[i]`.

`#=` lines are shown, never solved. In plain Python, outside `%%kilojoule`, a `==` statement does nothing, and an undefined name raises `NameError`: use [`kj.solve`](#in-plain-python) there.

## When it solves

After each statement, kiloJoule matches the equations to the unknowns and splits them into the smallest groups that can be solved one after another. A group is solved as soon as it has as many equations as unknowns, so later lines use the values it found as ordinary numbers. An equation left over once its unknowns are solved is checked like any `==` statement (✓, or ≠ with the residual).

Equations from earlier cells count too. A cell can leave $T_2$ unknown, with its equation, and a later cell can supply the equation that completes it. The report names an equation by its `eq:` label's number, or else by its line, with its cell when that's another one: "line 2 of cell [4]".

## How it solves

`solver.method` chooses, for a notebook (`kj.setup(..., solver={"method": "numeric"})`) or a cell (`%%kilojoule --solve numeric`):

| Method | What it does |
| --- | --- |
| `"auto"` (default) | Symbolically first, with SymPy, for up to 5 seconds (`solver.time_limit`); numerically if there's no symbolic solution. |
| `"symbolic"` | Symbolically only. A group with no symbolic solution stays unsolved, with a note saying why. |
| `"numeric"` | Numerically only. |

A `#[solve=…]` marker on one of the equations chooses for the group of equations solved with it, whatever the cell's method:

```python
%%kilojoule
h = c_p*(T_2 - T_1)   #[solve=numeric]
h = 100*kJ/kg
```

The marker applies only to that group: other equations in the cell are solved the cell's way. If two equations of one group ask for different methods, the group isn't solved, and the report says which lines ask for which. A marker on a line that isn't an equation for the solver (it has no unknown) is warned about.

`solver.time_limit` is how long, in seconds, SymPy may try before the group is solved numerically (`"auto"`) or left unsolved (`"symbolic"`): `kj.setup(..., solver={"time_limit": 20})`. A hard system can take SymPy a long time; the limit keeps a cell from hanging. The steps of a differential equation's solution have a longer limit of their own, [`solver.steps_time_limit`](#the-steps).

A property call, such as `water.specific_enthalpy(temperature=temperature[2], quality=0)`, can only be solved numerically. The numeric solver evaluates your own lines with trial values for the unknowns, so any function that takes quantities works.

A formula from the library called with an unknown is an expression of it, in the formula's output's units, even through the formula's `sinh`, `log`, `arccosh`, `erf` or Bessel functions:

```python
%%kilojoule --solve
z_max = Unknown('mm', bounds=(D, w))
S_max = kj.formulas.conduction_shape_factor(system='row of buried cylinders', D=D, z=z_max, w=w, L=L)
kj.formulas.shape_factor_heat_rate(S=S_max, k=k, T_1=T_tube, T_2=T_s)/(L*w) == q_pprime_target
```

`S_max` is in m, and the solver finds `z_max`. A formula whose case depends on the unknown's value (a square channel's `W/w` above or below 1.41) can't be written in terms of it: say which case applies with its option.

## More than one solution

kiloJoule never picks a solution without telling you. When a symbolic solution has more than one root, the group stays unsolved and the note lists the roots, unless a guess or bounds pick one:

```python
a = Unknown(guess=1)                     # the root nearest 1
T_s = Unknown('degC', bounds=(0, 100))   # between 0 and 100 °C
```

Roots that are complex numbers are left out, and named when there are no others. [`complex=True`](#complex-solutions) keeps them.

Some unknowns have bounds by default, from their units and names: an absolute temperature, a pressure, a specific volume, a density, a mass, a length, an area, a volume, a time and an amount are positive, and a quality (`x`, `quality[3]`) is between 0 and 1. A root outside them is named in the note. Bounds declared with `Unknown(..., bounds=...)` replace them on both sides, and `None` is no bound on that side: `Unknown('m', bounds=(None, 0))` is a length of zero or less. The `solver.positive_lengths` setting, off, leaves every length free in sign: [the dynamics preset](setup.md#the-dynamics-preset) turns it off, since a coordinate can be negative.

A numeric solution starts from the guess, or a typical value for the unknown's kind (300 K, 1 atm), and tries a few other starting points if that fails. It finds one root, so give a guess where more than one is possible.

## Where the solution goes

The equations stay as you wrote them, in symbols, and the solution follows the note that says which lines gave it:

```python
%%kilojoule
h = c_p*(T_2 - T_1)
h = Quantity(100, 'kJ/kg')
```

> [!example] Output
>
> $h = c_p\thinspace (T_2 - T_1)$
>
> $h = 100\ \mathrm{kJ/kg}$
>
> **Solved** lines 2 and 3 for $T_2$, symbolically:
> $T_2 = \dfrac{h}{c_p} + T_1 = \dfrac{100\ \mathrm{kJ/kg}}{1.005\ \mathrm{kJ/kg\thinspace K}} + 300\ \mathrm{K} = 126.35\ \mathrm{^\circ C}$

**The solution.** An unknown solved symbolically is written alone on the left: equal to an expression of the names its equations use, then that expression with their values, then its value. The equations it came from aren't drawn again.

- The expression is worked out from the equations as written, with every name a symbol, and it's written only if it gives the solver's value with the known values put in. Where an equation has more than one root, it's the root the solver chose.
- Some solutions can't be written this way: unknowns solved numerically, a group of more than three unknowns, a cubic or higher equation with the unknown in more than one term (radiation with convection, a quartic in the temperature), a matrix equation, or an equation with the unknown inside a property lookup or a formula from the library. The report then gives the values, and [checks each of those equations](#the-check) with them. A differential equation has [its own steps](#the-steps).
- A value an equation gives outright, as in `q == Quantity(100, 'kJ/kg')`, is shown as its value alone.
- When one statement lets the solver find several groups of unknowns, each group's solution follows its own note.

**The lines above it.** An unknown is gray with an orange dot while there's still a value to find. Once the solver finds it, it's black with no dot wherever the cell shows it: in the equations, in the line that declares it, and in the list of what's left. So a dot always means something still to solve. With `styles.mark_resolved` on, a found value has a check mark under it instead ([Styles by role](styles.md#marking-found-values)).

- In a line where some unknowns are solved and others aren't, only the others keep their marks.
- A line in an earlier cell loses its marks too, in that cell's output, which is updated where it is. If the values are cleared again, because a cell whose equations gave them runs again, the marks come back.
- The later cell's report names an earlier cell's line ("line 2 of cell [4]").
- The optimizer's lines follow its report the same way ([Optimizing a design](optimizer.md)). A design variable keeps its blue diamond where it's declared.

A line drawn with values has the values its other names had when it ran. If a later line gives `c_p` a new value, an earlier line that read `c_p` is still drawn with the old one, which is also the one its equation was solved with. Drawing it doesn't run its assignment again: a solved value stays the one the solver found, with where it came from.

### The check

An equation whose solution isn't written out is drawn again after the report with the values found, and so is each condition of a differential equation. A note says what they are:

> [!example] Output
>
> **Checked** lines 5 and 6 by putting the solution back in. Each side is worked out by itself, and ✓ means they agree:
>
> $T(r_i) = T_i$, so $T(11.1\ \mathrm{mm}) = 60\ \mathrm{^\circ C}$, and $60.0\ \mathrm{^\circ C} = 60\ \mathrm{^\circ C}$ ✓

- The explanation is given once in a cell. Another solution's check in it says "**Checked** line 8 the same way".
- A side that doesn't agree has ≠ and the residual, and the note says what ≠ means.
- A calculation has nothing to compare its value with, so its note is "**Worked out** line 3 with the solution".
- A line that [the unknowns were fitted to](#fitting-unknowns-to-measurements) holds nearly, not exactly, so its note is "**Compared** line 6 with the solution", and says that how far apart its sides are follows the ≈.
- After the optimizer's report, a limit's note says that ✓ means the limit is met.
- A line whose check isn't shown (`#[hide]`, `#[show=s]`) has no note, and neither has a line drawn [in place](#in-place).

### In place

`solver.solved_lines` chooses where a solved line is drawn:

| Setting | What it does |
| --- | --- |
| `"in report"` (default) | The line stays in symbols where it is, and the solution follows the note, as above. |
| `"in place"` | The line is drawn again where it is, with the values, and the report gives the unknowns' values alone. |

```python
kj.setup("thermo", solver={"enabled": True, "solved_lines": "in place"})
```

> [!example] Output
>
> $h = c_p\thinspace (T_2 - T_1) = 1.005\ \mathrm{kJ/kg\thinspace K}\thinspace (399.5\ \mathrm{K} - 300\ \mathrm{K}) = 100\ \mathrm{kJ/kg}$
>
> $h = 100\ \mathrm{kJ/kg}$
>
> **Solved** lines 2 and 3 for $T_2$, symbolically:
> $T_2 = 126.35\ \mathrm{^\circ C}$

A line is drawn again once every one of its unknowns has a value, as the cell would have shown it had they been known. One with an unknown left stays as it was, marks and all, and so do a differential equation and the line that declares an unknown. A line in an earlier cell is drawn again in that cell's output, which ends with a note saying which cell's solve did it:

> **Drawn again** with values solved in cell [5]: line 2

The values, the checks (✓) and what a rubric item shows are the same either way.

> [!note] Editors
>
> Updating an earlier output uses Jupyter's display updates, which VS Code and JupyterLab support. An editor that doesn't support them leaves the earlier output as it was first shown; the later cell's report still says what was solved.

## Solved values

A solved value is an ordinary value: it goes into the notebook's namespace, or into its table (`temperature[2]`), so plain cells, plots and `kj.Summary()` see it. Where later lines use it, it looks like any other value; with `styles.mark_resolved` on, it has a check mark under it ([Styles by role](styles.md#marking-found-values)).

kiloJoule keeps where each value came from: the equations, and so the cells. Running one of those cells again clears the value first, so the cell shows it as an unknown again and solves it again. A re-run gives the same output as the first run: an unknown an earlier cell declared or used still has the units, guess and bounds that cell gave it. When the value also took equations from another cell, the cleared cell says so: run that cell again to solve it.

kiloJoule recognizes a cell that runs again by the ID VS Code and JupyterLab send with it. CoCalc sends none, so there a cell is recognized by its statements: if you edit every statement of a cell, its old solved values stay until `kj.setup()` runs.

`kj.setup()` clears every solved value, so a notebook run from the top starts clean.

### Solving again in another cell

To solve a changed copy of a cell further down the notebook, keep its declarations in the copy. A cell that declares an unknown again starts it over: the equations and limits that gave it a value are no longer used, and neither are an earlier cell's equations whose unknowns have all been started over. The copy uses its own.

```python
%%kilojoule --solve
T = Unknown("K")
Q = C*T
Q = Q_max - b*T
```

A second cell with the same lines and another `Q_max` gives its own $T$ and $Q$, and the first cell's output keeps the values it found. The names hold the values of the cell that ran last. The report of the second cell names the equations it no longer uses: "**Set aside:** lines 3 and 4 of cell [2] are not used any more, because $T$ is declared again."

Equations from an earlier cell still count when only some of their unknowns are declared again. Declaring an unknown that an earlier cell used without declaring it gives it units, a guess or bounds, and that cell's equations stay in use.

## Differential equations

An unknown can be a function of an independent variable. Declare the variable with `kj.Variable(units)` and the function with `Unknown(units, of=...)`, then write its differential equation and its conditions as equations:

```python
%%kilojoule
t = kj.Variable("min")
T = Unknown("degC", of=t)
m*c_p*kj.d(T)/kj.d(t) == -UA*(T - T_inf)
T(t_0) == T_0
```

- `kj.d(T)/kj.d(t)` is the derivative dT/dt, and `kj.d(T, 2)/kj.d(t)**2` the second derivative. They're shown with an upright d, as on `#=` lines. `d(T)/d(t)` is the same, [without the `kj.`](#the-derivative-d). Of a whole equation, on a line of its own, `kj.d(2*s_A + s_B == l)/kj.d(t)` gives the equation between the rates ([Particles tied together](dynamics.md#particles-tied-together)).
- `T(t_0)` is the function's value at a point. The point is a value of the variable, with its units.
- `kj.at(kj.d(T)/kj.d(x), x=L)` is a derivative at a point, for a condition such as an insulated end: `kj.at(kj.d(T)/kj.d(x), x=L) == 0`. `kj.at` takes any expression of the function: the center of a cylinder, where the equation has $1/r$, takes `kj.at(r*kj.d(T)/kj.d(r), r=0) == 0` (no heat crosses r = 0). The point is put in after the solution, so `r*dT/dr` at r = 0 isn't 0 before T is known.
- A bare 0 on one side of an equation has the other side's units: `k*kj.d(T, 2)/kj.d(x)**2 + qdot == 0`. It doesn't set a function's units (see [Functions and variables from calls](#functions-and-variables-from-calls)). In a check row, a side that agrees with an exact 0 is shown as 0, not as float noise.

A differential equation of order n needs n conditions. Each condition is a line with its own number in the report. Conditions can be at one point (an initial-value problem) or at several points (a boundary-value problem, such as a fin with its base temperature and an insulated tip). An unknown in the differential equation, such as `UA` above when it isn't known, takes one more condition: `T(t_1) == T_1` gives it.

The solver works on the function the same way it works on other unknowns. With method `auto` it tries SymPy's `dsolve` first and then uses the conditions to find the constants. `dsolve` gets the equation with each number a symbol, which is much faster than with the numbers themselves, then the numbers go back into its solution; if that gives complex exponentials (an oscillation), it solves again with the numbers, for the real form. A function declared with `complex=True` keeps the exponentials ([Complex solutions](#complex-solutions)). The order counts derivatives of products, so `kj.d(r*kj.d(T)/kj.d(r))/kj.d(r)` is second order and takes two conditions. If that fails, it solves numerically by shooting: it integrates from the point of the first condition and adjusts the values there until every condition holds.

The report gives the solution. A symbolic solution is shown in closed form, in the units the function is shown in, along with the variable's units:

$$T(t) = \left( 20.0 + 65.0\thinspace e^{-0.049214\thinspace t} \right)\ \mathrm{°C} \quad (t \text{ in min})$$

A numeric solution is reported as "solved numerically, from t = 0 min".

The solved function is an ordinary function in the namespace:

- `T(t_2)` gives its value at a point, and `T(times)` gives an array of values, for a plot.
- `kj.d(T)/kj.d(t)` and `kj.at(...)` work on it too.
- Equations that use it are solved after it: `T(t_drink) == T_drink` gives `t_drink`.
- A numeric solution is integrated only as far as it's used, in either direction from its starting point, and the result is kept. Evaluating it further away extends it.
- In arithmetic it's a function too: `q = UA*(T - T_inf)` is a function of t, shown in closed form, so a line reads the same before and after T is solved. A function built on a numeric solution is shown as "a function of t, from a numeric solution".

The differential equation and its conditions stay in symbols, and the report gives the solution, then [checks each condition](#the-check) with it.

### The steps

A differential equation solved symbolically is reported with the steps of its solution, written with the notebook's names, before the closed form with the numbers. The cell above gives:

> [!example] Output
>
> **Solved** lines 4 and 5 for $T$, symbolically:
>
> $$
> \begin{gathered}
>   \begin{aligned}
>     \int \frac{\mathrm{d}T}{T - T_\infty} &= -\int \frac{UA}{m\thinspace c_p}\thinspace\mathrm{d}t \qquad \text{(separating the variables)} \\
>     &= -\frac{UA}{m\thinspace c_p} \int \mathrm{d}t \qquad \text{(moving the constants out of the integral)}
>   \end{aligned} \\
>   \ln\left(T - T_\infty\right) = -\frac{UA\thinspace t}{m\thinspace c_p} + C \qquad \text{(integrating)} \\
>   T(t) = C_1\thinspace e^{-\frac{UA\thinspace t}{m\thinspace c_p}} + T_\infty \qquad \text{(general solution)} \\
>   T(t_0) = T_0 \qquad \text{(initial condition: known temperature, line 5)} \\
>   C_1 + T_\infty = T_0 \qquad \text{(from the general solution)} \\
>   C_1 = T_0 - T_\infty \qquad \text{(solving for the constant)} \\
>   \begin{aligned}
>     T(t) &= \left(T_0 - T_\infty\right) e^{-\frac{UA\thinspace t}{m\thinspace c_p}} + T_\infty \qquad \text{(putting the constant in)} \\
>     &= \left( 20.0 + 65.0\thinspace e^{-0.049214\thinspace t} \right)\ \mathrm{{}^{\circ}C} \quad \left( t\ \text{in}\ \mathrm{min} \right)
>   \end{aligned}
> \end{gathered}
> $$

Each step is centered on a line of its own. Rows are lined up at their equals signs only where they go on from one another, as the integral and its constants do above, or give several unknowns at once, such as $C_1$ and $C_2$.

The steps are, in order:

- **How the equation is solved**, where it's one of three kinds. An equation with the function only inside derivatives, such as `k*kj.d(T, 2)/kj.d(x)**2 + qdot == 0` or `kj.d(r*kj.d(T)/kj.d(r))/kj.d(r)`, is integrated as it stands: each integration has a row with the integral, its constants in front, and a row with what it comes to and a new constant. A first-order equation whose variables separate is shown separated, then with the constants in front of the integrals, then integrated. A second-order equation with constant coefficients (a fin) gets its characteristic equation and its roots. Any other equation starts at its general solution.
- **The general solution**, with the constants $C_1$, $C_2$.
- **Each condition**, as it's written, with a few words on [what it says](#what-a-condition-says) and its line or its `eq:` number. The row after it has the general solution put in.
- **The constants**, and any unknown the conditions give with them. A constant its condition gives outright ($C_1 = 0$) isn't written twice, and the row that solves for the rest says "the other constant".
- **The solution** with the constants put in. An unknown found with the constants, such as `UA` from a second condition, keeps its name here, and its own row gives its expression.
- **The closed form with the numbers**, as before, in the units the function is shown in.

How to read them:

- Each name stands for its value in base SI units, so no conversion factor appears and a row holds in any consistent set of units. A temperature given in °C stands for its absolute temperature.
- A point that is 0, such as `t_0` above, is written as 0 once the general solution is put into its condition. A point that isn't 0 keeps its name: with `t_0` at 5 min the solution has $e^{-UA\thinspace (t - t_0)/(m\thinspace c_p)}$.
- The names are in the styles they have elsewhere in the cell.
- A system gets each function's general solution, the conditions, the constants and each function's solution, with no rows on how the system is solved. A function with no derivative (`q = UA*(T - T_inf)`) is written out in the differential equation first, in a row marked "substituting", and its own solution follows T's ("putting the solution into its equation").

A value typed into an equation has no name, so the steps show it with its units: `T(Quantity(0, "min")) == Quantity(88, "degC")` gives $C_1 = 88\ \mathrm{{}^{\circ}C} - T_\infty$.

The steps are worked out again from the equations as written, apart from the solve itself, and checked against the solver's solution with the values put in. When they can't be written, or don't give that solution, the report has the closed form alone, as it had before. That happens for a numeric solution, an equation with a property lookup or a library formula in it, and a notebook name that reads as one of the steps' own (`C`, `C1`, `lambda`).

Steps that take too long are left out too, and the report says so: "**Solved** lines 4 and 5 for $T$, symbolically (its steps took longer than 30 s and are left out)". `solver.steps_time_limit` is how long the steps of each solution may take, in seconds, 30 to start with: `kj.setup(..., solver={"steps_time_limit": 45})`. Most take a few seconds, and longer on a busy computer, so running the cell again can be enough. When a notebook is checked for a grade, a cell is stopped after 60 s unless the grading folder's [`timeout`](grading.md) is longer, so keep the limit below that.

A solution can also be too long to read. A formula wider than a page is written as one fraction. If it's still too wide, it's left out, and the report says "steps wider than a page are left out". A name for a group of symbols keeps the steps short. A fin's equation written with $m = \sqrt{h\thinspace P/(k\thinspace A_c)}$ shows every step:

```python
m = sqrt(h*P/(k*A_c)).to("1/m")
kj.d(T, 2)/kj.d(x)**2 == m**2*(T - T_inf)
```

Written as `k*A_c*kj.d(T, 2)/kj.d(x)**2 == h*P*(T - T_inf)`, with convection at the tip, the same fin has $\sqrt{h\thinspace P/(k\thinspace A_c)}$ in every exponent, and its solution is left out.

The steps are the symbolic stage shown in detail, the `S` of the show letters ([Stages in detail](calculations.md#stages-in-detail)), which the `display.show` setting has as a capital. A lowercase `s` leaves them out and the report then gives the closed form alone:

```python
%%kilojoule --solve
m*c_p*kj.d(T)/kj.d(t) == -UA*(T - T_inf)   #[show=s]
T(t_0) == T_0
```

- On one line, as above, it leaves out the steps of the equations solved with that line.
- `%%kilojoule --show sNr` leaves them out for a cell, and `kj.setup(..., display={"show": "sNr"})` for a notebook. A line's `#[show=S]` then puts its own back.

### What a condition says

The words beside a condition say what kind it is, where it holds, and what it sets there:

| Condition | Words |
| --- | --- |
| `T(t_0) == T_0` | initial condition: known temperature |
| `kj.at(kj.d(y)/kj.d(t), t=t_0) == 0` | initial condition: zero velocity |
| `T(L) == T_L` | boundary condition at $x = L$: known temperature |
| `kj.at(kj.d(T)/kj.d(x), x=x_0) == 0` | boundary condition at $x = x_0$: zero gradient |
| `-k*kj.at(kj.d(T)/kj.d(x), x=x_0) == q_w` | boundary condition at $x = x_0$: known heat flux |
| `-k*kj.at(kj.d(T)/kj.d(x), x=L) == h*(T(L) - T_inf)` | boundary condition at $x = L$: convection |
| the same with a heat flux added, `… - q_solar` | boundary condition at $x = L$: surface energy balance |
| `u(H) == U` | boundary condition at $y = H$: known velocity |
| `T(t_1) == T_1`, with `UA` unknown | condition at $t = t_1$: known temperature, which gives $UA$ |
| `Q == kj.Integral(q, (t, t_0, t_1))` | integral condition |

They come from the units and the form of the equation:

- A function of time has initial conditions, those at its first point, and a function of a length has boundary conditions. For a variable with no units, conditions at two or more points are boundary conditions. Anything else is a "condition at" its point.
- A value or a derivative is named by its units, where they say what it is. Where units have more than one meaning, the function's name decides: in Pa, `p` is a pressure and `tau` a shear stress. Otherwise it's a "known value", a "known gradient" or a "known rate of change".
- A flux that goes as the difference in temperature is "convection" for a coefficient named `h`, such as `h` or `h_inf`, and "radiation" for `h_rad`. With any other name it's a "surface energy balance", because conduction through another layer, `(T(L) - T_2)/R`, has the same form.
- A form that isn't in the table, such as a slip velocity, only says where the condition is.

The units can't tell an insulated face from a plane of symmetry, or a wall from a free surface. Say it yourself with a marker, and your words go in place of these:

```python
%%kilojoule --solve
k*kj.d(T, 2)/kj.d(x)**2 + qdot == 0
kj.at(kj.d(T)/kj.d(x), x=x_0) == 0                    #[condition="symmetry about the midplane"]
-k*kj.at(kj.d(T)/kj.d(x), x=L) == h*(T(L) - T_inf)    #[condition="cooled by air at $T_\infty$"]
```

The line for the first is then $\left.\dfrac{\mathrm{d}T}{\mathrm{d}x}\right|_ {x=x_0} = 0$ (symmetry about the midplane, line 3). The words are plain text, with math between dollar signs. They're shown in the steps only, so a report without the steps, such as a numerical solution's, doesn't have them.

### Systems

Several unknown functions of one variable whose differential equations hold each other are solved together, as a system. Write one differential equation for each function:

```python
%%kilojoule
t = kj.Variable("min")
T_1 = Unknown("degC", of=t)
T_2 = Unknown("degC", of=t)
kj.d(T_1)/kj.d(t) == -k*(T_1 - T_2)
kj.d(T_2)/kj.d(t) == k*(T_1 - T_2)
T_1(t_0) == T_10
T_2(t_0) == T_20
```

The system needs a condition for each order of each function: here one each. Until it has an equation for each function, it waits. More equations than functions, or an equation with no derivative of a function in it (`T_2 == T_1 - dT`), is reported as not solved. The report gives each function's closed form, or says it was solved numerically.

#### Written with vectors

A system can be written as one equation of vectors. Make a vector of the functions and use it as you would use them:

```python
%%kilojoule
t = kj.Variable("min")
T_1 = Unknown("degC", of=t)
T_2 = Unknown("degC", of=t)
Theta = kj.vector([T_1, T_2])
A = kj.matrix([[-k, k], [k, -k]])
kj.d(Theta)/kj.d(t) == A @ Theta
T_1(t_0) == T_10
T_2(t_0) == T_20
```

- `Theta` is a name for the two functions, not another unknown. The equation is solved as the two equations above, and the report gives each function.
- `kj.d(Theta)/kj.d(t)` is the vector of the elements' derivatives.
- The elements can have units of their own, and they can be expressions of the functions: `kj.vector([x, kj.d(x)/kj.d(t)])` is a position and its velocity, for a second-order equation written as two of the first order.
- `kj.at(Theta, t=t_0) == kj.vector([T_10, T_20])` is a condition for each function, on one line.
- Once the functions are solved, `Theta` is the vector of their solutions: `kj.at(Theta, t=t_1)` is its value at a point.
- The uncertainty of the matrix's elements is followed, as it is in the equations written out.

The steps aren't shown for an equation written with vectors, and the report says so. Write an equation for each function to see them.

Each function needs its own name and `of=`. The derivative of a vector of plain unknowns, such as `Unknown("K", size=2)` or a name nothing declares, is an error that says how to declare the functions. So is `kj.d(x)/kj.d(t)` when `x` was declared without `of=`: taken as a number, its derivative would be 0, and the equation would be solved as if the derivative weren't in it.

### Equations with no derivative

A name given an expression of unknown functions is an unknown function too, of the same variable, with no declaration:

```python
%%kilojoule
t = kj.Variable("min")
T = Unknown("degC", of=t)
q = UA*(T - T_inf)
m*c_p*kj.d(T)/kj.d(t) == -q
T(t_0) == T_0
```

Here q is a function of t, solved with T: q(t) = 78.0 e^(−0.049214 t) W. An equation of unknown functions with no derivative in it, such as `q = ...` above or `T_2 == T_1 - dT`, is solved for the function that has no derivative anywhere. SymPy rearranges it and puts it into the differential equations, which are then solved as before, and the function follows from their solution. It needs one such equation for each function that has no derivative. When SymPy can't rearrange it, or it has more than one solution (`y**2 == z`), the report says so.

### Functions and variables from calls

A call of a name that isn't defined makes it an unknown function, and a name in the call that isn't defined becomes its variable. Nothing has to be declared:

```python
%%kilojoule
m*c_p*kj.d(T)/kj.d(t) == -UA*(T - T_inf)
T(t=t_0) == T_0
```

- `T(t)` makes t an independent variable and T an unknown function of it. `T(t)` is T itself, so `q = UA*(T(t) - T_inf)` and `q = UA*(T - T_inf)` are the same.
- `kj.d(T)/kj.d(t)` makes them too.
- A keyword gives a point: `q(r=R_o)` makes r a variable and q a function of r, and it is q at r = R_o. It's shown as $q(R_o)$.
- Once T is a function, `T(t_0)` and `T(t=t_0)` are both its value at a point. Before T exists, `T(t_0)` is an error: it doesn't say what T's variable is called. Write `T(t=t_0)` or `T(t)` instead.

A variable takes the units of the first value the cell gives it with units (`t_0` above, in min). If the cell gives none, it takes its `solver.variables` setting: t in s, and x, y, z and r in m, unless a profile says otherwise ([below](#variables-without-a-declaration)).

A function takes the units its name gives (T in K, shown in °C, as `temperature[2]` does) when they fit the first equation it's in. Otherwise it takes that equation's units: `q(r=R_o) == h*(T_s - T_inf)` gives q in W/m², not the processes table's kJ/kg. A function whose name gives no units (θ) also takes the equation's.

`from kilojoule.symbols import *` makes T, x, q and other short names table columns. A call form makes the name a function or a variable instead, as `T = Unknown("degC", of=t)` would, and the cell's list says so. A variable keeps its column: after `T(x)`, `x` is the position and `x[2]` is still state 2's quality. A function doesn't, and `temperature[2]` then gives an error that explains it. To keep the column, use another name for the function, such as `T_w(t)`.

A function of two variables is made the same way: `T(t, x)`. `T(t=0, x=x)` and `T(t, x=0)` are its values where one of them is given, shown as $T(0, x)$ and $T(t, 0)$. See [Partial differential equations](#partial-differential-equations).

### Variables without a declaration

Time and position are what most functions depend on, so five names can be independent variables with no declaration: `t` in s, and `x`, `y`, `z` and `r` in m. Use one the way a variable is used, and it is one:

```python
%%kilojoule
g_0 = Quantity(9.81, "m/s^2")
h = g_0*t**2/2
V = d(h)/d(t)
```

Here `d(h)/d(t)` says that $t$ is a variable, so $h$ is a function of it, and $V = g_0 t$. Three things say so:

| The cell has | The variable |
| --- | --- |
| a derivative, `d(h)/d(t)` | what it's taken with respect to |
| an integral, `kj.Integral(f, (x, a, b))` | what it's over, in the units of its limits |
| an unknown function, `Unknown("K", of=t)` | what it's a function of |

The cell's list names each variable made this way, with its units. The line that says so can be in a later cell than the one that first has the name: in the example, `h` could be in one cell and `V` in the next.

**Anywhere else, the name is what it always was:**

- With a value (`t = Quantity(3, "s")`), it's that value.
- With none, it's an unknown. A value you forgot to give is still reported, and an equation can be solved for it, even if an earlier cell used the name as a variable. Under the [dynamics preset](setup.md#the-dynamics-preset), `x == v_0*t_f` finds the distance $x$.
- Where the name is a table's column, as `x` (quality) is under most presets, it's still the column. Under the dynamics preset the column `t` is a time too, so there `s = v_0*t` takes `t` as the variable, and `t["A"]` is the time at A.

The names and their units are the `solver.variables` setting. A course's profile can change a unit or add a name:

```toml
[profiles.me325.solver.variables]
t = "min"
xi = "mm"
```

For any other name, or other units in one notebook, declare the variable: `t = kj.Variable("min")`.

### The derivative d

`d` is `kj.d`, so a derivative can be written as it's read: `d(T)/d(t)`, and `d(T, 2)/d(x)**2` for a second derivative. In a `%%kilojoule` cell only `d(...)`, with parentheses, is the derivative. `d` by itself is a name like any other, such as a diameter:

```python
%%kilojoule
d = Quantity(25, "mm")
A = pi*d**2/4
V = d(h)/d(t)
```

In an ordinary Python cell a name has one meaning at a time: after `d = Quantity(25, "mm")`, write `kj.d(...)` there. A function of your own named `d` is used instead of the derivative.

> [!note] Not solved yet
>
> Conditions that tie two separate systems together, an equation with no derivative that SymPy can't rearrange (solving it numerically at each step is planned), an equation with no derivative between functions that have derivatives, a system whose equation uses another function's value at a point, and an integral equation, where an equation for the unknown function has it inside an integral ([below](#integral-equations)).

### Partial differential equations

A function of two variables, `T(t, x)`, has partial derivatives, $\partial T/\partial t$. The solver finds it for three kinds of equation:

- **First order in one variable and second in the other:** conduction that changes with time, diffusion, or heating along a pipe, where the distance down the pipe takes the place of time.
- **Second order in both,** a [steady field](#steady-fields): conduction in two directions, or the velocity in a duct.
- **First order in one variable and second in two others,** a [field that changes with time](#fields-that-change-with-time): conduction in the cross section of a bar as it cools, or in a short cylinder.

A wall, a cylinder or a sphere, solid or hollow, a thick solid or a rectangle with constant properties has an [exact solution](#exact-solutions-and-their-steps), which the report derives step by step. So does a bar or a short cylinder that changes with time, where its sides are insulated or all at, or losing heat to, one temperature: it's [the product of two of them](#the-product-of-two-solutions). The others are solved numerically.

A concrete wall 10 cm thick, at 200 °C and insulated on one side, cools in air:

```python
%%kilojoule --solve
k = Quantity(1.4, 'W/m/K')
rho = Quantity(2300, 'kg/m^3')
c_p = Quantity(880, 'J/kg/K')
h = Quantity(25, 'W/m^2/K')
L = Quantity(10, 'cm')
T_i = Quantity(200, 'degC')
T_inf = Quantity(20, 'degC')
t_0 = Quantity(0, 's')
t_1 = Quantity(2, 'hr')
x_0 = Quantity(0, 'm')

rho*c_p*kj.d(T(t, x))/kj.d(t) == k*kj.d(T, 2)/kj.d(x)**2
T(t=t_0, x=x) == T_i
kj.at(kj.d(T)/kj.d(x), x=x_0) == 0
kj.at(-k*kj.d(T)/kj.d(x), x=L) == h*(T(t, x=L) - T_inf)

T_c = T(t=t_1, x=x_0)
```

The center is at 142.4 °C after 2 hours. The calls make T, t and x here. They can be declared too, with `T = Unknown("degC", of=(t, x))`.

An equation that changes with time needs three conditions:

- **The start:** the function where the first variable starts, for every value of the second. `x=x` means every x. The right side can depend on x: `T(t=t_0, x=x) == T_i + a*x`.
- **One at each end** of the second variable, for every value of the first: the function there, `T(t, x=L) == T_s`, or its slope. A slope can depend on the function there, as for convection above or for radiation. Either can change with time: `T(t, x=x_0) == T_m + dT*kj.sin(2*np.pi*t/tau)`.

The conditions also say where the range starts and ends. A thick solid has no other end: `T(t, x=np.inf) == T_i` says that far below the surface it stays as it was. While there are fewer than three, the **Unknowns** list says what's missing.

The equation's terms can depend on the function, on time and on place:

| For | Write |
| --- | --- |
| a conductivity that changes with temperature | `kj.d(k*(1 + b*(T - T_o))*kj.d(T)/kj.d(x))/kj.d(x)` |
| a cylinder | `k*kj.d(r*kj.d(T)/kj.d(r))/kj.d(r)/r` |
| a sphere | `k*kj.d(r**2*kj.d(T)/kj.d(r))/kj.d(r)/r**2` |
| heat generated inside | `... + qdot` |
| the heat flux as a function of its own | `q = -k*kj.d(T)/kj.d(x)`, then `-kj.d(q)/kj.d(x)` in the equation |

At the center of a cylinder or a sphere the slope is 0: `kj.at(kj.d(T)/kj.d(r), r=r_0) == 0`, or `kj.at(r*kj.d(T)/kj.d(r), r=r_0) == 0`.

#### Exact solutions and their steps

The report for the wall above starts with how it was solved, and then has the steps:

> **Solved** lines 13, 14, 15 and 16 for $T$, symbolically (a series, whose first term alone is good to 1% from $t$ = $3.47\times 10^{3}$ s on):
>
> $\alpha = \dfrac{k}{\rho\thinspace c_p}$ (diffusivity)
>
> $\theta(t, x) = T - T_\infty$ (measured from the steady solution)
>
> $\dfrac{\partial \theta}{\partial t} = \alpha \dfrac{\partial^2 \theta}{\partial x^2}$ (substituting)
>
> $\theta(t, x) = G(t)\thinspace X(x)$ (separating the variables)
>
> $\dfrac{1}{\alpha\thinspace G} \dfrac{\mathrm{d}G}{\mathrm{d}t} = \dfrac{1}{X} \dfrac{\mathrm{d}^2X}{\mathrm{d}x^2} = -\lambda^2$ (one side has only $t$ and the other only $x$: both are constant)
>
> …
>
> $\lambda_n \tan\left(\lambda_n L\right) = \dfrac{h}{k},\quad n = 1, 2, \ldots$ (its roots are $\lambda_n$)
>
> …
>
> $T(t, x) = T_\infty + \left(T_i - T_\infty\right) \displaystyle\sum_{n=1}^{\infty} \frac{4 \sin\left(\lambda_n L\right)}{2 \lambda_n L + \sin\left(2 \lambda_n L\right)}\thinspace e^{-\alpha \lambda_n^2 t} \cos\left(\lambda_n x\right)$ (putting the coefficient in)
>
> $T(t, x) = 20.0 + 210.38\thinspace e^{-7.5162 \cdot 10^{-5} t} \cos\left(10.424 x\right) - 39.978\thinspace e^{-0.00089737 t} \cos\left(36.019 x\right) + \cdots \quad (T \text{ in °C}, t \text{ in s}, x \text{ in m})$

The last row has the first two terms with their numbers. Every value the cell works out from `T` uses as many terms as it needs, not those two.

An equation has an exact solution here when it's linear and its coefficients, its source and the values at its ends are constants:

| What | Where |
| --- | --- |
| a wall | between any two ends: a known temperature, a known flux, an insulated face or convection |
| a solid cylinder or a sphere | from its center to its surface, with any of those |
| a hollow cylinder or sphere, such as a pipe's wall | from its inner radius to its outer one, with any of those at each |
| a source that's the same everywhere, `... + qdot` | in any of the above |
| a start that depends on place, `T(t=t_0, x=x) == T_i + a*x` | in any of the above |
| a thick solid, with `T(t, x=np.inf) == T_i` or a zero slope there | below a surface with a known temperature, a known flux or convection; it starts at one temperature and has no source |

The first four are series, and the last is in terms of $\operatorname{erf}$. How deep does the frost go in 60 days, in soil at 12 °C whose surface falls to −8 °C?

```python
%%kilojoule --solve
alpha = Quantity(5e-7, 'm^2/s')
T_i = Quantity(12, 'degC')
T_s = Quantity(-8, 'degC')
t_0 = Quantity(0, 's')
x_0 = Quantity(0, 'm')

kj.d(T(t, x))/kj.d(t) == alpha*kj.d(T, 2)/kj.d(x)**2
T(t=t_0, x=x) == T_i
T(t, x=x_0) == T_s
T(t, x=np.inf) == T_i

x_f = Unknown('m')
T(t=Quantity(60, 'day'), x=x_f) == Quantity(0, 'degC')
```

The steps put $\eta = x/\left(2\sqrt{\alpha\thinspace t}\right)$ in place of $x$ and $t$, which leaves an ordinary differential equation, and end at

> $T(t, x) = T_s + \left(T_i - T_s\right) \operatorname{erf}\left(\dfrac{x}{2\sqrt{\alpha\thinspace t}}\right)$ (putting the constants in)

The frost goes 1.19 m deep.

How the steps are written:

- The names are the notebook's own. The diffusivity gets a row of its own when the equation has $\rho$, $c_p$ and $k$: as $\alpha$, or as $a$ if the notebook's `alpha` is something else. A name the steps need that the notebook has a value for, such as `n` or `C`, is replaced by another.
- $\theta$ is measured from the steady solution, so that its conditions have nothing on the right side. Where heat is supplied and has no way out there's no steady solution, and it's measured from one that keeps its shape as it warms.
- Where both ends have convection, the function of $x$ has two terms, and the sums have it by its name, $X_n(x)$.
- A hollow cylinder's function of $r$ keeps both Bessel functions, $J_0$ and $Y_0$, in the ratio that the condition at the inner radius gives, and the condition at the outer radius leaves an equation whose roots are the $\lambda_n$. A hollow sphere's is written from its inner radius, $\sin\left(\lambda\thinspace (r - r_i)\right)/r$, as a wall's is from its first face. For both, the steady solution has $\ln r$ or $1/r$ in it, with its two constants under names of their own, and each coefficient is left as its two integrals: worked out, they'd be wider than the page.
- They're checked against the solver's own values before they're shown, like [those of an ordinary differential equation](#the-steps), and `#[show=s]` leaves them out the same way.

`%%kilojoule --solve numeric`, or `#[solve=numeric]` on one of the equations, solves the same equations numerically, to compare the two. With `symbolic`, an equation with no exact solution stays unsolved, and the report says why: "no exact solution: line 16 isn't linear in $T$".

#### Results from the solution

| Write | It gives |
| --- | --- |
| `T(t=t_1, x=x_0)` | a value |
| `T(t=t_1)` | the profile then, a function of x |
| `T(x=L)` | the history there, a function of t |
| `T(t=t_1, x=places)` | an array of values, for an array of places or times |
| `q = -k*kj.d(T)/kj.d(x)` | the heat flux, a function of both: `q(t=t_1, x=L)` is 1545 W/m² |
| `kj.Integral(q(x=L), (t, t_0, t_1))` | the heat that crosses the surface in that time, 15.90 MJ/m² |
| `kj.Integral(T(t=t_1), (x, x_0, L))/L` | the average temperature then, 121.5 °C |

An unknown time or place is found from the solution. The center is at 100 °C after 3.57 hours:

```python
t_x = Unknown('hr')
T(t=t_x, x=x_0) == Quantity(100, 'degC')
```

When it holds at more than one time, the first is given, and the report says how many others it found. A guess, `Unknown('hr', guess=Quantity(5, 'hr'))`, picks another.

Profiles are plotted as any arrays are:

```python
places = Quantity(np.linspace(0, 10, 101), 'cm')
for time in Quantity([0, 15, 60, 120], 'min'):
    plt.plot(places, T(t=time, x=places).to('degC'), label=f'{time:~P}')
```

#### An unknown from a measurement

A value in the equation or its conditions can be unknown too, such as the convection coefficient `h`. It takes one more equation: a temperature measured at one time and place. In the cell above, make `h` an unknown on the line that gives its value:

```python
h = Unknown('W/m^2/K')
```

and add the center's temperature after 2 hours at the end:

```python
T(t=t_1, x=x_0) == Quantity(142, 'degC')
```

Then `h` is 25.3 W/(m²·K). The solver solves the partial differential equation again for each value it tries. It looks from $10^{-6}$ to $10^6$ of the unknown's units, and past them if nothing there fits.

The same works for a conductivity, an emissivity, a heat flux, a temperature or a thickness, and for anything measured that comes from the solution: a flux, an average, or the time a temperature is reached. Two unknowns take two measurements, and so on. A measurement more than that is compared with the solution, unless the measurements are marked `#[fit]`: then the unknowns are [fitted to all of them](#fitting-unknowns-to-measurements).

The report says how far to trust the value:

> **Solved** lines 13, 14, 15, 16 and 19 for $T$, $h$, symbolically (a series, whose first term alone is good to 1% from $t$ = $3.47\times 10^{3}$ s on; $h$, found numerically, changes by 0.84 W/K/m² for an error of 1 K in line 19)

- **An error in the measurement** of 1 K changes `h` by 0.84 W/(m²·K) here. For a measurement that isn't a temperature, it's an error of 1%. Where the measurement barely depends on the unknown, the report says so: the center of a wall that has nearly cooled is about as warm with any large `h`. An earlier time or another place then tells more.
- **More than one value** can fit. The smallest is given, and the report says where another is. A guess, `Unknown('W/m^2/K', guess=Quantity(300, 'W/m^2/K'))`, picks the nearest to it.
- **No value** can fit. The report then says between which values the measured quantity can be.

With uncertainties on, the unknown has the uncertainty that the measurement and the other values give it: here ± 2.2 W/(m²·K).

#### Steady fields

A steady temperature in two directions has the second derivative in each. It needs four conditions, one on each side, and has no start. A long concrete bar, 10 cm by 5 cm, is at 100 °C on its top and at 20 °C on its other sides:

```python
%%kilojoule --solve
k = Quantity(1.4, 'W/m/K')
L = Quantity(10, 'cm')
W = Quantity(5, 'cm')
T_1 = Quantity(20, 'degC')
T_2 = Quantity(100, 'degC')
x_0 = Quantity(0, 'm')
y_0 = Quantity(0, 'm')

kj.d(T(x, y), 2)/kj.d(x)**2 + kj.d(T, 2)/kj.d(y)**2 == 0
T(x=x_0, y=y) == T_1
T(x=L, y=y) == T_1
T(x=x, y=y_0) == T_1
T(x=x, y=W) == T_2

T_m = T(x=L/2, y=W/2)
q_y = -k*kj.d(T)/kj.d(y)
Qdot_b = kj.Integral(q_y(y=y_0), (x, x_0, L))
```

The middle is at 55.6 °C, and 126 W per meter of length leaves through the bottom. The report has the steps, which separate the variables and end at

> $T(x, y) = T_1 + \left(T_2 - T_1\right) \displaystyle\sum_{n=1}^{\infty} \frac{2}{\pi n} \left(1 - (-1)^n\right) \sin\left(\lambda_n x\right) \frac{\sinh\left(\lambda_n y\right)}{\sinh\left(\lambda_n W\right)}$ (putting the coefficient in)

with $\lambda_n = \pi n/L$.

Each side can have a known temperature, a known flux, no flux, or convection. The equation can have a source, `... + qdot/k`, a conductivity for each direction, `k_x*kj.d(T(x, y), 2)/kj.d(x)**2 + k_y*...`, or the terms of a cylinder, `kj.d(r*kj.d(T(r, z))/kj.d(r))/kj.d(r)/r + kj.d(T, 2)/kj.d(z)**2`. With `kj.Cartesian`, it can be [`kj.laplacian(T, xy) == 0`](matrices.md#equations). The solution is a series when

- the equation is linear, with no term in `T` itself, and its coefficients and its source are constants,
- a cylinder goes from its center, or from an inner radius, to its surface, and
- two facing sides have a condition that doesn't change along them. On the other two it can: `T(x=x, y=W) == T_1 + T_m*kj.sin(np.pi*x/L)`. One of those two can be at infinity: `T(x=x, y=np.inf) == T_1`.

The steps are left out where two facing sides both give the slope and one of the others changes along its side. Everything else is solved on a grid, in a rectangle or a cylinder: radiation from a side, `k` that changes with the temperature, or values that change along sides in both directions. [`kj.conduction.Grid`](conduction.md) solves other shapes, such as a corner or a chimney.

Values, profiles, fluxes, unknown places and an unknown `h` or `k` come from the solution as they do above. A contour plot takes arrays of both variables:

```python
across, up = np.meshgrid(np.linspace(0, 10, 41), np.linspace(0, 5, 21))
filled = plt.contourf(across, up, T(x=Quantity(across, 'cm'), y=Quantity(up, 'cm')).to('degC').magnitude, 16)
plt.colorbar(filled, label='T [°C]')
```

Where two sides meet at different temperatures, as at the top corners of the bar, the flux grows without limit toward the corner. The heat that crosses the whole top is then infinite, and the result says so, $-\infty$, with a warning. The heat that crosses the bottom, or a part of the top that ends before the corners, is finite.

#### Fields that change with time

A temperature that changes with time and in two directions is a function of three variables, `T(t, x, y)`. Its equation has the first derivative in time and the second in each direction. It needs five conditions: the start, everywhere, and one on each of the four sides, for every time. A long concrete bar, 20 cm by 10 cm and at 200 °C, cools in air. By symmetry, a quarter of its cross section is enough:

```python
%%kilojoule --solve
k = Quantity(1.4, 'W/m/K')
rho = Quantity(2300, 'kg/m^3')
c_p = Quantity(880, 'J/kg/K')
h = Quantity(25, 'W/m^2/K')
L = Quantity(10, 'cm')
W = Quantity(5, 'cm')
T_i = Quantity(200, 'degC')
T_inf = Quantity(20, 'degC')
t_0 = Quantity(0, 's')
t_1 = Quantity(1, 'hr')
x_0 = Quantity(0, 'm')
y_0 = Quantity(0, 'm')

rho*c_p*kj.d(T(t, x, y))/kj.d(t) == k*(kj.d(T, 2)/kj.d(x)**2 + kj.d(T, 2)/kj.d(y)**2)
T(t=t_0, x=x, y=y) == T_i
kj.at(kj.d(T)/kj.d(x), x=x_0) == 0
kj.at(-k*kj.d(T)/kj.d(x), x=L) == h*(T(t, x=L, y=y) - T_inf)
kj.at(kj.d(T)/kj.d(y), y=y_0) == 0
kj.at(-k*kj.d(T)/kj.d(y), y=W) == h*(T(t, x=x, y=W) - T_inf)

T_c = T(t=t_1, x=x_0, y=y_0)
```

The center is at 109.6 °C after an hour, and the corner at 51.5 °C.

The conditions are those of [a steady field](#steady-fields): a known temperature, a known flux, no flux, convection or radiation. Each can change along its side and with time. The equation can have a source, or the terms of a short cylinder, `T(t, r, z)`:

```python
rho*c_p*kj.d(T(t, r, z))/kj.d(t) == k*(kj.d(r*kj.d(T)/kj.d(r))/kj.d(r)/r + kj.d(T, 2)/kj.d(z)**2)
```

Results come from the solution as they do with two variables: a value, `T(t=t_1, x=x_0, y=y_0)`; a profile or a history, with an array for one of the three; the flux, `q_x = -k*kj.d(T)/kj.d(x)`; an integral along a side, `kj.Integral(q_x(t=t_1, x=L), (y, y_0, W))`; an unknown time or place; and an unknown `h` or `k`, [from one measurement](#an-unknown-from-a-measurement) or [fitted to several](#fitting-unknowns-to-measurements).

##### The product of two solutions

The bar above has an exact solution, and the report starts with it:

> **Solved** lines 15, 16, 17, 18, 19 and 20 for $T$, symbolically (the product of two series, whose first term alone is good to 1% from $t$ = $3.22\times 10^{3}$ s on):

Measured from the air's temperature, the bar's temperature is a solution along $x$ times a solution along $y$: that of a wall 20 cm thick times that of a wall 10 cm thick, each as the part of $T_i - T_\infty$ that's left. The steps say why, and then derive each of the two as they do [a wall's](#exact-solutions-and-their-steps), with each side's condition as it's written and as it is for its factor:

> $\theta(t, x, y) = T - T_\infty$ (measured from $T_\infty$: each side's condition then has 0 on its right)
>
> $\dfrac{\partial \theta}{\partial t} = \alpha \left(\dfrac{\partial^2 \theta}{\partial x^2} + \dfrac{\partial^2 \theta}{\partial y^2}\right)$ (substituting)
>
> $\theta(t, x, y) = \left(T_i - T_\infty\right) P(t, x)\thinspace Q(t, y)$ (the product of a solution in each direction)
>
> $Q \left(\dfrac{\partial P}{\partial t} - \alpha \dfrac{\partial^2 P}{\partial x^2}\right) + P \left(\dfrac{\partial Q}{\partial t} - \alpha \dfrac{\partial^2 Q}{\partial y^2}\right) = 0$ (substituting)
>
> $\dfrac{\partial P}{\partial t} = \alpha \dfrac{\partial^2 P}{\partial x^2}$ (it holds if $P(t, x)$ meets the equation in $x$ alone)
>
> $\dfrac{\partial Q}{\partial t} = \alpha \dfrac{\partial^2 Q}{\partial y^2}$ (and $Q(t, y)$ the one in $y$)
>
> $P(0, x)\thinspace Q(0, y) = 1$ (from the start)
>
> …
>
> $-k \left.\dfrac{\partial P}{\partial x}\right|_ {x = L} = h\thinspace P(t, L)$ (for $P(t, x)$)
>
> …
>
> $P(t, x) = \displaystyle\sum_{n=1}^{\infty} \frac{4 \sin\left(\lambda_n L\right)}{2 \lambda_n L + \sin\left(2 \lambda_n L\right)}\thinspace e^{-\alpha \lambda_n^2 t} \cos\left(\lambda_n x\right)$ (putting the coefficient in)
>
> …
>
> $Q(t, y) = \displaystyle\sum_{m=1}^{\infty} \frac{4 \sin\left(\mu_m W\right)}{2 \mu_m W + \sin\left(2 \mu_m W\right)}\thinspace e^{-\alpha \mu_m^2 t} \cos\left(\mu_m y\right)$ (putting the coefficient in)
>
> $T(t, x, y) = T_\infty + \left(T_i - T_\infty\right) P(t, x)\thinspace Q(t, y)$ (the two together)
>
> $T(t, x, y) = 293.15 + 233.54\thinspace e^{-0.00026344 t} \cos\left(10.424 x\right) \cos\left(16.498 y\right) - 44.378\thinspace e^{-0.0010856 t} \cos\left(36.019 x\right) \cos\left(16.498 y\right) + \cdots \quad (T \text{ in K}, t \text{ in s}, x \text{ in m}, y \text{ in m})$

The second solution has names of its own: $\mu_m$ and $D_m$ where the first has $\lambda_n$ and $C_n$. The last row has the two terms that die out most slowly, each a term of one sum times a term of the other.

A field that changes with time is such a product when:

| What | Has to be |
| --- | --- |
| the equation | linear, with constant coefficients and no source; each direction can have a conductivity of its own |
| each side | insulated, or at one temperature, or losing heat by convection to it: the same temperature for all of them, each with its own `h` |
| the start | the same everywhere, or a function of one direction times a function of the other above that temperature, such as `T_inf + DT*(1 - (x/L)**2)` |
| a short cylinder, `T(t, r, z)` | from its center, where the slope is 0, or hollow, from its inner radius |

A direction that's insulated on both sides, where the start is the same all along it, has 1 for its solution: nothing changes with it. With every side insulated, the temperature evens out to its average.

Anything else is solved on a grid, and so is one of these with `%%kilojoule --solve numeric`, or `#[solve=numeric]` on its equation, to compare the two. With `symbolic`, the report says why there's no product: "no exact solution: line 18 and line 20 are at, or lose heat to, different temperatures".

##### On a grid

> **Solved** lines 15, 16, 17, 18, 19 and 20 for $T$, numerically (with 60 intervals of $x$ and of $y$, closest together at the sides; half as many change $T$ by at most 0.18 K from $t$ = 36.1 s to $3.61\times 10^{3}$ s)

The equation at each point of the grid is an ordinary differential equation in time, and they're integrated together. There are as many intervals each way as `solver.intervals` says, up to 60, since the equations at all the points take longer to integrate than those along one line: a cell with such a field takes several seconds. With uncertainties on, it's solved again for each uncertain value on a coarser grid, which the two solutions that are compared share.

#### How good a numerical solution is

An equation with no exact solution, such as one for a wall that loses heat by radiation, is solved on a grid. The range of the second variable is divided into 100 intervals, closest together at the ends, where a sudden change starts. The equation at each point between them is then an ordinary differential equation, and they're integrated together as far as the solution is used. The solver does it again with half as many intervals and reports how much that changes the solution. For the wall above, solved with `--solve numeric`:

> **Solved** lines 13, 14, 15 and 16 for $T$, numerically (with 100 intervals of $x$, closest together at its ends; half as many change $T$ by at most 0.037 K from $t$ = 145 s to $1.45\times 10^{4}$ s)

For a [steady field](#steady-fields) both variables are divided, and the equations at all the points are solved together:

> **Solved** lines 10, 11, 12, 13 and 14 for $T$, numerically (with 100 intervals of $x$ and of $y$, closest together at the sides; half as many change $T$ by at most 0.087 K)

Twice as many intervals leave a quarter of the error, so the error with 100 is about a third of the change reported. The times in the first note are from a hundredth of $L^2/\alpha$, how long a change at one side takes to reach the other, to all of it.

Just after a sudden change, or next to a corner between two temperatures, a layer thinner than an interval holds all of it, and the grid is too coarse. A value, a slope or an integral there that half as many intervals change by more than 1% comes with a warning. `solver.intervals` sets how many there are: `kj.setup(..., solver={"intervals": 400})`.

With uncertainties on, the equation is solved again, exactly or numerically, for each uncertain value it uses, such as `h` or the thickness `L`, so a result has the uncertainty they give it, and a plot has a band. That's the uncertainty from the inputs, not the grid's error.

> [!note] Partial differential equations that aren't solved yet
>
> - A wave, whose equation is of second order in time too.
> - A steady field in a shape other than a rectangle or a cylinder. [`kj.conduction.Grid`](conduction.md) solves conduction in shapes made of rectangles, steady or changing with time.
> - Flow with no conduction or diffusion: an equation with no second derivative.
> - Three directions, or two partial differential equations that hold each other.
> - An end at infinity, where the equation has no [exact solution](#exact-solutions-and-their-steps), and a field with an end at infinity in both directions. Give the condition at a depth the change doesn't reach.

## Fitting unknowns to measurements

Measured values never agree with each other exactly, so an unknown can't be found from each of them in turn. Mark the lines that have the measurements `#[fit]`, and the solver finds the values of the unknowns that the measurements hold for most nearly: the ones that make the sum of the squares of their differences least.

A block of aluminum cools in air, and a thermocouple in it is read every few minutes. What's the convection coefficient?

```python
%%kilojoule --solve
m = Quantity(0.50, 'kg')
c = Quantity(900, 'J/kg/K')
A = Quantity(0.0100, 'm^2')
T_inf = Quantity(20, 'degC')
T_i = Quantity(90, 'degC')
t_0 = Quantity(0, 's')
t_m = Quantity(np.array([5, 10, 15, 20, 30, 40, 50]), 'min')
T_m = Quantity(np.array([83.3, 77.4, 71.7, 67.1, 58.8, 50.9, 46.0]), 'degC')
h = Unknown('W/m^2/K')

m*c*kj.d(T(t))/kj.d(t) == -h*A*(T - T_inf)
T(t=t_0) == T_i
T(t=t_m) == T_m   #[fit]
```

`h` is 14.98 W/(m²·K). The marked line is shown with ≈ in place of =, and once it's solved, with how far apart its two sides are. The report says how well the measurements hold:

> **Solved** lines 12, 13 and 14 for $T$, $h$, symbolically ($h$ fitted to the 7 measurements of line 14, by least squares; they differ from the solution by 0.29 K (root mean square), 0.58 K at most, a scatter that leaves an uncertainty of 0.22 W/K/m² in $h$ (a 95 % interval))

The steps that follow are those of the differential equation with `h` as a name, and end with its value.

What can be fitted:

| The unknowns of | For example |
| --- | --- |
| a differential equation and its conditions | the cell above, or a fin's `h` from temperatures along it |
| a [partial differential equation](#an-unknown-from-a-measurement) and its conditions | a wall's `h` and `k` from thermocouples at its center and its surface |
| equations with no derivative | the constants of a correlation, `Nu_m == C*Re_m**n   #[fit]` |

Where the measurements are lists, as here, `--fit` does it for the whole cell, without a marker:

```python
%%kilojoule --solve --fit
Nu_m == C*Re_m**n
```

Each equation that holds a list of measured values is fitted, and every other one holds exactly: a differential equation, its conditions, a single reading on a line of its own. A system of equations for a list of unknowns, `A @ x == b`, is exact too. `#[fit]` still marks one line, with the flag or without it. To fit in every solved cell of a notebook, set `kj.params["solver.fit"] = True`; `--no-fit` then leaves a cell out. Nothing is fitted unless one of the three asks for it.

How the measurements are written:

- **As arrays,** one line for a whole set, as above, **or a line for each:** `T(t=Quantity(5, 'min')) == Quantity(83.3, 'degC')   #[fit]`. Several marked lines with the same unknowns are fitted together: two thermocouples, or temperatures and a heat flux.
- **All in one cell.** The fit is made when the cell ends, so that every measurement in it is counted. A line after them that uses `h` is worked out then too.
- **With the model written in the line.** `Nu = C*Re_m**n` and then `Nu_m == Nu` isn't fitted yet: write `Nu_m == C*Re_m**n`.
- **At least as many as there are unknowns.** With exactly as many, the unknowns are found and nothing is left over to say how sure they are.

The conditions of a differential equation aren't marked: they hold exactly. A condition whose value isn't known takes an unknown, which is fitted with the rest. If the thermocouple was first read after the block had started to cool:

```python
T_i = Unknown('degC')
```

Then `h` is 14.99 W/(m²·K) and the block started at 90.0 °C.

How far to trust a fitted value:

- **The scatter** of the measurements about the solution gives each unknown an uncertainty, the one in the report. It's the interval that holds 95 %, or the part [`uncertainty.level`](uncertainty.md#monte-carlo) says, so that it means what any other ± does: the standard error of the fit times the factor of Student's t distribution for the number of measurements, 1.96 for many and more for a few. With uncertainties on, it's part of the unknown's ±, and of the ± of anything read from the solution. Two unknowns fitted together share it, so what's calculated from both has the uncertainty their covariance gives.
- **The digits** a measurement is typed with aren't counted as well: the scatter already says how good the measurements are.
- **The other values** in the equations give their uncertainty as they do for any solution. The unknowns are fitted again with each raised and lowered.
- **Measurements that say little** about an unknown leave it a large uncertainty: a wall's center, late in its cooling, is about as warm with any large `h`. Where they can't tell two unknowns apart at all, the report says so and gives no uncertainty.

Measurements of different kinds, fitted together, are each divided by how far that kind's values are spread, so that temperatures in kelvins and fluxes in watts per square meter count alike.

A correlation's constants are fitted as they're written. `Nu_m == C*Re_m**n   #[fit]` makes the differences in `Nu` least, so the largest values count most. Written with logarithms, `ln(Nu_m) == ln(C) + n*ln(Re_m)   #[fit]`, it's the differences in proportion that are least, and every point counts alike.

To see the fit, plot the measurements and the solution:

```python
times = Quantity(np.linspace(0, 60, 121), 'min')
plt.plot(t_m, T_m, 'o')
plt.plot(times, T(t=times).to('degC'))
```

> [!note] Fits that aren't made yet
>
> - Measurements weighted by an uncertainty of their own, where some are better than others.
> - An equation that holds exactly together with marked ones, for the same unknowns. A differential equation's conditions are the exception.
> - Measurements in more than one cell.

## Integrals

`kj.Integral(f, (t, a, b))` is the integral of `f` from `t = a` to `t = b`, where `t` is an independent variable: one of the names that [need no declaration](#variables-without-a-declaration), or one made with `kj.Variable`. It's shown as on a `#=` line, with its limits:

```python
%%kilojoule
Q_lost = kj.Integral(UA*(T - T_inf), (t, t_0, t_1))
```

- When everything in it is known, it's a value, worked out numerically. When the integral is the whole right side of a line and SymPy finds its antiderivative, the line also shows how it's worked out in symbols ([below](#an-integrals-steps)).
- When it has an unknown, it's an equation for the solver. The unknown can be a limit (`Q == kj.Integral(q, (t, t_0, t_x))` gives `t_x`), a value in the integrand, or an unknown function. The line above can come before T is solved: it's solved after T. As a condition, `Q_lost == kj.Integral(UA*(T - T_inf), (t, t_0, t_1))` can give an unknown in T's differential equation.
- `kj.Integral(f, t)`, with no limits, is the antiderivative: a function of t that is 0 at t = 0, called like a solved function. It's in closed form when SymPy finds one in time, else worked out numerically. Its integrand can't have an unknown in it yet.

### Integral equations

An equation that gives an unknown function by an integral of the same function isn't solved yet, and the report says so:

```python
y == y_0 - k*kj.Integral(y(s), (s, t_0, t))
```

When the integral's limits are fixed, it's a single value. Give it a name on a line before, and the solver finds that value along with the function:

```python
%%kilojoule
t = kj.Variable("s")
T = Unknown("K", of=t)
T_m = kj.Integral(T, (t, t_0, t_1))/(t_1 - t_0)
kj.d(T)/kj.d(t) == -k*T_m
T(t_0) == T_0
```

Here `T_m`, T's average from `t_0` to `t_1`, is solved with T. What's integrated can hold other factors, as long as none of them has the variable of the equation it's used in: write `x*kj.Integral(s*J(s), (s, x_0, L))` rather than `kj.Integral(x*s*J(s), (s, x_0, L))`, and name the integral.

### An integral's steps

A line whose right side is `kj.Integral(f, (t, a, b))` shows the integral with its constants in front, the antiderivative between the limits, what that comes to, and that with the values, before the result:

```python
%%kilojoule
t = kj.Variable("min")
Q = kj.Integral(q_0*kj.exp(-t/tau), (t, t_0, t_1))
```

> [!example] Output
>
> $Q = \displaystyle\int_{t_0}^{t_1} q_0 \exp\left(\frac{-t}{\tau}\right) \mathrm{d}t$
>
> $\quad = q_0 \displaystyle\int_{t_0}^{t_1} e^{-t/\tau}\thinspace\mathrm{d}t$
>
> $\quad = q_0 \left[ -\tau\thinspace e^{-t/\tau} \right]_ {t_0}^{t_1}$
>
> $\quad = q_0\thinspace\tau \left(1 - e^{-t_1/\tau}\right)$
>
> $\quad = 50\ \mathrm{W} \cdot 10\ \mathrm{min} \cdot \left(1 - e^{-\frac{30\ \mathrm{min}}{10\ \mathrm{min}}}\right)$
>
> $\quad = 475.11\ \mathrm{min \cdot W}$

- A factor of everything in the integral goes in front of it and stays there. A sum whose terms have no factor in common becomes an integral for each term: `kj.Integral(a + b*T, (T, T_1, T_2))` has $a \int_{T_1}^{T_2} \mathrm{d}T + b \int_{T_1}^{T_2} T\thinspace\mathrm{d}T$, and then $\left[ a\thinspace T + \frac{b\thinspace T^2}{2} \right]_ {T_1}^{T_2}$. An integral with no constants to move has no such row.
- The row with the values replaces the integral drawn with its values.
- A solved function in the integrand is written out with the notebook's names, from its [steps](#the-steps): `kj.Integral(UA*(T - T_inf), (t, t_0, t_1))` after the cell above has $UA \left(T_0 - T_\infty\right) \int_{t_0}^{t_1} e^{-UA\thinspace t/(m\thinspace c_p)}\thinspace\mathrm{d}t$.
- A limit that is 0 is written as 0 once it's put in, as `t_0` is above.
- In an equation the solver solves, such as `Q == kj.Integral(q, (t, t_0, t_x))` for `t_x`, the report has each integral's rows and then, where SymPy can solve what they come to and gets the solver's value, the unknown's expression: $t_x = \tau \left(\ln\left(q_0\thinspace\tau\right) - \ln\left(q_0\thinspace\tau - Q\right)\right)$. The report's first line still says how the solver itself found the value.
- An integral that is part of a longer right side, or one SymPy finds no antiderivative for, is shown as the integral with its values. So is one whose line shows its symbolic stage with a lowercase `s`, `#[show=snr]` ([Stages in detail](calculations.md#stages-in-detail)).
- If SymPy is still looking for the antiderivative after `solver.time_limit`, 5 s to start with, the line says "no steps found within 5 s".

## Complex solutions

An unknown is a real number unless you say otherwise, and its solution is in real form: an oscillation is a sine and a cosine. In some problems the complex number is the answer, such as the complex potential of a plane flow, the amplitude and phase of a vibration or a periodic temperature, or a current in an AC circuit. Declare the unknown with `complex=True` there:

```python
%%kilojoule --solve
U = Quantity(10, "m/s")
R = Quantity(2, "m")
Gamma = Quantity(100, "m^2/s")
z = Unknown("m", complex=True, guess=2)
U*(1 - R**2/z**2) + 1j*Gamma/(2*pi*z) == 0
```

> [!example] Output
>
> **Solved** line 6 for $z$, symbolically (the solution nearest the guess; also $z = \left(-1.8349 - 0.79577\mathrm{i}\right)\ \mathrm{m}$):
>
> $z = \dfrac{\sqrt{16\thinspace U^2 R^2 \pi^2 - \Gamma^2} - \mathrm{i}\thinspace\Gamma}{4\thinspace U\thinspace\pi} = \left(1.8349 - 0.79577\mathrm{i}\right)\ \mathrm{m}$

These are the stagnation points on a cylinder with a clockwise circulation $\Gamma$. Python writes the imaginary unit as `1j`, and it's shown as an upright $\mathrm{i}$, so it isn't taken for a variable named `i`, which is italic. For electrical engineering's $\mathrm{j}$, use `kj.setup(display={"imaginary_unit": "j"})`.

- A guess can be complex, `guess=2j`. It picks between roots, as for a real unknown. Bounds aren't allowed, since complex numbers have no order.
- Real and complex unknowns can be in the same equations: each is what its own declaration says. A name given an expression with a complex unknown in it, as `w = U*(1 - R**2/z**2)`, is complex too, with no declaration.
- A complex number is two real ones, so an equation of complex numbers counts as two equations. One of them gives a complex unknown or two real ones (`x + 1j*y == z_1`). `abs(z) == r` or `z.real == x_1` is one equation, and takes another to give `z`.
- A real unknown whose equation has only complex roots isn't solved, and the note gives the roots. A real function whose differential equation has a complex number in it isn't solved either. The imaginary part is never dropped without saying so.

### The parts of a complex value

| Written | Shown | Gives |
| --- | --- | --- |
| `W.real`, `np.real(W)` | $\operatorname{Re}\left(W\right)$ | the real part |
| `W.imag`, `np.imag(W)` | $\operatorname{Im}\left(W\right)$ | the imaginary part |
| `abs(W)` | $\left\lvert W\right\rvert$ | the size |
| `np.angle(W)` | $\arg\left(W\right)$ | the angle, in radians |
| `W.conjugate()`, `np.conj(W)` | $\overline{W}$ | the complex conjugate |

They work on a value, an array, an expression of a variable and a solved function. Each keeps the units.

### Potential flow

`kj.Variable("m", complex=True)` is an independent variable that is complex, the position $z = x + \mathrm{i}y$ in a flow. The velocity is the derivative of the complex potential:

```python
%%kilojoule
z = kj.Variable("m", complex=True)
W = U*(z + R**2/z)
w = kj.d(W)/kj.d(z)
V_1 = kj.at(abs(w), z=Quantity(1 + 2j, "m"))
```

Here $w = u - \mathrm{i}v$, and `V_1` is 16.125 m/s. For the velocity potential and the stream function in x and y, write the position with two real variables:

```python
%%kilojoule
x = kj.Variable("m")
y = kj.Variable("m")
z = x + 1j*y
W = U*(z + R**2/z)
phi = W.real
psi = W.imag
```

> [!example] Output
>
> $\phi = \operatorname{Re}\left(W\right) = \left(10x + \dfrac{40x}{x^2 + y^2}\right)\ \mathrm{m^2/s}$
>
> $\psi = \operatorname{Im}\left(W\right) = \left(10y - \dfrac{40y}{x^2 + y^2}\right)\ \mathrm{m^2/s}$

- `z = r*np.exp(1j*theta)`, with real variables `r` and `theta` (in `"rad"`), gives them in polar coordinates.
- `kj.at` takes an array of positions, for a plot of the streamlines: `kj.at(psi, x=X, y=Y)` on a grid, then Matplotlib's `contour`.
- [`kj.flow`](flow.md) has these flows ready-made, a uniform stream, sources, vortices and doublets that add, with their stagnation points, streamlines, pressures and pictures.
- An integral around a closed curve is one over the curve's angle: `kj.Integral(w*1j*z, (theta, 0, Quantity(2*pi, "rad")))`, with `z = r*np.exp(1j*theta)`. Its real part is the circulation, and its imaginary part the flow out through the curve.

### Complex functions

A differential equation's function takes `complex=True` the same way. Its solution stays in complex exponentials, in its [steps](#the-steps) too:

```python
%%kilojoule --solve
t = kj.Variable("s")
y = Unknown("m", of=t, complex=True)
m*kj.d(y, 2)/kj.d(t)**2 == -k*y
y(t_0) == y_0
kj.at(kj.d(y)/kj.d(t), t=t_0) == v_0
```

> [!example] Output
>
> $y\left(t\right) = \left(0.05\thinspace e^{10.0\thinspace\mathrm{i}\thinspace t} + 0.05\thinspace e^{-10.0\thinspace\mathrm{i}\thinspace t}\right)\ \mathrm{m}\quad \left(t\ \text{in}\ \mathrm{s}\right)$

- `y.real` is the real form, $0.1\cos\left(10.0\thinspace t\right)$ m, a function of t too.
- The equation can have complex coefficients, as for the flow over an oscillating plate, `kj.d(u, 2)/kj.d(y)**2 == 1j*omega/nu*u`, and so can the conditions.
- One solved numerically is integrated in complex numbers.

> [!note] Uncertainty
>
> A value's [uncertainty](uncertainty.md#complex-numbers) isn't followed through a complex number, and a warning says so.

## In plain Python

`kj.solve` solves equations in a script, a function or an ordinary cell. Python works out `x + y == L` and throws the answer away, so give each equation as text:

```python
x = Unknown("m")
y = Unknown("m")
found = kj.solve("x + y = L", "x - y = dL")
found["x"]
```

- An equation is Python on either side of `=` (`==` works too), with the names your code has where you make the call. `a = b = c` is two equations.
- The unknowns are names declared with `Unknown(...)`, names with no value that an equation gives (`"Q = m*c_p*dT"`), and undefined names whose units kiloJoule knows from the name (`T_2`). The order of the equations doesn't matter.
- Everything on this page works in the text: property calls with an unknown in them, formulas, differential equations. `method="numeric"` chooses how to solve.
- Nothing is displayed. `print(found)` lists the values and how they were found, and a notebook cell that ends with `found` shows the equations and the report, as `%%kilojoule` does.
- What isn't solved gives a warning, and `found["z"]` is an error that says why.

The values are written to their names and tables too, as a `%%kilojoule` cell writes them. In a function, only `found` has the names' values, though table entries are written.

To solve for the same unknowns again with other equations, declare them again first. A call that's run again, in a loop or a re-run cell, starts over by itself.

### Equation objects

`kj.solve` takes `kj.Equation` objects as well as text, so an equation you show can be the one you solve:

```python
energy = kj.Equation("Qdot = mdot*c_p*(T_out - T_in)")
kj.solve(energy, "Qdot = Quantity(5, 'kW')")
```

Showing an equation doesn't hand it to the solver. `solve=True` does: it keeps the equation, and `kj.solve()` solves all those kept, as does a later `%%kilojoule` cell with the solver on.

```python
kj.Equation("Qdot = mdot*c_p*(T_out - T_in)", solve=True)
kj.Equation("Qdot = UA*dT_lm", solve=True)
kj.solve()
```

## What isn't solved yet

- Integral equations, some [partial differential equations](#partial-differential-equations), and equations with no derivative that SymPy can't rearrange.
