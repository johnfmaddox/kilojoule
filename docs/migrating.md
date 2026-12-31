# Migrating notebooks

kiloJoule's syntax may change until version 1.0. Every change that would break an existing notebook comes with a rule that rewrites the old form into the new one:

```bash
kilojoule migrate "Ex13.1 Mass Fractions.ipynb"            # show the changes
kilojoule migrate --write "Ex13.1 Mass Fractions.ipynb"    # make them
```

- Without `--write`, nothing changes: the command shows each changed cell as a diff.
- With `--write`, each notebook is saved with the JSON formatting it had, so a version-control diff shows only the changed cells.
- Outputs are left as they were. Re-run a notebook after migrating it.
- Running it again changes nothing.
- A cell that a rule applies to but can't rewrite is left alone, with the reason. The command then exits with status 1.

Give it several notebooks at once, or a shell glob (`Homework/*/*.ipynb`).

## Rules

### `repeat-flags`: `%%showcalc --repeat-for` becomes a `for` loop

`%%showcalc --repeat-for "i in comps"` (or `-r`) ran the cell's code once for each value, with the loop variable set but never written in the cell. `--repeat-n N` (`-n`) ran it N times. Both were removed: the cell magic shows a `for` loop in the cell, as each equation once and then a line per pass.

```python
%%showcalc --repeat-for " i in ['N2', 'O2', 'Ar', 'm'] "
mf[i] = y[i]*M[i]/M['m']
```

becomes

```python
%%kilojoule
for i in ['N2', 'O2', 'Ar', 'm']:
    mf[i] = y[i]*M[i]/M['m']
```

`--repeat-n 3` becomes `for _ in range(3):`. The cell's other flags stay. The lines of a string written over several lines aren't indented, since that would change the string.

### `kilojoule-magic`: `%%showcalc` becomes `%%kilojoule`

The cell magic was named `%%showcalc` until kiloJoule 0.7.0. It's now `%%kilojoule`, with `%%kj` as a short form, as `kj` is for the package. The cell does more than show a calculation: a name with no value is an unknown, `==` states an equation, and `--solve` solves the cell's equations. The new name says which package reads the cell.

```python
%%showcalc --no-progression
h = c_p*(T_2 - T_1)
```

becomes

```python
%%kilojoule --no-progression
h = c_p*(T_2 - T_1)
```

- The flags and the cell's code stay as they are.
- A line magic, `%showcalc x = 2*y`, becomes `%kilojoule x = 2*y`.
- `%%showcalc` still works until kiloJoule 1.0, and warns the first time it runs in a session.
- The rule writes `%%kilojoule`. Use `%%kj` where you'd rather type less: the two do the same thing.

### `comments-flag`: the comments `--comments` showed become strings

`%%kilojoule --comments` (or `-c`) showed the cell's comments as Markdown text, between its calculations. A string on a line of its own is shown the same way with no flag, so the flag is deprecated. It still works until kiloJoule 1.0, and warns each time the cell runs.

```python
%%kilojoule --comments
# The mass flow rate, $\dot{m}$,
# from the density at the inlet
mdot = rho*V*A  # for one duct
```

becomes

```python
%%kilojoule
r"""
The mass flow rate, $\dot{m}$,
from the density at the inlet
"""
mdot = rho*V*A
"for one duct"
```

- Comment lines one after another become one string, and a blank line between comments starts another string.
- Text with a backslash becomes a raw string (`r"..."`), so LaTeX stays as you wrote it.
- A comment that ended a line was shown after the line. Its string goes on the line below.
- Comments the flag never showed stay comments: those in the body of a loop or an `if`, those inside a statement written over several lines, markers (`#[3] Mass flow`, `#[hide]`), `#=` lines, and a placeholder's units (`x = ...  # [kW]`).
- A marker among the comment lines goes below their string, directly above its statement, so it still applies to that statement.
- `--no-comments` (`-C`) changed nothing, and is taken out.
- This rule runs before `repeat-flags`. A comment that `--repeat-for` showed on each run is a string in the loop, which is shown in each pass.

### `passes-flag`: `--passes N` becomes `#[passes=N]` on each loop

`%%kilojoule --passes N` set how many passes are shown for every loop in the cell. A loop written in the cell says so itself: `#[passes=N]` at the end of its `for` or `while` line (see [Decisions and loops](calculations.md#decisions-and-loops)). The flag is deprecated. It still works until kiloJoule 1.0, and warns each time the cell runs.

```python
%%kilojoule --passes 8
for i in range(20):
    T[i] = T_0 + i*dT
```

becomes

```python
%%kilojoule
for i in range(20):  #[passes=8]
    T[i] = T_0 + i*dT
```

- Each loop that took its number from the flag gets the marker: the cell's own `for` and `while` statements, whose marker the loops inside them follow, and every loop inside an `if`.
- A loop with a `passes=` of its own keeps it.
- The marker joins a marker already on the line (`#[3 box]` becomes `#[3 box passes=8]`). If the line ends in an ordinary comment, the marker goes on a line of its own above the loop.
- A cell with no loop only loses the flag, which did nothing there.
- This rule runs after `repeat-flags`, so the loop that rule writes gets the marker.

### `template-imports`: a template import becomes `setup()`

`from kilojoule.templates.<name> import *`, `from kilojoule.fluids import *`, `from kilojoule.thermo import *` and `from kilojoule.heat import *` each set up a notebook in their own way. They become the two import lines and a `kj.setup()` call (this rule writes `from kilojoule import *` and `setup(...)`, and [`kj-namespace`](#kj-namespace-import-kilojoule-as-kj) then rewrites them):

```python
from kilojoule.templates.kSI_C import *
```

becomes

```python
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("thermo", units="kSI", T="degC")
```

| Old import                                          | `setup(...)`                                   |
| --------------------------------------------------- | ---------------------------------------------- |
| `templates.default`, `templates.kSI`, `templates.thermo`, `kilojoule.thermo`, `templates.colab` | `setup("thermo", units="kSI")` |
| `templates.kSI_C`, `templates.kSI_K`                | `setup("thermo", units="kSI", T="degC")`, `T="K"` |
| `templates.SI`, `templates.SI_C`                    | `setup("thermo", units="SI")`, plus `T="degC"` |
| `templates.USCS_F`, `templates.USCS_R`              | `setup("thermo", units="USCS", T="degF")`, `T="degR"` |
| `templates.humidair_default`                        | `setup("humid air", units="kSI", T="degC")`    |
| `templates.humidair_USCS_F`                         | `setup("humid air", units="USCS", T="degF")`   |
| `templates.ht`, `kilojoule.heat`                    | `setup("heat transfer")`                       |
| `kilojoule.fluids`, `templates.fluids`              | `setup("fluids")`                              |

- Only the first template import becomes `setup()`. A later import of the same template is removed: importing a template again changed nothing, but `setup()` empties the `states` table.
- Lines are added for the names a template gave that the notebook uses: `import kilojoule` (for `kilojoule.schemdraw...` and the like), `from kilojoule.solution_hash import export_html` (`kilojoule.fluids`), and `import scipy` and `from scipy.optimize import bisect` (`templates.ht`).
- A notebook that imports two different templates (a tutorial that switches unit systems, say) is left alone, with a note: choose its `setup()` by hand.

**Until 1.0, old imports still run.** Importing a template module raises a `KilojouleDeprecationWarning`, shown every time, that gives the lines replacing it. The module then runs that `setup()` (which prints its usual line) and gives the names a template gave: every name `from kilojoule.symbols import *` gives, the functions and objects `from kilojoule import *` gave before 0.7.0 (`states`, `processes`, `Summary`, `realfluid`, `np`, `plt`, `moody_friction_factor`, `properties_dict` and the rest), plus the template's own extras:

- `kilojoule` (the module), and `kj` for the new form
- the humid-air templates' `humidair` and `water` property objects, in the units they had
- `bisect` and `scipy` (`templates.ht`, `templates.fluids`)
- `sine`, `cosine` and the other spelled-out trigonometric names (`templates.fluids`)
- `export_html` (`kilojoule.fluids`)

In the thermo and fluids templates the `k` column is dimensionless again, as the ratio of specific heats. Running a later `setup()` puts it back. A notebook that imports two templates runs both `setup()`s, so the second one empties the `states` table. kiloJoule 1.0 removes the template modules.

**What changes when a migrated notebook runs.**

- Results show their uncertainty, and stop at its second digit: `Quantity(2.5, "m")*Quantity(1.25, "m")` is 3.125 ± 0.072 m². It comes from the digits you type and from the sources of the properties ([Uncertainty](uncertainty.md)). `kj.setup(..., display={"uncertainty": "hide"})` leaves out the ±, and `display={"significant_figures": 5}` shows five figures for every result.
- Temperatures are stored absolute. With `T="degC"`, `T[1]` is in K and shown in °C, and `T[1].magnitude` is in K. Property objects return absolute temperatures shown in the display unit. Specific heats, entropies and conductivities are per K (per °R) in every unit system, `kSI_C` and `USCS_F` included, where they used to be per Δ°C (Δ°F). The difference of two temperatures is in Δ°C, which cancels against K, so `c_p*(T[2] - T[1])` needs no `.to('K')`. A value in K added to a temperature in °C is read as a difference.
- Property diagrams follow the object's units, and a temperature axis is in the display unit: a T–s diagram in a `units="kSI", T="degC"` notebook has its temperature axis in °C, and in K with `T="K"`. Limits set with `Ts.ax.set_ylim(bottom=-30, top=80)` are in the axis's units: in the wrong unit they hide every line, and labeling one raises an error saying it is outside the diagram.
- USCS tables have US units in every column (mdot in lb/s, Vdot in ft³/s, M in lb/lbmol, N in lbmol, R, c_p and c_v in Btu/(lb·°R)).
- In heat-transfer notebooks, `Summary()` shows the `states` table, as it does in thermo notebooks; the `ht` template had none.

### `gamma-column`: the column `k[...]` becomes `gamma[...]`

In a notebook that used a thermo template, the table column for the ratio of specific heats is `gamma`, since `k` is the thermal conductivity everywhere in kiloJoule. `k['mix'] = c_p['mix']/c_v['mix']` becomes `gamma['mix'] = c_p['mix']/c_v['mix']`. Names in strings are renamed too, as solution checks write them (`store_solutions("T[2] k['mix']".split())`), so regenerate the notebook's stored solution hashes after migrating it. A cell is left alone, with a note, if the notebook also assigns `k` itself.

### `humidair-object`: the humid-air object is created in the notebook

The humid-air templates created an object named `humidair`. kiloJoule has a module of that name, `kj.humidair`, so the notebook creates the object, as `air`, and uses it:

```python
from kilojoule.templates.humidair_USCS_F import *
psych = humidair.psychrometric_chart()
states.fix(1, humidair)
```

becomes

```python
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("humid air", units="USCS", T="degF")
air = kj.humidair.Properties()
psych = air.psychrometric_chart()
kj.states.fix(1, air)
```

The object is `humid_air` if the notebook already uses the name `air`. A notebook that used the template's `water` object gets `water = kj.realfluid.Properties("Water")`. `humidair.Properties(...)` and comments are left as they are.

### `kj-namespace`: `import kilojoule as kj`

Notebooks start with two lines: the names used inside calculations come in bare, and everything else is reached through `kj.`:

```python
from kilojoule.templates.kSI_C import *
water = realfluid.Properties("Water")
T[1] = Quantity(25, "degC")
states.fix(1, water, T[1], x=0)
Summary()
```

becomes

```python
import kilojoule as kj
from kilojoule.symbols import *
kj.setup("thermo", units="kSI", T="degC")
water = kj.realfluid.Properties("Water")
T[1] = Quantity(25, "degC")
kj.states.fix(1, water, T[1], x=0)
kj.Summary()
```

- `from kilojoule.symbols import *` gives the math functions and constants (`pi`, `sqrt`, `ln`, `sin`, …), `Quantity`, its short name `qty` (`qty(300, "K")` or `qty("300 K")`), `Unknown`, and every table column (`T`, `p`, `h`, …, `q`, `Qdot`, `Delta_h`, …).
- These get `kj.` in front: `setup`, `params`, `Style`, `states`, `processes`, `realfluid`, `idealgas`, `humidair`, `solid`, `constants`, `ureg`, `Summary`, `Equation`, `Text`, `Calculations`, `set_latex`, `QuantityTable`, `ProcessTable`, `formulas`, `Formula`, `check_solutions`, `store_solutions`, `name_and_date`, and the optimization names `Design`, `maximize`, `minimize`, `target` and `tradeoff`.
- A name the notebook binds itself (`states = [1, 2, 3]`, `from kilojoule.solution_hash import name_and_date`) is left alone, and so are attributes (`air.states`), keyword arguments (`f(states=…)`), strings and comments.
- `#=` lines keep `formulas.NAME`: they're kiloJoule's grammar, not Python, so `formulas` there is always the library. A code line gets `kj.formulas.NAME`.
- `import numpy as np`, `import matplotlib.pyplot as plt` and `from IPython.display import Image` are added where the notebook uses `np`, `plt` or `Image`, which `from kilojoule import *` gave and the new lines don't. They are other packages' names, so there is no `kj.np`, `kj.plt`, `kj.scipy` or `kj.Image`.
- A later `from kilojoule import *` is removed.
- `kj` is a convention, not a requirement. `import kilojoule` or `import kilojoule as kJ` works the same: `%%kilojoule` drops whatever the notebook calls the package, a `#=` line may write `kJ.formulas.NAME`, and a note about a new column names the table as the notebook does (`kJ.states`).
- Left for a person, with a note: a notebook that binds `kj` itself, and one that calls `moody_friction_factor` (now `kj.formulas.moody_friction_factor`, with the formula's symbols `Re_D`, `epsilon` and `D`) or uses `properties_dict` (use a column's units, `kj.states.dict[name].units`).

After this change `from kilojoule import *` gives the math, `Quantity`, `qty` and `Unknown` only, so a notebook that takes `Summary`, `realfluid` or `np` from it raises `NameError` until it's migrated.

### `nbgrader`: nbgrader metadata becomes `#[student]` markers

nbgrader cell metadata, which CoCalc sets, marks what the student version removes. kiloJoule marks what it keeps ([Student versions](assignments.md)), so the metadata becomes markers:

```python
#[student locked]
kj.check_solutions(['T_s'], prefix='HW1.1: ')
```

- Each cell nbgrader would keep gets `#[student]` on its first line, after a `%%` magic line, or `<!--[student]-->` in Markdown. A locked or graded cell gets `#[student locked]`.
- The problem statement (the title, the Given and Find sections, part and question headings) is kept without a mark, so it gets none.
- A cell with hidden tests gets `#[student locked]` at the end of each statement outside its `BEGIN HIDDEN TESTS` … `END HIDDEN TESTS` region, so the tests stay out of the student version.
- Cells marked `remove` lose the metadata and nothing else: removed is the default.
- The metadata is dropped from every cell, so the notebook is saved whole, in the JSON style it had, rather than cell by cell.
- Left for a person, with their metadata: a statement cell marked `remove` (the student version would now keep it), an nbgrader `solution` cell holding more than nbgrader's stub, and a raw cell students kept.
- A notebook without nbgrader metadata isn't changed. Its kept cells are marked by hand.
