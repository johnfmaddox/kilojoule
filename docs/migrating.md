# Migrating notebooks

kiloJoule's syntax may change until version 1.0. Every change that would break an existing notebook comes with a rule that rewrites the old form into the new one:

```bash
python -m kilojoule.migrate "Ex13.1 Mass Fractions.ipynb"            # show the changes
python -m kilojoule.migrate --write "Ex13.1 Mass Fractions.ipynb"    # make them
```

- Without `--write`, nothing changes: the command shows each changed cell as a diff.
- With `--write`, each notebook is saved with the JSON formatting it had, so a version-control diff shows only the changed cells.
- Outputs are left as they were. Re-run a notebook after migrating it.
- Running it again changes nothing.
- A cell that a rule applies to but can't rewrite is left alone, with the reason. The command then exits with status 1.

Give it several notebooks at once, or a shell glob (`Homework/*/*.ipynb`).

## Rules

### `repeat-flags`: `%%showcalc --repeat-for` becomes a `for` loop

`%%showcalc --repeat-for "i in comps"` (or `-r`) ran the cell's code once for each value, with the loop variable set but never written in the cell. `--repeat-n N` (`-n`) ran it N times. Both were removed: `%%showcalc` shows a `for` loop in the cell, as each equation once and then a line per pass.

```python
%%showcalc --repeat-for " i in ['N2', 'O2', 'Ar', 'm'] "
mf[i] = y[i]*M[i]/M['m']
```

becomes

```python
%%showcalc
for i in ['N2', 'O2', 'Ar', 'm']:
    mf[i] = y[i]*M[i]/M['m']
```

`--repeat-n 3` becomes `for _ in range(3):`. The cell's other flags stay. The lines of a string written over several lines aren't indented, since that would change the string.

### `template-imports`: a template import becomes `setup()`

`from kilojoule.templates.<name> import *`, `from kilojoule.fluids import *`, `from kilojoule.thermo import *` and `from kilojoule.heat import *` each set up a notebook in their own way. They become one import line and a `setup()` call:

```python
from kilojoule.templates.kSI_C import *
```

becomes

```python
from kilojoule import *
setup("thermo", units="kSI", T="degC")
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

**Until 1.0, old imports still run.** Each template module is now a shim. Importing it raises a `KilojouleDeprecationWarning`, shown every time, that gives the two lines replacing it. The shim then runs that `setup()` (which prints its usual line) and gives the names `from kilojoule import *` gives, plus the template's own extras:

- `kilojoule` (the module)
- the humid-air templates' `humidair` and `water` property objects, in the units they had
- `bisect` and `scipy` (`templates.ht`, `templates.fluids`)
- `sine`, `cosine` and the other spelled-out trigonometric names (`templates.fluids`)
- `export_html` (`kilojoule.fluids`)

In the thermo and fluids templates the `k` column is dimensionless again, as the ratio of specific heats. Running a later `setup()` puts it back. A notebook that imports two templates runs both `setup()`s, so the second one empties the `states` table. Removing the shims at 1.0 is in [roadmap.md](roadmap.md#9-imports-and-setup).

**What changes when a migrated notebook runs.**

- Property objects created after `setup()` answer in its units: `realfluid.Properties("Water")` in a `units="kSI"` thermo notebook gives specific heats per K, where the old default was per Δ°C. Adding such a value to a temperature in °C raises `OffsetUnitCalculusError`; convert the temperature (`T.to("K")`) or give the object `unit_system="kSI_C"`. Notebooks that used the `ht` template had property objects in `kSI_C`; for one that works in °C, `setup("heat transfer", units="kSI", T="degC")` gives them back. (`T="degC"` alone isn't enough: the `SI_C` system gives specific heats and conductivities per K.)
- Property diagrams follow the object's units too, so a T–s diagram in a `units="kSI"` notebook has its temperature axis in K. Limits set with `Ts.ax.set_ylim(bottom=-30, top=80)` are in the axis's units: meant as °C, they hide every line, and labeling one raises an error saying it is outside the diagram. Write them in K (`bottom=243.15, top=353.15`).
- USCS tables have US units in every column (mdot in lb/s, Vdot in ft³/s, M in lb/lbmol, N in lbmol, R, c_p and c_v in Btu/(lb·°R)).
- In heat-transfer notebooks, `Summary()` shows the `states` table, as it does in thermo notebooks; the `ht` template had none.

### `gamma-column`: the column `k[...]` becomes `gamma[...]`

In a notebook that used a thermo template, the table column for the ratio of specific heats is `gamma`, since `k` is the thermal conductivity everywhere in kiloJoule (D21). `k['mix'] = c_p['mix']/c_v['mix']` becomes `gamma['mix'] = c_p['mix']/c_v['mix']`. Names in strings are renamed too, as solution checks write them (`store_solutions("T[2] k['mix']".split())`), so regenerate the notebook's stored solution hashes after migrating it. A cell is left alone, with a note, if the notebook also assigns `k` itself.

### `humidair-object`: the humid-air object is created in the notebook

The humid-air templates created an object named `humidair`. `from kilojoule import *` exports the module of that name, so the notebook creates the object, as `air`, and uses it:

```python
from kilojoule.templates.humidair_USCS_F import *
psych = humidair.psychrometric_chart()
states.fix(1, humidair)
```

becomes

```python
from kilojoule import *
setup("humid air", units="USCS", T="degF")
air = humidair.Properties()
psych = air.psychrometric_chart()
states.fix(1, air)
```

The object is `humid_air` if the notebook already uses the name `air`. A notebook that used the template's `water` object gets `water = realfluid.Properties("Water")`. `humidair.Properties(...)` and comments are left as they are.
