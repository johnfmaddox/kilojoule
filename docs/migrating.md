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
