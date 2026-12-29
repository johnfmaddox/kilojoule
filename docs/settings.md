# Settings files

kiloJoule reads its settings from files named `kilojoule.toml`. There are two kinds:

- **A course's**, in the notebook's folder or any folder above it. It defines *profiles*, sets of settings a notebook takes by naming one: `kj.setup("heat transfer", profile="me325")`.
- **Your own**, in `%APPDATA%\kilojoule` on Windows or `~/.config/kilojoule` elsewhere. It says how results look in every notebook you open, and never changes a value.

A notebook reads every `kilojoule.toml` above it, the nearest first and your own last. If two of them define the same profile differently, `kj.setup()` stops and says so.

## In VS Code

[kiloJoule's extension](editor.md) has a **Settings** view, which shows:

- **This notebook:** the profile it names, and other settings that aren't at their defaults. Click one to go to the line that sets it.
- **What calculations show**, **Solver and optimizer** and **Uncertainty:** the settings to change most often, each with its value and what gives it. Click one to pick another value, which is written into the notebook's `setup()` line ([more](editor.md#settings-files)).
- **Each file that applies**, with what it sets. A yellow triangle or a red cross marks a line with something wrong, and a crossed circle a section that does nothing where it is.
- **Make one for this folder…** and **Make my own…**, when there's no such file yet. The new file has the usual settings in it, explained, with `#` in front of those to turn on.

While you edit a `kilojoule.toml`, mistakes are underlined. Ctrl+Space lists the sections, settings and values that can go where the cursor is, and pointing at a setting says what it's for. A problem bank's `bank.toml` and `problem.toml`, and a [grading folder's](grading.md) `grading.toml`, get the same help.

After you save the file, run the notebook's `kj.setup()` cell again to use the change.

## In a terminal

```bash
kilojoule settings                     # the files for this folder, and what they set
kilojoule settings files "Homework 3"  # for another folder
kilojoule settings check               # check them
kilojoule settings check HT/bank.toml  # check one file
kilojoule settings check ME325-2027sp.md  # a course file or an assignment file
```

`check` finds what `kj.setup()` would stop at, and what it passes over without a word, such as a `[display]` section in a course's file. It ends with an error if a file has a mistake in it, and not for a warning.

For another editor that checks TOML with a JSON Schema, `kilojoule settings schema` writes one. Add `bank.toml`, `problem.toml` or `grading.toml` for theirs.

## What goes in a course's file

```toml
[profiles.me325]
units = { system = "kSI", T = "degC" }
textbook = "bergman7"

[profiles.me325.display]
significant_figures = 4

[homework]
format = "pdf"
```

| Section | What it's for |
|---|---|
| `[profiles.<name>]` | what a notebook that names the profile gets |
| `[nomenclature]` | [the symbol each full name is shown and written as](nomenclature.md), for every notebook under the file |
| `[conventions.<name>]` | [where *h* and *s* are zero](conventions.md) for some substances |
| `[homework]` | [the format homework is turned in as, and the web pages it's turned in on](homework.md#what-a-course-takes) |
| `[problems]` | [the folders of problem banks](problems.md) |
| `[grading]` | [how close an answer counts as close](rubrics.md) |
| `[walkthrough]` | [the colors of a course's walkthroughs](walkthroughs.md#colors), and whether they type what changes |

A profile can set:

| Key | What it sets |
|---|---|
| `preset` | the preset, if `kj.setup()` doesn't name one: `"heat transfer"`, `"thermo"` … |
| `units` | the unit system and the temperature unit |
| `textbook` | the book whose equation numbers [formulas](formulas.md) cite |
| `convention` | where *h* and *s* are zero |
| `display`, `styles`, `names`, `matplotlib` | how results, names and plots look |
| `nomenclature` | [symbols](nomenclature.md) to change from the course's |
| `aliases`, `properties` | [property names](property-names.md) |
| `solver`, `optimize` | how [the solver](solver.md) and [the optimizer](optimizer.md) search |
| `uncertainty` | which values carry an [uncertainty](uncertainty.md#turning-it-off): typed numbers, property values, correlations, or none |
| `worksheet` | a printed [worksheet's](assignments.md) style |

## What goes in your own

`[display]`, `[styles]`, `[names]`, `[nomenclature]`, `[abbreviations]`, `[matplotlib]` and `[formulas]` apply to every notebook by themselves:

```toml
[display]
significant_figures = 4

[matplotlib]
"figure.dpi" = 120
```

> [!warning]
> In a course's file these sections do nothing at the top level, other than `[nomenclature]`, which `kj.setup()` reads from a course's file as it finds the course's formulas. Put the others in a profile, as `[profiles.me325.display]`.

Settings that can change a result (`units`, `properties`, `solver`, `optimize`), or its uncertainty (`uncertainty`), go in a profile, in either kind of file, so the notebook says it uses them.

A matplotlib setting's name goes in quotes, because it has a dot in it. `kj.params.describe()` lists every setting with its value now.
