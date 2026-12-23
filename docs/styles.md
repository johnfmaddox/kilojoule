---
title: Styles by role
status: draft
updated: 2026-12-22
---

# Styles by role

`%%showcalc` highlights a symbol or a line by its *role*: an unknown, a design variable, a value the solver found, a known value, a result, or a line you marked for emphasis. Each role has one style, set in one place, so the notebook and the PDF look the same everywhere.

| Role       | What it highlights                                                                                  | Default                  |
| ---------- | --------------------------------------------------------------------------------------------------- | ------------------------ |
| `unknown`  | a name or table entry with no value yet, wherever it's shown                                         | red, underlined          |
| `design`   | a design variable, `kj.Design(...)`, that the optimizer picks but hasn't yet                            | purple, boxed            |
| `solved`   | a name or table entry whose value the solver found ([Solving equations](solver.md)), in its report and where later lines use it | lime, shaded             |
| `known`    | a name or table entry with a value, in a calculation's symbolic form                                 | none                     |
| `result`   | a calculation's result (the `r` stage), and each pass's result in a loop                             | none                     |
| `emphasis` | a line marked `#[emph]`, or `kj.Equation(..., emph=True)`: what `#[box]` would box                      | blue, double underlined  |

## A style

A style is a color, a decoration, both, or neither:

```python
import kilojoule as kj
from kilojoule.symbols import *

kj.Style(color="red", decoration="underline")
kj.Style(decoration="boxed")        # print-friendly: no color needed
kj.Style("yellow", "shaded")        # a highlighter
kj.Style()                          # no highlight
```

- Colors: `red`, `green`, `blue`, `cyan`, `magenta`, `yellow`, `black`, `gray`, `white`, `darkgray`, `lightgray`, `brown`, `lime`, `olive`, `orange`, `pink`, `purple`, `teal`, `violet`. These are the names LaTeX (`xcolor`), MathJax and KaTeX all know. Any other name is an error, because KaTeX would quietly draw it in black and LaTeX would stop on it.
- Decorations: `underline`, `double underline`, `boxed`, `bold`, `shaded`.
- `shaded` puts the symbol on a background, like a highlighter. Its color is the background's: `lightgray` (the default, with no color), `yellow`, `pink`, `cyan`, `lime` or `orange`. The symbol on it is always black, so it reads in a dark theme too; a darker color is an error. A shade prints as gray, so it survives a grayscale copy, and it's drawn at each size, in an exponent too.
- A style is exactly what you give it: `{"color": "blue"}` has no decoration.

Printed in grayscale, or read by someone who can't tell red from green, a color alone is lost. Each default therefore pairs its color with a decoration, no two defaults share one, and a style you set should do the same. Bold is available but isn't a default, because a bold symbol usually means a vector.

## Setting styles

Styles are settings (`styles.unknown`, `styles.design`, `styles.solved`, `styles.known`, `styles.result`, `styles.emphasis`), so they're set like any other:

```python
kj.setup("thermo", styles={"unknown": {"color": "blue", "decoration": "boxed"}})

kj.params["styles.result"] = kj.Style("purple")
with kj.params.context(styles={"known": {"color": "teal"}}):
    ...
```

A style can also go in a profile (`[profiles.me321]` with `styles = { emphasis = { decoration = "boxed" } }`), or in the `[styles]` section of your own `kilojoule.toml`, which applies to every notebook you open, since styles never change a value:

```toml
[styles]
unknown = { color = "orange", decoration = "underline" }
emphasis = { color = "purple", decoration = "double underline" }
```

`kj.setup()` starts from the defaults and your own file each time, so deleting an argument and running the cell again takes effect.

## `#[emph]`

`#[emph]` puts what `#[box]` would box in the emphasis style: a calculation's last stage shown, or an equation's last line. With both, the emphasis is inside the box.

```python
%%showcalc
Wdot_net = Wdot_t - Wdot_c          #[emph]
eta_th = Wdot_net/Qdot_in           #[emph box]
#= Qdot - Wdot = mdot*(h[2] - h[1])  #[emph]
```

It works where `box` does: on calculations, `#=` lines, `==` statements and `kj.Equation(...)` statements, and on a `#=` line in a loop's body. The rubric shows a line without its emphasis, as it does without its box. See [Display options](rubrics.md#display-options) for the other markers.

## Where roles apply

- `design` styles a design variable where `unknown` would style an unknown: in a line's symbolic and substituted forms, and in the cell's list of unknowns, which calls it "a design variable". Its own line reads `r_p = design variable`. A design variable is an unknown until the optimizer (roadmap feature 14) picks its value, so "the optimizer picks this" reads differently from "this is missing". An `Unknown(..., bounds=...)` is still an unknown.
- `known` styles names and table entries whose value is a number, an array or a quantity. It doesn't style a calculation's target (the line is what gives it its value), a subscript's index (the `i` in `T[i]`), a loop's variable, or a name a `sum(... for i in ...)` binds.
- A shown equation (`#=`, `Equation`) uses general symbols in its symbolic form, so no role applies there. Its substituted line highlights unknowns.
- Every style is expanded into plain LaTeX (`\color`, `\underline`, `\boxed`, `\boldsymbol`, and `\colorbox` in a `\mathchoice` for `shaded`), which LaTeX, MathJax and KaTeX all draw.
