---
title: Styles by role
status: draft
updated: 2026-12-26
---

# Styles by role

`%%kilojoule` marks a symbol or a line by its *role*: an unknown, a design variable, a value the solver found, a value the optimizer picked, a known value, a result, or a line you marked for emphasis. Each role has one style, set in one place, so the notebook and the PDF look the same everywhere.

| Role        | What it marks                                                                                        | Default                        |
| ----------- | ---------------------------------------------------------------------------------------------------- | ------------------------------ |
| `unknown`   | a name or table entry with no value yet, wherever it's shown                                          | a `?` under it                 |
| `design`    | a design variable, `kj.Design(...)`, that the optimizer picks but hasn't yet                          | an open diamond under it       |
| `solved`    | a name or table entry whose value the solver found ([Solving equations](solver.md)), in its report and where later lines use it | none; a check mark with `mark_resolved` |
| `optimized` | a design variable the optimizer has picked a value for ([Optimizing a design](optimizer.md)), in its report and where later lines use it | none; a filled diamond with `mark_resolved` |
| `known`     | a name or table entry with a value, in a calculation's symbolic form                                  | none                           |
| `result`    | a calculation's result (the `r` stage), and each pass's result in a loop                              | none                           |
| `emphasis`  | a line marked `#[emph]`, or `kj.Equation(..., emph=True)`: what `#[box]` would box                    | double underlined              |

The defaults are black marks and rules, so the equations look like the rest of the page:

$$\underset{?}{h} = c_p \cdot \left( \underset{?}{T_2} - T_1 \right) \qquad w_c = c_p \cdot T_1 \cdot \left( {\underset{\diamond}{r_p}}^{0.286} - 1 \right) \qquad \eta = \underline{\underline{0.537}}$$

A value that has been found is an ordinary value, so by default it looks like one. The solver's and the optimizer's reports still say which values they found.

## Marking found values

To mark found values too, turn on `styles.mark_resolved`:

```python
kj.setup("thermo", styles={"mark_resolved": True})
```

A value the solver found then has a check mark under it, and a design variable the optimizer picked has its diamond filled in, in the reports and wherever later lines use the value:

$$\underset{\checkmark}{T_2} = 374.63\ \mathrm{K} \qquad \underset{\blacklozenge}{r_p} = 14.777 \qquad \tau = \frac{\underset{\checkmark}{T_2}}{T_1}$$

The switch applies to a role with no style of its own. Give `solved` or `optimized` a style and that style is used, whatever the switch says.

## A style

A style is a mark, a color, a decoration, any of them together, or none:

```python
import kilojoule as kj
from kilojoule.symbols import *

kj.Style(mark="?")                  # a ? under the symbol
kj.Style(mark="check", color="teal")
kj.Style(color="red", decoration="underline")
kj.Style(decoration="boxed")
kj.Style("yellow", "shaded")        # a highlighter
kj.Style()                          # no highlight
```

- Marks: `?`, `check`, `circle`, `filled circle`, `diamond`, `filled diamond`, `square`, `filled square`, `triangle`, `star`. A mark sits under the symbol, one size smaller. These are the ones every renderer draws.
- Colors: `red`, `green`, `blue`, `cyan`, `magenta`, `yellow`, `black`, `gray`, `white`, `darkgray`, `lightgray`, `brown`, `lime`, `olive`, `orange`, `pink`, `purple`, `teal`, `violet`. These are the names LaTeX (`xcolor`), MathJax and KaTeX all know. Any other name is an error, because KaTeX would quietly draw it in black and LaTeX would stop on it. A color colors the symbol and its mark.
- Decorations: `underline`, `double underline`, `boxed`, `bold`, `shaded`.
- `shaded` puts the symbol on a background, like a highlighter. Its color is the background's: `lightgray` (the default, with no color), `yellow`, `pink`, `cyan`, `lime` or `orange`. The symbol on it is always black, so it reads in a dark theme too; a darker color is an error. A shade prints as gray, so it survives a grayscale copy, and it's drawn at each size, in an exponent too.
- A style is exactly what you give it: `{"color": "blue"}` has no mark and no decoration.

> [!note] What to expect from a style
> - A mark adds a little depth under its symbol, so parentheses around a marked symbol are drawn slightly taller, and a line of text with one is slightly further from the next.
> - Printed in grayscale, or read by someone who can't tell red from green, a color alone is lost. Pair a color with a mark or a decoration. `purple` and `lime` are also different colors in a PDF than on screen, and purple and blue are hard to read on a dark theme.
> - `shaded` isn't drawn in an HTML page that nbconvert exports, where the math is drawn by MathJax 2: the symbol shows as red `\colorbox` text. It's drawn in VS Code, JupyterLab and a PDF.
> - Bold is available but isn't a default, because a bold symbol usually means a vector.

## Setting styles

Styles are settings (`styles.unknown`, `styles.design`, `styles.solved`, `styles.optimized`, `styles.known`, `styles.result`, `styles.emphasis`, and the switch `styles.mark_resolved`), so they're set like any other:

```python
kj.setup("thermo", styles={"unknown": {"mark": "circle"}, "solved": {"mark": "filled circle"}})

kj.params["styles.result"] = kj.Style("purple")
with kj.params.context(styles={"known": {"color": "teal"}}):
    ...
```

A style can also go in a profile (`[profiles.me321]` with `styles = { emphasis = { decoration = "boxed" } }`), or in the `[styles]` section of your own `kilojoule.toml`, which applies to every notebook you open, since styles never change a value:

```toml
[styles]
mark_resolved = true
unknown = { mark = "?", color = "red" }
emphasis = { color = "blue", decoration = "double underline" }
```

`kj.setup()` starts from the defaults and your own file each time, so deleting an argument and running the cell again takes effect.

## `#[emph]`

`#[emph]` puts what `#[box]` would box in the emphasis style: a calculation's last stage shown, or an equation's last line. With both, the emphasis is inside the box.

```python
%%kilojoule
Wdot_net = Wdot_t - Wdot_c          #[emph]
eta_th = Wdot_net/Qdot_in           #[emph box]
#= Qdot - Wdot = mdot*(h[2] - h[1])  #[emph]
```

It works where `box` does: on calculations, `#=` lines, `==` statements and `kj.Equation(...)` statements, and on a `#=` line in a loop's body. The rubric shows a line without its emphasis, as it does without its box. See [Display options](rubrics.md#display-options) for the other markers.

## Where roles apply

- `design` styles a design variable where `unknown` would style an unknown: in a line's symbolic and substituted forms, and in the cell's list of unknowns, which calls it "a design variable". Its own line reads `r_p = design variable`. A design variable is an unknown until the optimizer picks its value, so "the optimizer picks this" reads differently from "this is missing". An `Unknown(..., bounds=...)` is still an unknown.
- `optimized` styles a design variable once the optimizer has picked its value: in the report's line with the optimum, and where lines use the value. The line that declares it and the report's range and derivation keep the `design` style, since there it's still the variable being chosen.
- A placeholder, `x = ...`, is shown as the target equal to a `?` in the `unknown` style, without that style's own `?` mark. The same goes for the word "unknown" where a value with no name of its own is listed, as in `Q = unknown kJ`: neither needs a `?` under it to say so.
- `known` styles names and table entries whose value is a number, an array or a quantity. It doesn't style a calculation's target (the line is what gives it its value), a subscript's index (the `i` in `T[i]`), a loop's variable, or a name a `sum(... for i in ...)` binds.
- A shown equation (`#=`, `Equation`) uses general symbols in its symbolic form, so no role applies there. Its substituted line highlights unknowns.
- Every style is expanded into plain LaTeX (`\underset`, `\color`, `\underline`, `\boxed`, `\boldsymbol`, and `\colorbox` in a `\mathchoice` for `shaded`). All but `\colorbox` were checked in pdfLaTeX, XeLaTeX, LuaLaTeX, MathJax 2, MathJax 3 and KaTeX. In a PDF, the check mark and the filled shapes come from `amssymb`, which nbconvert's template and kiloJoule's own load.
