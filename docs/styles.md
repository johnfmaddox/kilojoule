---
title: Styles by role
status: draft
updated: 2026-12-27
---

# Styles by role

`%%kilojoule` marks a symbol or a line by its *role*: an unknown, a design variable, a value the solver found, a value the optimizer picked, a known value, a result, or a line you marked for emphasis. Each role has one style, set in one place, so the notebook and the PDF look the same everywhere.

| Role        | What it marks                                                                                        | Default                        |
| ----------- | ---------------------------------------------------------------------------------------------------- | ------------------------------ |
| `unknown`   | a name or table entry with no value yet, wherever it's shown                                          | gray, with a raised orange dot ahead of it |
| `design`    | a design variable, `kj.Design(...)`, that the optimizer picks but hasn't yet                          | gray, with a small raised blue diamond ahead of it |
| `solved`    | a name or table entry whose value the solver found ([Solving equations](solver.md)), in its report and where later lines use it | none; a check mark under it with `mark_resolved` |
| `optimized` | a design variable the optimizer has picked a value for ([Optimizing a design](optimizer.md)), in its report and where later lines use it | none; a filled diamond under it with `mark_resolved` |
| `known`     | a name or table entry with a value, in a calculation's symbolic form                                  | none                           |
| `result`    | a calculation's result (the `r` stage), and each pass's result in a loop                              | none                           |
| `emphasis`  | a line marked `#[emph]`, or `kj.Equation(..., emph=True)`: what `#[box]` would box                    | double underlined              |
| `uncertainty` | the ± and what follows it, where a value is shown with its [uncertainty](uncertainty.md)            | gray and small, by the [digit style](uncertainty.md#coloring-the-digits) |
| `correlation_uncertainty` | the same for a [correlation's](uncertainty.md#correlations) own ± | orange and small, by the digit style |
| `uncertain_digits` | a value's digits from the first one its [uncertainty reaches](uncertainty.md) | gray, by the digit style |
| `correlation_digits` | the digits ahead of those that only a correlation's uncertainty reaches | orange, by the digit style |

What has no value yet is gray, with a small mark raised ahead of it; a result you emphasize has a black double rule:

$${\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu h}}} = c_p \cdot \left( {\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu T_2}}} - T_1 \right) \qquad w_c = c_p \cdot T_1 \cdot \left( {{\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu r_p}}}}^{0.286} - 1 \right) \qquad \eta = \underline{\underline{0.537}}$$

The mark sits where an exponent would, on the other side, so a line with an unknown is no taller than a line without one, and the parentheses around it keep their size. The dot is the logo's orange (`#E07A2F`) and the diamond a lighter tint of its blue (`#3B82C4`); both read on a light and on a dark theme, and in a grayscale print the two still differ by shape.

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

A style is a mark, a color, a decoration, a size, any of them together, or none. A mark has its own color and position:

```python
import kilojoule as kj
from kilojoule.symbols import *

kj.Style(mark="?")                  # a ? under the symbol
kj.Style(mark="?", mark_position="ahead")              # a raised ? ahead of it
kj.Style("gray", mark="filled circle", mark_color="#E07A2F", mark_position="ahead")   # the default for an unknown
kj.Style(mark="check", color="teal")
kj.Style(color="red", decoration="underline")
kj.Style(decoration="boxed")
kj.Style("yellow", "shaded")        # a highlighter
kj.Style("gray", size="small")      # gray, at an exponent's size: the default for an uncertainty
kj.Style()                          # no highlight
```

A `size` is `"small"` (the size of an exponent) or `"smaller"`. It's what sets an uncertainty back from its value: `kj.params["styles.uncertainty"] = None` writes the ± as the value is written, and `kj.Style(size="smaller")` smaller still, in the value's color.

The last four roles in the table go together, so one setting styles them all: `display.digit_style`, for a course or a notebook, `--digit-style` for a cell and `#[digit_style=...]` for a line ([Coloring the digits](uncertainty.md#coloring-the-digits)). Their own settings are `"auto"`, which is as that one has them, until you give one a style.

- Marks: `?`, `check`, `circle`, `filled circle`, `diamond`, `filled diamond`, `square`, `filled square`, `triangle`, `star`. These are the ones every renderer draws.
- Mark positions (`mark_position`): `below`, under the symbol, which is what a style with a mark gets unless it says otherwise; or `ahead`, raised in front of the symbol. A mark below makes the line taller (see the note); a mark ahead doesn't.
- Mark colors (`mark_color`): any color a style can have. Without one, the mark has the symbol's color.
- Colors: `red`, `green`, `blue`, `cyan`, `magenta`, `yellow`, `black`, `gray`, `white`, `darkgray`, `lightgray`, `brown`, `lime`, `olive`, `orange`, `pink`, `purple`, `teal`, `violet`. These are the names LaTeX (`xcolor`), MathJax and KaTeX all know. Any other name is an error, because KaTeX would quietly draw it in black and LaTeX would stop on it. Any other color is given as `"#RRGGBB"`, such as `"#E07A2F"` (see the note for what that means in a PDF). A color colors the symbol, and its mark unless the mark has a color of its own.
- Decorations: `underline`, `double underline`, `boxed`, `bold`, `shaded`.
- `shaded` puts the symbol on a background, like a highlighter. Its color is the background's: `lightgray` (the default, with no color), `yellow`, `pink`, `cyan`, `lime` or `orange`. The symbol on it is always black, so it reads in a dark theme too; a darker color is an error. A shade prints as gray, so it survives a grayscale copy, and it's drawn at each size, in an exponent too.
- A style is exactly what you give it: `{"color": "blue"}` has no mark and no decoration.

> [!note] What to expect from a style
>
> - A mark below its symbol adds depth under it. Parentheses around the symbol grow to match, up as well as down, so a line with one sits 60 to 100% further from the next, depending on the renderer. A mark ahead of its symbol adds nothing.
> - A `"#RRGGBB"` color is written into the notebook as MathJax and KaTeX read it, `\color{#E07A2F}`. LaTeX can't read that, so kiloJoule's own PDF routes ([`export_pdf()`](exporting.md), worksheets, answer keys and rubrics) rewrite it as `\color[HTML]{E07A2F}` before they compile. Plain `jupyter nbconvert --to pdf` doesn't, and stops with an error at the first one. The defaults for `unknown`, `design` and a correlation's digits use such colors, so use `export_pdf()`, or give those roles named colors and set `display.digit_style` to `matched,gray,orange`.
> - An export has the notebook's styles unless you ask for a plainer one: `export_pdf(style="report")` is in black ([A plainer look](exporting.md#a-plainer-look)).
> - Printed in grayscale, or read by someone who can't tell red from green, a color alone is lost. Pair a color with a mark or a decoration, or [turn colors off](#without-color). `purple` and `lime` are also different colors in a PDF than on screen, and purple and blue are hard to read on a dark theme.
> - `shaded` isn't drawn in an HTML page that nbconvert exports, where the math is drawn by MathJax 2: the symbol shows as red `\colorbox` text. It's drawn in VS Code, JupyterLab and a PDF.
> - In a table of states or processes, the digits and the ± have their styles too, decorations included. A mark isn't drawn there.
> - Bold is available but isn't a default, because a bold symbol usually means a vector.

## Setting styles

Styles are settings (`styles.unknown`, `styles.design`, `styles.solved`, `styles.optimized`, `styles.known`, `styles.result`, `styles.emphasis`, `styles.uncertainty`, `styles.correlation_uncertainty`, `styles.uncertain_digits`, `styles.correlation_digits`, and the switch `styles.mark_resolved`), so they're set like any other:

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
unknown = { mark = "?", mark_position = "below", color = "red" }
emphasis = { color = "blue", decoration = "double underline" }
```

`kj.setup()` starts from the defaults and your own file each time, so deleting an argument and running the cell again takes effect.

## Without color

`display.no_color` puts a whole notebook in black and grays, for a reader who can't tell some colors apart or for a grayscale print:

```python
kj.setup("thermo", display={"no_color": True})
```

What a color told apart is then told apart some other way:

| What | In color | Without |
| --- | --- | --- |
| an unknown, a design variable | an orange dot, a blue diamond | a gray dot, a gray diamond |
| digits only a correlation's uncertainty reaches | orange | underlined |
| a style of yours that is only a color | that color | underlined |
| a style of yours with a mark or a decoration too | both | the mark or the decoration |
| `shaded` | its color | light gray |
| the lines of a plot | colors | grays with different dashes |
| [error bars](uncertainty.md#on-a-plot) you set a color for | that color | gray |
| a temperature map ([Conduction on a grid](conduction.md)) | a color map | from black to white |
| the parts of the [figure style](figures.md) | colors | grays: arrows differ by shape, materials by pattern |

It applies over the other settings, so a cell's `--digit-style matched,blue,orange` has no color either. To have it in every notebook you open, put `no_color = true` in the `[display]` section of your own `kilojoule.toml` ([Settings files](settings.md)). Run the notebook again after changing it: outputs already in it keep their colors.

> [!note] What it doesn't change
>
> - A color your own code gives a plot (`plt.plot(x, y, color="red")`), and Matplotlib settings you give kiloJoule yourself. In a plot of your own, leave the color out and Matplotlib takes the next gray and dashes.
> - Lines drawn with `kj.figures.SERIES[0]`, `SERIES[1]` and so on have only four grays. Lines drawn one after another get different dashes too, but give each a `linestyle` if it has to be a certain one.
> - The colors of the notebook's code, and pictures that come ready made, such as the formula library's.
> - Two roles you give only a color are both underlined, so give one of them a mark.

## `#[emph]`

`#[emph]` puts what `#[box]` would box in the emphasis style: a calculation's last stage shown, or an equation's last line. With both, the emphasis is inside the box.

```python
%%kilojoule
Wdot_net = Wdot_t - Wdot_c          #[emph]
eta_th = Wdot_net/Qdot_in           #[emph box]
#= Qdot - Wdot = mdot*(specific_enthalpy[2] - specific_enthalpy[1])  #[emph]
```

It works where `box` does: on calculations, `#=` lines, `==` statements and `kj.Equation(...)` statements, and on a `#=` line in a loop's body. The rubric shows a line without its emphasis, as it does without its box. See [Display options](rubrics.md#display-options) for the other markers.

## Where roles apply

- `design` styles a design variable where `unknown` would style an unknown: in a line's symbolic and substituted forms, and in the cell's list of unknowns, which calls it "a design variable". Its own line reads `r_p = ??`, with its units: two marks for a value that is chosen, where an unknown, which is found, has one. A design variable is an unknown until the optimizer picks its value, so "the optimizer picks this" reads differently from "this is missing". An `Unknown(..., bounds=...)` is still an unknown.
- `optimized` styles a design variable once the optimizer has picked its value: in the report's line with the optimum, and where lines use the value. The line that declares it and the report's range and derivation keep the `design` style, since there it's still the variable being chosen.
- A placeholder, `x = ...`, is shown as the target, in the `unknown` style, equal to a plain `?`: the `?` is its value, still to find, and is written as a value is. A name declared unknown reads the same way: `T_s = kj.Unknown("degC")` is shown as $T_s$, with the unknown's mark, equal to a `?` in its units, and so is its entry where the cell's values are listed. An unknown function, `kj.Unknown("degC", of=t)`, is equal to $f(t)$ in its units: some function of $t$, still to find. Both are plain, whatever the `unknown` style is.
- `known` styles names and table entries whose value is a number, an array or a quantity. It doesn't style a calculation's target (the line is what gives it its value), a subscript's index (the `i` in `temperature[i]`), a loop's variable, or a name a `sum(... for i in ...)` binds.
- A shown equation (`#=`, `Equation`) uses general symbols in its symbolic form, so no role applies there. Its substituted line highlights unknowns.
- Every style is expanded into plain LaTeX (`{}^{...}` for a mark ahead, `\underset` for a mark below, `\color`, `\underline`, `\boxed`, `\boldsymbol`, and `\colorbox` in a `\mathchoice` for `shaded`). All but `\colorbox` were checked in pdfLaTeX, XeLaTeX, LuaLaTeX, MathJax 2, MathJax 3 and KaTeX. In a PDF, the check mark and the filled shapes come from `amssymb`, which nbconvert's template and kiloJoule's own load.
