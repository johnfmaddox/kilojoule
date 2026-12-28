---
title: kiloJoule roadmap to 1.0
status: draft
updated: 2026-12-23
---

# kiloJoule roadmap to 1.0

The working plan for the syntax and features to settle before the Spring 2027 term. Each section restates the goal, describes what exists today, and gives a **Proposal** to accept, change, or reject. Choices that block work are collected under [Decisions](#decisions).

Breaking changes are welcome until 1.0. They land in the December 2026 – early January 2027 window, so the spring term starts on syntax that then stays fixed.

**Course notebooks are not kept in step (decided 2026-12-17).** A clean, working library comes first. Features don't need migration rules, compatibility shims or per-change notebook updates. Once the features are in place, the course notebooks are updated or rewritten in one pass, which may also replace examples and homework problems. A breaking change notes what it breaks, and golden-output entries it breaks are updated or dropped, not fixed in the notebooks.

## Goals

- Developing a solution should feel like working on paper: write down what you know, see where the gaps are, fill them in piece by piece.
- The same code produces visually appealing documentation: the live notebook, the PDF export, and the grading rubric.

## Syntax guidelines

1. **Valid Python everywhere.** Code in a `%%showcalc` cell must also run as ordinary Python with kilojoule imported, in a plain cell or outside Jupyter.
   *Working rule:* showcalc may be more lenient than plain Python only where plain Python would raise an error (an undefined name, a missing table entry). It never gives a different value for code that runs in plain Python.
2. **No hidden surprises.** Avoid conventions where library behavior could quietly produce a wrong result. A convention with a low chance of surprising the user is described for consideration before it's adopted.
   *Working rule:* every leniency is visible in the output (unknowns are highlighted and listed at the end of the cell) and can be turned off.
3. **Re-running gives the same result.** Running the same code twice gives the same output, without restarting the kernel to clear the workspace.
   *Working rule:* symbolic and partial results never become ordinary namespace values. They live in a registry that records where each value came from, and they're cleared and recomputed on every run. Solver results are the exception (D94): they're ordinary values, so plain cells can use them, and the registry records which equations and cells gave each one; running one of those cells again clears it first.
   *Proposal:* showcalc also records which names each cell defined, so a name that a cell stops defining doesn't silently keep its old value. `setup()` resets everything, so "Run All" always starts clean (feature 9). For re-running a single cell:
   - **With a cell ID** (VS Code, JupyterLab: `ExecutionInfo.cell_id`): names the cell defined last time, and that no other cell has redefined since, are removed before it runs. A note in the output lists them.
   - **Without one** (CoCalc sends `None`, checked 2026-12-09): showcalc matches the cell to its previous version by text similarity (`difflib`). That match can be wrong, for example with two near-identical cells, so it only warns and never deletes: "This cell defined `T_s` last time but doesn't now; `T_s` still holds 300 K from that run."
4. **Standard library first.** Prefer `ast`, `tokenize`, `symtable`, `contextvars`, `difflib`, and `re` over third-party packages where practical.
5. **Proposal: color is never the only cue.** PDFs get printed in grayscale and some readers are color-blind, so each highlight pairs color with a second cue (a box, an underline, a mark). Styles are defined once, by role (see [Styles by role](#styles-by-role)).

## How the pieces fit

```mermaid
flowchart LR
  P["Parse<br/>AST + comment metadata"] --> E["Evaluate<br/>values, unknowns, provenance"]
  E --> R["Render<br/>LaTeX with roles and styles"]
  R --> N[Notebook]
  R --> F[PDF export]
  R --> G[Rubric]
  E <--> S["Equation registry<br/>and solver"]
```

Today these stages are interleaved: `display.FormatCalculation` builds LaTeX strings while it evaluates. Separating them ([Refactor A](#a-showcalc-pipeline-and-the-ast)) makes each feature below a change to one stage. Metadata is a parse change, unknowns are an evaluate change, and highlighting is a render change.

Dependencies:

- Refactor A comes before features 1, 2, 3, and 13.
- Feature 13 (loops and branches) uses feature 1's metadata (`passes=`, `hide`) to change how a loop is shown.
- Feature 4 (solver) builds on feature 3 (unknowns).
- Feature 14 (optimization) builds on feature 4: each trial point is a solve with the design variables fixed.
- Feature 15 (formula library) uses feature 2's equation grammar and display forms (D41) and feature 1's markers; its calculations are D26 lines and its equations `==` statements (D2), so the solver (4) uses them without new rules. Its sets are found as feature 12 finds `kilojoule.toml` files, and it cites through feature 11's `references`.
- Feature 18 (mixtures, reactions and equilibrium) builds on D19's mixture rules (feature 5), Refactor C's per-state substances, feature 17's processes (which it extends to several inlets and outlets) and feature 11's NASA data; its extent-of-reaction method and flame temperatures need the solver (4).
- Feature 5 (substance units) and Refactor C (QuantityTable) interact: a combined-cycle `states` table holds air and water states in the same `h` column.
- Feature 5 builds on feature 11's substance registry, which resolves `kg_H2O` and `kg_water` to one substance through its InChIKey and provides the molar masses for mass-to-mole conversions.
- Feature 12 (parameters) is where `setup()` (feature 9) stores its settings, and where feature 10's display unit, feature 8's table format and feature 2's styles are configured.
- Feature 12's `"standard"` default (D15) moves idealgas's water and air, and realfluid's air, to one zero per substance. That changes their values by a constant, so it lands together with the `"legacy"` convention (whether `"legacy"` is still wanted, now that notebooks are rewritten rather than migrated, is open). Feature 11's shared core is where the zeros are applied.

## Planned features

### 1. Comment metadata

**Goal.** One syntax for comments that decorate a line:

- rubric points (exists)
- equation labels for references
- boxing or emphasis
- hiding a line
- a per-line display style, for the notebook and the rubric
- LaTeX passthrough (rarely needed, so it can be longer)

**Today.** Rubric markers: `#[3]`, `#[-]`, `#[+]`, `#[3 sr]`, `#[3 @c]`, and `<!--[2]-->` in Markdown cells (see [rubrics.md](rubrics.md)). The grammar is strict, so unit comments such as `# [kPa]` are never read as markers.

**Proposal.** Keep the bracket at the start of a comment and extend what can go inside it. Tokens are separated by spaces or commas.

| Token                                  | Meaning                                                                          |
| -------------------------------------- | -------------------------------------------------------------------------------- |
| `3`, `3 pts`                           | rubric points (unchanged)                                                        |
| `-`, `+`                               | rubric item without points; added to the previous item (unchanged)               |
| `@c`                                   | rubric part (unchanged)                                                          |
| `3 sr`                                 | rubric display letters after a point value (unchanged)                           |
| `eq:first-law`                         | equation label, referenced as `\eqref{eq:first-law}`                             |
| `box`                                  | box the result                                                                   |
| `emph`                                 | apply the `emphasis` style                                                       |
| `hide`                                 | run the line but don't display it                                                |
| `show=sr`                              | stages shown in the notebook (s symbolic, n numbers, r result); rubric default   |
| `passes=8`, `passes=all`               | passes of a loop shown (feature 13)                                              |
| `factors=off`, `factors=on`            | unit conversions as factors in the substituted form (feature 16)                 |
| `solve=numeric`, `symbolic`, `auto`    | how the solver solves the group of equations with this line's (feature 4, D99)   |
| `tex.before="…"`, `tex.after="…"`      | raw LaTeX added before or after the equation, taken literally                    |
| `tex.symbolic="…"`                     | raw LaTeX that replaces the generated symbolic form                              |

```python
%%showcalc
T[2] = T[1]*(p[2]/p[1])**((k-1)/k)      #[eq:isentropic box]
Wdot_c = mdot*c_p*(T[2] - T[1])         #[3 @b show=sr] Compressor power
check = helper(T[2])                    #[hide]
eta = Wdot_net/Qdot_in                  #[tex.after="\quad\text{(cycle)}"]
```

- Attachment works as for rubric markers: at the end of a line, metadata applies to that statement; on its own line, to the statement below.
- If the first token isn't recognized, the comment is an ordinary comment. That keeps `# [kPa]` and `# [s]` safe. Flag words are chosen so none is a pint unit name, and a unit test checks this.
- If the first token is recognized but a later one isn't (`#[3 bxo]`), kilojoule warns instead of silently ignoring it.
- Cell-wide defaults stay as magic flags (`%%showcalc --rubric sr`). Notebook-wide defaults go in a settings object. The rubric display already has one, `set_rubric_display("sr")` (added 2026-12-09), which can fold into `setup()` (feature 9).
- These are comments, so plain Python ignores them (guideline 1).

**Step 1, done 2026-12-13: `hide`, `box` and `show=`.** The marker grammar in `kilojoule/rubric/_markers.py` takes display options alone (`#[hide]`) or after a rubric item's options (`#[3 show=r box]`). `scan_options` attaches them to statements by the rubric rules, and `assemble_equation` builds the equation from the `show=` stages, boxing the last. A comment that starts like a marker but has a word kilojoule doesn't know is an ordinary comment, with a warning (guideline 2). The warning is logged when the cell runs and listed by `export_rubric()`, as are options with no statement to attach to, `box` or `show=` on a statement that isn't a calculation, and options in Markdown or in a cell without `%%showcalc`. `show=` replaces the cell's display for its line. It is also the line's rubric display, after a marker's letters, `--rubric` and `set_rubric_display()`. A hidden calculation with a rubric marker still goes in the rubric. Documented in [rubrics.md](rubrics.md#display-options). Still to do: ~~`tex.*`~~ (step 3), ~~`eq:` labels~~ (step 2), ~~`emph`~~ (step 4, with styles by role) and ~~`passes=`~~ (done with feature 13).

**Equation numbers.** Labels need numbers, and numbering has to survive cells being run out of order (guideline 3). *Proposal:* the PDF export emits real `\label`s and lets LaTeX number by position in the saved notebook, which is reliable. In the live notebook, kilojoule assigns `\tag{n}` numbers itself on a best-effort basis. Whether `\eqref` in a Markdown cell resolves in the live notebook needs a prototype.

**Prototype, 2026-12-17: VS Code's KaTeX.** VS Code draws notebook math (Markdown cells and Markdown output alike) with KaTeX 0.16.47, run here from its own bundle (`ELECTRON_RUN_AS_NODE=1 Code.exe`):

- `\tag{n}` works in `align` and `align*`, one number per block, on any line. `align` isn't numbered by itself, so today's output shows no numbers.
- `\label`, `\ref` and `\eqref` are undefined: a block with one is a red error. So the live output can't hold `\label`, and `\eqref` in a Markdown cell can't resolve in VS Code (written outside `$…$` it shows as text; inside, as an error).
- `%` comments work in math, so a tag can carry its label for the export (`\tag{3} %kilojoule-label{eq:energy}`).
- Macros (`\gdef`) persist across cells (`globalGroup: true`, one shared `macros` object), but depend on render order, and couldn't look a label up anyway; not used.
- mathtools' `\Aboxed` is undefined too, which broke `#[box]` on a `#=` line (fixed in step 2).
- The notebook Markdown renderer allows HTML (`html: true`), so an HTML comment in output is hidden.
- In the PDF, every `align` line is already numbered by LaTeX (the export leaves room for the tags), so the PDF's numbers can't match the notebook's; each is consistent with its own references. JupyterLab (MathJax) wasn't tested: no JupyterLab in the environments here.

**Step 2, done 2026-12-17: `eq:` labels.** Documented in [rubrics.md](equations.md#equation-labels).

- Grammar: `eq:` then letters, digits, `-`, `.` and `:` (`_markers.LABEL_RE`; no `_`, which the export's double-subscript fix would rewrite). It's a marker option like `hide`, alone or after a rubric item's options. A malformed one, or two in one marker, makes the comment an ordinary comment with a warning; two markers giving one target different labels warn; a label used twice in a cell is numbered only the first time, with a warning (`DisplayOptions.label`, `label_row`).
- Numbering (`kilojoule/_showcalc/labels.py`): per namespace, the order labels are first seen; a cell's labels are numbered before it runs, in row order (`Calculations._number_labels`), so a reference above its equation in the same cell works. `setup()` resets it. A labeled calculation, `#=` line (top level or in an `if`'s body), `==` statement or `Equation(...)` statement gets `\tag{n} %kilojoule-label{…}` at the end of its last line (`labels.tag`, `Equation._tagged`); `Equation(..., label=)` too. On a loop or another statement, or in a loop's body (shown many times), it isn't numbered, with a warning (`Cell.loop_rows`).
- References: `\eqref{eq:x}` and `\ref{eq:x}` outside math in a string or `--comments` text become "(n)" or "n" between `<!--kilojoule-eqref{eq:x}-->` and `<!--/kilojoule-eqref-->` (`labels.references`); one with no number yet is left as written.
- PDF: `restore_equation_labels` in `_pdf_export.py` and the standalone script (kept in sync, `tests/test_pdf_export_sync.py`) turns the tag into `\label{…}` and the reference back into `\eqref{…}` before the double-subscript fix and width measurement. A sample compiles with pdflatex, references resolved.
- No golden output changed. `tests/test_equations.py` has 96 tests (13 new), and the sync test has one more.

**Step 3, done 2026-12-18: `tex.*`.** Documented in [rubrics.md](equations.md#raw-latex).

- Grammar: `_markers._tokens` replaces the marker regex. It reads the bracket's tokens, separated by spaces or commas, and a token ending in `=` followed by a quote has a quoted value. The value runs to the same quote and is taken literally, with no escapes; `'…'` holds a `"`. Outside quotes a `[` means it isn't a marker, as before. Only `tex.before=`, `tex.after=` and `tex.symbolic=` take quoted values (`Marker.tex`, `DisplayOptions.tex`, keyed `before`, `after` and `symbolic`). Strictness: a comment is a marker only if its first token is one, and quotes don't change that (`# [see "x"]`, `# [x="a]b"]` stay ordinary). Only `tex.` with a dot starts a marker, because pint has a unit `tex` (g/km). A quote left open, text after the closing quote, an unquoted value, an empty one, an unknown `tex.` key, a repeated key, or a quoted value on another option makes the comment an ordinary comment, with a warning. Markers on one target combine key by key, and a later value replaces an earlier one with a warning.
- What each does (decided here):
  - `tex.symbolic` replaces the symbolic form of the right side, everything after the first `=`. The left side stays generated so the `&=` stays aligned with the `n` and `r` lines. On a calculation it's the `s` stage (`FormatCalculation._with_tex`, so `rubric_parts["symbolic"]` too). On a `#=` line, `==` statement or `Equation` it replaces every side after the first on the symbolic row (`equations.with_symbolic`). The substituted row and the check are generated as before. A whole line of LaTeX is still a raw string, `r"$$…$$"`.
  - `tex.before` starts the first line and `tex.after` ends the last, in math mode: after a box (so it isn't boxed), and before a `\tag` (whose `%` comment runs to the end of the line). For a calculation that's `assemble_equation(tex=)`; for an equation, `equations.decorate`, applied by `block()` after boxing. `Equation.rows()` includes them, and `_plain_rows()` doesn't.
  - `Equation(..., tex_before=, tex_after=, tex_symbolic=)`: strings, non-empty (`TypeError`, `ValueError`). A marker on an `Equation(...)` statement replaces the argument with the same key and keeps the others (`_apply_options`).
  - Directly in a loop's body, a `#=` line's options apply to its first-lines form, or to each pass's line with `show=n`. In an `if`'s body they apply as at the top level. On a loop, an `if`, a string or another statement: a warning (`Calculations._warn_tex`). A hidden line shows nothing.
  - Rubric: a calculation's `rubric_parts` get `before` and `after` keys only when given, so saved rubric data without them is unchanged. `_notebook.equation` puts them around whatever stages the rubric shows. A `#=`/`==`/`Equation` item's `math` is `rows()`, so it has them.
- KaTeX check (the prototype's method, VS Code 0.16.47 bundle): a Node script run with `ELECTRON_RUN_AS_NODE=1 Code.exe` stubs `document`, activates `markdown-language-features/notebook-out/index.js` (the notebook's markdown-it renderer), extends it with `markdown-math/notebook-out/katex.js`, and renders each output's Markdown. It flags blocks with `katex-error`, or with no math. The controls `\label` and `\Aboxed` are flagged. Every case rendered without error: calculation (`box`, label, all three options, with commas and brackets in the value), `show=sr`, `#=` with `box` and label, three-sided `#=`, `==` with `box` and label, `Equation` with arguments and a marker, both loop-body cases, an `if` body, and the rubric items. The same blocks, after `restore_equation_labels`, compile with pdflatex. KaTeX has no `\intertext` either, which is noted in the docs.
- No golden output changed. `tests/test_rubric.py` has 105 tests (32 new: grammar, strictness, attachment, Markdown warnings, the rubric equation), and `tests/test_equations.py` has 114 (18 new: each target, the loop and `if` bodies, warnings, the PDF export).

**Step 4, done 2026-12-21: `emph`.** Documented in [rubrics.md](rubrics.md#display-options) and [styles.md](styles.md#emph).

- Decided here: `emph` puts what `box` would box in the `emphasis` style: a calculation's last stage shown (`assemble_equation(emph=)`), or an equation's last row, whole, from the alignment point (`equations.emphasized_row`, sharing `boxed_row`'s handling of the `&` and of a check's mark, which stays outside). With `box` too, the emphasis is inside the box. On a `#=` line in a loop's body it applies to the first-lines form, or to each pass's line with `show=n`, as `box` does.
- Grammar: a flag like `hide` and `box` (`_markers._FLAGS`; `Marker.emph`, `DisplayOptions.emph`), alone or after a rubric item's options. `emph` isn't a pint unit (the existing test checks every flag). On a statement that isn't a calculation or an equation it warns, with `box` and `show=`; in Markdown it warns with the other display options.
- `Equation(..., emph=True)`; `Equation.markdown(emph=)` overrides it, as `box=` does. A marker on an `Equation(...)` statement adds to it.
- Not in the rubric, as a box isn't: the rubric item's LaTeX comes from the stages (`rubric_parts`), not the displayed block.

### 2. Showing methodology

**Goal.** Display equations that aren't executed: governing equations, rearrangements, intermediate forms.

- They're written in the same Python syntax as calculations, with arbitrary expressions on either side of the `=`.
- Undefined names are shown as symbols, and known values can optionally be substituted.
- Raw LaTeX and Markdown in strings keep working.

Python can't express an arbitrary equation as an assignment (`h[2] - h[1] = q - w` is a `SyntaxError`). A display-only equation therefore has to live where Python doesn't execute it: in a comment or a string.

**Proposal: `#=` comments in showcalc cells, and `Equation("…")` anywhere.**

```python
%%showcalc
#= Qdot - Wdot = mdot*(h[2] - h[1] + (Vel[2]**2 - Vel[1]**2)/2)   #[eq:energy]
#= eta_th = Wdot_net/Qdot_in = 1 - Qdot_out/Qdot_in
#= Wdot = mdot*(h[1] - h[2])                                       #[show=sn]
Wdot = mdot*(h[1] - h[2])
```

- The text after `#=` is split at top-level `=` signs and each side is parsed as a Python expression. `tokenize` finds the split points, so `f(x=1)`, `==`, and `<=` are left alone. Chains such as `a = b = c` work.
- Rendering uses the same engine as calculations. Undefined names become symbols. With `show=sn`, known values are substituted and unknowns stay symbolic and highlighted.
- Python never evaluates a `#=` line, so it has no effect outside showcalc.
- `Equation("Qdot - Wdot = …")` renders the same thing from any cell, including plain cells and scripts, so methodology display isn't tied to showcalc (guideline 1).
- Strings are unchanged: a bare string is Markdown, and `r"$$…$$"` is raw LaTeX.

An alternative is a string with a marker, `"Qdot - Wdot = …"  #[eq]`. It overloads bare strings, which already mean Markdown, so it isn't proposed.

**Step 1, done 2026-12-17: `#=` lines.** The marker grammar finds them (`equation_lines` and `split_equation` in `kilojoule/rubric/_markers.py`), and `kilojoule/_showcalc/equations.py` renders them. Documented in [rubrics.md](equations.md#shown-equations).

- A `#=` comment on a line of its own at the top level of a cell is an equation, a part of the cell between its statements (`Cell.parts`, `Equation`). `tokenize` splits it at its top-level `=` signs, and each side must parse as an expression. A bracket left open carries it on to the next `#=` line. A `#=` comment ending a line of code or inside a statement isn't shown, and neither is one that doesn't parse, each with a warning. `#==…` is an ordinary comment, so `#=====` rules stay as they are.
- Markers attach to a `#=` line as to a statement, ending it or on their own line above it (`scan_code`, `scan_options`: `CodeMarker.equation`, `EquationRef`). `hide`, `box` (`\Aboxed` on the last line; `\boxed` since feature 1's step 2) and `show=` work; `show=` takes `s` and `n`, and an `r` is dropped with a warning. A rubric marker gives a `{"math": …}` item in the marker's stages, else the cell's or the notebook's rubric display, else the equation's own.
- The symbolic form is the default (`display.equation_show`). `n` adds a line with the known values substituted, left out when no value was. Unknowns are highlighted only on that line: in the symbolic form every name is an equation's general symbol.
- Values are read by an `EquationEvaluator`: an expression with a call that isn't `only_calculates` isn't evaluated, an undefined name is a symbol (an unknown from an earlier line keeps its value), a name used only with an index gives `h[2]`, and an entry the table doesn't have is `T[5]`. Nothing goes in the cell's registry or its summary, and `--strict` changes nothing here.
- No golden output changed (the corpus has no `#=` comments); `tests/test_equations.py` has 37 tests.
- `#=` lines in a body are step 3, `==` statements step 4; `eq:` labels are feature 1's step 2, which also boxes a `#=` line with `\boxed` (KaTeX has no `\Aboxed`).

**Step 2, done 2026-12-17: `Equation("…")`.** `kilojoule.display.Equation`, exported by `from kilojoule import *`. Documented in [rubrics.md](equations.md#shown-equations).

- The text is split as a `#=` line's is (`equations.text_sides`), dedented, and may run over lines inside brackets. Text that isn't an equation raises `SyntaxError`, and a comment in it `ValueError` (it's code, not a comment, so it fails loudly, guideline 2). The marker options are keyword arguments: `show=` (`s`, `n`; `r` raises `ValueError`), `box=`, `hide=`, plus `namespace=`.
- Values are read when it's created, with the same `EquationEvaluator`, from the caller's frame: a cell's globals (the dict itself, so its unknowns are found), a `%%showcalc` statement's notebook namespace behind its lenient locals, or a function's locals over its globals.
- A plain cell shows it where it's written, as `Summary()` does. `_ipython_display_` skips one already shown in the same execution, so a cell ending with it shows it once; `display(eq)` in a later cell, or `eq.display()`, shows it again. Outside IPython it prints its Markdown.
- In `%%showcalc` it isn't displayed by itself (`_in_calculations`). A bare `Equation(...)` statement, or `eq = Equation(...)`, is shown as the equation in its place, in an `if`'s or a loop's body too (`Calculations._format_statement`). At the top level its markers apply as to a `#=` line (`Calculations._show_equation`), rubric items included. `#=` lines and `Equation` share the class: the parse-side cell part is now `EquationPart`.
- On the way: a `states` column's name used alone in an equation (`m` in `m = rho*Vol[1]`) showed the column's repr in the substituted form; it's a symbol now.
- No golden output changed. `tests/test_equations.py` has 59 tests (22 new).

**Step 3, done 2026-12-17: `#=` lines in a body.** Documented in [rubrics.md](equations.md#shown-equations).

- Indentation places a `#=` line in a body, as Python would place a statement written there: the cell is parsed with a `pass` in place of each indented `#=` line (`_markers.equation_tree`), so one after a body's last statement is in the body, and one unindented between an `if`'s body and its `else` is a problem. The placeholders are kept only where they leave the top-level statements as they are (one at a time if all at once fails); an indented `#=` line after a statement with no body is at the top level, as before. `EquationLine.body` marks one in a body, and `Cell.body_equations` lists them; `Cell.tree` is the tree with the placeholders.
- `flow.instrument` turns each placeholder into an `equation` hook. Outside a loop, and in an `if` inside one, it shows the equation in its place, after the branch's "Since" line (in a loop with the pass's index values in its subscripts). Directly in a loop's body its symbolic form goes on the loop's first lines once, in order with the assignments' equations, and `n` adds a line with the values substituted to each pass shown; `box` boxes the first-lines form (each pass's line when there's no `s`).
- The bodies shown are the instrumented ones: `if`, `for` and `while`, but not a loop inside a loop; a `#=` line in a `def`, `with`, `try` or nested loop is a problem, as one ending a line of code still is. (A nested loop's body is shown since 2026-12-18, feature 13, so a `#=` line in it is too.)
- Markers: the innermost target wins (`_target_at`), so a marker ending a `#=` line in a body applies to it, not to the statement around it; an own-line marker directly above one, with only comments between, does too (`_body_equation_below`). Other markers inside a body still apply to the statement, as before. A rubric marker gives a `{"math": …}` item from the first pass's equation (`_Shown.equations`).
- No golden output changed. `tests/test_equations.py` has 70 tests (9 new; a case that was a problem is now shown, replaced by three that still aren't).

**Step 4, done 2026-12-17: `lhs == rhs` statements (D2).** Documented in [rubrics.md](equations.md#checked-equations).

- A top-level or body statement whose expression is `a == b`, or a chain of `==` only, is an equation (`equations.is_comparison`); `Calculations._comparison` makes a `_CheckedEquation`, a subclass of `Equation` whose stages are a calculation's, `s`, `n` and `r`. The sides are rendered with the cell's `Evaluator` and `Renderer`, so unknowns are highlighted as on a calculation line; nothing is assigned.
- The check (`r`): each side's value, then `\checkmark`, or `\neq` and "residual …, x %" for the first pair that doesn't agree (`equations.compare`, `check_row`). They agree if `|a − b| ≤ display.check_tolerance × size` (default `1e-6`), where the size is the largest of the sides and their top-level added and subtracted terms (`equations.scale`), elementwise for arrays, so `… == 0` balances work. The percentage is of the larger side, or of the size where the sides are no larger than the residual. Different dimensions: ≠ and a note. Non-numbers compare with `==`.
- A stage that repeats is left out, as `assemble_equation` does: the substituted form when it reads as the symbolic one or as the check's values (`x == 5` shows `x = 5`, then `5 = 5 ✓`).
- Defaults: `snr` (or `sr` without `progression`) when every value is known; with an unknown, `display.unknown_show` (`s`), no check, and its names listed as used on the line (not "wasn't run"). Strict mode raises as Python does, with the statement's lines in a note. A value that can't be read because a call might do more than calculate leaves it unchecked.
- Nothing is registered for the solver yet: feature 4 decides what it keeps. `display.check_tolerance` is a new parameter (`_fraction`).
- No course notebook has a `==` statement in a showcalc cell (checked 2026-12-17, 2,291 cells), so no golden output changed. `tests/test_equations.py` has 83 tests (13 new).

**Proposal (D2, decided: adopt; built in step 4): `lhs == rhs` statements are equations.**

```python
%%showcalc
h[2] - h[1] == q_in - w_out
```

- It's valid Python. In a plain cell it evaluates a comparison and discards it, or raises `NameError` for an undefined name, as a calculation would.
- In showcalc it's displayed as an equation:
  - When everything is known, it's checked and shown with ✓ or the residual (useful to see an energy balance close).
  - When there are unknowns, it's shown symbolically and, once the solver exists, registered with it.
- How it differs from `#=`: `==` equations are evaluated and feed the solver, while `#=` lines are illustrations only.
- Risk: in plain Python a `==` statement does nothing, so a user who meant `=` gets no error. Linters flag it (flake8-bugbear B015). In showcalc the output shows an equation and no assigned value, which makes the slip visible.

#### Richer `#=` lines

**Proposal (2026-12-22, D41–D46): `#=` lines take display forms that Python can't run.** D41–D44 and D46 decided 2026-12-22; D45's name open. `==` statements stay as built: valid Python, evaluated, and solved once the solver exists. The display function takes the same text as a `#=` line; whether it keeps the name `Equation` waits on feature 15 (D45). A `#=` line is never run, so it can show more: a canceled term, a term that cancels to a value, a sum over inlets, a limit, an integral, a derivative, or any LaTeX.

The course notebooks write these as Markdown today. Six notebooks (16 counting checkpoints: ME321's Thermo I Review examples, ME325 HW 3.2) use `\require{cancel}` or `\cancelto`. VS Code's KaTeX 0.16.47 has neither, so those blocks show as errors there. It has `\cancel`, `\bcancel`, `\xcancel`, `\underbrace`, `\overset`, `\oint` and `\partial` (checked 2026-12-22 against VS Code's bundle). The PDF export already loads `cancel`.

There are three layers, each one a step further from Python:

1. **Display forms** (D41): calls the renderer knows by name on a `#=` line. The names aren't looked up, so `d`, `delta` or `Sum` can still be variables elsewhere. A side that uses them is still a Python expression, so splitting, roles, markers, labels and the `n` row work as they do now.
2. **Inline LaTeX** (D42): `$…$` inside a side is an atom, shown as written on every row.
3. **A whole line of LaTeX** (D42): `#= $…$` is shown as written and takes markers (`box`, `emph`, labels, rubric points, `tex.*`), which a raw string can't.

```python
%%showcalc
#= cancel(d(E_cv)/d(t), 0) = Qdot - cancel(Wdot) + mdot*(h[1] - h[2] + cancel((Vel[1]**2 - Vel[2]**2)/2))   #[eq:energy]
#= m[2]*u[2] - cancel(m[1], 0)*u[1] = m_i*h_i
#= eta_c = cancel(mdot)*(h['2s'] - h[1])/(cancel(mdot)*(h[2] - h[1]))
#= cancel(d(S_cv)/d(t), 0, "steady") = Sum(Qdot[j]/T[j], j) + Sum(mdot[i]*s[i], i) - Sum(mdot[e]*s[e], e) + Sdot_gen
#= s[2] - s[1] = Integral(c_p/T, (T, T[1], T[2])) - R*log(p[2]/p[1])
#= h_fg = T*v_fg*(partial(p)/partial(T))["sat"]
#= Integral(delta(Q)/T, closed=True) <= 0
#= Wdot ~= mdot*c_p*(T[1] - T[2])
#= q = $-k\nabla T$
#= $\oint \frac{\delta Q}{T} \le 0$                                 #[eq:clausius]
```

| Written                                                    | Shown                                                                     | `n` row                                                   |
| ---------------------------------------------------------- | ------------------------------------------------------------------------- | --------------------------------------------------------- |
| `cancel(x)`                                                | `x` struck through (`\cancel`)                                            | left out: as 0 in a sum, as 1 in a product (D43)          |
| `cancel(x, 0)`                                             | struck through, the value above it (D44)                                  | the value                                                 |
| `cancel(x, 0, "steady")`                                   | the same, with the reason under it as text                                | the value                                                 |
| `d(x)`, `delta(x)`, `partial(x)`                           | dx, δx, ∂x, with an upright d (ISO 80000-2, `\mathrm{d}`); `display.differential = "italic"` gives the italic d the course notebooks write by hand. `d(E_cv)/d(t)` is the fraction dE_cv/dt, by the ordinary `/` rule | as written                                                |
| `d(T, 2)/d(x)**2`, `partial(T, 2)/(partial(x)*partial(y))` | d²T/dx², ∂²T/∂x∂y                                                         | as written                                                |
| `P*d(V)`                                                   | P dV: a differential factor is joined by a thin space, not the multiplication symbol | `P`'s value substituted                     |
| `(expr)[T]`, `(expr)[T, n]`, `(expr)["sat"]`               | `(expr)_T`: held constant, as `h[2]` is a subscript                       | `expr`'s values substituted                               |
| `at(expr, x=a)`, `at(expr, "forward")`                     | `expr` evaluated at: `\left. expr \right\|_{x=a}`                         | `a` substituted                                           |
| `at(F, (x, a, b))`                                         | `F` between bounds: `\left. F \right\|_{a}^{b}`                           | `a` and `b` substituted                                   |
| `Sum(f, i)`, `Sum(f, (i, 1, n))`, `Sum(f, "in")`           | ∑ with `i`, `i=1` to `n`, or the text `in` under it                       | known values in `f` substituted                           |
| `Product(…)`                                               | the same, with ∏                                                          | as `Sum`                                                  |
| `Integral(f, x)`, `Integral(f, (x, a, b))`                 | ∫ f dx, with the bounds                                                   | bounds and known values in `f` substituted                |
| `Integral(f)`, `closed=True`                               | no `dx` (the integrand has its own differential), ∮                       | as above                                                  |
| `Limit(f, x, a)`, `Limit(f, x, a, "+")`                    | lim with x → a, or x → a⁺                                                 | `a` substituted                                           |
| `underbrace(x, "label")`, `overbrace(x, label)`            | a brace with a label: text for a string, math for an expression           | `x`'s values substituted; the label as on the symbolic row |
| `tex.NAME(a, b)`                                           | `\NAME{a}{b}`, arguments rendered: `tex.vec(V)`, `tex.bar(x)`             | as on the symbolic row (an accent over a number means nothing) |
| `a ~= b`                                                   | a ≈ b; `~=` splits sides as `=` does (D46)                                | as `=`                                                    |

- In a display form, a string is text (`\text{…}`), so a reason or a label can have spaces.
- Bound variables (a sum's index, an integral's or a limit's variable, what a differential applies to) are never substituted and never styled `known` or `unknown`, as a comprehension's variable isn't today (`Renderer._element`).
- `Sum`, `Product`, `Integral` and `Limit` follow sympy's names and argument order, so a later solver feature for integral and differential equations (D38) could accept the same spelling in `==` statements. Nothing here commits the solver to that: `#=` lines still never feed it. `Derivative` isn't a display form, because `d(x)/d(t)` reads as written.
- A display form on a calculation or a `==` statement is an ordinary call. Plain Python raises `NameError` there (guideline 1), and showcalc warns that the form belongs on a `#=` line.
- `tex.NAME` covers macros of the form `\NAME{…}{…}` only. An argument that must be raw LaTeX (a color, a unit) is a `$…$` atom: `tex.textcolor($gray$, x)`. A macro with subscripts or optional arguments is written as a `$…$` atom whole. The prefix mirrors the markers' `tex.` options and keeps every LaTeX name from becoming reserved; common ones (`vec`, `hat`, `bar`) could become plain names later.
- `tex.symbolic` still replaces a whole side, and a raw string is still a whole Markdown line.
- Rubric: `rubric/_plaintext.py` already reads `\cancel`, `\overset` and `\underbrace`.
- Not proposed: a generated row with the canceled terms removed. A worked solution writes that step as the chain's next side (`… = Qdot + mdot*(h[1] - h[2])`), which is what students should write.
- Checks when built: every form through VS Code's KaTeX (the prototype's method, feature 1) and pdflatex. The corpus has no `#=` lines, so no golden output changes. The six notebooks above can move to `#=` lines, or have their LaTeX fixed, in the notebook pass.

**Built 2026-12-22.** Documented in [rubrics.md](equations.md#display-forms).

- `kilojoule/_showcalc/forms.py` renders the forms (`form_name`, `render`) when the renderer has `forms=True` (`Renderer(..., forms=True)`), which only `equations.render` sets: `#=` lines, `Equation("…")` and formulas' display text. `Renderer.binding` binds a form's variables, which are shown as written on the `n` row (`_form_bound`) and are never `known`; `_render_held` gives `(expr)[T]`; a product with a differential gets `\,`.
- D43: `forms.without_cancels` copies the sides without their canceled terms, and the `n` row is rendered from the copy: dropped from a sum or product, `1/V` for `cancel(m)/V`, 0 for a side canceled whole, the value for `cancel(x, v)`.
- D42 and D46: `split_equation` masks `$…$` atoms before `tokenize` (`_markers.masked_atoms`) and splits at an adjacent `~` `=` pair. It returns `_markers.Sides`, a tuple with `.relations`; `equation_text` writes it back with `~=`. `parse_sides` parses an atom as a name (`__kj_atom0__`), which the renderer shows as the LaTeX. A side that's a comparison renders without parentheses (`equations._side`).
- Added while building: `cancel(x, "reason")` (a reason, no value); `oo` is ∞ in a form, as in sympy; `Limit`'s `dir=` keyword. A form written otherwise raises `TypeError` with how it's written.
- A form on a calculation or a `==` statement: its name is an undefined name there, so the unknowns summary lists it as before, adding "if it's meant as `cancel(…)`, a display form, write it on a `#=` line" (`unknowns._is_display_form`). That's a note in the output rather than a logged warning, and it's conditional because `d` and `delta` are also ordinary variable names (a diameter, a thickness).
- **`cancel` in calculations, built 2026-12-25 (D177, D178).** `_showcalc/cancels.py` reads a statement into two, as written and without its canceled terms (`forms._strip`). The second runs, gives the substituted form and goes to the solver; only the symbolic form comes from the first (`cancels.symbolic`). A canceled term's names are looked up without the lenient session, so they don't become unknowns. `kilojoule/_cancel.py` has the function for plain Python; `Quantity`'s arithmetic leaves a canceled term to it. A formula called inside a line with canceled terms is expanded as usual, unless the canceled term is in its arguments. Docs: [rubrics.md](equations.md#display-forms).
- `display.differential` (`"upright"` default, `"italic"`) is a new parameter.
- Checks: VS Code's KaTeX 0.16.47 rendered 20 blocks covering every form (the bundle's KaTeX object exposed from a scratch copy, `renderToString` with `throwOnError`); it caught `\textcolor{ gray }` (no spaces in a color's name), so `tex.NAME` arguments have none. The same blocks compile with pdflatex and the export's packages (amsmath, cancel, xcolor). No golden output changed (core: 63 passed). `tests/test_equations.py` has 162 tests (47 new).
- **Added 2026-12-22 (9dfcca8): the derivative of an operation is an operator.** `d(m*h)/d(t)` shows d/dt (m h), and `partial(k*r*(partial(T)/partial(r)))/partial(r)` shows ∂/∂r (k r ∂T/∂r), as a derivation writes it (`forms.is_operator_derivative`: the numerator a `d` or `partial` of an operation, the denominator a differential, a power of one, or a product of those). A factor before it gets `\,`, not `\cdot`. ME325 HW 3.2's heat equation needed it.
- **Course notebooks converted 2026-12-22.** The six `\cancelto` notebooks were converted, and the experimental `#=` cell in Examples Ex0.3 was replaced:
  - ME321 Ex0.2 and Ex0.3 (Examples and Examples-Blank)
  - ME325 HW3.2-C (both copies; the new cells keep nbgrader `remove`)
  - Ex16.1 (`\cancel` only)

  Each derivation is now its Markdown intro, a `%%showcalc` cell of `#=` lines with the sentences between equations as strings, and any remaining text; outputs are saved. The 5 golden entries were re-recorded; their other cells were unchanged.
- **Not converted, kept as Markdown:**
  - Ex0.1: its derivation comes before the notebook introduces Python, and its first method uses only the standard library, so a `%%showcalc` cell there would need kiloJoule loaded first.
  - Final Exam Fa21 Q3: a reaction in `\ce{…}` with an aligned atom balance, which `#=` lines can't express except as raw LaTeX.

  Both use only `\cancel`, which KaTeX renders.

#### Styles by role

The renderer tags each symbol with a role: `known`, `unknown`, `solved`, `result`, or `emphasis`. A style maps a role to LaTeX in one place:

```python
kj.styles["unknown"] = Style(color="BrickRed", decoration="underline")
kj.styles["solved"] = Style(color="NavyBlue")
kj.styles["unknown"] = Style(decoration="boxed")   # print-friendly alternative
```

(Names are illustrative.) Bold is available but isn't the default, because bold usually means a vector. The renderer expands styles into plain LaTeX (`\color`, `\boxed`, `\underline`), which MathJax and LaTeX both understand, so the notebook and the PDF match.

**Done 2026-12-21.** `kilojoule/styles.py`; documented in [styles.md](styles.md).

- `Style(color=None, decoration=None)`, frozen, exported by `from kilojoule import *`. Colors are the 19 names LaTeX's `xcolor` (without options), MathJax and KaTeX all know (`styles.COLORS`). The roadmap's `BrickRed` and `NavyBlue` are `dvipsnames` colors, which KaTeX draws in black without an error, so any other name is an error with a suggestion. Decorations: `underline`, `double underline`, `boxed`, `bold` (`\boldsymbol`), and `shaded` (added 2026-12-22).
- Settings, not a separate object: `params["styles.unknown"]` and so on (the roadmap's `kj.styles[...]` was illustrative), given a `Style`, a dict with `color` and `decoration` (as TOML writes it), or `None` for no highlight. A dict is the whole style: what it leaves out is `None`, not inherited. Also `setup(styles={...})`, a profile's `styles` table, and the user's `[styles]` section, which applies to every notebook (D16). `display.unknown_color` is removed (breaking).
- Roles built: `unknown` (red, underlined, as before), `known` (none), `result` (none), `emphasis` (blue, double underlined; `#[emph]`, feature 1 step 4), and `design` (purple, boxed; feature 14, added 2026-12-22). Each default with a color has a decoration (guideline 5; a test checks it), and no two defaults share one, so they differ in grayscale too (another test), but a style a user sets isn't held to that. `solved` waits for the solver (feature 4): an unused setting would do nothing visibly.
- `known`: a name or table entry whose value is a number, an array or a quantity, in a calculation's symbolic form (`Renderer._is_known`). Not a target (`Renderer.target`), a subscript's index, a `for` loop's variable (the `loop_variables` context variable, set while a loop's statement is formatted) or a comprehension's (`_element`). `Renderer(roles=False)`, the former `style_unknowns=False`, turns roles off for shown equations' symbolic forms and t-strings.
- `result`: the `r` stage in `assemble_equation`, and each pass's result in a loop (`pass_row`). Unstyled output is byte for byte as before.
- Checked: every decoration, with and without a color, on all four roles, and `emph` on each target, render in VS Code's KaTeX (0.16.47 bundle, the method of feature 1 step 3; the `\Aboxed` control fails), and compile with pdflatex and xelatex after `restore_equation_labels`. The PDF export's width-measuring preamble now loads `xcolor`, as nbconvert's template does, so rows with `\color` are measured instead of skipped.
- No golden output changed. `tests/test_styles.py` has 31 tests.
- **`shaded`, added 2026-12-22.** A highlighter's background, `\colorbox{shade}{\(… \color{black} x\)}`. The style's color is the shade (`styles.SHADES`: `lightgray`, the default, `yellow`, `pink`, `cyan`, `lime`, `orange`), and the symbol is black so it reads in a dark theme; a darker color is an error. Of the other decorations the three renderers share, the rest carry a meaning in thermo (`\overline` a molar property, `\dot` a rate, `\hat` a unit vector, `\tilde` an approximation, an arrow or bold a vector, `\cancel` cancelling), are LaTeX only (a wavy underline, `ulem`'s `\uwave`) or MathJax only (`\enclose`, `\bbox`).
  - `\colorbox` holds text, so the symbol goes back into math with `\( \)`: a `$` would end the `$…$` of the cell's list of unknowns in Markdown (a control with `$` is caught). A text box keeps its size in an exponent in LaTeX, so it's in a `\mathchoice` with one box for each math style (display, so a fraction keeps its size; text; script; scriptscript).
  - Checked on every role, with the default shade and with yellow, in a cell with each kind of line (a design variable, a substituted form, `#[emph]`, `#[emph box]`, a limit, fractions, unknowns in exponents, the list of unknowns): VS Code's Markdown renderer with its KaTeX plugin (0.16.47, both installed builds), run as Node with a stubbed `document`, draws every shade with no `katex-error`; MathJax 3.2.2 (LaTeX Workshop's `mathjax-full`) typesets it with no `merror`, the `\( \)` as math and the script-size box in an exponent; `export_pdf` compiles it with pdflatex and xelatex with no error or overfull box, and the pages, in color and grayscale, look right.
- **Marks, new defaults and the `optimized` role, 2026-12-26 (D213–D215).** The user found the colored boxes out of place beside the rest of the LaTeX. A style gained a `mark`, a small symbol under the name (`{\underset{?}{T_2}}`, from `styles.MARKS`), and the defaults are now black: a `?` under an unknown, an open diamond under a design variable, a double underline for emphasis, and no style on a value that was found. `styles.mark_resolved` puts a check under what the solver found and a filled diamond under what the optimizer picked (`styles.RESOLVED`), where the role has no style of its own. `optimized` is a seventh role: a design variable the optimizer has given a value (`unknowns.known_role`, the optimum's row in the report); the line that declares it and the report's range and derivation keep `design`. A placeholder's `?` and the word an unnamed unknown is listed as (`Q = unknown kJ`) drop the `?` mark, which would say it twice.
- **Marks ahead of the symbol, in the logo's colors, 2026-12-27 (D228).** The user found that a mark under a symbol made lines too tall: where the symbol is in parentheses, they grow up as well as down, and the line spacing goes up by 60 to 100%, depending on the renderer. After six rounds of candidates drawn in six renderers (vault folder `Indicator style/height`), the defaults for what has no value yet are: the symbol in gray, with a small mark raised ahead of it where an exponent would sit on the other side (`{{}^{\bullet}\mkern-1mu T_2}`), an orange dot for an unknown and a smaller blue diamond for a design variable. No line gets taller in any of the six. A style gained `mark_color` and `mark_position` (`"below"`, as before, unless a style says `"ahead"`), and a color can be any `"#RRGGBB"` (`styles.ORANGE` is the logo's `#E07A2F`; `styles.BLUE`, `#3B82C4`, is a lighter tint of the logo's blue, which is lost on a dark theme). LaTeX can't read `\color{#E07A2F}`, so `styles.for_latex` rewrites it as `\color[HTML]{E07A2F}` in `export._pdf.compile_latex` (which `export_pdf`, worksheets and keys go through), in the row-width measurement, in the rubric's pandoc filter and in `tools/pdf_export`; plain `jupyter nbconvert --to pdf` stops on it. The optimizer's and the solver's symbolic reports print with `parenthesize_super=False`, so a marked name with an exponent is `{name}^{2}` and not `(name)^{2}`. `rubric._plaintext` leaves a mark ahead out of a name. `emphasis` and `styles.mark_resolved` (a check or a filled diamond under the symbol) are as they were. A declared unknown reads as a value still to find (user, 2026-12-27): `T_s = Unknown("degC")` is shown as the marked name equal to a `?` in its units, as a placeholder is, in place of the words *unknown [°C]*; an unknown function is `?(t)`; and where a cell's values are listed (`Quantities`), an unknown's name has the mark and its value is the `?` (it was the word *unknown*, and the name had no mark). The `?` is plain, whatever the `unknown` style is, in a placeholder too (it took the style's color and decoration before): the name carries the style, and the `?` is its value. A design variable's value is `??` (user, 2026-12-27), on its own line (`D = ?? mm`, which read *design variable [mm]*) and where values are listed: two marks for a value that's chosen, not found.
  - Nine candidates and today's style were drawn from real output in KaTeX 0.16.47 (VS Code's), MathJax 2.7.7 as nbconvert's HTML export loads it, MathJax 3.2.2, pdfLaTeX, XeLaTeX and LuaLaTeX (TeX Live 2024). Every mark in `styles.MARKS` draws in all six. `\bigstar` and `\blacktriangle` have no glyph in Latin Modern Math (XeLaTeX and LuaLaTeX with `unicode-math`) and are left out.
  - Found on the way: `\colorbox` isn't defined in MathJax 2 as nbconvert loads it, so `shaded` (the old `solved` default) showed as red `\colorbox` text in an exported HTML page. `shaded` is kept, with that said in [styles.md](styles.md); no default uses it.
  - A mark adds depth under its symbol, so `\left( \right)` around it is drawn taller and a line of text with one sits further from the next. Marks over the symbol push an exponent away, and a mark ahead of it (a raised prefix) keeps the height but a check there reads as a root sign; the user chose marks below.
  - `purple` and `lime` are different colors in `xcolor` and in CSS, and purple and blue are hard to read on a dark theme, which black marks avoid: they take the theme's text color.
  - The row-width measurement for PDFs (`_pdf_export.py`) now loads `amssymb`, as nbconvert's template does, so a check or a filled shape is measured under pdfLaTeX.

The display forms are independent of the highlighting:

- symbolic only (`s`)
- knowns substituted, unknowns left symbolic (`n`)
- both (`sn`)
- plus the result (`r`) when there is one

### 3. Incremental development

**Goal.** Keep evaluating past unknowns instead of stopping at the first one, and show the whole cell with every unknown highlighted, so it's clear where the missing information fits. Add knowledge piece by piece until the solution is complete.

**Today.** The first `NameError` stops the cell. The failing equation is shown with `??` in place of the missing numbers.

**Proposal.**

- Each statement in a showcalc cell runs with a namespace wrapper that hands out an *unknown* for an undefined name instead of raising `NameError`. The wrapper exists only for that one `exec` call, so Python's `NameError` behavior isn't changed anywhere else and nothing is monkeypatched.
  *Tested:* `exec(code, user_ns, wrapper)` routes top-level name lookups and assignments through the wrapper.
- Lookups inside nested scopes (generator expressions, lambdas) bypass the wrapper and still raise `NameError`. showcalc catches these, reads `NameError.name` (Python 3.10+), and re-runs the statement with that name as an unknown.
- An unknown is a pint Quantity whose magnitude is a sympy symbol. Arithmetic, unit conversion (including °C → K offsets), and dimension checks keep working.
  *Tested* with pint 0.25 and sympy 1.14: `Quantity(T_4, "degC").to("K")` gives `T_4 + 273.15 K`, and adding kJ/kg to kg raises `DimensionalityError`.
- An unknown's units come from the first of these that applies:
  1. an explicit declaration (`T_s = Unknown("K")`)
  2. the table column (`T[5]` takes the `T` column's units)
  3. the naming conventions already in `common.py` (`T_s` → temperature)

  If none applies, the equation is shown symbolically only, with a note.
- An undefined name used as `var[idx]` on the right side becomes an indexed unknown (`var_idx`).
- A missing table entry (`T[5]` before it's set) is an unknown only while showcalc's lenient mode is active. That mode is a `contextvars.ContextVar` that showcalc sets. In plain Python, `QuantityTable.__getitem__` raises `KeyError` as it does now.
- An assignment whose right side has unknowns makes its target an unknown of its own (D26): `h = c_p*(T_2 - T_1)` gives the unknown `h`, which depends on `T_2`, not the expression `1.005 T_2 - 301.5 kJ/kg`. Later lines that use it see the unknown `h`, so the dependency chain stays visible. A line whose right side can't be worked out with symbols (a property lookup, `np.sqrt`) does the same. Unknowns stay in a registry, never in the user namespace (guideline 3), so a plain cell that uses one gets `NameError` as usual. A name that held a value before the cell ran and is now unknown is removed from the namespace, with a note.
- Such a line shows its symbolic form only by default. `#[show=…]` adds the substituted form (knowns substituted, unknowns left as symbols) and the result (worked out with the unknowns as symbols, where the arithmetic allows). The notebook-wide default is a setting (feature 12), so `setup()` and profiles can change it.
- Each cell ends with a summary: the unknowns, the lines they affect, and close matches for likely typos via `difflib` (`h_l`: did you mean `h_1`?).
- `%%showcalc --strict` restores stop-at-first-error.
- *Auto columns:* an undefined name used as a target, as in `cp[3] = …`, adds a `cp` column to `states` and says so in the output. This only happens in showcalc; plain Python raises `NameError`. See D6.

`Unknown("K")` works in plain Python too. It's an explicit, visible opt-in to symbolic behavior, so guideline 1 holds.

**Step 1, done 2026-12-17: undefined names.** `kilojoule/_showcalc/unknowns.py`.
- Each statement runs with a `LenientLocals` mapping as its local namespace. A top-level name that the cell's namespace and the builtins don't have gets an unknown from the namespace's `Registry`; an assignment stores into the namespace, or makes its target an unknown. In a nested scope (a generator, a lambda's body) the `NameError` names the missing name, and the statement is evaluated again with an unknown in the globals for as long as it runs. Verified on Python 3.14.7: top-level names and inlined list comprehensions go through the mapping; generators and lambdas raise `NameError` with `.name`.
- **The code is read before it runs.** A statement whose code reads an undefined name doesn't run: an expression (`log.append(x + 1)`), an `if` or a loop is listed as not run, and each name it would assign is an unknown. An assignment is still shown, and its right side is worked out with the unknowns as symbols only if every call in it only calculates (builtins such as `sum` and `abs`, `Quantity`, numpy's and math's functions, unit conversions), so a function can't keep a symbol (a list, a table's `fix`). Names bound in a comprehension or as a lambda's arguments aren't unknowns, nor names in a `lambda` or `def` body, which are looked up when it's called.
- An unknown is a pint Quantity whose magnitude is an `UnknownSymbol`, kiloJoule's subclass of sympy's `Symbol`, or a bare `UnknownSymbol` if no units apply. The subclass keeps a notebook's own sympy symbols from being taken for unknowns (guideline 1): the ME330 Fall 2024 Exam 2 notebooks use `symbols(...)`, and a first version that counted any sympy symbol changed their output. Units come from `Unknown(…)`, from the right side's value, or from the name: the name whole, then without its last `_` part, and so on, against the `states` columns (so `T_s` is in K, shown in °C, under `setup()`'s units), with `Q`/`W` (`Qdot`/`Wdot`) in the energy (power) column's units. A name's units win over the right side's when the dimensions agree (`Qdot` in kW, not kJ/s).
- Unknowns are red and underlined (`{\color{red}{\underline{…}}}`, the styled text in its own group so that MathJax 2, which nbconvert's HTML export uses, reads it as `\color`'s argument (fixed 2026-12-23; `{\color{red}\underline{…}}` failed there): a color name that LaTeX, MathJax and KaTeX all know, and an underline so it reads in grayscale), in the target, the symbolic form and the substituted form. `display.unknown_color` changed the color, until styles by role replaced it (`styles.unknown`, 2026-12-21).
- The cell ends with a list: each undefined name, the lines that use it, its units and where they came from, and a likely typo (letters that look alike such as `h_l`/`h_1`, case, two letters swapped, or a long name nearly the same; `T_2` isn't taken for a typo of `T_1`); each unknown the cell made and what it depends on; values removed; statements not run.
- `%%showcalc --strict` (`Calculations(strict=True)`) stops at the first undefined name. `display.unknown_show` (default `"s"`) is the stages a line with unknowns shows. `setup()` forgets the notebook's unknowns.
- `get_caller_namespace` sees through the lenient mapping, so `Summary()` and `store_solutions()` called in a cell still find the notebook's namespace.
- A registry entry outlives a cell that no longer makes it (D7 territory): a later cell that uses the name is told it depends on what it depended on before.
- No golden output changed. Four tests that check stopping at the first error now pass `strict=True`; `tests/test_unknowns.py` had 25 tests.

**Step 2a, done 2026-12-17: table entries.** A table entry is an unknown the way a name is, and nothing is ever added to the table (D26).

- `T[2] = T[1] + dT` with `dT` undefined makes the entry an unknown `T[2]` (a `Cell` in the registry, with its column and state), in the column's units. `states[2, 'T'] = …` does the same when the column exists. A value the table held from an earlier run is removed, with a note. Once the line can be worked out, the entry goes into the table and leaves the registry.
- Every unknown a line makes keeps that line's right side, as written (`source`) and worked out with the unknowns as symbols (`expression`, or `None`), for the solver. Names do too.
- Reading an entry the table doesn't have gives an unknown in the column's units, listed as "isn't in the table". The read-ahead check finds `T[5]` and `states[6, 'T']` with a constant or name index. Otherwise `PropertyDict.__getitem__` and `QuantityTable.__getitem__` ask `table_unknown`, which answers only while a lenient statement runs (a `ContextVar`) and only for code whose globals are the notebook's. So `states.fix` and other library code still get `KeyError`. `PropertyDict.__setitem__` and `QuantityTable.__setitem__` hand a value holding an unknown to `table_store` under the same conditions, so a notebook function can't put one in the table either.
- An index that the statement binds itself (a comprehension's or a loop's) is never read from the namespace. A piece of a line that reads such an index on its own, as the renderer evaluates `M[i]` of `sum(y[i]*M[i] for i in …)`, gets no table unknowns. Found by the golden replay: Ex13.1 Mass Fractions has a leftover `i = 'm'` from an earlier loop.
- Table entries that are unknowns are styled where they're read, too. No golden output changed; `tests/test_unknowns.py` has 36 tests.

**Step 2b, done 2026-12-17: elements of undefined names.** A name that isn't defined and that a statement uses only with an index (`cp[3]`) is a `Family`. Each element is an unknown of its own (`Indexed`, `"cp[3]"` in the registry), in the units the name gives, and nothing is made for the name itself.

- `q = cp[3]*dT` makes `q` depend on `cp[3]`; `sum(cp[i] for i in [1, 2])` works out to `cp[1] + cp[2]`, with the pattern `cp[i]` styled.
- `h[4] = cp[3]*dT` with `h` undefined makes `h[4]` an unknown, with its right side for the solver. `cp[3] = Unknown('kJ/kg/K')` declares one.
- A name the statement also uses alone (`cp + cp[3]`) stays one plain unknown. A typo is suggested by the name (`c_P[3]`: did you mean `c_p`?).
- `m[2] = 5` with `m` undefined, a known value, is still listed as not run, and its target is rendered as written (step 1 styled `m` twice). Step 2c changed this case when the namespace has a `states` table.
- No golden output changed; `tests/test_unknowns.py` has 44 tests.

**Step 2c, done 2026-12-17: auto columns (D6).** `cp[3] = …` with a known value and `cp` undefined adds a `cp` column to the notebook's `states` table, binds `cp` to it and stores the value (`Session.add_column`, called from `FormatCalculation._add_column`).

- The column's units are the name's when they fit the value (`h_x[1] = 5` in kJ/kg; a temperature name gives an absolute column shown in °C or °F), else the value's (`Quantity(4.18, 'kJ/kg/K')`), else dimensionless (a plain number). A column the table holds but doesn't show (`remove_property`) is shown and used as it is.
- The cell's summary gets a **New columns** block: where the column came from, its units and why, a likely typo (`c_P`: did you mean `c_p`?), and the line plain Python needs instead (`cp = states.add_property('cp', units='kJ/K/kg')`), so guideline 1 has a visible way out.
- The registry remembers the statement that added the column. Running that statement again notes the column again, so a re-run cell shows the same output (guideline 3). Other lines that store into the column aren't noted.
- `setup()` (`unknowns.reset()`) takes the added columns out of the table and the namespace, so Run All starts as a fresh kernel would.
- Elements that were unknowns before the column existed (`cp[2]` from step 2b) become table entries of the new column (`Cell`), keeping their right sides for the solver.
- No column is added, and the line is listed as not run as before, when the namespace has no `states` table, the value isn't a number or a quantity (`'liquid'`), the index isn't a constant or a name, or the name is an unknown of its own from an earlier line (`cp = x*2`). `--strict` and plain cells still raise `NameError`.
- Tuple targets (`a[1], b[1] = 1, 2`) add a column for each name.
- `tests/test_unknowns.py` has 56 tests.

**Checked 2026-12-21: the proposal is built**, steps 1 to 2c, against the code. One bug found and fixed the same day: an `Unknown` couldn't be printed outside `%%showcalc` (`str(Unknown('K'))` raised `TypeError`, the default format `.5g~P` being a number format and the magnitude a sympy expression). Each of pint's formatters now writes a sympy magnitude as sympy does (`kilojoule/units.py`). An `Unknown()` without units is a bare sympy symbol, so a number format still fails on it, as on any sympy symbol.

### 4. Nonlinear solver

**Goal.** Enter equations in any order. Whenever the equations with unknowns contain a solvable subset, solve it, preferring a symbolic solution and falling back to a numeric one with sensible default ranges (D38; a notebook or a cell can choose symbolic only or numeric only). Re-running a cell re-derives solved values and still shows the unknowns from before the solve. Display each equation when it's entered, then report which equations (by number) were combined and show the result.

**Proposal.**

- **Equations** come from `==` statements and from assignments whose right side has unknowns: `q = h*(T_s - T_1)` is the equation q − h(T_s − T_1) = 0. `#=` lines never feed the solver. Feature 3 already keeps each such assignment's right side with its unknown, for names and table entries (`T[2]`) alike, so the solver can write a solved table entry back to its column.
- **Registry.** A notebook-wide equation registry, keyed by cell, so re-running a cell replaces that cell's equations instead of adding duplicates (guideline 3).
- **Choosing what to solve.** After each statement, match equations to unknowns (bipartite matching) and split the system into the smallest blocks that can be solved in order (block-triangular decomposition, as EES and Modelica tools do). `scipy.sparse.csgraph` provides the matching and the strongly-connected-components step, so no new dependency is needed.
- **Solving a block** (D38). `solver.method` chooses how: `"auto"` (the default), `"symbolic"` or `"numeric"`.
  - `"auto"`: try symbolic first (`sympy.solve`), with a time limit, since sympy can stall on hard systems.
  - Otherwise solve numerically.
  - `"numeric"` skips the symbolic attempt, for systems where it's slow or the closed form isn't wanted. `"symbolic"` never falls back: a block with no symbolic solution within the time limit stays unsolved, its unknowns still unknowns, with a note saying why. A block that needs a property call (a black box) can only be solved numerically, so under `"symbolic"` it gets that note too. The residuals evaluate the user's own Python expressions with trial values for the unknowns, so property calls such as `water.h(T=T[2], p=p[2])` work as black boxes, which sympy alone can't handle.
  - Values are converted to base SI magnitudes for the solver and back afterward.
- **Guesses and bounds.** Defaults come from quantity type (temperature > 0 K, quality in [0, 1], pressure > 0, …) using the same symbol → type tables. Each variable can override them (`Unknown("K", guess=…, bounds=…)`), and each system can choose its solver.
- **Provenance.** Solved values are written to the namespace or table and tagged as solved: by which equations, in which cell. Re-running clears solved values first, so the cell again shows them as unknowns and the solver re-derives them.
- **Display.** Equations are numbered and shown when entered, with unknowns highlighted. When a block is solved, the output says "Solved (3), (5), (7) for T₄, h₄" and shows the results in the current style. Earlier outputs can optionally be updated in place (IPython display handles) to show the solved values.
- **Explicit declarations.** `Unknown(…)` declares a solver variable. The form for declaring what a variable depends on is settled when the solver is built.
- **Later: differential and integral equations.** The solver will be extended to equations with derivatives and integrals of unknown functions, such as a tank's temperature over time. The same methods apply: `"symbolic"` is a closed-form solution (`sympy.dsolve`, `sympy.integrate`), `"numeric"` integrates numerically (`scipy.integrate.solve_ivp`, `quad`), and `"auto"` tries them in that order. That's why the setting says *symbolic* rather than *algebraic*. The syntax for them isn't designed yet; it will need to declare an unknown function and its variable (an `Unknown` keyword, added later without breaking anything), give initial or boundary conditions, and stay valid Python (guideline 1). It mustn't take over sympy's `diff` and `integrate`: 16 ME330 exam notebooks (with their copies) call them, after `from sympy import *`.
- **Scope for spring.** The solver is the largest item. Before January, only its syntax needs to be reserved: `==` statements, `Unknown`, and provenance tags. The solver itself can then land during the spring as a non-breaking addition.

**Reserved syntax, done 2026-12-21.** What a notebook writes for the solver is fixed in 0.7, so the solver can land during the term without changing any notebook's code or, unless the notebook turns it on, its output.

- Equations, as above: `==` statements (D2) and assignments whose right side has unknowns (D26). **Reassigning is an equation too (D31):** with `h = c_p*(T_2 - T_1)` on line 3 and `h = 100*kJ/kg` on line 7, the solver will use both lines and solve for `T_2`. Today line 7 rebinds `h` and the solver isn't there to use line 3, so nothing visible changes. The risk is a name reused for something else quietly feeding a system (guideline 2). The solver's report lists every line it combined, so a reused name shows up there.
- **References (D32).** The report names an equation by its number when it has an `eq:` label, and otherwise by its line ("line 3", with its cell when it's another cell's). Nothing is numbered automatically, so labeled equations keep their numbers when the solver lands, and numbers don't come and go as a student fills in values.
- **Off until 1.0 (D33).** A setting, `solver.enabled` (default `False`), turns it on: `params["solver.enabled"] = True`, `setup(solver={"enabled": True})`, or a profile's `solver = { enabled = true }`. It changes values, so the user's own file can't set it for every notebook: `[solver]` there is refused, as `[properties]` is, with the advice to put it in a profile. `%%showcalc --solve` and `--no-solve` override it for one cell (`Calculations(solve=)`, `None` for the setting). Until the solver exists, turning it on warns, at the notebook's line (`warnings.warn(skip_file_prefixes=)`), and changes nothing. A later setting can choose the method (`solver.method`, …); the `[solver]` section is where it goes.
- **`Unknown(units, *, name=None, guess=None, bounds=None)`.** A guess, and bounds `(low, high)` with `None` for an open side, each a quantity or a number in the declared units (`Unknown("degC", guess=25)` is 25 °C), kept in the unknown's units (a temperature absolute, shown in °C). Checked when called: one finite number, units that convert (`TypeError`), low below high, the guess inside the bounds (`ValueError`). The cell's list of unknowns shows them ("guess 25 °C, between 0 °C and 100 °C"); the registry keeps them (`Entry.declaration`, `unknowns.Declaration`). A named unknown (`name=`) takes its latest declaration, since sympy keeps one symbol per name.
- **No solver names for `from kilojoule import *`.** 37 course notebooks (exams and their copies, checked 2026-12-21) use `from sympy import *`, most of them before importing kilojoule, so a kilojoule `solve` or `Eq` would replace sympy's in them. If plain Python ever gets a way to call the solver, it's reached as `kilojoule.something`, not exported. (Optimization's names, feature 14, are settled there.) Under D56 (2026-12-22), every non-symbol name is reached as `kj.<name>`, so a `kj.solve` can't replace sympy's.
- **The method (D38).** `solver.method`: `"auto"` (default; symbolic, then numeric), `"symbolic"` or `"numeric"`, set as `solver.enabled` is (`params`, `setup(solver={"method": "numeric"})`, a profile's `[solver]`). Choosing a method doesn't turn the solver on and doesn't warn. For one cell, `%%showcalc --solve numeric` (or `symbolic`, `auto`) turns it on that way; `--solve` alone uses the setting's method (`Calculations(solve="numeric")`, `Calculations.solve_method`). A method per system (a marker on one of its equations) is left for the solver build; it would be additive.
- **Waiting for the solver** (additive, so not reserved): the `solved` style role, the provenance kept with a solved value (which equations, which cell), and the equation registry keyed by cell, which needs D7's cell IDs. Open for the solver build: guideline 3 says solver results never become ordinary namespace values, while the provenance bullet above writes solved values to the namespace; one of them has to give. *Settled 2026-12-23 by D94 and D95, below.*
- No golden output changed. `tests/test_solver_syntax.py` has 39 tests (11 for the method).

**Decided 2026-12-23 (user).**

- **Solved values are ordinary values (D94).** They go into the namespace or their table, so plain cells, plots and `Summary()` use them; guideline 3's working rule makes them its exception. The registry keeps, for each, the relations it came from and so the cells. Considered: keeping them in the registry, where only `%%showcalc` cells see them, which keeps guideline 3 as written and needs no way to recognize a cell, but leaves a student unable to print or plot a solved value.
- **Earlier cells' equations count (D95).** A cell solves with its own equations and those still waiting from other cells, so a later cell can complete an earlier cell's system. Considered: each cell's system on its own, simpler and the same in every editor, but an unknown left by one cell could then never be solved by another.

**Step 1, done 2026-12-23: the solver.** `kilojoule/_showcalc/solver.py`; user guide `docs/solver.md`.

- **Relations.** An assignment that makes an unknown (D26), a `==` statement with an unknown (each `==` of a chain; not a limit) and an assignment of a known value to an unknown that a relation uses (D31) are each a `Relation`: both sides as expressions, its unknowns, the values the sides read (so a later line that rebinds `c_p` doesn't change an earlier equation), and `lhs - rhs` worked out with the unknowns as symbols in base SI units when it can be (`None` for a property call). The session collects them as the statement runs (`Session.relate`, `Session._given`), and the cell adds them to the registry with its label's number and the cell (`Registry.relations`, `Registry.given`). They're kept with the solver on or off, so a `--solve` cell can use an earlier cell's.
- **After each statement**, with the solver on: the relations with an unknown left (`solver.active`) are matched to their unknowns (augmenting paths, in the order entered) and split, Dulmage–Mendelsohn style, into the part with more equations than unknowns, the square part and the part with more unknowns; each of the first two into strongly connected components (Tarjan), in the order they can be solved. Pure Python: the systems are small, and guideline 4 prefers it to `scipy.sparse.csgraph`.
- **A block** is solved symbolically (`sympy.solve` in a daemon thread, `solver.time_limit`, 5 s), then numerically, as `solver.method` says. Numerically, the notebook's own expressions are evaluated with trial values (`scipy.optimize.least_squares` within the bounds, each residual scaled by its larger side, from the guess and then 5 other starting points, all fixed so a re-run gives the same answer), so a property call works as a black box; a table entry's trial value comes through the same hook that gives a missing entry an unknown (`trial_entry`). Converged means each pair of sides agrees within `display.check_tolerance`.
- **Never a quiet choice (guideline 2).** A symbolic solution with more than one root, within the bounds, isn't picked: the note lists the roots and asks for a guess or bounds, and the numeric solver isn't tried. With a declared guess, the root nearest it is chosen and the others are named. Default bounds: an absolute temperature, a pressure, a specific volume, a density, a mass, a length, an area, a volume, a time and an amount are positive, and a quality (`x`) is in [0, 1]; a root outside them is named with the reason ("$T_s$ is an absolute temperature, positive"). Declared bounds replace them. Default guesses come from the kind too (300 K, 1 atm, 0.5 for a quality).
- **More equations than unknowns.** The part's matched relations are solved and the rest checked against the solution; if one disagrees, nothing in the part is solved ("they disagree"). Since the solver runs after each statement, an extra equation usually arrives after its unknowns are solved and is simply checked (✓ or ≠).
- **Writing back.** A name goes into the namespace, a table entry into its column, and an element of an undefined name (`cp[3]`) into a column added as D6 adds one (noted under **New columns**). `Registry.solved` keeps a `Solved` for each: the value as stored, the relations it took (its block's, the D31 assignments that gave values it used, the relations of values solved before it, and extra equations checked), the method and the cell.
- **Report.** After the statement: "**Solved** lines 2 and 4 for $T_2$, symbolically:" and the values, each name in the new `solved` style (`styles.solved`, shaded lime: the only decoration left, since bold reads as a vector); or "**Not solved:** … for …: why". References follow D32 (`references`): label numbers, then this cell's lines, then other cells' ("line 2 of cell [4]", or "another cell" without an execution count). A relation whose sides' units don't match says so ("**Not used by the solver:**"). Later lines show a solved name in the `solved` style (`unknowns.known_role`). The cell's list of unknowns leaves out what was solved, and isn't shown when nothing is left. A block that failed isn't tried again until its relations or the values they use change, so a later cell doesn't repeat the note. An exception inside the solver is shown and logged, and the cell goes on.
- **Re-running (D94, D95).** A cell is recognized by the ID the editor sends (`displayhook.exec_result.info.cell_id`, which IPython keeps for the running cell: VS Code, JupyterLab), else by its statements' text (CoCalc). Before it runs, `forget_cell` clears every solved value that took one of its relations or is an unknown of one, takes away the values its D31 assignments gave (only when it solves, so with the solver off a re-run still shows "that's removed", D33), drops its relations, and drops the relations of other cells that took part in a cleared value, until those cells run again; the cell's output ends with "**Solved values cleared**", naming them. A re-run therefore shows what the first run showed. `setup()` (`unknowns.reset`) takes every solved value away, and the column added for a solved `cp[3]` goes with its value.
- **Turned on** as reserved (D33): `solver.enabled`, `setup(solver=…)`, a profile's `[solver]`, `%%showcalc --solve [METHOD]`; the "isn't in this version" warnings are gone. Without it nothing changes: all 235 golden notebooks replay as before.
- **Left for later:** ~~a method per block (a marker on one of its equations); `solver.time_limit` as a setting~~ (step 4); ~~in-place updates of earlier cells' outputs~~ (steps 2 and 3); differential and integral equations; and the optimizer (feature 14), which builds on these relations and blocks. On CoCalc, a cell whose every statement was edited isn't recognized, so its old solved values stay until `setup()`.
- `tests/test_solver.py` has 31 tests; `tests/test_solver_syntax.py` lost its "changes nothing yet" test and checks that turning the solver on no longer warns.

**Step 2, done 2026-12-23: earlier lines drawn again (D96, D97).**

- **What a line becomes (D96, user).** Once the solver gives every unknown a line used a value, the line is drawn again as the cell would have shown it had they been known: symbolic form, values substituted, result, with the solved values in the `solved` style; an `==` statement or a limit is drawn again checked. The solver's report stays where the solve happened. Considered: keeping the line as first shown with the value noted under it ("T₂ = 399.5 K, solved from lines 2 and 4"), which shows the order the work was done in but never reads as a finished calculation.
- **Only in the cell that solves (D97, user).** A cell's output is displayed once, when it ends, so its own lines are drawn again before anything is shown: no display handles, the same in VS Code, JupyterLab, CoCalc and PDF export. A line in an earlier cell keeps its unknowns. Considered: redrawing earlier cells in place (`display_id`, `update_display`), which can't be tested on CoCalc from here and makes an earlier cell's saved output depend on a later cell; left for a later step.
- **How.** With the solver on, `Calculations._keep_for_redraw` puts a placeholder where a line with unknowns was shown (an assignment that made one, not a declaration; a `==` statement or limit with one) and keeps the statement. After each solve, `_redraw_ready` runs each kept statement whose reads and targets all have values through `process_node` again, lenient mode off and marker warnings quiet, keeps what it showed, and puts back the very objects its targets held (`solver.restore`), so a solved or given value keeps its provenance and a re-run still clears it. `_filled` puts the lines in place before the cell is displayed (also when the cell raises). Labels keep their numbers; a rubric item gets the line's full stages.
- With the solver off nothing is kept or drawn again. 8 more tests in `tests/test_solver.py` (39).

**Step 3, done 2026-12-23: earlier cells' lines drawn again in place (D98).**

- **What changes (D98, user).** A later cell's solve draws an earlier cell's lines again, in the earlier cell's output, updated where it is (`display_id`, `update_display`). The earlier output's list of unknowns leaves out those solved, and it ends with "**Drawn again** with values solved in cell [5]: line 2". When the values are cleared again (a cell whose equations gave them runs again), its lines show their unknowns again, and its "Solved values cleared" note drops values solved again since. The saved notebook holds the updated output, rubric items included. Considered: leaving earlier cells as they were first shown (D97 for good), so a saved output never depends on a later cell; but then a multi-cell problem never reads as finished calculations.
- **Values as the line read them.** A line is drawn again with the values its other names had when it ran (kept with it, `_Redraw.reads`), as its equation was solved with them (`Relation.bindings`): a later `c_p = …` doesn't change an earlier line. Names only: a table entry a later line changes (`T[1] = …`) is read as it is now, as the solver reads it.
- **When.** A line is ready once each unknown it read, and each target, has the value the solver gave it or an assignment to the unknown gave it (`solver.sourced`); not merely any value. It's drawn again after each solve (its own cell's or a later one's), drawn again when a later solve replaces those values (`_Redraw.drawn`), and put back when they're gone: after a cell clears values (`forget_cell`) and when a cell ends (`Calculations._refresh_others`).
- **How.** A cell with lines kept for drawing again is displayed with a display ID and kept in `Registry.outputs` until it runs again (`CellRef.reruns`) or `setup()`; `Calculations._update` composes its output again (`_compose`: lines, the unknowns still unknown, the notes) and updates it. Cells without such lines, and every cell with the solver off, are displayed as before, without an ID: all 235 golden notebooks replay unchanged.
- **Cell numbers.** IPython 9 counts on to the next cell while one runs, so "cell [n]" was one too high in a kernel; the running cell's number now comes from its result (`exec_result.execution_count`).
- **Editors.** VS Code and JupyterLab apply display updates; checked in a real kernel with nbclient, whose saved notebook holds the updated output. Not checked on CoCalc.
- 9 more tests in `tests/test_solver.py` (48), one of them through an IPython shell.

**Symbolic steps, done 2026-12-27 (D227).** The user asked for more symbolic steps when the solver solves differential and integral equations. `_showcalc/steps.py` works them out apart from the solve: `_Reading` evaluates each side with the notebook's own code, each known name a sympy symbol in base SI units (named in the order the names are written, so sympy keeps `m*c_p`), the unknown function's `kilojoule_of` swapped to its variable in base units while it reads; `function_steps` then integrates directly, separates, or gives the characteristic equation, takes `dsolve`'s general solution otherwise, applies the conditions, and compares the result with the solved function at a few points. A solved function keeps its `form` in symbols, which `integral_steps` (a calculation line, from `FormatCalculation`) and `equation_steps` (a solver block with an integral) use for an integrand. `_tidy` picks the shortest of a few forms; `latex_rows` prints with symbols that have no sign, so a root of a product stays whole.

**Solved lines after the report, done 2026-12-27 (D216, D218, D219).** The user asked for a second way to show what the solver found: the equations left in symbolic form where they are, and their solved form after the note on which equations were used. Then, on seeing it: the solved form of a variable solved symbolically is its symbolic solution, not the original equation again; and with marks on found values off, the original equation loses its marks too.

- **The setting (D216).** `solver.solved_lines`: `"in place"` (the default, D96 and D98 as they were) or `"in report"`. `Calculations(solved_lines=...)` says otherwise for one cell's object; there's no `%%showcalc` flag for it yet.
- **The solution written out (D218).** `kilojoule/_showcalc/solution.py`. The solver's residuals are numbers in base units, so the expression is worked out again from the relations' sides as written (`Relation.lhs`, `rhs`), each name a sympy symbol, real and nothing more (a positive symbol makes sympy split `sqrt(2 KE/m)` into three roots). A value written with its units (`100*kJ/kg`, `Quantity(...)`) and a known call or attribute are one symbol shown as its value. `sympy.solve` runs within `solver.time_limit`; the root whose value, with the knowns' base-unit magnitudes put in, is the solver's (to 1e-6) is the one written, tidied (`T_1 + h/c_p`, `T_L/(1 - eta)`). Shown as three stages in one `align`: with names, with values (in parentheses under an exponent or when negative), and the value. Not written (`NotWritten`, and the report falls back to the values and the equations drawn with them): a method other than symbolic, more than `solution.MOST` = 3 unknowns, matrix elements, an unknown function, an unknown inside a call that isn't one of sympy's functions, or no root matching.
- **In their places (D219).** In the report's mode `_redraw_ready` draws a ready line twice: in full, for the report and the rubric's captured line, and with `show="s"` and no box or emphasis (`_symbolic_only`) for its place, where each name gets the style it has now. Earlier cells' outputs are updated for it (no "**Drawn again**" note), and `_undraw` puts the first form back.
- **Which lines the report draws.** `Calculations._show_solved_lines` returns the lines drawn with their values, earlier cells' first, less those whose relations a written solution covers (`_written_relations`). `_after_statement` adds them after the statement's report; the optimizer's report takes them before its plot and table.
- **Unchanged.** In place, nothing: no golden output differs. Either way, the values, the checks, the rubric's captured line (`_captured`), and when a line is ready.
- 13 tests in `tests/test_solver.py`, 9 in `tests/test_solution.py`.

**Step 4, done 2026-12-23: a method per group, and the time limit (D99).**

- **The marker (D99, user chose this step; the rules were proposed with it).** `#[solve=numeric]` (or `symbolic`, `auto`) on an equation's line chooses how the group of equations solved with it is solved, whatever the cell's method (`DisplayOptions.solve`, `Relation.method`). It travels with the relation, so it counts when a later cell completes the group. Two equations of one group asking for different methods leave it unsolved, with a note naming both (guideline 2: no quiet choice). A marker on a line with no equation for the solver is warned about; on a `#=` line, or a loop in a body, it's a marker problem. It doesn't turn the solver on, as `solver.method` doesn't (D38).
- **`solver.time_limit`** (default 5 s, a positive number of seconds), set as the other `[solver]` settings are: `params`, `setup(solver={"time_limit": 20})`, a profile. It writes `solver.time_limit`, which the symbolic attempt's thread waits for.
- 8 more tests in `tests/test_solver.py` (56), 6 in `tests/test_solver_syntax.py`.

**Step 5: differential and integral equations (D100–D103, decided 2026-12-23 by the user).** The example to aim at is ME325's Ex1.1c (coffee in a travel mug), whose student solves the lumped-capacitance equation by hand:

```python
%%showcalc
t = kj.Variable("min")
T = Unknown("degC", of=t)
m*c_p*kj.d(T)/kj.d(t) == -UA*(T - T_inf)
T(t_0) == T_0              # t_0 = Quantity(0, 'min')
T(t_1) == T_1              # with UA unknown: solved for it too
T_2 = T(t_2)
T(t_drink) == T_drink      # solved for t_drink
```

- **Derivatives (D100).** `kj.d(T)/kj.d(t)`, the `#=` lines' spelling (D41) with `kj.`; `kj.d(T, 2)/kj.d(x)**2` for higher orders; shown as dT/dt with the upright d (`display.differential`). A bare `d` is out: 22 course notebooks use `d` as a name. Integrals follow: `kj.Integral(f, (t, a, b))`, sympy's spelling, as on `#=` lines. Considered: `kj.Derivative(T, t)` (sympy's), `T.diff(t)`.
- **Declaring (D101).** `t = kj.Variable("min")` declares an independent variable, which is a name in plain Python too (guideline 1); `T = Unknown("degC", of=t)` makes `T` an unknown function of it, the keyword the reserved syntax left room for. `guess=` and `bounds=` keep their meaning, for `T`'s values. Later, `of=(x, t)`. Considered: a separate `kj.Function(...)`.
- **Conditions (D102).** Equations: `T(t_0) == T_0`, and a derivative at a point with the `#=` lines' `at`: `kj.at(kj.d(T)/kj.d(x), x=x_0) == 0`. Each is a line with its number in the report; boundary-value problems are written the same way. Considered: `Unknown(..., initial=(t_0, T_0))`.
- **Range (D103).** A solved function is a function: `T(t_2)` gives a value, `T(times)` an array for a plot (D94: an ordinary value). A numeric solution of an initial-value problem is integrated from its initial point as far as it's evaluated, and kept, so `T(t_drink) == T_drink` needs no range chosen. A boundary-value problem's range is between its boundary points. Considered: a range required on the variable (`kj.Variable("min", bounds=(0, 180))`).
- **How (plan).** An unknown function's magnitude is a sympy function applied to the variable's symbol, `T(t)`, made with `Function("T", kilojoule=True)` so a notebook's own `Function("T")` is never one (sympy keeps the two apart; `dsolve` takes it). Its quantity is a `Quantity` subclass whose call gives `T(0)`, the argument in the variable's units. A group of an equation with derivatives of `T` (order n) and the conditions on `T` is solved together: symbolically with `dsolve` (general solution, then the conditions with any scalar unknowns, `sympy.solve`), numerically by shooting (`solve_ivp` from the first condition's point, `least_squares` on the rest). A symbolic solution is shown as its closed form; a numeric one as "solved numerically", evaluated from a kept dense solution, extended as needed.
- **Order of the build.** (a) the syntax in plain Python and `%%showcalc`, shown, with the unknowns listed; (b) initial-value problems, symbolic then numeric, with scalar unknowns in the conditions; (c) boundary-value problems; (d) `kj.Integral`.
- **Solved functions in expressions (D106, decided 2026-12-23 by the user).** A solved function works in arithmetic: `UA*(T - T_inf)` with T solved is a function of t too (the closed form, or a numeric solution evaluated point by point), so a line reads the same before and after T is solved, as the differential equation's own line does, and an integrand can hold it. `T(t_2)` still gives a value; `T(t)` is T. This replaces step 5b's refusal ("call it at a point"). Considered: only `T(t)` in integrands, bare T an error.
- **Integrals (D107, decided 2026-12-23 by the user).** `kj.Integral(f, (t, a, b))` is a value: worked out numerically (`scipy.integrate.quad`) when everything in it is known, kept as sympy's `Integral` for the solver when it has unknowns (an unknown limit, an unknown in `f`, an unknown function), so `Q == kj.Integral(UA*(T - T_inf), (t, t_0, t_1))` can be a condition or give `t_1`. `kj.Integral(f, t)`, with no limits, is a function of t that is 0 at t = 0 (the antiderivative), callable like a solved function. Considered: definite integrals only.
- **Built (2026-12-23).** (a) and (b), and with them (c): `dsolve` and shooting from the first condition's point both take conditions at any points, so a boundary-value problem is solved the same way (tested on a fin with an insulated tip). A solved function is a `SolvedFunction` in the namespace; a numeric one is integrated as far as it's used, either way from its starting point, so a boundary-value problem's solution extends past its boundary points when evaluated there. The differential equation's line isn't drawn again; its conditions are. `sympy.solve` gets `rational=False` for equations with an exponential or the like: by default it turns their floats into fractions and can run for minutes. Not yet: systems of equations, conditions tying functions together, `of=(x, t)`.
- **Built (2026-12-23): (d), D106–D107.** `kj.Integral` in `calculus.py`, shown through the `#=` form (`code_form`); a name in `kj.Integral(...)` is taken at points, so an integral of T is a condition, not a second differential equation. A solved function's expression holds a numeric solution as a sympy `implemented_function`, so expressions of it evaluate, differentiate (through the solution's own derivatives) and integrate (`quad`) alike. Not yet: integral equations (an unknown function inside an integral with no differential equation), an antiderivative of an expression with unknowns.
- **Implied functions (D108, decided 2026-12-23 by the user).** A name assigned an expression of unknown functions, `q = UA*(T - T_inf)` with T unknown, is an unknown function of the same variable, with no declaration: `m*c_p*kj.d(T)/kj.d(t) == -q` uses it as one, and it's solved with T. Considered: requiring `q = Unknown("W", of=t)` and `q == UA*(T - T_inf)`.
- **Equations with no derivative (D109, decided 2026-12-23 by the user).** An equation of unknown functions with no derivative in it is an algebraic part of its system: sympy solves those equations for the functions with no derivative and substitutes them into the differential equations, which are then solved as before; each such function follows from the solution. One that sympy can't rearrange (a radiation balance for a surface temperature) is reported as not solved. Later, on top of this: solving it numerically at each integration step (a DAE solver). Considered: both now.
- **Built (2026-12-23): systems.** Functions whose differential equations use each other as functions are one system (`_Group`: names, odes, orders, scalars), one equation per function; its constants are every function's, so its conditions solve together. `dsolve` takes the list; shooting solves the equations for each function's highest derivative and integrates the joined state (`ode_function(..., offset, n)`). Waits while short of equations; notes for more equations than functions, a function with no derivative (an algebraic equation: a DAE, not yet), functions of different variables, separate systems tied by a condition. Not yet: DAEs, `of=(x, t)`, integral equations.
- **Built (2026-12-23): D108–D109.** `calculus.variable_of` (an unknown function applied at its variable, the variable free: an integral's t is bound) makes an assignment's unknown an implied function (`implied_function`). In a system, a function of order 0 needs an equation with no derivative; `_eliminated` solves those for them with sympy (timed, `rational=False` for transcendental ones) and substitutes; their forms follow from the solution (closed form, or the numeric one's expression). A system with no constants and no other unknowns (`T_s == T - dT` with T solved) is a block of its own (`_plain_systems`). Notes: too few or too many equations with no derivative, a constraint between functions with derivatives (higher-index DAE), more than one solution, sympy can't rearrange. Later: numeric solving at each step (D109 B).
- **Call forms (D110, decided 2026-12-24 by the user).** In a `%%showcalc` cell, a call of a name that isn't defined, with names that aren't defined as its arguments, makes them: `T(t)` makes t an independent variable and T an unknown function of it, and is T itself. A keyword is a point: `q(r=R_o)` makes r a variable and q a function of r, and is q at r = R_o. `T(t_0)` with no T is an error that suggests `T(t=t_0)`, since the variable's name isn't given. Considered: a positional value also making a point, its variable named after the value's stem.
- **Units of call forms (D111, decided 2026-12-24 by the user).** A function takes the units its name gives, else those of the first equation it's used in; a variable takes the units of the first value the cell takes it at (`q(r=R_o)`: R_o's), else a per-name default from `solver.variables` (t: s; x, y, z, r: m), adjustable per profile. Built as D108 does: the name's units if they fit the first equation, else the equation's (`q(r=R_o) == h*(T_s - T_inf)`: W/m², not the processes column's kJ/kg). Considered: a unit comment on the line; functions auto and variables declared.
- **Derivatives make them too (D112, decided 2026-12-24 by the user).** `kj.d(T)/kj.d(t)` with T and t not defined makes t a variable and T a function of it; for T(t, x) it's the partial derivative. Considered: only call forms.
- **Functions of more than one variable (D113, decided 2026-12-24 by the user).** `T(t, x)` makes T a function of t and x (and `Unknown(units, of=(t, x))` declares one); it's shown and kept as equations, and the solver reports that partial differential equations aren't solved yet. The syntax doesn't change when solving them arrives. Considered: one variable only for now.
- **Column names (D114, decided 2026-12-24 by the user).** A call form's function or variable takes the place of a table column of that name (T, x, q from `kilojoule.symbols`), as `T = Unknown("degC", of=t)` does; the cell's list says so, and `T[2]` then says why it isn't the table's. Considered: both, T[2] the table and T(t) the function, with bare T still the column.
- **Built (2026-12-24): D110–D114.** `Session.begin` reads a statement's call forms (`calculus.call_forms`: calls of names with names or keywords, and differentials of names in a quotient) and makes the variables in the namespace (`Registry.variables`) and the functions in the registry (kind `undefined`, `Registry.unsettled` until an equation settles their units). A function of several variables keeps a tuple in `kilojoule_of`; `call_at` takes its points in order or by name; the renderer draws its derivatives with ∂ and its points in order. `called_only` counts `T(t)` as the function itself. The list's **Functions and variables** block notes the variables, their units' source and the columns replaced.

**In plain Python, built 2026-12-25 (D173–D176): `kj.solve`, `Equation(..., solve=True)` and the optimizer's calls with text or a function.** Docs: [solver.md](solver.md#in-plain-python), [optimizer.md](optimizer.md#in-plain-python).

- `kilojoule/_plain.py`: `_Call`, a `Calculations` that writes the equations given as a cell's statements, runs them with nothing displayed, and solves once at the end. A name with no value alone on an equation's left becomes an assignment, so it takes its units, and goes before the equations that use it.
- A relation from a plain call has a `CellRef` with `noun="equation"`, so reports say "equation 2" and "equation 1 of an earlier call". A call replaces what it left before: by the cell's ID when the cell runs again, else by the equations' text (a loop, a script).
- `Session.adopt` and `give_back` name the unknowns made in plain Python while a call or a cell runs. `%%showcalc` uses them too: before, an `Unknown` from an ordinary cell was shown as an unknown and never solved.
- Tests: `tests/test_plain.py`.

### 5. Substance-specific units

**Goal.** Mass and mole quantities carry their substance (kJ/kg_water rather than kJ/kg), so a calculation that mixes substances where that makes no sense raises an error instead of giving a number. This happens automatically for everything from property objects and tables, and plain kg and kmol keep working.

**Today.**

- The humid-air units in `units.py` are separate pint dimensions (`[mass_dry_air]`, `[mass_water]`, …), each defined by hand, so `kg_dry_air` doesn't convert to `kg`.
- **Done 2026-12-10** (`kilojoule/units.py`): a substance unit displays as kg with a subscript (`\mathrm{kg}_{\mathrm{w}}`). pint's `~L` formatter is replaced on kilojoule's registry. A unit counts as substance-specific by its dimension, and its suffix shows abbreviated (water → w, dry_air → a, humid_air → ha) or as written. Table headers and axis labels use `units_text()`, e.g. `kJ/kg$_\mathrm{w}$`. Plain `str()` still reads `kJ/kg_water`.

**Separate dimensions (D8).** Every mass or mole quantity from a property object or table carries its substance as its own pint dimension: `water.h(…)` is in kJ/kg_water, and a formation-table value for CO2 is in kJ/kmol_CO2.

- **Units are defined on first use.** A unit written as a mass or mole unit, an underscore and a substance (`kg_R134a`, `kmol_CO2`, `lbmol_water`) is defined the first time pint reads it: in `Quantity(…)`, `.to(…)` or anywhere else. The suffix must name a substance in the registry (feature 11). Each substance gets a mass dimension and an amount dimension (`[mass_R134a]`, `[substance_R134a]`, using pint's name for amount of substance), with the usual mass and mole units in them.
  - The suffix starts after the longest known unit, so `pound_mole_water` is a pound-mole of water.
  - An unknown suffix is an error with suggestions (guideline 2), so a typo never creates a substance.
- **One substance, one dimension.** The registry resolves the suffix through its InChIKey (feature 11), so `kg_water`, `kg_H2O` and `kg_R718` are the same dimension. Mixtures, which have no InChIKey, are matched by their registry name and aliases (`dry_air`, `a`).
- **Display.** Each substance has one abbreviation, shown as a subscript (kg_w):
  - set when the property object is created, `realfluid.Properties("Water", abbreviation="w")`, or afterwards, `water.abbreviation = "w"`
  - or in the user's config file, a display setting that applies automatically (D16)
  - by default, the registry's short name (w, a, ha), or else the formula with subscript digits (kg_CO₂)

  The abbreviation belongs to the substance, not the object: two objects for water share it, and setting a different one replaces it everywhere and says so.
- **Conversions.** Mass and amount of one substance convert through its molar mass: `N.to("kg_water")` (a pint context per substance, built from the registry). `.to("kg")` or `.to("kmol")` drops the substance, explicitly, and is always allowed.

**Plain kg and kmol are generic.** They combine with any substance and take it on:

- In `+` and `−`: 2 kg + 3 kg_water is 5 kg_water.
- In `×` and `÷`, a generic unit takes the substance whose unit it would cancel. kg/s × kJ/kg_water is kJ/s, and kg/s × kg_water/kg_dry_air is kg_water/s. With no such substance it stays generic.
- With two candidates it also stays generic. Each operation is decided on its own, so an expression with two candidates, such as kg × kg_water/kg_air × kJ/kg_CO2, can come out differently depending on the order Python evaluates it. showcalc can flag a generic unit left in a result.
- Different substances never combine on their own: kg_water + kg_CO2 and kJ/kg_air + kJ/kg_water raise `DimensionalityError`, with a note on the fix (see mixtures below).
- A generic value can't be checked. `mdot_air*h_water` passes if `mdot_air` was written in plain kg/s. To have kilojoule check a given flow rate, write it with its substance: `Quantity(2, "kg_air/s")`. Flow rates computed from property results, such as `Q/(h[2] - h[1])`, carry their substance anyway.
- Plain numbers stay plain. `1*h_CO2 + 2*h_H2O` adds kJ/kmol_CO2 to kJ/kmol_water and raises. Amounts written with units, `Quantity(1, "kmol")*h_CO2 + Quantity(2, "kmol")*h_H2O`, give kJ. The error's note says so.

**Step 1, done 2026-12-21: the units.** `kilojoule/units.py`, tests in `tests/test_substance_units.py`.

- The registry's `parse_unit_name` defines a substance's units the first time a name it can't parse is a plain mass or mole unit (gram, pound, mole, pound-mole, with any prefix, and the new generic alias `lbm`), an underscore and a substance the registry knows. Each substance gets `gram_<name>`, `pound_<name>`, `mole_<name>` and `pound_mole_<name>`, named after its registry name (`carbon_dioxide`, `R134a`). The spelling used becomes an alias. An unknown suffix is pint's `UndefinedUnitError`, with the registry's suggestions as a note. A formula several substances share warns the first time it's read.
- Water, dry air and humid air keep their dimension names (`[mass_water]`, `[mass_dry_air]`, `[mass_humid_air]`) and every old spelling (`kg_a`, `lbma`, `kgha`, …); `kg_air` is dry air. Short suffixes `w`, `a`, `da` and `ha` are read for them.
- Plain text (`str()`) shows the formula when it names the substance alone (`kg_CO2`), a refrigerant's number (`kg_R134a`), or the unit's name; the old three are unchanged (`kg_water`, `kg_a`).
- **Abbreviations** (LaTeX, table headers, axis labels): the registry's short name (w, a, ha), a refrigerant's number (R134a), or the formula with its digits as subscripts (CO₂). The refrigerant rule is an addition to D8, which said the formula: C₂H₂F₄ for R134a would read badly. `kilojoule.units.set_abbreviation` sets one for every unit of the substance and warns when it replaces another; `params["abbreviations.water"]` and an `[abbreviations]` section in the user's `kilojoule.toml` (applied automatically, like `[names]`) do the same.
- `SubstanceQuantity` (the registry's Quantity, below `TemperatureQuantity`) relabels plain units in `+`, `−`, `*`, `/`, their in-place forms, comparisons and numpy's `add`, `subtract`, `multiply` and `divide`, as the rules above say. Relabeling keeps the magnitude, since `kilogram_water` is as large as `kilogram`. Adding different substances raises with a note on `.to()` and on plain numbers as amounts. A product with no substance units costs what it did; one that relabels a unit is about 1.6× slower (the prototype was 6×).
- The registry's `_convert` lets `.to()` drop a substance, take one on (only for plain mass and mole units the value has: a plain number never becomes a humidity ratio), and convert a substance's mass and amount through its molar mass when both units name the substance (`kmol_water` to `kg_water`). Mass never becomes amount otherwise (`Quantity(1, "kmol_water").to("kg")` raises), since code that tells a density from a molar density by trying `.to()` relies on it. One substance never converts to another. Humid air has no molar mass, so its kg and kmol don't convert.
- **Implicit plain mass** (added in step 2): a substance cancels against plain mass a unit holds without naming it, when that mass balances it exactly: kJ/kg_water against the kg in kJ, V²/(2 c_p,air) against the kg in J/kg written m²/s². So h_water + V²/2 is kJ/kg_water and T + V²/(2 c_p) a temperature, in `+`, `−` and `.to()`. A ratio such as kg_water/kg_air holds no plain mass, and two different substances never match this way.
- Helpers for property objects: `with_substance`, `without_substance`, `substances_of`, `is_generic`, `check_substance`, `substance_slug`, `abbreviation`.
- **Side effect:** code that tells a value's kind by trying `.to()` now accepts substance units for plain ones. `states.fix()` for humid air fills the `y` column, whose `mol_water/mol_humid_air` values were refused before (golden: Ex14.6, two new values).
- A `states` table column holds one unit, so a value stored in it loses its substance until Refactor C (done 2026-12-21, below).

**Step 2, done 2026-12-21: property objects and tables.**

- `units.SubstanceUnits`, a mixin of `realfluid.Properties` and `idealgas.Properties`: results go through `with_substance` (kJ/kg_water, kg_water/m³, kJ/kmol_water, M in kg_water/kmol_water; T, p and viscosity unchanged), state inputs (`T`, `p`, `v`, `h`, …) in another substance's units raise `DimensionalityError` with a note, and `abbreviation` is a property and an argument of both constructors. Humid air already returned full substance units, so it is unchanged. The native liquids (SAE 30, …) aren't registry substances and stay plain; `abbreviation=` for one is an error.
- The registry's constants: `M`, `ho_f_molar`, `go_f_molar`, `so_molar`, `HHV`, `LHV` in the substance's units; critical constants unchanged. kiloJoule's own uses convert them to plain units first.
- The combustion tables: a gas table's values in its gas's units (`N2.h_molar` in kJ/kmol_N2, the air table in kJ/kg_a), and a formation or fuels row's values in its substance's (every row resolves in the registry). `reactions` works in plain floats, and Δh per kmol of reaction stays plain.
- Fixed on the way: pint passes a casting helper as the magnitude operation of `/`, so step 1's quotients never relabeled (J/kg_a ÷ m³/kg gave J·kg/(kg_a·m³)).
- **Golden corpus, all 250 notebooks**, replayed against a copy re-recorded at the commit before step 1 (47 entries outside the core set were already stale from earlier commits, so the comparison isolates this work): 139 unchanged; 75 differ only by the substance subscripts (values identical once subscripts are stripped); 16 humid-air notebooks fill the `y` column; 4 mixtures notebooks show a molar mass twice, `M_Ar = 39.948 lb_Ar/lbmol_Ar = 39.948 lb/lbmol`, because the table stores it without its substance; 16 now raise `DimensionalityError`. The 59 entries of the first two groups that weren't already stale were re-recorded; the rest wait for the decision below.
- **The 16 that raise** (Ex15.2–15.5, Ex16.2, HW8C, HW8 15.17, HW8 15.45, the Q3 combustion finals Fa21–Su24, Ex14.2): all are the "plain numbers stay plain" rule. Fourteen sum molar enthalpies or Gibbs functions of different species with plain-number coefficients (`a*hf_CO2 + b*hf_H2O`); HW8 15.17 builds a molar mass from atom counts (`3*M_C + 8*M_H`); Ex14.2 multiplies h_fg by ω computed as a plain number (0.622 p_v/(p − p_v)).

**D27, decided 2026-12-21: keep the rule.** These notebooks are rewritten with amounts in kmol in ME321's notebook pass, before Summer 2027 (D68; `Quantity(1, "kmol")*hf_CO2`, `Quantity(3, "kmol")*M_C`, ω in kg_water/kg_dry_air). Until then their golden entries record the errors as expected output (re-recorded 2026-12-21, with the 4 doubled molar masses; Ex13.4 was left out then, its entry already stale before feature 5, and re-recorded with its error 2026-12-22). To rewrite, by first failing cell:

- Ex15.2 Enthalpy of Combustion (cell 4, H2O + N2), Ex15.3 First Law for Combustion (cell 4), Ex15.4 Adiabatic Flame Temperature (cell 5), Ex15.5 Second Law Analysis (cell 5): CO2 + H2O sums
- Ex16.2 Ideal Gas Equilibrium (cells 2, 4, 6): `gbar = x*(… O2 …) + …` with a plain extent of reaction `x`
- Ex14.2 Sling Psychrometer (cell 4): `omega_wb*h_fg_wb` with ω a plain number
- HW8C Combustion (cell 8), HW8 15.45 Enthalpy of Combustion (cell 6), HW8 15.17 Air-to-fuel Ratio (cell 6, molar mass from atom counts)
- Final Exam Q3 Combustion: Fa21, Fa22, Fa24, Su23, Su23-alt, Su24 (cell 4), and the Exam Archive copy of Su23
- Added with Refactor C (2026-12-21): Ex8.3 Heat Exchanger Analysis (`mdot[4] = mdot[1]` should be `mdot[3]`) and Ex13.2 Mixing Gases (`N['Ar'] + N['He']`; runs since D19's rule 2 was built, 2026-12-23, so off this list)
- Added with the table API (2026-12-21): ME321 Design Project Part 2, Bottom Cycle (2026 Fall, and its pdf-export copy; cell 6, `states.fix(12,p,x,water)` and later calls with the property object last, D34: `states.fix(12, water, p, x)`)
- Added 2026-12-22: Ex13.4 Constant-composition Expansion (cell 4): `M_mix = y_N2*M_N2 + y_CO2*M_CO2 + y_H2O*M_H2O` with plain mole fractions

**Step 3, done 2026-12-21: table columns per state** (Refactor C, first step). See [C](#c-quantitytable-on-pandas).

**Mixtures (D19, decided 2026-12-22).** Worked through on the course's calculations: humid air, ideal-gas mixtures and combustion. The draft rules were adopted, except rule 2, which the user changed: a mixture can't be recognized from its set of components, since lean and rich products have the same species and the textbook's air (O2 + 3.76 N2) isn't the built-in air. **Built 2026-12-23** (`units.py`, tests in `tests/test_substance_units.py`): rules 2, 3, 5 and 7, and rule 1 for air and humid air, with `units.define_mixture()` to declare another; rules 4 and 6 follow from them. Declaring a mixture as a substance of its own (`kj.Mixture`, D62) and plain fractions taking on units from the species table (D63) were built with feature 18 (2026-12-23).

1. **A mixture is a substance** with its own dimensions and a list of components. Two are built in: humid air (dry air and water) and air (N2, O2, Ar and CO2). Others are declared, e.g. `products = kj.Mixture({"CO2": 1, "H2O": 2, "N2": 7.52}, abbreviation="p")` (the API is D62).
2. **Amounts of different substances add to a generic amount** (user, 2026-12-22). kg_water + kg_dry_air is kg, N_CO2 + N_H2O is kmol, and m_fuel + m_air is kg, so totals and mass balances need no conversion. A generic amount takes on a substance where one is given, as D8's plain kg and kmol do: in a mixture state's row, or with `.to("kmol_p")`.
   - When the denominator names a mixture, the sum is that mixture's amount: kg_N2/kmol_p + kg_CO2/kmol_p is kg_p/kmol_p. This is what makes M_p = Σ y_i M_i (rule 4) come out per amount of the mixture. A term whose substance isn't one of the named mixture's components raises an error that names it.
   - This applies only to amounts: the substance unit in the numerator, as in kg_X, kg_X/s or kmol_X/kmol_fuel.
   - Replaces the draft's rule, under which the components had to match exactly one declared mixture, and anything else raised.
3. **Values per amount of different substances never add,** mixture or not. For kJ/kg_air + kJ/kg_water, the error suggests weighting by fractions.
4. **Fractions keep their meaning.** y_CO2 = N_CO2/N_p is in kmol_CO2/kmol_p, a mass fraction in kg_X/kg_mixture, and ω in kg_water/kg_dry_air, as today. Weighted sums then come out per amount of mixture:
   - Σ y_i h̄_i is in kJ/kmol_p
   - M_p = Σ y_i M_i is in kg_p/kmol_p, by rule 2
   - Σ mf_i c_p,i is in kJ/(kg_p·K)
   - **A plain fraction takes on its units from the species table** (user, 2026-12-22; the table is D63): `y[2, 'N2'] = 0.66` is in kmol_N2/kmol_2, as a plain value takes on a state's substance today. A plain fraction in a name of its own stays plain, so D27 still catches `y_N2*M_N2` (Ex13.1 and Ex13.4 get their fractions in the species table in the rewrite).
5. **A component-to-mixture ratio cancels next to a quantity with no mass or mole units.** p_CO2 = y_CO2·p comes out in kPa, ready for a property call. Next to anything with substance units the ratio stays, so the wrong pairing y_CO2 × h̄_H2O keeps kmol_CO2/(kmol_p·kmol_H2O) and fails when summed.
6. **Combustion's energy balance needs no declaration.** With amounts per kmol of fuel, Σ N_i h̄_i is in kJ/kmol_fuel, and dividing by M_fuel gives kJ/kg_fuel. A mass balance across the reaction adds amounts of different substances, which gives generic kg by rule 2.
7. **Air is one substance** (built). Humid air's dry air and air are the same substance (`dry_air` is an alias), so an evaporative cooler feeding a gas turbine uses one air dimension.

**How rule 2 is built.** A sum of different substances' amounts is in a unit of its own, kg_mixed or kmol_mixed (a `[mass_mixed]` or `[substance_mixed]` dimension), shown everywhere as plain kg or kmol. It acts as a plain unit, taking on a substance in a product (`mdot_total*h_P`), a conversion (`.to("kmol_P")`, `.to("kmol")`) and a table row, except in a sum. With a truly plain result, N_CO2 + N_H2O + N_N2, worked left to right, would give plain kmol + kmol_N2, which D8's rule makes kmol_N2. Other choices made in the build:

- **Comparisons don't mix substances:** 1 kg_water == 1 kg_CO2 is False, as before, and `<` raises. A mixed amount compares as a plain one.
- **A component outside the mixture:** kg_water/kg_a + kg_CO2/kg_a raises, since water isn't a component of air, with a note naming the components.
- **Fractions (rule 5)** cancel only next to a quantity with dimensions and no mass or mole unit in its units (kPa, m³, K, kJ). Next to a plain number they stay, so 2·y_CO2 keeps its units. ω isn't a component's fraction of its mixture (water isn't a component of dry air), so ω·p doesn't cancel.
- **Speed:** plain arithmetic unchanged within noise (17–22 µs a product); y·p takes 26 µs.
- **Golden corpus, all 250 notebooks**, replayed at the parent commit (250 match) and with the rules (249): the one change is Ex13.2 Mixing Gases, whose `N['mix'] = N['Ar'] + N['He']` raised and now gives 15 lbmol, so its final pressure (26.111 psi) shows too. It was re-recorded (backup in `backups/golden-2026-12-23-d19-mixtures`). The other notebooks on the D27 list still raise: they multiply plain-number coefficients by values per amount, which rule 3 and D27 keep an error.

Settled in feature 18:

- The mixture API: which object computes mixture properties, whether components are given as mole or mass fractions, and whether CoolProp's real-fluid mixtures are included. Decided in [feature 18](#18-mixtures-reactions-and-equilibrium): `kj.Mixture`, evaluated by `idealgas` and `realfluid`, by moles or by mass, CoolProp's mixtures included (D62).
- Whether a reaction object, needed later for equilibrium constants (feature 11), should also handle the per-kmol-of-fuel bookkeeping. Decided in feature 18: yes (D66).

**Prototype findings** (2026-12-12, pint 0.26, outside the repo):

- **Defining units on first use works.** The registry's `get_name`, which every unit lookup passes through, defines them, and pint then parses the prefix itself (`kg_water` is kilo + `gram_water`). `kJ/kg_H2O` and `kJ/kg_water` came out as one dimension.
- **Generic units take on substances** in a `Quantity` subclass's `_mul_div` and `_add_sub`, pint's documented way to customize Quantity. Python operators on arrays and pint-pandas columns go through them. numpy's `np.multiply` and `np.add` don't, so `__array_ufunc__` needs the same step.
- **Speed:** the naive prototype made a multiplication 6× slower (102 µs vs 16 µs). It needs a fast path for the common case with no substance units, and caching per unit combination.
- **Existing units:** the hand-defined humid-air units (`[mass_dry_air]`, `[mass_water]`, …) become registry substances. Their display (kg_a, kg_w) doesn't change.
- **Tables:** a `states` table column holds one unit, so a table with air and water states needs a per-state substance (Refactor C, done 2026-12-21).

**Migration.**

- Property results change units, from kJ/kg to kJ/kg_water. Converting to the old units drops the substance, so stored solutions made with plain units still match.
- Code that mixes substances, such as a plain-number sum of molar enthalpies, now fails loudly. The migration script flags plain numbers multiplied by property results, since it can't know which of them are amounts.

### 6. Numeric values inside function calls

**Goal.** Keep the function name and show the numeric arguments, e.g. tanh(12 m⁻¹ · 0.05 m), rather than tanh's evaluated result.

**Today.** In testing this already works for direct calls:

- `eta_fin = tanh(m*L)/(m*L)` renders the substituted line as `tanh(12.0 1/m · 0.05 m) / (12.0 1/m · 0.05 m)`.
- `water.h(T=T_1, p=p_1)` and `I_0(m*L)` behave the same way.

**Dropped for now (2026-12-22, D10).** It would need an example where it doesn't work, to scope a fix. Noticed while testing: `I_0` renders as `\mathrm{I\_0}` rather than $I_0$.

### 7. Text with live values (template strings)

**Goal.** Write explanatory text that quotes computed values without retyping them, in Python syntax rather than LaTeX.

**Proposal.** Python 3.14's template strings (`t"…"`, PEP 750) are now available. They follow f-string conventions, so the only new thing to learn is the `t`:

```python
%%showcalc
t"The compressor exit temperature {T[2]=} is below the limit {T_max}."
```

renders as: The compressor exit temperature $T_2 = 549.12\ \mathrm{K}$ is below the limit $600\ \mathrm{K}$.

- **How it differs from an f-string.** An f-string formats its values into a finished `str` right away, so kilojoule only ever sees text such as `"549.1 kelvin"`. A t-string evaluates the same expressions at the same moment, but returns a `Template`: the literal text pieces plus, for each `{…}`, the actual value object, its source text (`"T[2]"`), and its format spec, still unformatted. kilojoule then renders each value its own way: LaTeX symbols and units, showcalc's significant figures, and the unknown style.
- **`{x}` gives the value and `{x=}` gives symbol = value**, mirroring the f-string debug form. A `{T[2]=}` arrives as the literal text `T[2]=` followed by the value, which kilojoule turns into $T_2 = …$.
- **Format specs** reach kilojoule as text (`{T[2]:.4}` → `".4"`), so kilojoule decides what they mean, e.g. significant figures, or a unit to convert to.
- **Unknowns** render as highlighted symbols (feature 3). Like f-strings, t-strings evaluate immediately, so an undefined name raises `NameError` in plain Python. In showcalc the lenient namespace supplies an unknown instead.
- **A t-string isn't a `str`.** `print()` shows its internal structure rather than the text, and `t"…" + "text"` raises `TypeError`. In showcalc the cell renders it. Elsewhere a small function renders it (name open), so the code still runs anywhere (guideline 1).
- Bare strings keep meaning Markdown and f-strings keep their usual meaning. The `t` prefix is the explicit opt-in.

Verified on Python 3.14.7: the parts listed above, the `{x=}` form, the `TypeError`, and the `NameError`.

**Done 2026-12-17.** `kilojoule/_showcalc/text.py` renders a `Template`; documented in [rubrics.md](equations.md#text-with-live-values).

- Values go through `numeric_to_string` (temperatures in their display unit, unknowns highlighted); a `str` goes in as text, other objects as `str()`. `{x=}` is detected from the text before the value ending with the expression and `=` (spaces allowed), so `t"p = {p}"` reads the same; the symbol comes from rendering the expression with an `EquationEvaluator`, which runs nothing that could change anything.
- The format spec is `.N` (significant figures, through `params.context`; a whole number is rounded too) and a unit (`value.to(unit)`); anything else is an error, as is a unit for a value without units. `!s`, `!r` and `!a` give Python's text, except `!r` from `{x=}`, which Python adds by itself.
- The text is dedented like a docstring (`inspect.cleandoc`, with placeholders for the values), and references resolve (`labels.references`); a reference's braces are doubled in a t-string, as in an f-string.
- In showcalc a `t"…"` statement isn't skipped for an undefined name: in lenient mode the name is supplied as an unknown (listed as used on the line), and strict mode raises `NameError`. Any expression whose value is a `Template` is rendered, in bodies too; the value for the rubric is the Markdown, so a marker gives a text item.
- The render function's name: `Text(t"…")`, a class like `Equation` (shown where it's created in a plain cell, once; part of the output in showcalc; printed outside IPython). It also takes plain Markdown.
- No golden output changed (no t-strings in the corpus). `tests/test_text.py` has 22 tests.

### 8. Property table formatting

**Done (2026-12-09).** Displayed tables used pandas' default of 6 decimal places (`8000.000000`, `125.733973`). Each column now gets one number of decimal places, enough to show its smallest nonzero value with 4 significant figures, so columns line up as in printed property tables:

```
        T         p          v       h       s       x   mdot
1   30.00     4.247   0.001004   125.7  0.4368  0.0000  20.00
2   30.18  8000.000   0.001001   133.8  0.4368       -      -
3  500.00  8000.000   0.041767  3399.5  6.7266       -      -
4   30.00     4.247  25.801017  2032.5  6.7266  0.7847      -
```

- A column whose smallest value would need more than 6 decimal places switches to scientific notation (`1.846e-05` for a viscosity).
- Overrides, from the most specific:
  1. `states.display(decimals={"T": 1})` for one display, or `decimals=2` for every column
  2. `T.decimals = 1` for every display of that column
  3. module settings `kilojoule.organization.table_sig_figs` and `table_max_decimals`
- A single state (`display(row=…)`, used by `fix()`) is formatted with the whole table's decimal places, so it matches the full table.
- `str(states)` uses the same formatting. `to_pandas()` still returns numbers.
- The PDF export reads the HTML table, so PDFs get the same numbers.

### 9. Imports and setup

**Goal.** The same import line in every notebook, with no template names to look up, and a much faster import.

**Today.**

- Course notebooks use 15 different import paths for kilojoule's star-import setups. The most common are `templates.default` (262 notebooks), `kilojoule.fluids` (179), `templates.kSI_C` (39), `templates.humidair_USCS_F` (38) and `kilojoule.schemdraw` (34).
- Each template is a module that builds a `states` table when it's imported.
- Importing `templates.default` takes 5.5–6.9 s on this machine. Most of that is packages a given notebook may never use: CoolProp 1.3 s, pint 1.0 s, pyromat 0.8 s, sympy 0.7 s, matplotlib 0.6 s, pandas 0.5 s, and scipy.special 0.3 s.
- Guideline 3 problem: Python imports a module only once per kernel. Re-running `from kilojoule.templates.default import *` hands back the same `states` table with every value from the previous run, so deleting a line and re-running everything doesn't remove its value.

**Proposal: one import, then `setup()`.**

```python
from kilojoule import *
setup("thermo", units="kSI", T="degC")
```

- `from kilojoule import *` is the same in every notebook and exports a fixed, documented list of names:
  - `Quantity`, `Summary`, the math functions, `np` and `plt`
  - `realfluid`, `idealgas` and `humidair`
  - `states`, plus the column names any preset uses (`T`, `p`, `h`, `s`, `omega`, …)

  Because `__all__` is a fixed list, VS Code (Pylance) sees every name and doesn't flag `T` or `p` as undefined. A setup function that injected names at run time would get those warnings on every line.
- `setup()` configures those same objects in place:
  - which columns `states` shows, and their units
  - clears the table and showcalc's registries, so re-running the setup cell starts clean (guideline 3)
  - prints one line saying what it set up (guideline 2)
- **Presets** replace the template module names: `"thermo"`, `"humid air"`, `"fluids"`, `"heat transfer"`. Where two presets use a name differently, the preset decides its units. For example, `k` is the specific-heat ratio in thermo and the conductivity in humid air. (Property methods no longer differ: since 2026-12-14, D21, `k` is the thermal conductivity and `gamma` the ratio of specific heats in every module. The thermo templates still have a `k` column, which `states.fix` no longer fills from an ideal gas; the presets should name that column `gamma`.)
- **Units** are a system (`"SI"`, `"kSI"`, `"USCS"`) plus a temperature unit, so `kSI_C`, `kSI_K`, `USCS_F` and `USCS_R` become `units=…, T=…`.
- A misspelled preset or unit raises an error that lists the valid choices (`"thermos"`: did you mean `"thermo"`?).
- It works the same in plain scripts (guideline 1).
- The fluids template's angle-aware `sin`/`cos`/`tan` aren't needed any more. pint already handles angles in numpy (`np.sin(Quantity(30, "deg"))` is 0.5, and an angle in metres raises `DimensionalityError`), so every preset can share numpy's functions. `sec`, `csc` and `cot` can be exported for every preset.

Old import lines and their replacements (the migration script applies this):

| Old import                                          | New `setup(…)`                                   |
| --------------------------------------------------- | ------------------------------------------------ |
| `templates.default`, `templates.kSI`, `templates.thermo`, `kilojoule.thermo` | `setup("thermo", units="kSI")`  |
| `templates.kSI_C` / `templates.kSI_K`               | `setup("thermo", units="kSI", T="degC")` / `T="K"` |
| `templates.SI`, `templates.SI_C`                    | `setup("thermo", units="SI")`, plus `T="degC"`  |
| `templates.USCS_F` / `templates.USCS_R`             | `setup("thermo", units="USCS", T="degF")` / `T="degR"` |
| `templates.humidair_default`                        | `setup("humid air", units="kSI", T="degC")`      |
| `templates.humidair_USCS_F`                         | `setup("humid air", units="USCS", T="degF")`     |
| `templates.ht`, `kilojoule.heat`                    | `setup("heat transfer")`                         |
| `kilojoule.fluids`, `templates.fluids`              | `setup("fluids")`                                |
| `templates.colab`                                   | any preset; Colab is detected automatically      |

`kilojoule.schemdraw` is a drawing library rather than an environment, so it keeps its own import. The old template modules stay through the spring term as one-line shims that warn and show the replacement, so old notebooks still open. They're removed at 1.0.

**Done (2026-12-16): `setup()`, the presets and the migration rule.** `kilojoule/_setup.py`.

- `from kilojoule import *` exports a fixed list: `setup`, `params`, `realfluid`, `idealgas`, `humidair`, `solid`, `constants`, the math functions with `sec`, `csc`, `cot` and `ln`, `moody_friction_factor` (moved to `kilojoule.friction`), and `states` with a column for each of the 39 names any preset uses. `__init__.py` writes the column names out, so Pylance sees them, and a test checks them against `_setup.COLUMNS`. Import time is unchanged (0.85 s).
- `setup(preset, units=, T=, profile=, config=, aliases=, display=, names=, matplotlib=)` checks everything first and changes nothing if any of it is wrong. It resets `params`, applies the preset's settings, then the profile's, then the arguments', empties `states`, shows the preset's columns in the chosen units, and prints one line ("kiloJoule set up for thermo: kSI units, T in °C, states table empty"), naming the profile, the user's file and any changed shortcuts.
- Every column stays in the table; a column outside the preset appears once it gets a value. (Fixed on the way: `table[state, prop]` for a column the table held but didn't show replaced the column object, so a name bound to it no longer reached the table.)
- Default units: thermo kSI, humid air kSI with °C (°F with USCS), fluids and heat transfer SI. T defaults to K (°R with USCS), except humid air. SI and kSI take K or °C, USCS °R or °F.
- The fluids preset brings `kilojoule.fluids`' name rules (`Density` → ρ, `dudx` → du/dx).
- Decided with the user (D22–D25): the humid-air object is created in the notebook; property objects follow `setup()`'s units; the thermo column for the ratio of specific heats is `gamma`; USCS columns all get US units.
- Migration rules `template-imports`, `gamma-column` and `humidair-object` ([migrating.md](migrating.md)). A dry run over `Courses/` (nothing written) rewrites 502 notebooks. 9 import two or three templates and are left for a person (the two kilojoule Intro and the two Property Evaluation tutorials, Ex13.2, Ex13.3, and three Exam 1 Q2 notebooks). Replaying the 244 golden notebooks with their cells migrated: 133 give the same output. Of the rest, apart from 35 that already differ without migration, the differences are table columns (the `gamma` header, and `gamma` now filled for real fluids), USCS units, per-K instead of per-Δ°C values from property objects, an empty `states` table from `Summary()` in 17 heat-transfer notebooks, and 8 errors in 6 notebooks from adding per-K values to °C temperatures (`OffsetUnitCalculusError`), to fix by hand (D23). `gamma-column` renames `k[...]` in solution-check strings too; the user regenerates every notebook's solution hashes before the term anyway.
- The course notebooks were migrated and the golden corpus re-recorded from them on 2026-12-16. The 9 notebooks that import more than one template are still to be done by hand.
- **Template shims, done 2026-12-17.** Each old template module, including `kilojoule.fluids` and `kilojoule.thermo` (now single-file modules, no longer packages), has two lines that call `kilojoule/templates/_shim.py`. The shim:
  - raises a `KilojouleDeprecationWarning`, shown every time and pointing at the notebook's import line, that gives the `from kilojoule import *` and `setup(...)` lines replacing it, and the migration command
  - runs that `setup()`, using the table in `migrate.TEMPLATES`, so the shims and the migration can't disagree
  - gives `__all__`'s names plus the extras the template had: `kilojoule`, the humid-air templates' `humidair` and `water` objects in their old units, `bisect` and `scipy`, the fluids template's spelled-out trigonometric names, and `export_html`
  - makes `k` dimensionless again in the thermo and fluids templates

  The import sweep in `tests/test_imports.py` skips the shims, because importing one changes the session's settings. `tests/test_templates.py` imports each shim in turn. Replayed through the shims: Ex13.2 runs clean. The Property Evaluation tutorial and the kilojoule Intro fail in 3 cells each, just as they did before the shims. In both, `water.x(...)` for a superheated state gives `"N/A"`, which pint reads as newtons per ampere.

**Import speed. Done (2026-12-09)** for the existing templates, ahead of `setup()`: `templates.default`, `templates.kSI_C` and `kilojoule.fluids` now import in about 0.9 s, down from 5.0–6.8 s. `templates.humidair_USCS_F` takes 2.5 s, because it creates its property objects at import, which loads CoolProp. Under `setup()` the notebook creates those objects itself. Of the remaining 0.9 s, pint's own import is about 0.7 s. The helpers are in `kilojoule/_lazy.py`. Each heavy package now loads the first time it's used:

| Package       | Loads when                                         |
| ------------- | -------------------------------------------------- |
| CoolProp      | the first `realfluid.Properties(…)` is created     |
| pyromat       | the first `idealgas.Properties(…)` is created for a gas that uses it (since 2026-12-18 only the 148 whose NASA fits start at 298.15 K) |
| sympy         | never by kilojoule since 2026-12-13 (variable names are written as symbols without it) |
| pandas        | a table is first displayed                         |
| scipy.special | a Bessel function is first called                  |
| matplotlib    | the first plot is made (`plt` is a lazy stand-in for `matplotlib.pyplot`) |

- pint's registry cache (`UnitRegistry(cache_folder=":auto:")`) cuts building the unit registry from 0.20 s to 0.03 s after the first run.
- kilojoule's matplotlib defaults (figure size, font size, style) and pint's matplotlib support are applied whenever matplotlib is first imported, including by a notebook's own `import matplotlib.pyplot`. A small import hook in `_lazy.call_after_import` does this.
- A notebook that uses everything still pays the total, but spread across the first cells that need each package. A notebook that never uses pyromat or matplotlib skips them entirely.
- Python 3.15 adds `lazy import` (PEP 810), which can replace the hand-written laziness later.

#### `import kilojoule as kj` (D56)

**Decided (2026-12-22).** Notebooks start with:

```python
import kilojoule as kj
from kilojoule.symbols import *    # math, constants, qty, Quantity, Unknown, every column
kj.setup("thermo", units="kSI", T="degC")
```

The rule: **a name used inside calculations comes in bare. Everything else is reached through `kj.`**

**Two star imports, no more (decided 2026-12-22).**

- **`from kilojoule.symbols import *`** is the taught form, and the one in the course notebooks. Its `__all__` is a fixed list, so Pylance sees each name:
  - the math functions and constants: `pi`, `e`, `sqrt`, `exp`, `log`, `ln`, `log10`, the trigonometric and hyperbolic functions with `sec`, `csc` and `cot`, and the special functions (Bessel `I_0` … `Y_1`, `erf`, `erfc`, `erfinv`, `ierfc`, `Gamma`, `exp1`)
  - `Quantity`, `qty` (D61) and `Unknown`, which appear on the right side of most input lines. They're the same objects as `kj.Quantity` and `kj.Unknown`.
  - every table column, whatever the preset: the `states` columns (`T`, `p`, `h`, …, the names in `_setup.COLUMNS`), the `processes` columns (`q`, `w`, `Q`, `W`, `Qdot`, `Wdot`), and the `Delta_` columns (`_setup.DIFFERENCE_COLUMNS`, D60)
- **`from kilojoule import *`** gives the functions and constants only: the math, `Quantity`, `qty` and `Unknown`, with no variable names. It's for a notebook or script that doesn't want the columns. sympy works the same way: `from sympy import *` gives sympy's functions and constants (`pi`, `E`, `I`, `oo`) but defines no `x`, which comes from `from sympy.abc import *` (sympy 1.14, checked 2026-12-22).
  - `setup`, `Summary` and the rest of the API aren't on either list, so an old notebook's `setup(…)` after `from kilojoule import *` fails with a `NameError` instead of half working.
- **One list behind both.** The math functions and constants live in a private module, `kilojoule/_math.py`, whose `__all__` both star imports include. A test checks that `kilojoule.symbols` gives everything `from kilojoule import *` gives.
  - The module is private so that it isn't a third import path.
  - `pi` and `e` belong with the math, not in `kilojoule.constants`, which holds the physical constants (`kj.constants.R_u`).
  - A public `kilojoule.math` would also read like Python's own `math` module.
- **`np` and `plt` aren't bare (decided 2026-12-22).** A notebook imports numpy and matplotlib itself. They aren't `kj.np` and `kj.plt` either, and IPython's `Image` goes the same way (D226). kiloJoule's matplotlib defaults still apply, since they're applied whenever matplotlib is first imported (feature 9, import speed).
- **The name stays `symbols`.** The formula library uses `[symbols]` for the same idea: the names written in equations (feature 15).
  - `notation` is more exact but less obvious to a student, and `names` is vague.
  - `abc`, as in `sympy.abc`, means abstract base classes in Python's standard library.
  - `vars` is a Python builtin.
- **No subsets by topic (considered and dropped 2026-12-22).** Per-preset modules (`kilojoule.symbols.thermo`, `.heat_transfer`, …) would bring back the templates' problem of many import lines, and choose the preset twice, once in the import and once in `setup()`. They'd also save little:
  - The presets share most columns: 37 in all, 25–27 each. Fluids and heat transfer show the same 27, enthalpy `h` included.
  - Since a bare name can be rebound safely (below), a heat-transfer notebook's own `h` or `q` breaks nothing.
  - So the rule `_setup.py` states holds: a notebook's names don't depend on its preset.
- **Clashes with sympy go by import order, as `sympy.abc`'s do.**
  - Three columns are also sympy names: `N`, `Q` and `gamma`. `from kilojoule.symbols import *` after `from sympy import *` replaces sympy's numeric evaluation, assumptions object and gamma function with the columns, and before it, the reverse.
  - Fourteen of the math names are also sympy's: `sqrt`, `exp`, `log`, `ln`, `pi`, `sin`, `cos`, `tan`, `sec`, `csc`, `cot`, `sinh`, `cosh` and `tanh`. Whichever import comes last wins, as it does today. Most of the 37 notebooks that use `from sympy import *` import it before kilojoule (checked 2026-12-21).
  - Checked 2026-12-22, sympy 1.14.
- Everything else is reached only through `kj.`:
  - setting up: `kj.setup`, `kj.params`, `kj.Style`
  - tables: `kj.states`, `kj.processes`, `kj.QuantityTable`
  - property sources: `kj.realfluid`, `kj.idealgas`, `kj.humidair`, `kj.solid`, `kj.constants`, `kj.ureg`
  - display and grading: `kj.Summary`, `kj.Equation`, `kj.Text`, `kj.Calculations`, `kj.set_latex`, `kj.check_solutions`, `kj.store_solutions`, `kj.name_and_date`
  - formulas (feature 15): `kj.formulas`, `kj.Formula`
  - optimization (feature 14): `kj.Design`, `kj.maximize`, `kj.minimize`, `kj.target`, `kj.tradeoff`
  - the solver (feature 4), if plain Python gets names for it: `kj.solve` and the like
- `moody_friction_factor` moves to the formula library, as `kj.formulas.moody_friction_factor` with the aliases it's known by (decided 2026-12-22; feature 15, [starter sets](#starter-sets-and-citations-d54)). `kilojoule.friction` is removed.
- `properties_dict`, kept for old code, is dropped.
- `kj.T[...]` works, but it isn't the house style. The property columns are notation, like `sqrt`, and appear in equations as they're written.

**Why.**

- **Name clashes.** kiloJoule's functions and classes, and a notebook's other imports, can't replace each other (the bare symbols follow import order, above). A notebook that runs `from sympy import *`, or imports scipy's `minimize`, after kilojoule keeps both. That removes feature 4's reason to keep solver names out of the star import (37 notebooks use `from sympy import *`), and feature 14's special case where kiloJoule's `minimize`, given a callable, says it isn't scipy's.
- **Reusing a name is safe.** A bare name is the same object as `kj.<name>`. That's already true today, because `setup()` configures `kilojoule.states` in place and never rebinds it. A notebook that reuses a name (`Qdot = Quantity(5, "kW")`, `states = [1, 2, 3]`) rebinds only its own name, and `kj.states`, `kj.processes` and `kj.Summary()` keep working.
- **Students can see where things come from.** `kj.` says which functions are kiloJoule's, `kj.` plus Tab lists them, and the docs use the same names.

**Rejected.**

- `kj.setup()` writing `T`, `p`, … into the caller's globals. Pylance can't see names added at run time, so it would flag every `T` and `p` as undefined (the reason feature 9 chose a fixed `__all__`), and it would be a hidden effect (guideline 2).
- Keeping everything in `from kilojoule import *` and adding `import kilojoule as kj` beside it. The clashes would stay, and `kj.` would be optional.

**What it needs.**

- `kilojoule/_math.py` (private), holding the math functions and constants that `__init__.py` defines today.
- `kilojoule/symbols.py`, a module: `_math`'s names, `Quantity`, `qty`, `Unknown` and the columns, written out so Pylance sees them. A test checks the column names against `_setup.COLUMNS`, the `processes` columns and `_setup.DIFFERENCE_COLUMNS`, as `__init__.py`'s test does now, and that its list includes all of `kilojoule.__all__`.
- `kilojoule/__init__.py`'s `__all__` shrinks to `_math`'s names, `Quantity`, `qty` and `Unknown`. Everything else stays importable by name and reachable as `kj.<name>`.
- showcalc recognizes a `Quantity(…)` call by the name `Quantity` (`_showcalc/render.py`, twice; `display.py`; `_PURE_FUNCTIONS` in `_showcalc/unknowns.py`). It should match the object instead, so that `kj.Quantity(…)` and D61's short name are shown the same way.
- `kj.Summary()` with no arguments shows `kj.states` and `kj.processes` itself, instead of finding them in the caller's namespace (`get_caller_namespace()`). It still finds the notebook's own quantities and tables there. A notebook that rebinds `states` still gets the table.
- showcalc drops a leading `kj.` when it writes a name in LaTeX (`kj.constants.R_u`, `kj.formulas.dittus_boelter(…)`).
- `#=` lines are kiloJoule's grammar, not Python, so they keep `formulas.NAME` (D49). A code line uses `kj.formulas.NAME`.
- A test that no object reached as `kj.<name>` shares its name with a submodule: importing `kilojoule.<name>` would replace the attribute with the module. Modules meant to be reached this way (`kj.realfluid`, `kj.formulas`) are exempt. There are no clashes today (checked 2026-12-22 on `devel` and `processes`).
- A migration rule (`kj-namespace`) that rewrites the import line into the two lines above, rewrites `setup(…)`, and puts `kj.` before the other names. It adds `import numpy as np` or `import matplotlib.pyplot as plt` where the notebook uses them. It works with `tokenize` on names, not text, and skips a name the notebook assigns itself. It's run in the one-pass notebook rewrite before classes. The template shims give the new names too.
- The examples in `docs/` and the course templates switch to the new form.

**Built (2026-12-23, with D61; merged to devel f49c20a, eb3951d, 5ecdb0e).** As above, with these details:

- `kilojoule/_math.py` holds the math (the Bessel functions are now functions, not lambdas). `kilojoule/symbols.py` writes its columns out; `__all__ += _math.__all__` in both modules keeps Pylance's view.
- showcalc matches `Quantity`/`qty` by the object it resolves to in the cell's namespace (`unknowns.is_quantity_call`), and drops a leading `kj.` in LaTeX. Auto-columns for unknowns go into `kj.states` and `kj.processes`, and the notes name them so.
- `kj.Summary()` adds `kj.states` (once `setup()` has run or it has a state) and `kj.processes` (once it has a process) when the namespace doesn't hold them, sorted with the notebook's own tables as if named `states` and `processes`, so the outputs match the old ones.
- `kilojoule.friction` stays until the notebook pass, unimported by `__init__`: the template shims still give `moody_friction_factor` and `properties_dict` with the other pre-D56 names, plus `kj`. The migration rule raises for a notebook that uses either, pointing at `kj.formulas.moody_friction_factor`.
- `kj-namespace` runs after `template-imports`. It skips names the notebook binds (assigned or imported), attribute names, keyword arguments, strings and comments (so `#=` lines keep `formulas.NAME`), raises if the notebook binds `kj` itself, and removes later star imports.
- `kj` is the house style, not a requirement: `import kilojoule` or `import kilojoule as kJ` works the same. showcalc finds the package by the object a name is bound to, not by the name, so it drops `kilojoule.` or `kJ.` from LaTeX, and `#= kJ.formulas.NAME(…)` is a formula line. A new-column note names the table as the notebook does: `states` when the notebook binds it, otherwise `<alias>.states`. A call on an attribute with nothing left in front (`kj.ureg(…)`) shows the plain name.
- **Course notebooks migrated (2026-12-23).** `kilojoule migrate --write` rewrote 504 of the 533 course notebooks that use kilojoule; a second run finds nothing to change. Backup: `backups/courses-before-kj-namespace-2026-12-23.tar`. The 5 that call `moody_friction_factor` got `from kilojoule.friction import moody_friction_factor` first, so the rest of each is migrated; the call is rewritten in the notebook pass. The 9 that import several templates still run through the shims.
- **Golden corpus swapped** to the migrated notebooks (backup `backups/golden-2026-12-23-kj-namespace`): all 250 match on devel once D19 merged (ef52b80; Ex13.2 Mixing Gases had been re-recorded on its branch), and the core set (58, unchanged) passes. HW3 9.132 Ideal Jet-Propulsion was re-recorded from its file, which had gained process path lines (feature 17) its entry lacked.

#### What `kj.` lists (D226)

**Decided (2026-12-27, user): `kj.` holds kiloJoule's own names only, and `kj.Image` is removed.** `kj.np`, `kj.plt`, `kj.scipy` and `kj.Image` were other packages' objects under kiloJoule's name, left from the imports `from kilojoule import *` once passed on. A notebook imports them itself, as D56 already said of `np` and `plt`. `kj.kilojoule` was the package under its own name.

- **Removed:** `kj.np`, `kj.plt`, `kj.scipy`, `kj.Image` and `kj.kilojoule`. No course notebook, golden entry or doc used any of them (checked 2026-12-27). The template shims still give `np`, `plt`, `Image` and `scipy` to a notebook that imports a template, until 1.0.
- **`kj-namespace` writes `from IPython.display import Image`** where a notebook uses `Image`, as it does `import numpy as np`, and no longer writes `kj.Image`.
- **`dir(kj)` leaves out the modules behind the API.** Python binds every submodule that has been imported to its package, so `kj.display`, `kj.organization`, `kj.common`, `kj.magics` and nine more are attributes whatever `__init__.py` does. They stay (4 older ME321 and ME330 notebooks write `kj.display.Summary`), but `dir(kj)`, which is what `kj.` + Tab offers in Jupyter, lists only the modules that are part of the API: `aliases`, `constants`, `diffusion`, `formulas`, `gallery`, `humidair`, `idealgas`, `realfluid`, `snippets`, `solid`, and the ones that load on first use.
- **The names that load on first use are listed from the start:** `kj.conduction`, `kj.radiation`, `kj.reactions`, `kj.equilibrium`, `kj.problems` and `kj.figures` were missing from Tab completion until something had used them. One table in `__init__.py` gives both what loads and what's listed.
- **Tests** check that `dir(kj)` lists exactly those modules, that every listed name resolves, that only modules are left out, and that each public name is kiloJoule's own. The exceptions are pint's `Quantity` under its two names and the math functions.
- **Not done: renaming the modules** (`common.py` to `_common.py` and so on). It would mark them private for editors that read the source (Pylance ignores `__dir__`), at the cost of every import of them in the package, the tests, the API docs and those 4 notebooks. The five removed names are gone for such editors too, since `__init__.py` no longer binds them. What Pylance offers after `kj.` wasn't checked.

#### A short name for `Quantity` (D61)

**Decided (2026-12-22): `qty`.** `qty(300, "K")` and `qty("300 K")` both work. `qty` is a second bare alias from `from kilojoule import *`, the same object as `kj.Quantity`, and `Quantity` stays as well. `Quantity(300, "K")` is on most input lines (570 course notebooks call it). The options considered:

| Option | Example | For | Against |
| --- | --- | --- | --- |
| `qty` | `T[1] = qty(300, "K")` | Short, and reads as "quantity". It isn't a numpy, scipy, sympy, math or pint name, nor a column, and no course notebook uses it (checked 2026-12-22). | A name new to students and to pint users. |
| `Q_` | `T[1] = Q_(300, "K")` | pint's own documented alias (`Q_ = ureg.Quantity`). An earlier kiloJoule exported it: course notebooks' `.ipynb_checkpoints` copies have `Q_(300,'K')`. | Reads as heat next to the processes column `Q`, `Q[1, 2]`, and names like `Q_in` and `Q_loss`. |
| One string | `T[1] = qty("300 K")` | Fewer quotes and commas. pint already parses it (`Quantity("300 K")` works today). Works with any of the names. | The value is inside a string, so showcalc must parse it to show it. A unit error shows only when the line runs. |
| Number times unit | `p[1] = 101.325*kj.ureg.kPa` | No call. showcalc already shows `*` with a unit. | Longer. pint refuses an offset unit this way (`25*ureg.degC` raises `OffsetUnitCalculusError`, checked 2026-12-22), so it fails for °C and °F. A short registry name would clash: `u` is the internal-energy column. |
| Bare unit names | `p[1] = 101.325*kPa` | Shortest. | Hundreds of names in the namespace, clashing with columns and student names (`s`, `m`, `K`, `J`). The offset-unit problem too. Rejected. |
| A string into a table | `T[1] = "300 K"` | Shortest for table entries. | Works only for table entries, not for names. A string where a value belongs is a hidden convention (guideline 2). Rejected. |

`Q_` would also have worked, but in thermodynamics `Q` is heat.

`qty` needs the showcalc change listed under D56: matching the object, not the name `Quantity`. showcalc shows `qty("300 K")` as it shows `Quantity(300, "K")`.

#### The cell magic is `%%kilojoule` (D223)

**Decided 2026-12-27 (user), built the same day.** The cell magic was `%%showcalc` from the first version. The user's reasons for changing it: the name doesn't say which package the cell belongs to, the solver and the optimizer work fully only in such a cell and have nothing to do with showing, and the package's own name in each cell helps people find it. They would rather rename now, before 0.7.0, than carry a name they like less. The sections above and below were written before the rename and still say `%%showcalc`.

- **`%%kilojoule` is the name**, and `%kilojoule` the line magic. The docs, the snippets, the code kiloJoule writes (scaffolds in student versions, formulas inserted by the editors) and its messages all use it.
- **`%%kj` is a short form** that does the same thing, as `kj` is for the package and `qty` for `Quantity`. A magic named `kj` doesn't get in the way of the name `kj`: `kj.setup(...)`, a bare `kj` and `kj = 5` are Python as before (checked in IPython).
- **`%%showcalc` still works until 1.0**, with a `KilojouleDeprecationWarning` each time it runs, like the other deprecated forms. The migrate rule `kilojoule-magic` rewrites it. The magics class is `KilojouleMagics`; its old name, `ShowCalcMagics`, stays until 1.0 too, since two old tutorial notebooks import it to register the magic themselves.
- **Everything that reads a cell's first line takes all three names** (`kilojoule._magic`): the rubric, snippets, the editors' insert at the cursor, the migrate rules, and the recordings tool.
- **Named after the old name, and renamed with it:** `Formula.code(style="kilojoule")` (was `"showcalc"`), `Snippet.magic` (was `.showcalc`), the VS Code setting `kilojoule.insert.magic` (was `kilojoule.insert.showcalc`), and the file name in a traceback, `<kilojoule>`. None of these was in a release.
- **Not renamed:** the package `kilojoule._showcalc` and the class `Calculations`, which notebooks don't name.
- **For review:** the warning comes with every run of a `%%showcalc` cell, as kiloJoule's other deprecation warnings do; once per session would be quieter. The course notebooks and the sources they're built from still say `%%showcalc` and need the migrate rule (the notebook pass).

#### Two of its flags are deprecated: `--comments` and `--passes` (D224)

**Decided 2026-12-27 (user), built the same day.** With the magic renamed, the user asked for two of its flags to go, each with a message that says what to write instead.

- **`--comments` (`-c`)** showed the cell's comments as Markdown text. A string on a line of its own does that with no flag, and is what the examples written since use. A comment is then always a note to whoever reads the code.
- **`--passes N`** set how many passes are shown for every loop in the cell. It was added when `for` loops in a cell replaced `--repeat-for`, next to the loop's own `#[passes=N]`, which does the same thing where the loop is and can differ from loop to loop. It was never in a release.
- **Both still work until 1.0 and warn** each time the cell runs, as `%%showcalc` does, with a `KilojouleDeprecationWarning` under the name the cell was written with (`%%kj --comments ...`). Neither is in the magic's help. `--no-comments` (`-C`) warns too: it would be an unknown flag in 1.0.
- **The messages say what to write.** For `--comments`: the text as a string, `"..."` or a triple-quoted string for several lines. For `--passes`: what a loop in the cell shows, and `#[passes=N]`, with the cell's own number, at the end of the loop's `for` or `while` line.
- **Migrate rules** `comments-flag` and `passes-flag` rewrite the cells. Each comment the flag showed becomes a string, a raw string if it has a backslash, and the comments it never showed stay comments. A marker among the comment lines goes below their string, so it still applies to its statement, and a cell where a marker would apply to something else afterwards is left for a person. Each loop that took its number from the flag gets the marker. `comments-flag` runs before `repeat-flags`, so a comment `--repeat-for` showed on each run becomes a string in the loop, shown in each pass; `passes-flag` runs after it, so the loop it writes gets the marker.
- **Checked on the course notebooks** (2026-12-27, nothing written): 18 notebooks use `--comments`, in 19 cells, and none uses `--passes`. All 19 cells are rewritten, with the same text and statements in the same order.
- **For review:** the flags work until 1.0, where the user's words were "remove ... and deprecate"; removing `--comments` now would make it an error in those 18 notebooks until they're migrated. `Calculations`' `comments` and `passes` arguments are left as they are, since the flags still use them. The 18 notebooks are for the notebook pass.

### 10. Temperatures

**Today.** Most temperature calculations need `.to('K')`. °C is an offset unit, and pint refuses to multiply it (`OffsetUnitCalculusError`).

**pint's `autoconvert_offset_to_baseunit`.** This is a registry option. When it's on, multiplying or dividing by an offset temperature silently converts it to K (or °R) first. Tested with pint 0.25, T1 = 30 °C and T2 = 80 °C:

| Expression                                      | Off (today)    | On                                   |
| ----------------------------------------------- | -------------- | ------------------------------------ |
| `T1*(p2/p1)**0.2857`                            | error          | 549.12 K ✓                           |
| `T2/T1`                                         | error          | 1.1649 ✓                             |
| `R*T1/p1`                                       | error          | 0.87004 m³/kg ✓                      |
| `c_p*(T2 - T1)`                                 | 50.25 kJ/kg ✓  | 50.25 kJ/kg ✓                        |
| `(T1 + T2)/2`                                   | error          | error                                |
| `2*T1`                                          | error          | 60 °C (not converted, unlike the rows above) |
| `c_pa*T1` (psychrometric h, T meant in °C)       | error          | 304.67 kJ/kg, no error (meant 30.15) |

It fails guideline 2. The psychrometric enthalpy h = c_pa·T + ω·h_g is written with T in °C, and with this option it comes out 274.5 kJ/kg too high with no error. showcalc would also display 30 °C while the calculation used 303.15 K. Not recommended.

**Proposal: store temperatures as absolute values, display them in °C or °F.**

- Temperature columns store K (or °R). °C or °F becomes a display unit for tables, `Summary` and result lines: `setup(…, T="degC")`, or `T.set_units("K", display="degC")` for one column.
- Table temperatures then work directly in `T[1]*(p[2]/p[1])**…`, `T[2]/T[1]` and `(T[1] + T[2])/2`, with no `.to('K')`.
- The substituted line shows the value actually used (303.15 K). If a formula that needs a °C reference is written as `c_pa*T[1]` instead of `c_pa*(T[1] - T_ref)`, the 303.15 K is visible on the page. That's exactly the mistake the autoconvert option hides.
- Scalars entered in °C (`T_0 = Quantity(30, "degC")`) stay strict. When showcalc hits `OffsetUnitCalculusError`, it adds a note to the error (`add_note`): "T_0 is in °C, an offset unit: use `T_0.to('K')` for an absolute temperature, or `(T_0 - T_ref)` for a difference."
- Breaking: `T[1]` returns K in notebooks that showed °C. Code using `.to('K')` keeps working. Code that reads `.magnitude` expecting °C changes, and the migration script flags it (D12).

**Done (2026-12-17).** Built as proposed, with these details:

- **Storage and display.** A temperature column stores K (°R); `setup(…, T="degC")` or `T.set_units("degC")` stores K and shows °C (`T.units` is the storage unit, `T.shown_units` the one shown). Property objects return absolute temperatures marked with the unit system's display unit (`display_units` on the quantity), and read a plain number for a temperature in that unit. `SI_C`, `kSI_C` and `USCS_F` are now the `SI`, `kSI` and `USCS_R` systems with °C (°F) as the display unit (`common.DISPLAY_TEMPERATURES`), so specific heats, entropies and conductivities are per K (per °R) in every system. That resolves the `SI_C`/`kSI_C` inconsistency, and the `ht`-template question from the migration is moot.
- **Differences in the value.** kiloJoule's `Quantity` (`units.TemperatureQuantity`) makes the difference of two known temperatures (marked, or in °C/°F) a Δ°C (Δ°F) value, in plain Python as well as in showcalc. A temperature plus or minus a difference stays a marked temperature. Δ°C cancels against K (Δ°F against °R) in products, so `c_p*(T[2] - T[1])` is in kJ/kg. Unmarked K − K stays K, since a value typed in K could be a difference.
- **Offset arithmetic.** A value in K added to °C is read as a difference (`T_inf + q*R`, where W·K/W is just K), unless it's a known temperature: then pint's `OffsetUnitCalculusError` gets a note to write the difference in `delta_degC`. Subtracted from °C, a value in K that isn't a known temperature (marked, or converted from one with `.to('K')`: `Quantity(20, 'degC').to('K')` is shown in K but known) raises `AmbiguousTemperatureError` (2026-12-24), with a note giving both readings: it could be a difference (`T_inf - q*R''/A`) or an absolute temperature (`T_1 - p*v/R`, `T_1 - T_1.to('K')*(p_2/p_1)**n`), and its units can't say which. Until then a value in plain K was read as a temperature and one in units that reduce to K (`kW*s*K/kJ`) as a difference, so `T_inf - q/(h*A)` was silently wrong, and so was `T_1 - p*v/R` with p in kPa. Always reading it as a difference would make the second kind wrong instead. `.to('delta_degC')` or a resistance in `delta_degC` says it's a difference, `.to('degC')` that it's a temperature. Multiplying, dividing or raising °C raises with a note pointing to `.to('K')`.
- **showcalc.** The substituted step shows °C only where it can't change what the step reads as: both sides of a difference of temperatures, the temperature in temperature ± difference, comparisons, property-lookup arguments and `min`/`max`, and a right side that is a single value. Everywhere else (products, quotients, powers, numpy functions) it shows K. A result that is a known temperature is shown in °C, after its value in K when the substituted step showed K: `= 549.12 K = 275.97 °C`. That K is left out for arrays, and when the substituted step already reads the same. A temperature written in °C (`Quantity(20, 'degC')`) is shown as written.
- **Elsewhere.** `Summary`, the table display and `to_pandas` show the display unit, and a property diagram's temperature axis is in it.
- **Breaking.** `T[1].magnitude` is in K. Property values in `kSI_C`/`USCS_F` are per K (°R), not per Δ°C (Δ°F). Integer temperatures typed in °C show as floats after the round trip through K (`85.0 °F`). Of 250 golden entries, 34 changed and were re-recorded. Two cells that recorded an `OffsetUnitCalculusError` now run, including the units tutorial's deliberate `Quantity(300, 'K') + Quantity(20, 'degC')`, which now gives 320 °C. The tutorial is rewritten with the other notebooks.
- Fixed along the way: pint 0.26 printed each element of an array quantity in LaTeX as the format spec (`.5 & .5`), and `to_pandas(plainstr=True)` left the units out of its headers.
- Not covered: numpy ufuncs (`np.subtract(T2, T1)`) bypass the Quantity's operators and give K.

### 11. Substances and property sources

**Goal.** Name a substance and get its properties from whichever source has them. The user chooses the model, `idealgas` or `realfluid`, because that's a physics decision. The user never chooses the data source. Both modules have the same methods.

**Today.**

- Until 2026-12-18, `idealgas` passed the name to PYroMat (985 ideal gases, keyed by formula only; now the registry, below), and `realfluid` passed it to CoolProp (about 120 fluids, under CoolProp's names; now the registry too). Neither looked in the other's source, and formation data came from separate tables: `tables.combustion`, built from public data. `Cengel.Table` is deprecated (2026-12-13) and forwards each of the textbook's combustion tables to its replacement.
- `kilojoule.reactions` (2026-12-13) evaluates NASA's 9-coefficient fits natively, for the 37 gases of the combustion tables: Kp, ln Kp and the standard ΔH, ΔG and ΔS of any reaction among them, at any temperature the fits cover, with nothing interpolated. It's a first piece of the native NASA backend. The ME321 combustion and equilibrium notebooks (chapters 15 and 16, HW8, HW9 and the final-exam combustion questions) use it and `tables.combustion` since 2026-12-13.
- **Solids, liquids and citations (2026-12-14).** `kilojoule.solid` gives k, c_p, ρ and α for 33 pure metals, ceramics and glasses: k from NSRDS-NBS 8 and 16, c_p from NASA's solid-phase fits, ρ from the X-ray densities of NBS Circular 539. Gold, platinum, thorium dioxide and the diamonds have no c_p yet, and the three glasses no c_p or ρ; asking raises `MissingPropertyError`. `realfluid.Properties` also opens liquids CoolProp doesn't have, evaluated natively in `kilojoule/_liquids.py`: ethylene glycol, glycerin, mercury, and SAE 30 and SAE 40 engine oil (a bare "engine oil" is an error that names both). Each property comes from a cited correlation or government table, and a temperature outside its range is an error.
- **Engineering alloys (2026-12-15).** `kilojoule.solid` has nine alloys, category `"alloy"`. Stainless steels 304 and 347, aluminum 2219-T852, 6061-T6 and 7075-T6, a dilute beryllium alloy, Inconel X-750 and Ti-5Al-2.5Sn come from the recommended tables of NASA CR-71699 (Touloukian, 1966; NTRS: government public use permitted): k and c_p from 0.1 K or 1 K to the melting range, interpolated in straight lines, and density at 300 K. The report's c_p below about 100 K (300 K for 304, every row for 2219 and 6061) is calculated from the Kopp-Neumann law, and `.source` says so, as it does for extrapolated and estimated rows. Stainless steel 316 comes from the straight-line fits of Argonne report ANL-75-55 (Kim, 1975), 300 K to 1700 K. Property records in `solids.json` now carry a `form`: `table`, `polynomial` or `nasa9`.
- **Low temperatures from NIST (2026-12-15).** The curve fits of NIST's cryogenic material properties database (a US Government work), copied by `tools/fetch_nist_cryogenic.py` into `tools/solid_sources/nist_cryogenic_fits.csv` (59 fits), as a new form, `log10poly`, with piecewise segments. Decided: NIST is used only for materials kiloJoule had no source for, and for 316 as a separate entry, `"stainless steel 316, cryogenic"`; 304, 347 and the aluminum alloys keep NASA CR-71699 and don't get a second entry. 22 materials, 64 in all: aluminum 1100, 3003-F, 5083 and 6063-T5, stainless 310, four nickel steels, Inconel 718, Invar, Ti-6Al-4V, Ti 15-3-3-3, cartridge brass, beryllium copper, nylon, Kapton, Teflon, PET, and G-10CR normal and warp (categories `"polymer"` and `"composite"`). A material may now lack k. The build states, in `.source`, any join between two fits that differs by more than 1% (310's c_p: 13% at 47 K). Only 316, cryogenic, has a density (Argonne's, at 300 K).
- **Insulation and building materials (2026-12-16).** From NIST SRD 81's guarded-hot-plate measurements (NBS and NIST, 1932–1983; © U.S. Department of Commerce under the Standard Reference Data Act). Decided 2026-12-15: copy selected facts only. `tools/fetch_nist_srd81.py` downloads the database, keeps the records each material's selection names (database material, density band, words that keep or drop a record) and writes them to `tools/solid_sources/nist_srd81_selected.csv` (633 records); the download isn't kept. 37 curated materials, each one product type and density class: 18 `"insulation"`, 14 `"building"` and 5 plastics and rubbers in `"polymer"`. k is a least-squares line through the records (their mean if they span under 20 K, there are fewer than three, or `SRD81_FIT` says the specimens differ more than their temperatures), held strictly to the records' span (±5 K around the middle when narrower than 10 K); ρ is the specimens' mean. `.source` gives the record IDs, the density range and the scatter (±1% to ±14%). No c_p (the database has none).
- **Gas transport from NASA (2026-12-15).** Where CoolProp has no viscosity or conductivity model (carbon monoxide, carbonyl sulfide, chlorine, deuterium, fluorine, hydrogen chloride, neon, nitrous oxide, sulfur dioxide, R21, R40; conductivity of hydrogen sulfide and krypton), realfluid uses NASA's dilute-gas fits (Svehla, NASA TM-4647, in NASA CEA's `trans.inp`), built into `kilojoule/gas_data/nasa_transport.csv` by `tools/build_gas_transport.py` (all 66 pure species, for the native backend later). They're used up to 5% of the critical density, and denser, liquid and two-phase states raise `MissingPropertyError`. `realfluid.Properties(...).source` and `.references` name CoolProp (Bell et al., 2014) and the fits. Compared with CoolProp's reference models at 1 atm, the fits for simple gases agree within about 1% (viscosity) and 3% (conductivity); those for polar and many-atom gases are rougher (R23's conductivity: 23%).
- **One citation scheme** for every correlation and table in kilojoule: `kilojoule.references`. Each source is one `Reference` in `kilojoule/_bibliography.py`, keyed by surname and year (`"Assael2012"`), and each property one `Correlation` naming the equation, range and uncertainty. Objects give `.source` (text) and `.references`, and `references.cite(key, style="bibtex")` formats one. Modules added later cite the same way.
- `tables.Bergman` is deprecated (2026-12-14). It forwards each textbook table to its replacement: the liquids to realfluid's, the gases to realfluid at 1 atm, the refrigerants to the saturated liquid. ME325 Ex8.3 uses `realfluid.Properties("SAE 40 engine oil")` since 2026-12-14. The `ht` template no longer imports Bergman and imports `solid`.
- `tables.air` and `tables.water`, a textbook's tables of air at 1 atm and saturated water, are deprecated too (2026-12-14). Their functions answer from realfluid with the same names and units; air stops at 2000 K.
- Formula keys picked unexpected isomers (until 2026-12-18): `idealgas.Properties("C2H2")` was vinylidene, with an enthalpy of formation 186,600 kJ/kmol above acetylene's. `"C3H6"` is cyclopropane, `C4H8`, `C5H10` and `C6H12` are the cycloalkanes, and `C5H12` is neopentane.
- `idealgas` lacked the molar methods `realfluid` has (`h_molar`, `s_molar`, …); it has them since 2026-12-18.

**Proposal.**

- **A substance registry** shared by both modules. Each entry holds:
  - names and synonyms, formula and CAS number
  - the key each source uses (CoolProp, PYroMat, NASA, NIST)
  - constants: M, enthalpy and Gibbs function of formation (gas and liquid), absolute entropy, critical point, HHV and LHV

  A tool script builds it offline from the sources, as `tools/build_combustion_tables.py` does, and it ships as one data file.
- **Backends behind the existing classes.** idealgas: NASA 9-coefficient polynomials evaluated by kilojoule, PYroMat, and the ideal-gas part of CoolProp's equations of state. realfluid: CoolProp's Helmholtz equations, its incompressible-liquid models, and REFPROP when installed.
- **One source per object for state properties** (h, s, v, …), fixed per substance when the registry is built. Values never switch sources partway through a problem. Constants can come from any source. `.source` and the object's repr name the substance and source, e.g. "propylene (C3H6), ideal gas, NASA Glenn 2002".
- **The same methods on both classes**, molar ones included, plus constants named like the combustion table columns: `M`, `ho_f_molar`, `go_f_molar`, `so_molar`, `HHV`, `LHV`. A plain `h_f` would clash with the saturated-liquid enthalpy.
- **What it replaces.** Table A-26 becomes `fuel.ho_f_molar`. A-27 becomes `fuel.HHV`, `fuel.LHV` and densities from the real-fluid model. A-28's equilibrium constants come from each gas's Gibbs function, as `kilojoule.reactions` does now (`reactions.Kp("O2 <-> 2 O", T)`). With the registry, it covers every gas the registry has, not just the combustion set. `tables.combustion` stays for notebooks that read values from tables.

**Done (2026-12-18): the registry and the native NASA backend, as new modules, behind idealgas and realfluid, with conventions (feature 12) in all three property modules.**

- `kilojoule.substances` (`docs/substances.md`): 1,466 substances in `kilojoule/substance_data/substances.json`, one per line. These are every CoolProp fluid (137), every NASA species (1,277 gases, 822 liquids and solids, condensed phases joined to their gas), and the combustion tables' substances, blends included. `substances.get()` follows D14. Each entry has a name, synonyms, formula, composition and charge, CAS number, InChI and InChIKey, its CoolProp, PYroMat and NASA keys (NASA by phase), and constants: M, formation values by phase, HHV and LHV, and the critical point. `properties.warn_ambiguous` is in the parameter store.
- `tools/build_substances.py` builds it from `thermo.inp`, CoolProp, the combustion build (its formation and heating values, so the two agree) and `tools/substance_sources/pubchem_identifiers.csv`. `tools/fetch_pubchem_identifiers.py` writes that file: identifiers of the 59 named substances CoolProp lacks, with the CAS number most of PubChem's sources give, and each InChI's formula checked against the substance. The build stops if two substances share a name or an ambiguous formula has no default, and it rewrites the defaults table in `docs/substances.md`.
- `kilojoule._nasa`: NASA's fits for all 2,079 species in `substance_data/nasa9.csv`, evaluated for pure gases and mixtures (air from NASA's N2, O2, Ar and CO2), with T from h, u, or s and p (Newton's method inside a bracket) and p from s and T. Plain floats and arrays in K, kPa and kJ/kmol, on NASA's formation basis. It loads in 35 ms.
- `kilojoule.reactions` uses both: any of 1,277 NASA gases (was 37), by any name or formula the registry takes. Breaking: `Reaction.nu` keys are registry names and the messages changed (CHANGELOG). Values are unchanged. `tables.combustion` keeps its own tables; its old `nasa9.csv` is gone.
- `tools/check_nasa_parity.py` compares the native backend with PYroMat for every species with a PYroMat key (760). See *Dropping PYroMat* below.
- **idealgas on the registry (2026-12-18).** `idealgas.Properties` takes any form D14 allows and evaluates NASA's fits natively, for the 1,265 NASA gases with fits and air. The 148 gases whose NASA fits start at 298.15 K and PYroMat's at 200 K (ethane, propane, n-butane, benzene, ...) use PYroMat, so no range is lost; the build records the choice per substance (`ideal_gas`), and `.source` names it. h keeps the formation basis (conventions are feature 12). New: molar methods (also as inputs), the substance's constants (`ho_f_molar`, `HHV`, `T_critical`, ...), `T_min`/`T_max`, arrays, `.source`, `.references` and a repr naming gas and source. `X` and `Y` are keyed by registry names. Values moved to NASA's 2002 data: 14 golden notebooks changed in the fourth or fifth significant figure (Ex8.3's exergy destruction by 0.05%, the largest) and were re-recorded. HW6's `Properties('C4H10')` now warns that it's n-butane. The PYroMat fallback for the 148 gases and the formation basis until conventions were accepted 2026-12-18.
- **realfluid and humidair on the registry, with conventions (2026-12-18).** `realfluid.Properties` takes any form D14 allows (`"water"`, `"Water"`, `"H2O"`, `"7732-18-5"`) for the 137 CoolProp fluids; `.fluid` keeps the text the notebook wrote, and CoolProp's mixture and backend strings (`"HEOS::Water[0.5]&Ethanol[0.5]"`, `"INCOMP::MEG-20%"`) still pass through. A substance CoolProp lacks is an error that points to idealgas or humidair. The unused `HEOS` and `BICU` CoolProp states each object built are gone, so creating one is nearly free. humidair takes a convention and makes its liquid water through realfluid with the same one. Golden outputs: 10 notebooks changed, each only in absolute h, u and s of air (idealgas +29.72 kJ/kg and −6.77 kJ/(kg·K), realfluid −399.29 kJ/kg and −3.79 kJ/(kg·K)), and were re-recorded; no result that uses differences changed.

Decisions taken in the build, reviewed and accepted 2026-12-18 (C5H12 changed to n-pentane):

- **Breadth: everything.** Uncurated NASA species keep NASA's name (`"C3H3,1-propynl"`, `"ALCL3"`) and are found by exact NASA name or by formula. A name that reads as a formula is matched only exactly, so `"co"` still finds nothing.
- **Joining sources by hand where it matters.** The transport map, the combustion list, `NASA_FOR_COOLPROP` and `NASA_FOR_NAME` say which NASA species is which CoolProp fluid. Elsewhere a CoolProp fluid and a NASA gas join only when each is the only one with its composition. That join was checked case by case: two NASA entries are equilibrium mixtures of isomers ("1,1 cis & trans in equil."), C2H2Cl2 and C2H2F2, so they don't join R1130(E) or R1132. Left out: NASA's inert copies, its Air (air is the mixture), and ADN, whose record gives M = 630 for H4N4O4.
- **Defaults for all 42 ambiguous formulas.** 25 are listed by hand. Where the combustion tables resolve the formula, they agree with them: C8H10 is ethylbenzene, as the textbook's fuels table lists it, and C4H10O is 1-butanol. C5H12 is n-pentane in both, by the straight-chain rule (the textbook lists isopentane first; changed 2026-12-18). The other 17 are groups of NASA radicals and small molecules nobody chose (C3H7, C4H9, BHO, …), and their default is the most stable member, the lowest enthalpy of formation.
- **PYroMat is GPL-3, and kiloJoule MIT**, so no PYroMat value is copied; only its keys are stored. A key matches by composition, and among isomers by enthalpy within 4 kJ/mol. That confirms what was found above: PYroMat's C2H2 is vinylidene, C3H6 cyclopropane, and C5H12 neopentane.
- **Monatomic gases from 10 K**: a first fit with constant c_p = 5/2 R holds at any temperature the ideal-gas model does. Other fits from 300 K apply from 298.15 K, as `reactions` already did.

**Naming substances (D14).** A formula resolves to a documented default isomer, with a warning when the registry has more than one substance with that formula. Substances can be written as:

- **Names** are the unambiguous form and never warn: common and IUPAC names and their synonyms, case-insensitive (`"propylene"` or `"propene"`, `"cyclopropane"`, `"isobutane"` or `"2-methylpropane"`, `"isooctane"` or `"2,2,4-trimethylpentane"`).
- **Formulas** are the shortcut. They're case-sensitive: `"CO"` is carbon monoxide and `"Co"` cobalt, and `"co"` is an error that suggests both. For a formula with several isomers, the warning names the default and the alternatives: "C3H6 is taken as propylene; write "propylene" to silence this, or "cyclopropane" for the ring."
- **CAS numbers** (`"115-07-1"`), **InChI** and **InChIKey** are exact and accepted everywhere. InChI is IUPAC's structure identifier, and InChIKey a fixed-length hash of it, as shown by PubChem and the NIST WebBook (propylene's InChIKey is `QQONPFPTGQHPMA-UHFFFAOYSA-N`). Both are canonical, one string per molecule, so matching them as plain text is exact.
- The warning comes every time an object is created from an ambiguous formula, not once per session, so re-running gives the same output (guideline 3). It's an `AmbiguousSubstanceWarning` (a `UserWarning`), so it can be filtered, and `properties.warn_ambiguous` (feature 12) turns it off.
- Defaults are the substance an engineering text means: propylene, acetylene, n-butane, n-octane rather than isooctane, and ethanol rather than dimethyl ether for C2H6O. The docs list them.
- Not accepted: SMILES strings. One molecule has many valid SMILES (`CCO`, `OCC` and `C(C)O` are all ethanol), so matching them would need a cheminformatics library such as RDKit to put them in canonical form. Also not proposed: an `isomer=` keyword, since the name already says it.
- Inside the registry, a substance is identified by its InChIKey where it has one. CoolProp stores InChI, InChIKey and SMILES for its pure fluids (checked 2026-12-12) and the NIST WebBook lists them, so the build script can join sources on them reliably. NASA's species have none and are matched once by hand. Mixtures such as air have none and are keyed by name.

**One core under all three modules (D18).** idealgas, realfluid and humidair keep their own classes. Humid air is a different model: a state needs three properties (T, p and humidity), and values are per kilogram of dry air. A merged class would need special cases throughout, as CoolProp's own split between `PropsSI` and `HAPropsSI` suggests. Underneath, though, the three modules share one core: argument handling, unit conversion, calls to the sources, and reference states. Reference states are shared since 2026-12-18 (`kilojoule.conventions`), so the modules can't disagree about a substance's zero (feature 12). Argument handling and unit conversion aren't yet: realfluid and humidair each have their own `PropertyLookup`, and humidair uses a realfluid object for liquid water.

**Dropping PYroMat (D17).** Checked 2026-12-12 against NASA's `thermo.inp` from NASA CEA:

- NASA's database has 1,276 gases and 770 liquids and solids, with each isomer named.
- Air built natively, as a mixture of NASA's N2, O2, Ar and CO2 in PYroMat's own proportions, matches PYroMat's air within 0.006 kJ/kg from 200 to 300 K, 0.11 kJ/kg up to 1000 K and 1.5 kJ/kg up to 3000 K. Air loses no range.
- The gap: in the CEA copy, the fits for He, Ne, ethane, propane, n-butane, n-octane and acetylene start at 300 K, and PYroMat's start at 200 K. Possible fills:
  - monatomic gases exactly (c_p = 5/2 R)
  - CoolProp's ideal-gas part for the hydrocarbons it models
  - for the rest, the 1993 NASA data (TM-4513) that PYroMat adapted, a US Government work (to be checked)
- The inverse functions (T from h, or from s and p) are one-dimensional root finds on monotonic functions, simple to do natively.
- PYroMat is dropped when a parity test passes: every PYroMat species kilojoule exposes agrees with the native backend across PYroMat's temperature range, within a set tolerance, and the inverse functions and mixtures work.
- **First parity run (2026-12-18, `tools/check_nasa_parity.py`, 760 species).**
  - The common gases agree within about 50 kJ/kmol in h (CO2: 110) and 0.1 kJ/(kmol·K) in s, from 200 to 6000 K: N2, O2, H2O, CO, H2, NO, O and OH. That's the gap between NASA's 1993 data, which PYroMat adapted, and its 2002 data. Air with NASA's proportions (Ar 0.9365%, CO2 0.0319%) is within 0.07 kJ/kg of PYroMat's air from 200 to 300 K and 1.4 kJ/kg at 2000 K.
  - Larger molecules agree within about 1% in c_p below 2000 K. Above about 2500 K, NASA 2002's fits extrapolate: methane's c_p reaches 146 kJ/(kmol·K) at 6000 K, against PYroMat's 129, and styrene's falls. Neither is measured data there.
  - PYroMat's Zn is 906 kJ/mol off NASA's enthalpy of formation.
  - Native fits start at 298.15 K where PYroMat's start at 200 K for 217 species, among them ethane, propane, n-butane, ethanol, benzene and chlorine. The monatomic gases are filled (from 10 K). Left: the hydrocarbons, from CoolProp's ideal-gas part or TM-4513, as listed above.
  - To decide: the tolerance, and whether the parity test covers all 760 species or only those a notebook can reach by name.

**Solids and liquids, still to do.**

- The rest of `kilojoule.solid`, each from public data:
  - ~~more alloys: carbon and low-alloy steels~~ (done 2026-12-25: carbon steels from NIST NCSTAR 1-3E, 15 alloys from MIL-HDBK-5J, cast and wrought iron from Shelton 1934). Left: brasses and bronzes other than manganese bronze, and gray cast iron's specific heat and density.
  - the conductivity of silicon below 615 K. From 615 K to 1100 K it's in (2026-12-26), read from Figure 3 of Klein, Shanks and Danielson (Ames Laboratory, IS-835, 1963); the report gives its lower temperatures only as a residual resistivity. Lead: the measurements themselves, Shanks, Maycock, Sidles and Danielson, *Physical Review* 130, 1743 (1963).
  - densities for the NIST cryogenic materials that lack one: aluminum 1100, 3003-F and 6063-T5, 310, the nickel steels, Invar, cartridge brass, nylon, Kapton, Teflon, PET and G-10CR (5083, Inconel 718, Ti-6Al-4V, Ti 15-3-3-3 and beryllium copper done 2026-12-25 from MIL-HDBK-5J). Leads: the Air Force's Cryogenic Materials Data Handbook (AFML-TDR-64-280, 1970 revision; DTIC AD0713619 and AD0713620, which refuse scripted downloads, so fetch them by hand). Not found online: Mann, *LNG Materials and Fluids* (NBS, 1977).
  - NIST's foams (polystyrene, polyurethane, PVC) and woods (balsa, beechwood/phenolic): each fit is for one density, and the k and c_p fits are mostly for different densities, so they need a decision on how to name and pair them. Left out for now, with Kevlar (another fit form), glass fabric/polyester (measured in helium and nitrogen gas), Apiezon N, indium and pure beryllium (specific heat only).
  - ~~building and insulation materials: NIST SRD 81, Heat Transmission Properties of Insulating and Building Materials~~ (done 2026-12-16: 37 materials, k and ρ). Specific heats for 22 of them added 2026-12-25, from NBSIR 85-3223, the Wood Handbook and quartz's; woods by species too. Left: specific heats for the other 15 (corkboard, loose fills, aerogel, rubbers, polyethylene, epoxy, asphalt, …); and materials needing a temperature outside the records' span (gypsum board stops at 24.4 °C, sand plaster at 16.4 °C).
  - ~~surface emissivities of ideal surfaces: NASA CR-71699, Chapter III~~ (done 2026-12-15: `total_hemispherical_emissivity`, with shortcuts `emissivity` and `epsilon`, for 18 materials, with the report's uncertainty; polycrystalline silica was added with emissivity only, and pure beryllium with k, c_p and density from CR-71699's Chapters I, V and VI). Real surfaces done 2026-12-25: `solid.Surface`, 62 paints, coatings, finished and oxidized metals and building surfaces, from NASA RP-1121, NBSIR 85-3223 and Wade (1959). Left: the solar absorptivity of building materials; normal emissivity of ideal surfaces, if a problem needs it (the report's normal tables for 7075-T6 and 347 are not transcribed).
- ~~c_p for gold, platinum and thorium dioxide, and graphite~~ (done 2026-12-25: USGS Bulletin 2131 for the first three and diamond; graphite's conductivity too, from NSRDS-NBS 16).
- **Before the spring term: surface tension in realfluid** (asked 2026-12-25; built 2026-12-25: `surface_tension`/`sigma`, see docs/heat-transfer-properties.md, and HT Examples 3.12a, 3.12b and 3.13a use it). A `surface_tension` property, with a shortcut such as `sigma` under the D21 naming rules, for the liquid–vapor interface at saturation: what Rohsenow's nucleate boiling, the critical and minimum heat fluxes, the Bond and confinement numbers and the condensation formulas take. CoolProp gives it for water and most of its fluids (`PropsSI("surface_tension", "T", T, "Q", 0, fluid)`, which the deprecated `tables.water.sigma_f` already calls); the incompressible liquids have none, so they say so. Its correlations go into `kilojoule.references` like the other properties. ME325 Examples 3.12a and 3.12b give water's 58.9 mN/m at 100 °C in their statements until then; switch them to the library's value once it's in.
- ~~Gas transport properties CoolProp lacks, such as carbon monoxide's: NASA's transport fits~~ (done 2026-12-15). Left: dense-gas and liquid transport for those fluids, which the fits don't cover, and CoolProp's R11 and R22, whose transport models fail to converge at some states (a CoolProp failure, not a missing model, so no fallback).
- **Diffusion coefficients of gases (built 2026-12-25, for HT Module 5).** `kilojoule.diffusion`: 64 pairs from the recommended correlations of Marrero and Mason (1972), copied by hand from the scanned tables in `tools/build_binary_diffusion.py`, which writes `kilojoule/gas_data/binary_diffusion.csv`. Checked against measured coefficients and Fuller's method (`tests/test_diffusion.py`). `mass_diffusivity`, short name `D_AB`, is a method of a pair object, since it belongs to two gases. Water vapor in air starts at 9 °C, where the review's data do. Left: vapors of organic liquids in air, water vapor in air below 9 °C, and liquids and solids (gases in water, polymers, salt in concrete), which problems give with their source.
- **More liquids (2026-12-26).** `sodium` (Fink and Leibowitz 1995, ANL/RE-95/2) and `solar salt` (Zavoico 2001, SAND2001-2100) open through `realfluid`, their equations checked against the reports. Left, each needing its source read: lead and lead-bismuth eutectic (the OECD/NEA handbook, NEA No. 6195, whose server refused an automated download, so the correlations weren't confirmed and the liquids were left out), seawater (Sharqawy, Lienhard and Zubair 2010), chloride and fluoride salts, foods by composition (Choi and Okos 1986) and phase-change materials.
- Air above 2000 K at 1 atm, with dissociation, which realfluid's equations leave out (the old `tables.air` went to 3000 K): NBS Circular 564 (Hilsenrath et al., 1955), a lead, to be checked. realfluid warns with `OutOfRangeWarning` above a fluid's `T_max` or `p_max` (done 2026-12-15).
- **After the other features are done:** look for better public sources for the transport properties of the polar and many-atom gases that NASA's dilute-gas fits now cover: carbonyl sulfide, chlorine, fluorine, hydrogen chloride, nitrous oxide, sulfur dioxide, R21 and R40, plus the conductivity of hydrogen sulfide. Where CoolProp has a reference model to compare with, fits of this kind are off by up to 7% for viscosity and 23% for conductivity. Decided 2026-12-15: keep the NASA fits for all 13 gases until then. Leads to check: NIST and NBS publications, NASA and DTIC reports, and open-access reference correlations in J. Phys. Chem. Ref. Data and Int. J. Thermophys. Better sources for dense-gas and liquid transport of these fluids belong to the same search.
- **On hold until asked:** keep searching government archives (DTIC, OSTI, HathiTrust, the NBS/NIST publications) for public tables that could replace the journal correlations the liquids use now, e.g. the Navy and AEC *Liquid-Metals Handbook* (NAVEXOS P-733) for mercury, and engine-oil viscosity tables.

### 12. Parameters and conventions

**Goal.** One place for every kilojoule setting: property conventions, units, display, variable names and styles. Settings can be defined in files, but a notebook's values never depend on a file it doesn't name. The same notebook on the same kilojoule version gives the same values on every machine, or stops with an error.

**Today.**

- Settings are scattered: a unit system per object (`unit_system="kSI_C"`), the template modules (feature 9), module-level lists in `display` (`italic_multichar_exceptions`, `dimensionless_group_names`), and kilojoule's matplotlib defaults.
- Until 2026-12-18, each module had its own zero for h and s (checked 2026-12-12; now the conventions, below):
  - realfluid used CoolProp's reference for each fluid: the IAPWS triple point for water (the steam tables' zero), and IIR for R-134a (h = 200 kJ/kg and s = 1 kJ/(kg·K) for saturated liquid at 0 °C).
  - humidair used the psychrometric zero for dry air (h = 0 at 0 °C) and the steam tables' zero for water. Water vapor in saturated humid air at 25 °C carries 2,545.7 kJ/kg, against 2,546.5 kJ/kg for saturated vapor from realfluid, and humidair's liquid water is a realfluid object. Water already agrees between the two.
  - idealgas (PYroMat) included the enthalpy of formation in h, so it disagreed with both. Water vapor at 25 °C is −13,423 kJ/kg (realfluid: 2,547.6 kJ/kg at 1 kPa).
  - Air had a different zero in each module. At 0 °C its h is −29.4 kJ/kg in idealgas, 399.3 kJ/kg in realfluid and 0 in humidair.

**Default: the standard convention (D15).** The default is fixed in kilojoule's code, and no file changes it. Each substance has one zero, the same in every module, chosen to match the property tables mechanical-engineering courses use:

- water: the steam tables' zero (IAPWS), as realfluid and humidair use now. idealgas's H2O moves to it.
- air: one zero in all three modules, the psychrometric zero (dry air h = 0 at 0 °C), which humidair uses now and psychrometric charts use. idealgas and realfluid air move to it.
- refrigerants and the other CoolProp fluids: CoolProp's reference for the fluid, as now.
- species that no property table covers (O, OH, NO and the other combustion species): the formation basis, their only defined zero.

Consequences:

- An ideal-gas object and a real-fluid object for the same substance agree at low pressure, so absolute values can be compared between the two models.
- idealgas values for H2O, air and every other gas CoolProp has (N2, O2, CO2, CH4, propane, …), and realfluid values for air, shift by a constant. Differences such as h₂ − h₁ don't change. The `"legacy"` convention keeps the old values for old notebooks and their stored solutions. No migration rule adds it: notebooks are rewritten in one pass (2026-12-17).
- Under `"standard"`, the substances in one reaction can have unrelated zeros. An energy balance written with absolute enthalpies (Σ N h̄) is right only under `"formation"`. The textbook method, h̄°f + (h̄ − h̄°), is right under either. Built-in reacting calculations (HHV, LHV, Kp, later flame temperatures) use formation data directly, whatever the convention.

**The formation convention**, an option: `convention="formation"`. h includes the enthalpy of formation and s is the absolute entropy at 1 bar, for every substance in all three modules.

- The shared core (feature 11) applies the shift: for each fluid, the Δh and Δs that bring its ideal-gas state at 25 °C and 1 bar to the NASA or NIST values. CoolProp's own `set_reference_state` changes every object of that fluid in the session, so it isn't used.
- Liquid water at 25 °C has h ≈ −15,870 kJ/kg, instead of the steam tables' 104.8 kJ/kg.
- A substance with no formation data, such as most refrigerants and their blends, raises an error under it. The error suggests `convention="standard"` for that object.

**Conventions are selected by name, in the notebook (D16).**

- Built-in conventions: `"standard"` (the default), `"formation"` and `"legacy"`. Their names are reserved and can't be redefined, so each means the same thing everywhere.
- User-defined conventions live in a TOML file, under `[conventions.<name>]`. Each starts from a built-in one and sets references per substance, using CoolProp's named reference states (`"IIR"`, `"ASHRAE"`, `"NBP"`) or an explicit zero, plus the standard-state pressure.
- A notebook selects one for every object it creates (`setup(…, convention="me321")`) or for one object (`realfluid.Properties("R134a", convention="me321")`).
- A file never changes a notebook's values by itself. A name that isn't found raises an error that says where kilojoule looked. A notebook run on a machine without the definition stops instead of giving different numbers.
- Definitions are looked up in:
  1. the built-in conventions
  2. a `kilojoule.toml` in the notebook's folder or a folder above it, such as a course folder
  3. the user's config folder (`~/.config/kilojoule/kilojoule.toml`, or `%APPDATA%\kilojoule\kilojoule.toml` on Windows)
  4. a file named explicitly: `setup(config="path/to/file.toml")`

  None of these is inside the installed package, so updating kilojoule never touches them. A name defined differently in two places is an error.
- `setup()` prints the convention and where its definition came from (guideline 2). Stored solutions record the convention's name and a hash of its definition. A check made under a different definition reports that, rather than "wrong".
- This follows matplotlib's style sheets (`plt.style.use("name")`, with user styles in a config folder that survives upgrades), not its `matplotlibrc`, which applies automatically and can make the same script give different output on two machines.

**Profiles** bundle a convention with units, display settings, variable names and styles. A profile is defined under `[profiles.<name>]` and applied by `setup("thermo", profile="me321")`. Arguments given to `setup()` override the profile's.

**Personal display settings apply automatically.** Display settings never change a solution, so the user's own config file can set them for every notebook without naming them:

- The sections that apply automatically from the user's config file are `[display]`, `[styles]`, `[names]` and `[matplotlib]`. These cover significant figures, table format, styles by role, variable-name substitutions and plot style.
- `[properties]` and `[units]` change values or the units answers come out in, so they never apply automatically. Written at the top level of the user's file, they raise an error that says to put them in a profile instead, rather than being ignored.
- Only the user's own config file applies automatically. A `kilojoule.toml` in a course folder only supplies definitions, so a notebook in a shared folder behaves the same for everyone who opens it.
- `setup()`'s one-line output names the user file it applied (guideline 2).

**The parameter store.**

- `kilojoule.params` is dict-like, with dotted keys grouped by section:

  | Section          | Holds                                                                 |
  | ---------------- | --------------------------------------------------------------------- |
  | `properties.*`   | the convention, standard pressure, `warn_ambiguous`, the shortcuts (`properties.aliases`, D21) |
  | `units.*`        | the unit system and temperature display unit (features 9 and 10)     |
  | `display.*`      | significant figures, table decimals (feature 8), the italic and dimensionless-group lists |
  | `names.*`        | variable-name substitutions                                           |
  | `styles.*`       | styles by role (feature 2)                                            |
  | `matplotlib.*`   | passed through to matplotlib's `rcParams`                             |

- Every key and value is validated. A misspelled key or an invalid value raises an error with the valid choices (guideline 2).
- Files are TOML, read with the standard library's `tomllib` (guideline 4).
- Precedence, later wins: the built-in defaults, then the display settings from the user's config file, then the profile named in `setup()`, then `setup()`'s other arguments, then `with kilojoule.params.context(…):` for one block. A profile the notebook names overrides personal preferences.
- `setup()` resets the parameters to the built-in defaults plus the user's display settings before applying its arguments, so deleting an argument and re-running takes effect (guideline 3).

**Done (2026-12-16): the parameter store.** `kilojoule/_params.py`, exported as `kilojoule.params`.

- The settings stay where kiloJoule's code reads them (`organization.table_sig_figs`, `display.DEFAULT_PASSES`, the rubric's default display, `aliases`' session shortcuts); the store checks every write, resets, changes settings for one block, and reads files.
- Keys now: `properties.aliases`; `units.system` and `units.T` (set by `setup()`); `display.significant_figures` (new: 5 was fixed), `table_significant_figures`, `table_max_decimals`, `table_caption`, `loop_passes`, `rubric`, `multiplication_symbol`, `upright_multichar_names`, `italic_multichar_exceptions`, `dimensionless_group_names`, `latex_pre_rules`, `latex_post_rules`; and two free sections, `names.*` (the table `set_latex()` writes, with kiloJoule's own names as its defaults) and `matplotlib.*` (checked against matplotlib's `RcParams`, applied when matplotlib loads, put back on reset).
- `params.update()` merges dict settings (`None` removes an entry); `params[key] = …` replaces. `params.changed()`, `params.describe()`, and a `repr` listing what differs from the defaults.
- The user's file is `%APPDATA%\kilojoule\kilojoule.toml` on Windows (`$KILOJOULE_CONFIG_DIR` overrides it; the tests point it at a temporary folder). Its `[display]`, `[names]` and `[matplotlib]` apply on import and on every reset; `[properties]` or `[units]` there is an error that says to use a profile.
- Profiles are found in `kilojoule.toml` in the working folder and each folder above it, the user's file, and `setup(config=…)`; a name defined differently twice is an error. A profile can set `preset`, `units`, `display`, `names`, `matplotlib`, `aliases` and `properties`.
- `styles.*` done (2026-12-21, with styles by role). `properties.warn_ambiguous` is done (2026-12-18, with the registry).

**Done (2026-12-18): conventions.** `kilojoule.conventions` (`docs/conventions.md`), the shared core of D18 for reference states.

- Built in: `"standard"` (the default), `"formation"` and `"legacy"`, as above. Air's standard zero is ASHRAE's state of real air (h = s = 0 at 0 °C and 101.325 kPa), where humidair's zero already was, so humidair's values are unchanged under it; the ideal gas has h = 0.28 kJ/kg there, real air's departure from ideal.
- Each module adds a constant Δh and Δs per substance to its own values and takes them off h, u and s inputs, so inverse lookups are exact. Between CoolProp's zeros and NASA's, the constants come from CoolProp's ideal-gas part (`hmolar_idealgas`, `smolar_idealgas`) and NASA's fits at 25 °C and 1 bar: exact there, within about 0.1% of h elsewhere. Humid air moves by dry air's constant plus w times water's, so a humid-air state fixed by h or s needs w under a convention that moves either.
- Chosen by `setup(..., convention=...)`, a profile's `convention`, `params["properties.convention"]`, or `convention=` on one object; `setup()`'s line names any but `"standard"`. Each object has `.convention`, and `.source` says where its substance's zero is.
- User conventions in `kilojoule.toml`, `[conventions.<name>]`: a `base` and, per substance, `"IIR"`, `"ASHRAE"`, `"NBP"`, `"CoolProp"`, a built-in name, or a state (T with p or x, h and s with units). Looked up like profiles; an unknown name is an error that lists where kiloJoule looked; built-in names can't be redefined.
- Not yet: the standard-state pressure as a convention setting (1 bar is fixed); stored solutions recording the convention's name and a hash of its definition.

```toml
# Courses/ME321/kilojoule.toml: definitions only.
# A notebook applies them with setup("thermo", profile="me321").
[conventions.me321]
base = "standard"
R134a = "ASHRAE"   # h = s = 0 for saturated liquid at -40 °C

[profiles.me321]
convention = "me321"
units = { system = "kSI", T = "degC" }
display = { significant_figures = 4 }
names = { mdot = '\dot{m}' }
aliases = { k = "heat_capacity_ratio" }   # if a course wants k for the ratio
```

**Property shortcuts (D21, 2026-12-14).** `kilojoule.aliases` holds the shortcuts (`k`, `conductivity`, `gamma`, and any a notebook adds). Today a notebook sets them with `aliases.set(...)` or per object with `aliases={...}`. They change values, so like `[properties]` they never apply from the user's file by themselves: `setup()` will take them as an argument (`setup(…, aliases={…})`) or from a profile's `aliases` table, reset them each run (guideline 3), and print the ones that differ from the defaults (guideline 2).

### 13. Loops and branches

**Goal.** Calculations inside `for`, `if` and `while` statements are displayed like the rest of the cell, and the code stays ordinary Python.

**Today.** showcalc displays only assignments and expressions at the top level of a cell. A `for`, `if` or `while` statement runs but shows nothing, and so does `x += y`. The course notebooks (2,291 showcalc cells, counted 2026-12-13) have 8 `for` loops in 4 notebooks, 3 `if` statements in 2 and no `while` loop:

- HW6 computes each component's molar mass, mass fraction and specific heats in `for i in comps:` loops, and its output jumps from the inputs to the mixture sums.
- Ex13.1 uses `%%showcalc --repeat-for "i in …"` instead. Every pass is shown as `y_i = V_i/V_m`, without which component it is, and the cell isn't valid Python on its own because `i` is undefined (guideline 1).

**Proposal (D20).**

- **The statement runs once, as Python runs it.** kilojoule rewrites the statement's AST to call display hooks around each assignment in its body, and executes the rewritten statement. `break`, `continue`, a loop's `else` and nested statements behave as in plain Python. Each hook reads values the way a top-level statement does: the right side before the assignment runs, the target after it.
- **`for`: the equation once, then a line per pass.** The equation has the loop variable as a symbol and the range after it, written as sums write theirs (`i \in \mathrm{comps}`, `state = 1, …, 11`). Each pass's line has the loop variable's value in the subscripts, then the values substituted, then the result. A body with several assignments shows each equation once, then the lines grouped by pass.

  ```python
  %%showcalc
  for state in range(1, 12):
      psi[state] = h[state] - h[0] - T[0]*(s[state] - s[0])
  ```

  ```text
  ψ_state = h_state − h_0 − T_0·(s_state − s_0)        state = 1, …, 11
  ψ_1  = (values of pass 1) = (result)
  ψ_2  = …
  ψ_3  = …
  ψ_4  = …
    ⋮
  ψ_11 = …
  ```

- **Long loops are shortened.** A loop of up to 5 passes shows every pass. A longer one shows the first 4, ⋮, and the last, as sums show their first and last terms. Metadata on the loop's line (feature 1) changes this: `#[passes=8]` sets the number, `#[passes=all]` shows every pass, and `#[hide]` runs the loop without displaying it. A cell-wide default is a magic flag (`--passes 8`), and a notebook-wide one a display setting (feature 12).
  **Done (2026-12-14).** `flow.instrument` wraps the loop's iterable in a `passes` hook, which marks the start of each pass, and puts an `end` hook in a `finally`. An assignment directly in the body goes on the loop's first line once, and on a line in each pass shown (`render.pass_row`, with the target's loop-variable indices replaced by their values, `render.with_index_values`). Anything else in the body, and anything inside an `if` in it, is shown as at the top level in its place in the pass, with the pass's index values in its subscripts. If the iterable has a length and no `break` can end the loop early (`flow.breaks_out`), only the passes shown are formatted and the rest just run; otherwise every pass is formatted and only the first ones and the latest are kept. A nested loop ran without being shown at first; it's shown since 2026-12-18 (below). `render.loop_blocks` lays the lines out in one `align` block, with a little space between passes when a pass has several lines. `#[passes=…]` and `--passes` are in; the notebook-wide default waits for feature 12. A marker on the `for` line gives a rubric item of the lines (`{"math": …}` steps). 3 golden notebooks changed, the ones whose loops have assignments: HW4 Challenge (ψ for states 1–11), HW6 (four loops over `comps`) and ME325 HW4.2C (the finite-difference matrix rows, `A_{2,1} = −1.0`).
- **`if`/`elif`/`else`: only the branch that ran.** Its equations are introduced by the condition with its values, "Since …:". An operand that isn't a number written in the code is shown as its symbol and value:

  ```python
  %%showcalc
  if Re_D_h < 2300:
      f = 64/Re_D_h
  else:
      f = (0.790*ln(Re_D_h) - 1.64)**-2
  ```

  ```text
  Since Re_Dh = 27483 ≥ 2300:
  f = (0.790 ln Re_Dh − 1.64)^−2 = (0.790 ln 27483 − 1.64)^−2 = 0.02415
  ```

  - For `elif`, the condition that held is shown. For `else`, the last condition is reversed (`<` to `≥`, `==` to `≠`, `in` to `∉`). A condition that doesn't reverse simply (`and`, `or`, a call) is shown as "Since (…) is false:".
  - The branches that didn't run aren't shown.
  - **Done (2026-12-14).** `kilojoule/_showcalc/flow.py` rewrites the `if` with hook calls: `since` at the start of each branch, and `statement` in place of each assignment and expression, which the hook runs and formats as at the top level (`Calculations._format_statement`). Other statements are left in place. A branch's "Since" line waits until the branch shows something, so `pass` leaves none, and the hook name is in the namespace only while the statement runs. `render.since_text` writes the line: an operand with variables as its symbol and value (an expression's value, not its substituted form), `x == 3` as "x = 3", strings as text. A marker on the `if` line gives a rubric item of steps, which the exporter writes on one line. On the way, an error now shows the cell's output so far for every kind of statement; a failing calculation showed only its own equation. 2 golden notebooks changed, the only ones with an `if`: Second Law Efficiency (ME321 scratch) now shows its two branches, and ME325 HW8-C's branches were rewritten as plain strings (`"The flow is turbulent, …"`), where they had built a sentence in `flow_str` to show after the `if`.
- **`while`: the last pass.** The equations once, then the last pass's lines and the number of passes ("after 12 passes"). `#[passes=…]` shows more. No course notebook uses one yet.
  **Done (2026-12-14).** `flow.instrument` passes the condition through a `test` hook, which starts a pass each time it holds and lays the passes out when it fails, before the loop's `else` runs. The layout is the `for` loop's, with no range on the first line and "after N passes" on the last; a ⋮ now also marks passes left out before the first one shown. By default only the last pass is shown, so every pass is formatted, to keep the latest: a loop of thousands of passes is slow to show, and `#[hide]` runs it at full speed. `#[passes=N]` or the cell's `--passes N` shows the first N − 1 as well. A `break` counts the passes that ran; an error gets a note naming the pass (`in pass 4`) and no count. No golden output changed: the corpus has no `while` loop.
- **A loop inside a loop: one display.** Every equation in either body once, in source order, each loop's range after its first line (`i = 1, …, 3,  j = 1, …, 3` when they share it), then a line per innermost pass with all the loops' index values in the subscripts (`A_{2,3}`), a little space after each outer pass. Each loop is shortened on its own, so two long loops show up to 6 × 6 lines. `#[passes=…]` or `#[hide]` on an inner loop's line, or on its own line above it, applies to that loop; on the outer line, or `--passes`, it's the default for every loop in the statement. A rubric marker on an inner loop's line makes an item of the whole statement, as other markers in a body do. A loop in an `if` in a loop is shown as at the top level, in its place in the pass (its first line with the outer pass's index values). Decided 2026-12-18, over a block per outer pass with the inner equation repeated in each.
  **Done (2026-12-18).** `flow.instrument` rewrites a loop in any shown body as at the top level, its `Site` naming the loop it's in and whether directly in its body (`header`). `_Hooks` keeps a stack of running loops. A `_Loop` directly in a running loop's body is *merged*: its equations go into its root's (outermost merged loop's) header with the chain of loops they're in, which places each loop's range on its first line (`_Loop.blocks`), and when it ends its passes (`_Loop.items`: lines, ⋮, and a `gap` after each pass when a pass has several lines) go into the current pass of the loop around it. `render.loop_blocks` takes `(line, ranges)` header rows and leaves `[2ex]` between outer passes when an inner loop has its own `[1ex]` gaps. A pass of an inner loop renders only if the outer pass does; a loop in a pass that isn't shown, or a hidden one, just runs. `_markers.LoopRef(row)` is the new marker target for a loop in a body (`_inner_loops`, `_loop_below`): `scan_options` gives it the options of markers on its line or directly above it, rubric markers' included, while `scan_code` still gives the rubric item to the top-level statement; `box`, `show=` and labels there are warned about. An error names every loop's pass (`in the pass where i = 1, j = 1`). `#=` lines in a nested loop's body are shown, not a problem. No golden output changed: the corpus's one nested loop (ME321 Exam 1 Fa21 Q2) only calls `store_solution`.
- **`x += y` is shown as `x = x + y`**, with the value `x` had before the statement, at the top level as well as in a body. `-=`, `*=` and `/=` likewise.
  **Done at the top level (2026-12-14).** `as_assignment` in `render.py` turns the `AugAssign` into the `Assign` it is shown as, with a copy of the target on the right, so the evaluator reads its old value before the statement runs and the target's new value after. The original statement is what runs, so `L += [2]` still extends a list in place. No golden output changed: the corpus has no top-level augmented assignment. **In bodies too (checked 2026-12-17).** The `statement` hook formats a body's assignments with `Calculations._format_statement`, which applies `as_assignment` as at the top level, so `x += y` in an `if`'s branch, in an `if` in a loop (with the pass's index values, `x_1 = x_1 + x_0`) and directly in a `for` or `while` body (the equation once, then the running value in each pass's line) has been shown as `x = x + y` since the loops landed; tests now cover each place.
- **Other statements in a body** behave as at the top level, in their place in each pass that's shown. A call returning `None` (`store_solution(…)`) shows nothing, and a bare string is Markdown text, so a template string (feature 7) can label each pass.
- **Errors.** When a pass raises, the lines so far are shown and the error carries the statement's cell lines, as at the top level.
- **Rubric.** A marker on the `for`, `if` or `while` line makes one item of the whole display. Markers on lines inside a body aren't supported at first.
  **Done (2026-12-14, checked 2026-12-21).** `scan_options` and the rubric attach a marker on the loop's or `if`'s line to the whole statement, so the item holds every line it showed (`tests/test_rubric.py` covers `if`, `for` and `while`).
- **`--repeat-for` and `--repeat-n` are removed.** A migration rule rewrites such a cell into a `for` loop over its statements (2 cells in the course notebooks).
  **Done (2026-12-14).** The flags and `Calculations`' `repeat_for`/`repeat_n` raise an error naming the replacement and the migration command. `kilojoule/migrate.py` is the migration script's first version: a list of rules, each taking a code cell's source and returning the new source, a diff by default and `--write` to save, keeping each notebook's JSON formatting (indent, empty containers, final newline, CRLF). It works on cell text, with `shlex` for the magic line and `tokenize` for the rows inside multi-line strings, which aren't indented; a full `tokenize`-based rewriter can come with the first rule that changes code inside a line. Ex13.1 is migrated (its two cells, nothing else), and its golden entry re-recorded from the migrated notebook: the same values, with each line now naming its gas (`y_N2`). Two loop headers there read poorly, from the renderer, not the loop: `i \in \underset{'N2 O2 Ar m'}{split}()` for `'N2 O2 Ar m'.split()`, and `[N2, \ldots, m]` for a list of four. `ME321-old` still has the old Ex13.1.

The rewrite and hooks are an evaluate-stage change and the layout a render-stage change ([Refactor A](#a-showcalc-pipeline-and-the-ast)).

### 14. Optimization

**Goal.** Pick the values of one or more design variables that maximize or minimize any quantity the notebook calculates, bring it as close as possible to a target value, or map the trade-off between two or more such quantities. Examples: the pressure ratio for the best cycle efficiency, the intercooler pressure for the least compressor work, the insulation thickness for the lowest total cost, or the temperature of water's greatest density. Each design variable gets a range or a list of allowed values. The syntax follows the solver's (feature 4): a declaration where the variable is introduced, equations and limits written as statements, and a result that says what it came from.

**Today.** Nothing in kilojoule. Notebooks call scipy by hand. *Maximum Liquid Water Density* (ME330 Notes) wraps `water.v` in a function that strips units for `scipy.optimize.minimize`, then builds a temperature array in a loop to plot density. The scipy names used in the course notebooks are `fsolve` (11 calls), `brentq` (7) and `minimize` (1).

**Proposal.**

```python
%%showcalc
r_p = Design(bounds=(2, 30))                 # a range
N_reheat = Design(values=[0, 1, 2])          # a list of allowed values
D = Design('in', values=[0.5, 0.75, 1, 1.5]) # standard sizes
p[2] = r_p*p[1]
# … the rest of the cycle …
x[6] >= 0.88                                 # a limit
maximize(eta_th)
```

The water-density notebook becomes three lines in a showcalc cell:

```python
T = Design('degC', bounds=(0.01, 10))
rho = water.density(T=T, p=Quantity(1, 'atm'))
maximize(rho)    #[plot]
```

- **Design variables.** `Design(units, *, name=None, bounds=None, values=None, guess=None)` takes the arguments of `Unknown` (reserved in feature 4), plus `values=`. Exactly one of `bounds=(low, high)` for a range or `values=[…]` for a list is given.
  - Bounds, values and the guess are quantities or plain numbers in the declared units, checked when called as `Unknown`'s are. A range needs both ends: `None` for an open side, which `Unknown` allows, is an error here, since the search starts from a grid across the range.
  - `values=` takes any iterable: `range(1, 6)`, `np.linspace(…)`, or non-numbers such as refrigerant names (`values=['R134a', 'R1234yf']`), which are tried one by one.
  - `guess=` gives a starting point within a range.
  - A table entry is declared like an unknown: `p[2] = Design('kPa', bounds=(200, 2000))`.
  - Until the optimization runs, a design variable is an unknown (feature 3). Lines that use it keep their right sides, as unknowns' lines do. They're shown in a `design` style ([Styles by role](#styles-by-role)), not the `unknown` one, so "the optimizer picks this" reads differently from "this is missing". The cell's closing list names the design variables not yet optimized.
  - **Why not `Unknown(…, bounds=…)`?** In the solver, bounds narrow the search for a value that the equations determine. A design variable is one that the equations leave free. A separate name shows that where the variable is declared (guideline 2). It also lets the solver report a design variable that an equation also determines as overconstrained, instead of quietly solving for it.
- **Objective.** `maximize(expr)` and `minimize(expr)` take any expression: a name, a table entry, or a formula (`minimize(C_capital + C_energy)`).
  - The search covers every design variable that the objective depends on and that isn't already optimized. `over=[r_p]` limits it to the variables listed. A listed variable that the objective doesn't depend on is an error ("eta_th doesn't depend on N_reheat").
  - Given a callable, kilojoule's `minimize` raises an error saying it isn't scipy's, and that `scipy.optimize.minimize` is (a notebook that imports scipy's after `from kilojoule import *` gets scipy's, as today).
- **Target (D30).** `target(expr, value)` looks for the design that brings `expr` as close to `value` as the ranges and lists allow, such as the pipe size for a 50 kPa pressure drop or the pressure ratio for 300 kJ/kg of net work.

  ```python
  D = Design('in', values=[0.5, 0.75, 1, 1.25, 1.5])
  # … dp from the pipe-flow equations …
  target(dp, Quantity(50, 'kPa'))
  ```

  - **Why not `dp == Quantity(50, 'kPa')`?** An equation must hold exactly, and the solver uses it to determine unknowns. A list of pipe sizes usually can't meet a target exactly, and a range may not reach it. A target is met as nearly as possible, and the output says how near.
  - "Close" is the absolute difference, in `expr`'s units. A call has one target, so no weighting between targets is needed. Several targets at once go in a trade-off (below).
  - The target counts as met within `display.check_tolerance`, the tolerance that `==` checks use; `tol=` changes it for one call. Design variables, limits and `over=` work as in `maximize`.
  - **Method, ranges:** symbolic first (solve expr = value). Otherwise, with one variable, the grid is scanned for crossings and each is refined with `scipy.optimize.brentq`; with no crossing, the closest point is found as in `minimize`.
  - **Not unique is an error**, never a quiet choice (guideline 2). If the target is met at more than one point ("met at r_p = 4.1 and r_p = 22.7"), the error lists them and asks for a narrower range. With several design variables, the points that meet the target form a curve or surface, and the error asks to fix all but one or to add a second goal with `tradeoff`.
  - **Method, lists:** every combination is evaluated and the closest is chosen. A tie is reported like a non-unique result.
  - **Display.** A met target (D over a range): "Δp = 50 kPa ✓ at D = 0.873 in". A missed one (D from the list): "Δp = 47.1 kPa at D = 1 in, 2.9 kPa (5.8 %) below the target", followed by the nearest result on the other side ("D = 0.75 in gives 61.2 kPa"). With `#[plot]`, the target is a horizontal line on the objective's plot. The result is written back as for `maximize`.
  - **Not exceeding the target** (the closest pressure drop that's still under 50 kPa) is a limit plus `maximize`, with no extra syntax: `dp <= Quantity(50, 'kPa')`, then `maximize(dp)`.
- **Limits.** `<=`, `>=`, `<` and `>` statements are limits, just as `==` statements are equations (D2): `x[6] >= 0.88`, `T[3] <= Quantity(600, 'degC')`. Today such a statement is shown as an expression.
  - With every value known, a limit is shown and checked (✓, or ✗ with the margin), as `==` is.
  - With unknowns, it's shown with them highlighted and applies to the optimization whose variables it depends on. The numeric solver can use the same limits to choose between roots.
  - In plain Python it evaluates to a bool and is discarded, so no `subject_to=` argument is needed.
- **What a trial point does.** The design variables are fixed at trial values, the solver works out the unknowns that the objective depends on, block by block (feature 4), and the objective is evaluated.
  - With the design variables fixed, that part of the system must be exactly determined. A design variable that an equation also determines is overconstrained. An unknown that nothing determines is named: "eta_th also depends on T_3, which nothing determines: give it a value or an equation, or declare it a `Design`".
  - A trial point where a property call or the solver fails (a state outside the property range, a quality outside [0, 1]) counts as infeasible and is reported, not raised.
- **Method.** Values are converted to base SI magnitudes for the search, as in the solver. All methods use scipy, so no new dependency is needed.
  - **Symbolic first**, as in the solver. When the objective works out to a sympy expression in the design variables (no property calls), set its derivative to zero with a time limit and compare with the ends of the range. The optimal intercooler pressure, √(p₁p₂), comes out this way, and the output can show the derivative step.
  - **Lists only:** try every combination, up to `optimize.max_combinations` (default 1000), and keep the results as a table.
  - **Ranges:** first a coarse grid, `optimize.grid_points` per variable (21 for one variable, fewer each for more), so that a second local peak isn't taken for the optimum. Then `scipy.optimize.minimize` from the best grid point: L-BFGS-B within the bounds, SLSQP when there are limits.
  - **Both:** the range search for each combination of listed values. Past `max_combinations`, `scipy.optimize.differential_evolution` treats each list's index as an integer variable (`integrality=`).
  - Anything random uses a fixed seed, so a re-run gives the same result (guideline 3).
  - The defaults live in the parameter store (feature 12). `method=` and `tol=` change them for one call.
- **Provenance.** The optimum is written back the way solved values are: the design variables, and every unknown solved on the way, go to the namespace or table, tagged with the optimization (objective and cell) that produced them. Re-running clears them first (guideline 3). Settled with the solver's (D94): they're ordinary values, tagged with where they came from.
- **Display.**
  - When entered: "Maximize η_th over r_p ∈ [2, 30], N_reheat ∈ {0, 1, 2}, subject to the limits on lines 12 and 14". As in the solver's report (D32), a limit with an `eq:` label is referred to by its number, and otherwise by its line (and cell).
  - The result: "η_th = 0.4123 at r_p = 14.2, N_reheat = 1", with the method and the number of evaluations, then the solved values in the current style.
  - Warnings for an optimum at the end of a range ("r_p = 30 is the upper bound: the optimum may be outside the range"), for a limit that holds with equality ("x₆ ≥ 0.88 is active"), and for infeasible points.
  - `#[plot]` on the `maximize` line plots the objective against a single design variable, with the grid points and the optimum marked and infeasible stretches shaded. `#[table]` shows every point evaluated, which for a list is the whole comparison. Both go into the PDF export.
- **More than one objective: trade-offs (D29).** When goals pull against each other, such as efficiency against cost, `tradeoff(…)` finds the Pareto front: the points where neither objective can get better without the other getting worse.

  ```python
  front = tradeoff(maximize=eta_th, minimize=C_total)    #[plot]
  ```

  - Its keyword arguments say which way each objective goes, and each takes one expression or a list (`maximize=[eta_th, W_net]`). Design variables, limits and `over=` work as in `maximize`.
  - A target is an objective too: `target=(dp, Quantity(50, 'kPa'))`, or a list of such pairs. What's minimized is its miss. `tradeoff(minimize=C_total, target=(dp, Quantity(50, 'kPa')))` shows how much each step closer to the target costs, and its row with no miss is the cheapest design that meets the target.
  - It returns a table with a row per point on the front and a column per objective and design variable (a target has a column for its value and one for its miss), so `front` can be shown, plotted or exported like any table.
  - **No point is chosen**, so nothing is written back: the design variables stay open, and the closing list says they were explored in a trade-off but not fixed. To pick a point, add a limit on one objective and optimize the other, using the syntax above: `C_total <= Quantity(2e6, 'USD')`, then `maximize(eta_th)`.
  - **Method, lists only:** every combination is evaluated and the dominated ones are dropped. That's exact, for any number of objectives.
  - **Method, ranges:** the ε-constraint method. The first objective is optimized with the second held no worse than each of a series of levels (`points=`, default 11) spread between the two objectives' separate optima. It reuses the single-objective search, spreads the points evenly, and finds fronts that bend the "wrong" way, which a weighted sum of the objectives misses. With three or more objectives over ranges, the levels form a grid, so the cost grows quickly. An error explains this past `optimize.max_combinations`.
  - **Display:** "Trade-off between η_th (maximized) and C_total (minimized) over …", then the table. `#[plot]` draws the front, objective against objective, with each point's design values in its hover text and the PDF's table, the separate optima marked, and (for lists) the dominated points faded. With more than two objectives the table is shown, and `#[plot]` draws each pair.
  - Warnings, as for one objective: front points at the end of a range, and infeasible points.
- **On when called (D33).** The solver is off until 1.0 (`solver.enabled`), so that no existing notebook changes its values. A call to `maximize`, `minimize`, `target` or `tradeoff` is a request in itself, and no existing notebook makes one. So the call solves the equations its search needs whether or not `solver.enabled` is on. Other unknowns in the notebook are left alone. `%%showcalc --no-solve` skips the search, with a note.
- **Names.** `Design`, `maximize`, `minimize`, `target` and `tradeoff` come with `from kilojoule import *`, as `Unknown` does. Feature 4 keeps its names out because `solve` and `Eq` would replace sympy's in the 37 notebooks that use `from sympy import *`. None of these five is a sympy or numpy name (those have `maximum` and `minimum`). scipy's `minimize` is the one clash: a notebook that imports it after kilojoule gets scipy's, and kilojoule's, given a callable, says which one it is (above). Superseded by D56 (2026-12-22): these five become `kj.Design`, `kj.maximize` and so on, so neither clash arises and the callable check can go.
- **Plain Python (guideline 1).** `Design`, `maximize`, `minimize`, `target` and `tradeoff` are ordinary functions, and every statement above is valid Python. What they do outside showcalc is the open question the solver has too, since the equations and the registry live in showcalc. The solver settled it for itself (2026-12-23): outside showcalc nothing is solved, a `==` statement does nothing and an undefined name raises `NameError`.
- **Later:** a parametric table that shows outputs at each listed value without picking one (`sweep(…)`, as in EES) can use the same `Design` declarations.
- **Scope.** This builds on the solver's equations, registry, block decomposition and numeric residuals, so it lands after the solver in the spring. The syntax is reserved before January with the solver's: `Design`, `maximize`, `minimize`, `target`, `tradeoff`, and inequality statements as limits.

**Reserved syntax, done 2026-12-21.** As for the solver (feature 4), what a notebook writes is fixed in 0.7, so the optimizer can land during the term without changing any notebook's code.

- **`Design(units, *, name=None, bounds=None, values=None, guess=None)`** (`kilojoule/_showcalc/unknowns.py`). Exactly one of `bounds=` and `values=`. A range is checked as `Unknown`'s bounds are, and needs both ends. `values=` takes a list, a `range`, a numpy array or an array quantity: at least two, none twice, each converted to the declared units. With no units, the values can be anything but numbers (refrigerant names, `False`/`True`), tried one by one. `guess=` is for a range only. The declaration is kept on the symbol, including the named one later lines use (so `over=` recognizes it), and in the registry (`Declaration.values`, `Declaration.design`). The cell's list says "is a design variable" with its range or values ("one of 0, 1, 2"; past 6 values, the first 3 and the last 2). A design variable with no units isn't told to declare them, since a ratio or a count has none.
- **`maximize`, `minimize`, `target`, `tradeoff`** (`kilojoule/_optimize.py`) check their arguments and warn at the notebook's line that the optimizer isn't here yet; `tradeoff` gives `None`. Checked:
  - The objective is one number or quantity holding an unknown. A function is refused, and kiloJoule's `minimize` names scipy's. So are a name in quotes, a comparison (a limit goes on its own line), an array, and a known value (it can't depend on a design variable).
  - `over=` holds design variables and isn't empty.
  - A target's value is one number or quantity in the objective's dimensions, with units when the objective has them.
  - `tradeoff` needs two objectives in all. `target=` is a pair or a list of pairs. `points=` is a whole number, at least 2.
  - The dependency checks (a design variable the objective doesn't depend on, an unknown nothing determines) need the solver's equations and wait for it.
- **In showcalc** a statement that calls one of them, `maximize(eta_th)` or `front = tradeoff(…)`, runs with the cell's unknowns as symbols (`Calculations._optimization`), where any other expression with an unknown is listed as not run. It shows nothing, and the assignment binds `front` to `None`. An error from the checks carries the statement's cell lines.
- **Limits:** a `<`, `<=`, `>` or `>=` statement, or a chain of them (`0 <= x <= 1`), is shown and checked like a `==` statement (`equations.is_limit`, `check_limit`, `limit_row`). It used to show `True` or `False`.
  - `<=` and `>=` hold within `display.check_tolerance` of the largest term, so a limit met with equality isn't failed by rounding. `<` and `>` are strict.
  - A failed limit shows the negated relation (`0.85 \ngeq 0.88`), as a failed equation shows `\neq`, then "fails by 0.03", or "the sides are equal" for a strict limit.
  - With unknowns it's shown symbolically. An `eq:` label numbers it. A comparison that isn't a limit (`!=`, `in`) is still an expression.
- **`#[plot]` and `#[table]`** are marker options (`_markers._FLAGS`), kept on an optimizer's call and warned about anywhere else. The display above wrote `#[show=table]`, but `show=` takes the stage letters s, n and r, so the table got a flag of its own. A comment that starts `# [Table A-4]` now draws a "read as an ordinary comment" warning, as `# [Box 3]` already did; no course notebook has one.
- **The `design` style role, done 2026-12-22.** `params["styles.design"]`, purple and boxed by default (`styles.DEFAULTS`), so it differs from `unknown` (underlined) and `emphasis` (double underlined) without its color. `unknowns.role(value)` picks `design` for a design variable (`is_design`) and `unknown` otherwise, and `style`/`styled` take the value. It applies wherever an unknown is styled: the name in a line's symbolic and substituted forms, a target, the cell's closing list (from the registry entry's declaration), and `value_latex`. The line that declares it shows `\text{design variable}` (with its units) where `Unknown(...)` shows `\text{unknown}`. An `Unknown` with bounds stays in the `unknown` style. Outside showcalc a design variable prints as an unknown does, unstyled. No golden output changed (no course notebook has `Design`); 6 more tests in `tests/test_optimization_syntax.py`, 1 in `tests/test_styles.py`.
- **Waiting for the optimizer** (additive, so not reserved): the search itself, what `tradeoff` returns, `method=` and `tol=`, the `[optimize]` settings, and `--no-solve` skipping the search.
- No golden output changed: all 250 notebooks replay as at the parent commit (the same 47 stale entries fail at both), since no course notebook has a limit statement, these names or these markers. `tests/test_optimization_syntax.py` has 69 tests; one test in `tests/test_equations.py` that expected `True` from `x < 3` now expects the check.

**Step 1, built 2026-12-25 (branch `optimizer-step1`): `maximize` and `minimize`.** The search, as proposed above, for one objective over ranges and lists, within limits. Docs: docs/optimizer.md.

- **Where.** `kilojoule/_showcalc/optimizer.py` (`Search`). In showcalc the call hands the cell a `Request` (`_optimize._REQUESTS`, a context variable); `Calculations._search` runs it, writes the result, draws the lines again and gives the report as the statement's output. Outside showcalc the call warns that the optimizer searches only in a `%%showcalc` cell, as an equation does nothing outside one (D142).
- **The system.** The solver's active relations, decomposed with the design variables counted as known (`solver.decompose` with its own adjacency). The objective's unknowns are followed back through the square blocks; an unknown in the part with more unknowns than equations is an error naming the free ones ("depends on z, which nothing determines"), and one in the part with more equations is an error saying an equation determines a design variable. `over=` checks both ways. The limits that depend on a searched design variable apply, with their blocks and design variables.
- **Limits are kept.** A limit statement with unknowns is a `solver.Relation` with `op` set, in `Registry.limits`, not `Registry.relations`, so the solver never uses it. Running its cell again drops it.
- **A trial point.** Blocks in order: an assignment's right side is evaluated (`solver.evaluate_codes`, split out of `_evaluate`); any other block by `solver._numeric` from the last point's solution, then `_solve_block("auto")` if that fails. A failure makes the point infeasible, counted and reported with its error. Points are cached by their values.
- **The search.** As proposed: every combination of listed values up to `optimize.max_combinations` (past it, an error for now); over ranges a grid (21 for one variable, 11 each for two, 6 for three), then Brent's method between the best grid point's neighbors (one range, no limits), L-BFGS-B, or SLSQP with each limit's margin as a constraint, in coordinates scaled to [0, 1]. The refined point is kept only if it's feasible and better than the grid's best.
- **Write-back.** Like the solver's (D94): `solver.Solved(..., method="optimized", entry=…)`. Its relations include one for the call itself, so running the call's cell clears the values as a solved value's cell does. The kept `entry` is put back, so the design variables are design variables again, and other cells' equations aren't dropped as stale, unlike the solver's rule for values solved with several cells' equations (D144). A design variable shown with its value keeps the `design` style (`unknowns.known_role`), so "the optimizer picked this" still reads differently from "the solver found this" (D143).
- **Redrawing.** A cell that calls `maximize` or `minimize` keeps its lines with unknowns for redrawing even with the solver off; after the search they're drawn in full, and earlier cells' too (D98).
- **Report.** "**Maximized** ρ over T ∈ [0.01 °C, 10 °C], within the limit on line 11: a grid of 21 points, then Brent's method; 39 points evaluated.", an `align` with the objective, the design variables and the values solved on the way, then warnings: an optimum at the end of a range, a limit that holds with equality, skipped points, and other combinations of listed values within the check tolerance. With no feasible point: "**Not optimized:** …", naming the limit the closest point misses, and nothing is written. `--no-solve` skips the search with a note.
- **Settings.** `optimize.grid_points` (21) and `optimize.max_combinations` (1000), profile-only (`PROFILE_ONLY_SECTIONS`), and `kj.setup(..., optimize={...})`.
- **Fixed on the way.** sympy keeps one symbol per name, and a declaration was kept on the symbol, so a later undefined `a` took the bounds of an earlier `a = Design(bounds=(-2, 2))` (or `Unknown(..., bounds=...)`), and the solver missed `a = 6`. `unknowns._symbol` now makes a symbol with no declaration, and a declaration's line sets it again.
- **Tests.** `tests/test_optimizer.py` (32): the water-density and intercooler examples, two ranges, an implicit equation, skipped points, lists and names, lists with ranges, limits (an active one, a turbine with `x[2] >= 0.88` on table entries, none feasible), the errors, redrawing, re-runs in the same and a later cell, the solver setting, `--no-solve`, the settings. Four tests in `tests/test_optimization_syntax.py` changed: `maximize`/`minimize` now warn that they search only in `%%showcalc`, and the showcalc test runs `tradeoff` before `maximize`, which gives the objective a value.

**Step 2, built 2026-12-25 (branch `optimizer-step2`): `#[plot]` and `#[table]`.** On the call's line, after the report. Docs: [optimizer.md](optimizer.md#plot-and-table).

- **Where.** `kilojoule/_showcalc/optimizer_views.py`; `Calculations._optimizer_views` passes the call's marker options to it. Both go into the cell's Markdown output, after the report and its warnings, so they stay in place when a later cell's solve updates the output (D98) and print with it (D149): the plot as an HTML `<figure>` holding a PNG with its caption, as `PropertyPlot.show` draws one, and the table as a Markdown pipe table under an italic caption, as the formula library's are, since VS Code doesn't typeset the math in an HTML table's headers.
- **The plot** (D150). The objective against the design variable over a range, or with lists alone the first one listed, in its declared units (°C, not K). The curve goes through every point evaluated; the grid's points are dots, the optimum a star with its design in the legend. Each combination of the other lists' values is a curve of its own, up to 10. Values that aren't numbers are categories. Points outside a limit are open circles; with one curve, stretches of them are shaded red, and points that couldn't be evaluated gray. Over two ranges or more there's no plot, and the report's list says so. Drawn with matplotlib's `Figure`, not `pyplot`, so nothing else in the notebook shows it; a label mathtext can't draw is drawn as plain text.
- **The table** (D148). A column per design variable, the objective, and what came of the point: "optimum" (the row in bold), "misses the limit on line 4", or "not evaluated: …". Rows: every listed value or combination, the grid's points and the optimum, in order of the design variables' values. The local search's other points, which crowd round the optimum, are counted in the caption. Numbers to the decimals each column needs: a design variable's enough to tell its nearest two points apart, the objective's enough to show its spread near the optimum, whole numbers none.
- **The PDF export** takes `<figure>` blocks from a `text/markdown` output too, every one in it (`extract_cell_figures`, here and in the standalone script), and pandoc makes the pipe table a LaTeX table.
- **Quiet trial points.** numpy's and Python's `RuntimeWarning`s are off while a trial point is worked out (`optimizer._quiet`): a point where a square root goes negative is infeasible, and the report counts it.
- **Checked:** a notebook with the water-density example and a list-and-range search with two limits, run with nbconvert and exported to PDF: figures numbered with captions, the 64-row table across pages with its header repeated, the optimum row in bold.
- **Tests.** 13 more in `tests/test_optimizer.py` (45), 1 in `tests/test_pdf_export.py`.

**Step 3, built 2026-12-25 (branch `optimizer-step3`): `target` (D30).** `kj.target(expr, value, over=None, tol=None)` searches in a `%%showcalc` cell as `maximize` does; outside one it warns (D142). Docs: [optimizer.md](optimizer.md#aiming-at-a-target).

- **Where.** `Search` takes the target's value and `tol=` (`Request.value`, `Request.tol`), and `Search._run_target` replaces `run`'s loop. A point's `miss` is the objective less the target, in the target's own units (water's kg_w/m³ and plain kg/m³ differ in base units; a °C target's miss is a difference), and its score is the miss's size, so the range search of step 1 finds the closest point unchanged.
- **One range.** The grid of `optimize.grid_points`; each pair of neighbors on either side of the target, both within the limits, is refined by `scipy.optimize.brentq`; a run of grid points that already meet it is one meeting, at its closest point (D152). With no meeting, the closest point, as `minimize` finds it.
- **Two ranges or more.** Where the grid has points within the limits on both sides of the target, it's met along a curve, or a surface: an error that says to fix all but one, or to use `tradeoff`. Otherwise the closest point, which may meet the target at one design (`a**2 + b**2` at 0).
- **Lists.** Every combination; with ranges, the range search for each. More than one design meeting the target, in one combination or across them, is an error naming them ("met at r = 1 and r = 2"), as is a closest design that another comes equally close to, from the other side (D152).
- **Met** within `display.check_tolerance` times the target (times the largest value seen, for a target of 0), or within `tol=`: a number for a fraction of the target, a quantity for an amount in the objective's units, a temperature as a difference (D151).
- **Units.** `target`'s argument check passes an objective that is still an undeclared unknown (a property call's result), whose units the search checks at its first value: a target that doesn't convert is a `TypeError`, not an infeasible point.
- **Report.** "**Met the target** $\mathrm{dp} = 50\ \mathrm{kPa}$ over …", with ✓ by the value, or "**Closest to the target** …", then "$\mathrm{dp}$ is 3.679 kPa (37 %) below the target; the nearest result above it is 48.0 kPa, at D = 0.5 in." No percentage for a target in °C or °F. A closest design at the end of a range is warned about ("the target may be met outside it"); a met one isn't. The objective's value is shown in the target's units.
- **Plot and table.** The target as a dashed line, the best point "met" or "closest"; the table has a miss column, rounding-level misses shown as 0.
- **Tests.** 18 more in `tests/test_optimizer.py` (65); `tests/test_optimization_syntax.py`: `target` warns as `maximize` does outside `%%showcalc`, and `tol=` is checked (2 more tests).

**Step 4, built 2026-12-25 (branch `optimizer-step4`): `tradeoff` (D29).** `front = kj.tradeoff(maximize=…, minimize=…, target=…, over=None, points=None)` searches in a `%%showcalc` cell and binds a `kj.Front`; outside one it warns and gives `None` (D142). Docs: [optimizer.md](optimizer.md#trading-off-objectives).

- **Where.** `Search` takes a list of `Goal`s (`kind`, the expression's node, its value, a target's value), in the order the call writes its keywords (`display._tradeoff_goals`), and works each out at every trial point (`Point.values`, `scores`, `misses`); `Search._run_tradeoff` gives a `FrontResult`. `Calculations._tradeoff` writes the report; `_optimization` binds the assignment's name to the `Front`.
- **Lists alone.** Every combination, less the dominated ones.
- **Ranges** (D154). The ε-constraint method: each goal optimized alone; then the first goal, with each other goal held no worse than a level between its best and its worst at those optima. Two goals: `points` levels counting both ends, which are the single-goal optima, so `points − 2` searches. Three or more: `points` levels for each goal after the first, every combination, `points^(k − 1)` searches; more than `optimize.max_combinations` is an error. Each search is the range search of step 1, with SLSQP when there are levels or limits. With listed values too, all of this for each combination, and the front drawn from every candidate.
- **The front.** The feasible candidates no other beats on every goal (a target's goal is its miss), sorted by the first goal's value. Notes: the front reaching the end of a range ("both ends of the range of $x$"), points that couldn't be evaluated. No front: "**No trade-off found**" with the reason, and an empty `Front`.
- **Nothing written back** (D29). The design variables stay design variables; the closing list adds "explored in the trade-off on line N, not fixed" (`Session.explored`).
- **`kj.Front`** (D153). Columns: the design variables, then each goal, and a target's miss (`"dp miss"`). `front["eta_th"]` is a column (a quantity array, a numpy array, or a list), `front[0]` a row dict, `len`, iteration over row dicts, `columns`, `to_pandas()` with "name [units]" labels; shown, it's the cell's table.
- **Report.** "**Trade-off** between $\eta_{\mathrm{th}}$ (maximized) and $w_{\mathrm{net}}$ (maximized) over …: each objective optimized alone, then `eta_th` with `w_net` held to each of 3 levels between those optima (the ε-constraint method), each by …; 92 points evaluated, 5 on the front." Then the front's table, a column per design variable and goal, and the notes.
- **Plot and table** (D155). `#[plot]`: the goals against each other, a panel per pair (up to 6), the front in blue (joined by a line only for two goals over ranges alone), other designs evaluated in gray, each goal's best alone in black, a target's dashed line in its panel's legend. `#[table]`: every point as in step 2, a column per goal and target miss, "on the front" (bold) or "dominated".
- **Tests.** 16 more in `tests/test_optimizer.py` (80); `tests/test_optimization_syntax.py`: `tradeoff` warns as the others do outside `%%showcalc`, and the showcalc test now runs the trade-off. `OPTIMIZER_NOTE` removed.

**Step 5, built 2026-12-25 (branch `optimizer-step5`): symbolic first, `method=`, differential evolution.** Docs: [optimizer.md](optimizer.md#how-it-searches).

- **Symbolic first** (D156). `Search._formula`: the blocks the objective needs, solved with sympy block by block (`rational=False`: sympy otherwise makes `p**0.2857` a power with denominator 10000 and can spend minutes factoring, in a step that holds the GIL, so the time limit can't stop it), the listed values put in, and the objective's own symbolic value (`Goal.objective`) rewritten in the ranges' symbols. A block with more than one solution keeps the one real and within its unknowns' bounds at the middle of the ranges. Then `_faces`: where the gradient is zero inside the box, and the same on each face, down to the corners, with symbols that know their sign (`_signed`: sympy takes `p**0.2857` apart only for a positive `p`). `_checked` works the formula out across the ranges (401 points for one, 61² for two, 21³ for three, cheap with `lambdify`): a better point, or one where it isn't a finite real number, means sympy missed something. Every candidate is worked out by the model, as any trial point is. All within `solver.time_limit`; a time-out stops the search's symbolic attempts.
- **Falls back numerically**, with no note: a function call (property lookup) or a corner (`Abs`, `Min`, `Piecewise`) in the formula, no single symbolic solution for a block, a root of a sum holding a root (a cubic's Cardano formula, whose derivative kept sympy busy past the time limit) or more than 200 operations, a formula not finite across the ranges, a symbolic optimum outside the limits, more than three ranges.
- **A target** over one range: `solve(f = target)` within the range; with no root, the least of the squared miss, as above. Two roots are the same error as two numeric meetings (D152).
- **`method=`** (D157) on `maximize`, `minimize` and `target`: `"auto"`, `"symbolic"`, `"numeric"`; `None` for the new `optimize.method` setting (default `"auto"`). `"symbolic"` with no symbolic optimum: "**Not optimized:** …: no symbolic optimum: why", nothing written. `tradeoff` has no `method=`.
- **Differential evolution** (D158) past `optimize.max_combinations`, for `maximize` and `minimize`: each list's position an integer (`integrality=`), the ranges as fractions, limits as a `NonlinearConstraint`, `seed=0`, `maxiter=60`, no polish; then the ranges searched again (symbolically first) for the best combination. The report names it and how many combinations it tried; a note says it's a heuristic. `target`, `tradeoff` and `method="symbolic"` still stop with an error, saying why.
- **`tol=` for `maximize` and `minimize`** (D160, user: the objective's tolerance). As `target`'s (D151): a number is a fraction of the optimum, a quantity an amount in the objective's units (a temperature as a difference), kept in the score's base SI units (`Search._optimum_tolerance`). The local search stops within it: L-BFGS-B's and SLSQP's `ftol`, Brent's `xatol` from the grid's curvature at the best point (f − f* ≈ f″(u − u*)²/2), differential evolution's `atol` or `tol`. Ties are within it (`Search._tie`). The method text ends ", to within 0.001 kg/m³" or ", to within 0.01 % of the optimum". Default `None`: as before.
- **Plot and table after a symbolic search** (D159). `Search.fill_grid` evaluates the grid a numeric search starts from, so the curve is drawn; the report adds "and 19 more for the plot".
- **Tests.** 21 more in `tests/test_optimizer.py` (101); 7 earlier tests pinned to `method='numeric'`, as they check the numeric path's report; the too-many-combinations test is now a target's. 2 more in `tests/test_optimization_syntax.py`.

**The derivation, built 2026-12-25 (branch `optimizer-derivation`; D161).** A symbolic search keeps how it found its optimum (`Search.derivations`, a `Derivation` per combination of listed values: the formula, every real root, the candidates), and the report shows it before the result (`optimizer_views.derivation_markdown`): the objective as a formula in the design variables, its derivative or each partial derivative set to zero (`\frac{d}{dr}\left(…\right)` for an expression), or a target's formula set equal to it; then "It's zero at r = 1.5 (and at …, outside the range)", the units the formula's numbers are in, and the candidates compared ("Compared with the ends of the range, where y = 1.25 at r = 0.5 and y = −4 at r = 4, it's the largest"; past 4, their count). Powers are tidied with sign-aware symbols (`(1/p)**0.2857` as `p**(-0.2857)`); numbers to 4 significant figures, exponents to 6, whole ones as integers. With listed values, the best combination's, under "With n = 2:". Tests: 8 more in `tests/test_optimizer.py` (109).

**Next steps.** None planned for feature 14; the decisions for review are D142–D144 and D148–D161.

### 15. Formula library

**Goal.** Provide ready-made equations (laws, definitions, correlations) that a notebook can show, rearrange, evaluate, add to its system of equations, or copy out as plain Python. Each one keeps its source, assumptions, range and instructions with it. A user finds one by searching and then filtering on what applies (internal or external flow, isothermal or isoflux surface, Re, Pr). Users and courses add their own formulas without editing kiloJoule, and an upgrade never overwrites them. The class isn't tied to thermodynamics or heat transfer, so other courses can use it.

**Today.** Course notebooks type correlations as calculations: the name goes in a comment or a string, and the coefficients are set by hand. Examples are Hilpert's `C` and `m` chosen from the Reynolds-number table, Dittus–Boelter's `n = 0.3` for cooling, and "Zukauskas: all properties at T∞ except Pr_s". Counted 2026-12-22, excluding checkpoints: Dittus–Boelter appears in 4 notebooks, Hilpert in 4, Churchill–Bernstein in 2, Zukauskas in 2 and Gnielinski in 1. The name `references.Correlation` is already used for something else: which source a property value comes from (feature 11). The new class is therefore `Formula`.

**Proposal (2026-12-22, D47–D54).**

#### The object (D47)

There is one class, `Formula`, for every kind of formula. The kind (`law`, `definition`, `correlation`, `model`) is metadata, not a subclass. The library is `formulas`, exported by `from kilojoule import *`, and `formulas.dittus_boelter` is a `Formula`.

| Call                                             | Gives                                                                                                                                                                 |
| ------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `f` as a cell's last line, or `f.show()`         | The general form, with its note and, when the formula has cases, the cases table                                                                                       |
| `f.solved_for("Re_D")`                           | A `Formula` rearranged for `Re_D` with sympy. A formula with no closed form raises an error that points to `evaluate`. More than one root gives the roots as a list    |
| `f(Re_D=…, Pr=…)`                                | The value of its output (`Nu_D`), in the output's declared units                                                                                                     |
| `f.evaluate("Re_D", Nu_D=…, Pr=…)`               | The value of any other symbol: the closed form if there is one, else solved numerically, bracketed by the symbol's valid range                                         |
| `f(Nu_D=…, Re_D=…, Pr=…)`, every symbol given    | A check, as a `==` statement gives: ✓, or the residual where the sides don't agree                                                                                    |
| `f.check(Re_D=…, Pr=…)`                          | Each condition, listed as met, not met, or not checked (a name it needs wasn't given)                                                                                 |
| `f.code(target="Nu_D", names={…}, style=…)`      | Text to paste that runs without kiloJoule (only `math`): the comments, the cases as `if`/`elif`, the equation. `style="showcalc"` gives a `#=` line with markers instead |
| `f.name`, `f.references`, `f.assumptions`, …     | The metadata; `help(f)` and `f.info()` show all of it                                                                                                                 |

- **Units.** Each symbol declares its units. Arguments are converted, and a quantity that can't be converted raises `TypeError`, as `Unknown` does. A dimensionless symbol takes a plain number or a dimensionless quantity.
- **Ranges (D51, decided 2026-12-22).** A value outside a formula's stated range warns (`FormulaRangeWarning`), naming the symbol, the value and the range. In showcalc the warning is a note on the line (guideline 2). The setting `formulas.out_of_range` turns it off with `"ignore"`; `"warn"` is the default, and `"error"` is also available. A range the source doesn't state isn't checked, and `check()` says so.
- **Cases (D52).** Some coefficients depend on the conditions:
  - When they depend on a value, the case is chosen automatically, and the choice is shown. For Hilpert: "Re_D = 2.0 × 10⁴ is in 4000–40 000: C = 0.193, m = 0.618".
  - When they depend on something no value gives, the notebook names an option, for example `process="cooling"` for Dittus–Boelter. If the option is left out, the call raises `TypeError` and lists the choices. There is no default, because a wrong guess is a silent 10 % error.
  - A value outside every case raises `ValueError`.

#### `#=` shows, code calculates (D49)

This follows the rule features 2 and 4 already set: `#=` lines never run and never feed the solver, while calculations and `==` statements do. A formula doesn't add a third way.

```python
%%showcalc
#= formulas.dittus_boelter                                            # general form, note, cases
#= formulas.dittus_boelter(Nu_D=Nu_D_air, Re_D=Re_D_air, Pr=Pr_air)   #[show=sn] with this problem's names
#= formulas.first_law_cv.solved_for("Wdot")                           #[box]
Nu_D_air = formulas.dittus_boelter(Re_D=Re_D_air, Pr=Pr_air, process="cooling")
Nu_D_water == formulas.hilpert(Re_D=Re_D_water, Pr=Pr_water)
formulas.steady_flow_energy(Qdot=Qdot, Wdot=Wdot, mdot=mdot, h_i=h[1], h_e=h[2])
```

- **`#= formulas.NAME`, with or without arguments, is a display form** in the D41 family. `formulas.` is looked up in the library, not in the namespace, the way `tex.NAME` isn't looked up. The arguments are expressions, as anywhere on a `#=` line (`h[1]`, `Re_D_air`), and they replace the formula's symbols. Markers apply: `show=`, `box`, `emph`, labels, rubric points and `tex.*`. The formula's note goes under it.
- **A calculation expands the formula.** `Nu_D_air = formulas.dittus_boelter(…)` shows `Nu_D_air = 0.023 Re_D_air^{4/5} Pr_air^{0.3}`, then the substituted form and the result, then a source line: "Dittus–Boelter (1930); n = 0.3 (cooling); properties at T_m". The rows are a calculation's, so `s`, `n`, `r` and every marker work. With an unknown it's D26: the line is shown symbolically and kept for the solver with the formula already expanded. That lets the solver solve for any of the formula's symbols, not only its output, and lets the symbolic method see inside it.
- **`lhs == formulas.NAME(…)` is a `==` statement** (D2): checked when every value is known, and solved for whichever value is unknown once the solver exists.
- **A bare call that gives every symbol is an equation.** This is for laws with no single output, such as `formulas.steady_flow_energy(…)` above. It's shown and checked like a `==` statement. In plain Python it returns the check, and an undefined name raises `NameError`, as `==` does. A bare call that leaves a symbol out raises `TypeError`, in showcalc and plain Python alike (guideline 1).
- **In a plain cell** the same calls run as Python. `Equation(formulas.dittus_boelter, Re_D="Re_D_air", Pr="Pr_air", box=True)` shows a formula with the cell's names. The names are text, read from the namespace as `Equation`'s text is, so `Equation` stays display only (D3). A formula's symbols may not be named like `Equation`'s keywords (`show`, `box`, `label`, …); loading a formula checks this.
- **Alternative (not proposed): `Equation(formula, solve=True)` feeds the solver.** It would give `Equation` a second meaning, and a plain cell has no solver to feed.

#### Defining a formula: one TOML file each (D48, decided 2026-12-22)

A formula is a TOML file whose name is its ID (`dittus_boelter.toml`), so the name must be a Python identifier. The equation is written in kiloJoule's equation grammar, so the renderer, the solver and sympy can all read it.

```toml
schema = 1
name = "Dittus–Boelter"
aliases = ["Dittus-Boelter", "McAdams"]
kind = "correlation"
description = "Local Nusselt number for fully developed turbulent flow in a smooth circular tube"
equation = "Nu_D = 0.023*Re_D**(4/5)*Pr**n"
output = "Nu_D"
note = "Properties at the mean temperature T_m."               # shown with every display
instructions = "For large property variations, use Sieder–Tate; for 3000 < Re_D < 10⁴, Gnielinski."
assumptions = ["fully developed", "smooth tube", "moderate temperature difference"]
valid = ["Re_D >= 1e4", "0.6 <= Pr <= 160", "L/D >= 10"]       # L and D are checked only if given
references = [{ key = "Dittus1930" }, { key = "Winterton1998", where = "Eq. (1)" }]

[facets]
flow = "internal"
convection = "forced"
regime = "turbulent"
development = "fully developed"
geometry = "circular tube"
surface = ["isothermal", "isoflux"]

[symbols]
Nu_D = { quantity = "Nusselt number", latex = '\mathrm{Nu}_D' }
Re_D = { quantity = "Reynolds number", latex = '\mathrm{Re}_D' }
Pr   = { quantity = "Prandtl number", latex = '\mathrm{Pr}' }

[options]
process = ["heating", "cooling"]

[[cases]]
when = { process = "heating" }
n = 0.4

[[cases]]
when = { process = "cooling" }
n = 0.3

[[examples]]                                # run by `check` and by the tests
given = { Re_D = 5e4, Pr = 0.7, process = "heating" }
expect = { Nu_D = 114.5 }
```

- A case chosen by value writes its condition as a string: `when = "4000 <= Re_D < 40000"`, with `C = 0.193` and `m = 0.618`.
- `valid` uses the limit syntax from feature 14. A chain with numbers, such as `0.6 <= Pr <= 160`, is also read as a range for filtering.
- `[constants]` gives constants with units (`g = "9.80665 m/s^2"`). They're shown as symbols and substituted in `n` rows.
- `display` (optional) is the general form written with D41 display forms. It's used when a formula is shown with no arguments, while `equation` is what's computed. For example, the first law's general form shows `cancel(d(E_cv)/d(t), 0)` and sums over inlets, and its steady single-stream form computes. A formula that has only `display` (sums over any number of inlets) is shown but can't be called, and calling it raises an error that names the variants that do compute (`variants = [...]`).
- The same fields are keyword arguments to `Formula(...)`, so a formula can be defined in a notebook and added for the session with `formulas.add(f)`. A TOML file is simply those arguments written down.
- **Why TOML.** `tomllib` is in the standard library (guideline 4), `kilojoule.toml` already uses it, and a file is data, not code: a shared set can be listed, searched and checked without running anything. Every field can also be validated.
- **Alternatives.**
  - A Python module per formula: more flexible, but it runs code when loaded, and the library can't be listed without importing every module.
  - Markdown with YAML frontmatter: each file would be its own doc page, readable in Obsidian and myst. But YAML needs PyYAML, which isn't in the standard library, and equations in prose are harder to validate.
- **Later (additive): `function = "module:name"`** for a formula that isn't an equation, such as a value read from a chart or an iterative procedure.

#### Sets: where formulas come from (D50)

A set is a folder of formula files plus a `set.toml` with its name, description, version, the facet values it defines, and the references it adds (in the `Reference` fields from feature 11, for sources `_bibliography.py` doesn't have). The library looks in four places:

1. **Built in:** `kilojoule/formulas/<set>/`, with the sets `thermo`, `heat_transfer` and `fluids`.
2. **Installed packages:** packages that declare a `kilojoule.formulas` entry point. A course or a colleague shares a set with `pip install`.
3. **The user's own:** `formulas/` in `config_dir()` (`%APPDATA%\kilojoule\formulas` on Windows). This is outside the installed package, so upgrades don't touch it.
4. **A course or project:** `formulas/` next to a `kilojoule.toml` in the notebook's folder or a folder above it, found the way `find_definition` finds profiles. For example, `Courses/ME325/formulas/` could hold the textbook's equation numbers.

- **IDs are qualified by their set:** `heat_transfer.dittus_boelter`. The short form `formulas.dittus_boelter` works when only one set has that name. When two sets do, it raises an error that lists both full names. Nothing is overridden silently (guideline 2).
- **`extends = "heat_transfer.dittus_boelter"`** in a set's file adds references, notes or instructions to that formula and shows them as coming from the set. It can't change the equation, the coefficients or the ranges. A changed formula needs a name of its own.
- **Every set found is loaded.** D16 applies definitions only when a notebook names them, because they change values. A formula changes nothing until a notebook calls it by name, so there's nothing to opt into. Loading is lazy: the files are read the first time `formulas` is used, and sympy is imported only when solving. A name the notebook uses that isn't found raises an error listing the sets that were searched and where.
- **`kilojoule formulas validate PATH`** validates a set (`validate`, not `check`, since `f.check()` is a formula's range check). It parses every equation, checks that symbols are declared, that units convert, that facet values are in the set's vocabulary and that references exist, and runs every `examples` entry. The built-in sets run it in the tests.

#### Finding a formula (D53)

```python
formulas.search("Nusselt")
formulas.search("Nusselt").where(flow="external", geometry="cylinder", Re_D=Re_D, Pr=Pr)
```

- **Search** matches the words in any order, ignoring case, against the name, aliases, output quantity, description, facets and assumptions.
- **The result shows a table** with each formula's name, conditions, ranges and source. Under the table it lists the facets that are left, with counts and the call that narrows them:
  ```text
  24 formulas for "Nusselt". Narrow with .where(…):
    flow: internal (9), external (11), enclosure (4)
    convection: forced (16), free (8)
    surface: isothermal (14), isoflux (7)
    geometry: circular tube (7), flat plate (6), cylinder (4), sphere (3), …
    ranges: Re_D, Re_x, Ra_L, Pr, e.g. .where(Re_D=2.1e4)
  ```
- **`.where(facet=value)`** keeps the formulas that have that value. **`.where(Re_D=…)`** keeps those whose ranges admit the value, and for a formula with cases it shows which case applies. A formula with no stated range for that symbol stays in the list, marked "range not stated". One that doesn't use the symbol is dropped. Values can be quantities; units are converted.
- **The facet vocabulary comes from the sets** (`[facets] flow = ["internal", "external", "enclosure"]` in `set.toml`). A misspelled value in a formula file fails `check`, and `.where(flow="externall")` raises with a suggestion.
- **The result is a list (`FormulaList`):** it can be indexed and iterated, and its formulas reached by name.
- **The search is written as code** in the notebook, so it can be re-run and it prints in the PDF.
- **Later (additive): `formulas.browse()`**, with ipywidgets dropdowns for facets and number boxes for ranges, which shows the matching `.where(…)` line to copy. Only when ipywidgets is installed: it isn't a dependency, and CoCalc and PDFs don't show widgets reliably.

#### Documentation

- **Built-in sets:** a page per set in `docs/formulas/`, with the facets as a table at the top, then a section per formula. Each section shows the general form, note, assumptions, ranges, cases, references and a code sample. A small Sphinx extension generates the pages from the files when the docs are built, so the docs and the files can't disagree and Sphinx's search finds every formula.
- **Other sets:** `kilojoule formulas docs OUT [PATH …]` writes the same pages as Markdown for a user's or a course's set (built as `OUT` first, like `validate [PATH …]`).

#### Starter sets and citations (D54)

- **`thermo`:**
  - The first law: closed system, the control volume's general form (display only), and steady flow with one stream.
  - The second law: entropy balances for a closed system and a control volume.
  - Isentropic efficiencies for a turbine, compressor, pump and nozzle.
  - Carnot efficiency and COPs.
  - The ideal gas law, the ideal-gas entropy change (constant c_p, and the s° form), and polytropic work.
- **`heat_transfer`:**
  - Internal flow: laminar fully developed (3.66 and 4.36), Hausen, Sieder–Tate, Dittus–Boelter and Gnielinski.
  - External flow: flat plate (laminar, turbulent and mixed, isothermal and isoflux), Churchill–Bernstein, Hilpert, Zukauskas, Whitaker (sphere) and Ranz–Marshall.
  - Free convection: Churchill–Chu (vertical plate and horizontal cylinder), horizontal plates and Morgan.
  - Definitions: Re, Pr, Nu, Gr, Ra and the film temperature.
- **`fluids`:** laminar 64/Re, Colebrook, Haaland and Swamee–Jain.
  - **`moody_friction_factor` becomes a formula (decided 2026-12-22, with D56).** It's the Darcy friction factor for fully developed flow in a circular tube, `kj.formulas.moody_friction_factor`, with two cases chosen by value (D52): laminar, f = 64/Re_D, up to Re_cr = 2300 (an option, as the function's `Re_cr` argument is now); and Colebrook above it.
    - It gets aliases for the other names it goes by: `"Moody"`, `"Colebrook"`, `"Colebrook–White"` and `"Darcy friction factor"`.
    - `kilojoule/friction.py` is removed. 5 course notebooks call `moody_friction_factor(Re, e, D, relative_roughness=…)`; they're rewritten in the notebook pass, with the formula's symbols (`Re_D`, `epsilon`, `D`).
    - **Colebrook's own formula folds into it (done 2026-12-22 for Colebrook; the laminar 64/Re formula stays a formula of its own, a variant).** A lookup tries IDs before aliases (`_sets._find`), so while `colebrook.toml` exists, `formulas.colebrook` reaches it, and the alias `"Colebrook"` on this formula would never be used. So `colebrook.toml` and the laminar 64/Re formula become this formula's two cases, and `haaland`, `petukhov_friction_factor` and `gnielinski` point their `see_also` at `moody_friction_factor`. `#= formulas.colebrook` then shows both cases, like any formula with cases.
    - Colebrook's stated range is Re_D ≥ 4000, so 2300 < Re_D < 4000 warns (D51), where the function was silent. The transitional range is uncertain, so the warning is right.
- **Citations:** built-in formulas cite the original sources (Dittus and Boelter 1930, Hilpert 1933, Žukauskas 1972, Churchill and Chu 1975, Gnielinski 1976, Churchill and Bernstein 1977), keyed in `_bibliography.py` as feature 11 does. The coefficients are checked against the originals or a public secondary source, and the `examples` come from them. A textbook's equation numbers belong in a course set through `extends`, since Bergman is deprecated as a data source.

#### Order

- **Wanted for the spring term (decided 2026-12-22).** Steps 1–3 land before classes, with a first set of formulas. More formulas are added throughout the term.
  - **The formula file format (schema 1) is fixed before classes**, as the syntax is (D9). Later fields may only be added, so formulas written during the term never need rewriting.
  - A formula added to a course set (place 4) or to the user's own folder (place 3) is available at once. One added to a built-in set waits for a kiloJoule release.
- **Nothing here breaks anything.** Reserved for 0.7:
  - The names `formulas` and `Formula` in `from kilojoule import *`. Neither is in sympy (checked 2026-12-22).
  - `formulas.` as a display form on `#=` lines. No course notebook has a `#=` line.
- **Step 1** (done 2026-12-22, below): `Formula`; TOML loading; sets from all four places; `show`, `evaluate`, `solved_for`, `check` and `code`; ranges and cases; a few formulas from each starter set.
- **Step 2** (done 2026-12-22, below): showcalc: the `#=` display form, expanded calculations, and `==` and bare-call equations.
- **Step 3** (done 2026-12-22, below): search and facets, and the generated docs.
- **Step 4** (done 2026-12-22, below): the rest of the starter sets. More formulas go in through the term, under schema 1.
- **With the solver (feature 4):** solving expanded formulas, and a case chosen by an unknown value (as sympy's `Piecewise`, or numerically).
- **Later:** `browse()` and `function=`.

**Step 1, done 2026-12-22.** `kilojoule/formulas/`; documented in [formulas.md](formulas.md).

- **The package is the library.** `kilojoule.formulas` is a module whose `__getattr__` gives sets (`formulas.heat_transfer`) and formulas by ID (`formulas.hilpert`); `get()` also takes a name or an alias, ignoring case, dashes and accents. `add`, `reload`, `sets`, `ids`, `problems` and `validate` are its functions, so no set or formula can take those names (`_sets.RESERVED_NAMES`). `from kilojoule import *` exports `formulas` and `Formula`. The sets are read the first time a formula is used, and sympy and scipy load only when rearranging or solving.
- **`Formula`** (`_formula.py`) checks every field when it's made: the equation has two sides of names, numbers, arithmetic and the listed functions (no subscripts, attributes or other calls); every name is a declared symbol, constant or coefficient, and each has one role; options aren't in the equation; every case gives the same coefficients; no symbol is named like a keyword of `Equation` or `evaluate`. An unknown field in a file is an error (schema 1 is fixed; later fields are additive).
- **Evaluating.** `f(**given)` gives the output; with every symbol given, a `Balance` (✓ or the residual, to `display.check_tolerance`). `evaluate(target, bounds=None, **given)` takes the other side when `target` is a side by itself, and otherwise finds it numerically: a sign-change scan over the range the conditions give it (else 10⁻¹² to 10¹², and negative values unless the symbol is `positive`), each bracket narrowed with `brentq`, poles dropped. There's no symbolic attempt, so evaluating never waits on sympy; a root in range is preferred, and more than one is an error that asks for `bounds`. Solving for a symbol a case depends on tries each case and keeps the roots inside it.
- **Numbers in conditions are in each symbol's declared units** (`"T_s <= 400"` is 400 K when `T_s` is in K), so conditions stay plain comparisons. A symbol only a condition uses (`L/D >= 10`) is optional, and `check()` lists its condition as not checked.
- **Units.** Arguments convert to the declared units, and a plain number for a symbol with units is refused (`TypeError`), so a value in the wrong units can't slip in. Results are quantities in the target's units.
- **Ranges (D51).** `FormulaRangeWarning` at the notebook's line (`skip_file_prefixes`), `FormulaRangeError` with `"error"`. `formulas` joins the sections the user's own file applies by itself (`AUTO_SECTIONS`), since the setting changes no value.
- **Rearranging.** `solved_for` uses sympy with each decimal standing in for a symbol while it solves, so the result keeps `0.023` as written (`Re_D = Nu_D**(5/4)/(Pr**(5*n/4)*0.023**(5/4))`) rather than `1000*230**(3/4)/529` or `111.645…`. Positive symbols drop the other roots; more than one root gives a list.
- **Showing.** `Equation` takes a formula in place of its text, with each symbol as the notebook's expression (a string) or a value, and options; `f.show(...)` is the same. A symbol not named stays the formula's own (the notebook's `C` is never read for Hilpert's `C`), and a name both the notebook's expression and the formula use is an error. When the values decide a case, its coefficients go in the `n` row. Under the equation, `Equation.note`: the name, the source, the case in math, and the notes. A formula as a cell's last line shows `markdown()`: description, general form, notes, cases table, range, assumptions, symbols, options, instructions and source. Symbols' `latex` applies while it's rendered, unless the notebook set its own.
- **`code()`** (`_code.py`) writes comments (source, range, notes, units, inputs), constants, the cases as `if`/`elif` with `process = ...` for an option not given (so it can't run on a choice nobody made), then the equation; another target uses its closed form when the target appears once, else a `brentq` residual with the range's bounds or `...`. `style="showcalc"` adds the source as a Markdown string and the general form as a `#=` line.
- **Sets** (`_sets.py`): built in, entry points, `config_dir()/formulas`, and `formulas/` beside each `kilojoule.toml` from the working folder up. `set.toml` is optional; formula files loose in a `formulas/` folder are the set `user` or `local`. A second set with a name already loaded is skipped with a warning. A file that can't be read is skipped with a `FormulaFileWarning` naming it, and `formulas.problems()` lists them. `extends` adds only references, notes and instructions, and resolves references in the extending set's `set.toml` first.
- **`validate()`** and `kilojoule formulas validate [PATH …]`: reading, references found, facet values in the set's vocabulary, both sides of the equation with the same dimensions (each symbol a distinct multiple of its units, so a difference isn't zero), every example within its tolerance and inside the range, and a citation on every correlation.
- **Starter sets, 17 formulas.** `heat_transfer`: Reynolds number, Newton's law of cooling, Dittus–Boelter, Gnielinski, laminar fully developed flow (isothermal and isoflux), Hilpert, Churchill–Bernstein. `thermo`: first law (closed system; steady flow with kinetic and potential energy), turbine and compressor isentropic efficiencies, Carnot efficiency. `fluids`: laminar, Colebrook, Haaland and Petukhov friction factors. Ten references added to `_bibliography.py`, each DOI checked against Crossref; Gnielinski cites the 1975 German original, with the 1976 translation in its note. The examples are computed by hand from the equations (Colebrook and Haaland from Moody-chart values); values printed in the sources should replace them where they can be read.
- **Not built in step 1:** `display` is read and shown as written, since D41's display forms don't exist yet; no starter formula uses it.
- Equation's other uses are unchanged. `tests/test_formulas.py` has 48 tests; the suite passes (2,391 without the golden outputs), and no golden output changed (63 of 63 replay).

**Step 2, done 2026-12-22.** `kilojoule/_showcalc/formulas.py`; documented in [formulas.md](formulas.md#in-a-kilojoule-cell).

- **Expansion is on the AST.** `expand()` finds each call whose function is a formula (a name or attributes of one, looked up without calling anything) and, where it can, replaces the call node with the formula's other side: the argument nodes in place of its symbols (they keep their positions in the cell), the case's coefficients as numbers, and its constants as names bound in the namespace only while the line is shown (`Expansion.bound`), whose source text is the formula's own name (`g`). The side's text is appended to the renderer's lines so the new nodes have positions too. Expanded nodes go to the renderer; the statement as written is what runs, so the result is the formula's (in its output's units) and the substituted form is the notebook's values.
- **When it can't expand**, the call is shown as written: the output isn't a side by itself (Colebrook), a symbol isn't given, or the case isn't decided (an unknown value, an option missing). A function the formula calls must be the notebook's numpy or math one, or one the notebook hasn't (bound while shown); a notebook's own `log` stops expansion.
- **The line underneath** (`Formula._note_line`): name, source, case in math, notes; with cases and none chosen, the cases table (`_cases_table`, shared with `markdown()`). `Equation(formula)` without arguments now shows the table too.
- **Ranges.** `formulas._formula.range_notes()` collects the range warnings a statement gives (a context variable that `_warn_range` checks), and `**Outside its range:** … holds for …; here …` goes under the line. A hidden line warns after all; inside a loop or an `if` nothing is collected, since a loop's lines don't show notes. `"error"` still raises.
- **`==`**: `_comparison` renders the expanded sides and checks the sides as written. **A bare call giving every symbol** renders both sides expanded and checks with the `Balance` the call returns, its right side converted to the left's units. With an unknown it's shown highlighted and not checked; if the case can't be decided it's shown as a `#=` line would show it.
- **Unknowns (D26).** The unknown keeps the expanded right side for the solver, with constants written as `Quantity(…)` (`FormatCalculation(solver_source=…)`).
- **`#=` lines** (`display_form`, `Equation._of_line`, also in loops): `formulas.NAME`, `formulas.SET.NAME`, either with `(symbol=expression, …)` or `.solved_for("x")`. `formulas` (or `kj.formulas`, `kilojoule.formulas`, for D56) is the library whatever the notebook binds; a name the library hasn't is a `LookupError` with its suggestion, a set alone or a positional argument an error.
- **Not done:** loop passes don't show the line underneath; an implicit formula isn't written out in a calculation (a `#=` line shows it); `f.evaluate("Re_D", …)` in a calculation is shown as the call.
- Tests: 27 more in `tests/test_formulas.py` (75). The suite passes (2,478 without the golden outputs), and no golden output changed (63 of 63 replay): no course notebook calls a formula yet.

**Step 3, done 2026-12-22.** `kilojoule/formulas/_search.py`, `_docs.py` and `_sphinx.py`; documented in [formulas.md](formulas.md#finding-a-formula).

- **`formulas.search(text="", **conditions)`** gives a `FormulaList` over every set (`FormulaSet.search` and `.where` over one). Words are matched as substrings, case, accents and dash kind ignored, against ID, name and aliases (ranked first), the output's quantity, description, facet values and assumptions.
- **`FormulaList`** is indexed, sliced (a `FormulaList`), iterated, and reached by ID as an attribute or key; `ids` lists full IDs. `str()` and `_repr_markdown_` are the Markdown table (so a bare search in `%%showcalc` shows it), `repr()` a plain-text list.
- **`.where`.** A keyword that's a facet of these formulas' sets (or one they use) filters by value; one that's a symbol filters by range. A facet value outside the vocabulary, or a keyword that's neither, raises `ValueError` with a suggestion. Values are converted to each formula's units; a failed conversion leaves the formula out with the reason, a failed range condition too ("Left out" under the table). The cases a value allows are worked out without options, so Dittus–Boelter isn't dropped for lacking `process`; exactly one case with a condition is shown in the "Here" column, with ranges not stated and conditions not checked (another symbol needed).
- **Hints under the table:** facets with more than one value among the formulas, or not on all of them, with counts, in the set's order; symbols with a stated range or deciding a case, most used first. None for a single formula.
- **Pages** (`_docs.py`): a set page (front matter marking it generated, description, facets with counts of the values used, a table of formulas, then per formula its ID, kind, aliases, description, general form as `$$\begin{aligned}…$$`, notes, cases table, range, assumptions, facets, options, constants, symbols, instructions, see also, full references, the call, and `code()`), and an index with a hidden `toctree`. `write()` rewrites only changed pages and removes generated pages of sets that are gone, never other files.
- **Sphinx:** `kilojoule.formulas._sphinx` in `docs/conf.py` writes the built-in sets (read from kiloJoule's own folder only, so a user's sets and `extends` never reach the docs) into `docs/formulas/` at `builder-inited`; the folder is in `.gitignore`, and `docs/index.rst` lists `formulas/index`. Checked with a Sphinx 9.2 / MyST 5.2 build: the pages build with no warnings of their own.
- Tests: 23 more in `tests/test_formulas.py` (94). The suite passes (2,504 without the golden outputs), and no golden output changed (63 of 63 replay).

**Step 4, done 2026-12-22: the rest of the starter sets.** 47 formulas; documented in [formulas.md](formulas.md#a-formula-file).

- **`heat_transfer`, 18 more.** Sieder–Tate (laminar entry; turbulent), flat plate (laminar local, isothermal or isoflux by option; laminar average; turbulent local, isothermal or isoflux; mixed boundary layer average with `Re_x_c`, 0 for a tripped plate), Zukauskas, Whitaker's sphere, Churchill–Chu (vertical plate, all Ra and laminar; horizontal cylinder), Morgan, horizontal plates (Lloyd–Moran upper surface, Radziemska–Lewandowski lower surface, by option), and the Prandtl, Nusselt, Grashof and Rayleigh numbers and film temperature.
- **`thermo`, 11 more.** Second law (closed system; steady flow), pump (incompressible, `v*(p_e - p_i)`) and nozzle isentropic efficiencies, Carnot COPs (refrigerator; heat pump), ideal gas law, ideal-gas entropy change (constant specific heats; s°), boundary work (polytropic; isothermal ideal gas). `set.toml` gains the facet `substance = ["ideal gas", "incompressible"]`.
- **`fluids`, 1 more:** Swamee–Jain.
- **Two additions to case conditions** (schema 1, additive): comparisons joined with `and` (Zukauskas's eight cases: `"40 <= Re_D < 1000 and Pr <= 10"`; `or` is refused), and a case needing an option and a condition both, `when = { orientation = "hot facing up", condition = "1e4 <= Ra_L < 1e7" }`. `condition` is reserved as a name. `code()`, `solved_for` (the `when` round trip), `where()` and the cases table handle both; a condition shows its comparisons separated by commas.
- **Powers of ten in ranges.** A number in a condition of 10⁴ or more, or below 10⁻³, is shown as `10^{7}` or `4 \times 10^{4}` (cases tables, the line under a calculation, `where()`, pages); `code()` keeps the numbers as written.
- **References:** 12 added to `_bibliography.py`, each DOI checked against Crossref: Sieder–Tate 1936, Pohlhausen 1921, Colburn 1933 (DOI of the 1964 reprint), Žukauskas 1972, Whitaker 1972, Churchill–Chu 1975 (both), Lloyd–Moran 1974, Radziemska–Lewandowski 2001, Morgan 1975, Swamee–Jain 1976 (erratum in its note); Kays, Crawford and Weigand (4th ed., 2005) as a print book, like Knudsen1958. Left out for want of a source to check: Hausen's laminar entry correlation (1943, no DOI) and Ranz–Marshall (Chem. Eng. Prog. 1952, not in Crossref).
- **Ranges follow the textbook forms** where they're wider than a source's data (Lloyd–Moran: 2.2×10⁴ to 1.6×10⁹ in the paper, 10⁴ to 10¹¹ here, with the change at 10⁷), and the instructions say so. Horizontal plate exponents are written `Ra_L**(1/m)` so `m = 3` shows rather than 0.333. The lower-surface `Pr >= 0.7` is in the instructions rather than a case condition, so a low Pr isn't "no case applies".
- **Examples** are computed by hand from the equations, as in step 1.
- **Moody friction factor (D56):** its two cases have different equations (64/Re_D; Colebrook, implicit), and schema 1 gave cases coefficients only. Decided 2026-12-22: a per-case `equation` (below).
- Tests: 3 more in `tests/test_formulas.py` (97); the step 3 tests that counted the starter formulas now count from the library. The suite passes (2,575 without the golden outputs), and no golden output changed (63 of 63 replay).

**Per-case equations, done 2026-12-22 (decided the same day, for `moody_friction_factor`).** Additive to schema 1; documented in [formulas.md](formulas.md#a-formula-file).

- **The field.** A case may have `equation`, used in place of the formula's. The formula's `equation` is left out when every case has one (and refused then, as never used); a case without one uses the formula's, which it must then have. Cases sharing the formula's equation give the same coefficients; a case with its own gives only coefficients its equation uses (`Formula.params` is every coefficient, in order, and the cases table shows "—" where a case has none). The output must be in every case's equation. `equation` is reserved as a name.
- **Evaluating.** Only the equations of the cases that can apply need their symbols: `moody_friction_factor(Re_D=1000)` needs no roughness. Finding a symbol tries each case it has every symbol for, and names the others' missing symbols if none gives a root (`evaluate("Re_D", f=0.064)` is 1000). Every symbol of the decided case given is a check.
- **Showing.** With no case decided, the general form is raw LaTeX, `\begin{cases}` with each case's equation beside its condition and options (`Formula._piecewise`), shown wherever the general form is (`markdown()`, pages, `#=` lines, `code(style="showcalc")`); a decided case shows its own equation, and the line underneath gives it (`_case_latex`), so an implicit case left as a call still shows its equation. The cases table is left out when there are no coefficients.
- **Rearranging and code.** `solved_for` rearranges each equation (one root each, else `ValueError`); a target missing from a case's equation is refused. `code()` computes the target in each branch, with `brentq` inside a branch for an implicit equation, its range narrowed by the case's condition.
- **Fixed on the way:** `code(target=…)` wrote `if` tests on the symbol being found when the case depends on it (Hilpert's `Re_D`), code that couldn't run; it now refuses, pointing to `evaluate`.
- **`fluids.moody_friction_factor`:** laminar `f = 64/Re_D` for `Re_D <= 2300`, Colebrook above; aliases Moody and Darcy friction factor; cites Moody (1944, DOI checked against Crossref) and Colebrook (1939). The examples are `kilojoule.friction.moody_friction_factor`'s doctest values (0.064; 0.0245207 smooth and 0.0501568 at ε/D = 0.02, Re_D = 25000). **Not yet as decided with D56:** `kilojoule/friction.py` stays until the notebook pass. `Re_cr` is a symbol with a default (below).
- **Colebrook folded into `moody_friction_factor` (done 2026-12-22):** `colebrook.toml` removed; Moody gains the aliases Colebrook and Colebrook–White (so `formulas.colebrook` reaches it, `formulas.fluids.colebrook` doesn't) and Colebrook's example; `haaland`, `petukhov_friction_factor`, `swamee_jain` and `gnielinski` point `see_also` at it. A condition can join comparisons with `or` (not mixed with `and`; its `bounds` are open, since it leaves a gap), so Moody's range is `Re_D <= 2300 or Re_D >= 4000` and a transitional Re_D warns (D51). 47 built-in formulas.
- **Laminar folded in too (done 2026-12-22, 431e782):** `laminar_friction_factor.toml` removed; aliases "laminar friction factor" and "Hagen–Poiseuille friction factor". 46 built-in formulas.
- **`facets` renamed `applies_to` (D69, 17ac24c), docs links (D71, 0d6016a), figures (D70):** four starter SVG schematics, drawn for kiloJoule: `fluids/figures/tube_roughness.svg` (Moody, Haaland, Swamee–Jain), `heat_transfer/figures/tube_flow.svg` (Dittus–Boelter, Gnielinski, Sieder–Tate, laminar tubes), `cylinder_crossflow.svg` (Hilpert, Zukauskas, Churchill–Bernstein), `flat_plate.svg` (the four flat-plate correlations). Added 2026-12-23: `sphere_crossflow.svg` (Whitaker), `vertical_plate_free_convection.svg` (both Churchill–Chu vertical plate), `horizontal_cylinder_free_convection.svg` (Churchill–Chu horizontal cylinder, Morgan), and two for the horizontal plate, `horizontal_plate_free_convection.svg` (both orientations) and `horizontal_plate_length.svg` (L = A_s/P for a rectangle and a disk). Every geometry-specific formula has one; definitions (Reynolds, Nusselt, Grashof and other numbers), Newton's law, Petukhov and the thermo set don't.
- Tests: 10 more in `tests/test_formulas.py` (107). The suite passes (2,587 without the golden outputs), and no golden output changed (63 of 63 replay).

**Symbol defaults, done 2026-12-23 (for `Re_cr`, decided with D56).** Additive to schema 1; documented in [formulas.md](formulas.md#a-formula-file).

- **The field.** A symbol may have `default`: a number in its declared units, or a string with units, converted to them. A call that leaves the symbol out uses it (`Formula.with_defaults`, applied wherever given values are split, so cases, ranges, checks and `evaluate` all see it); `evaluate` of the symbol itself ignores it. A symbol with a default counts as given when deciding whether a call is a check.
- **Conditions can compare two symbols** (`"Re_D <= Re_cr"`), refused unless both are declared in the same units, since conditions compare numbers in each symbol's units. `Condition.bounds(name, known)` uses known values (the defaults) for the other symbol, so `evaluate`'s search range and `code()`'s `brentq` range still come from such a condition.
- **Showing.** The symbol table (notebook and docs) adds "default 2300". A calculation expands with the default as a number (or a hidden quantity with units), and the line underneath adds "with Re_cr = 2300 (its default)" when the call left it out (`Use.given`). The docs call leaves defaulted symbols out. `code()` sets each default the equation or a case's condition uses (`Re_cr = 2300  # …, its default; change it if needed`) and leaves it out of the inputs. `ranges()` (the search hints) leaves defaulted symbols out: they're set, not searched by.
- **`moody_friction_factor`:** `Re_cr` (default 2300) decides the case (`Re_D <= Re_cr`), and the range is `Re_D <= Re_cr or Re_D >= 4000`, so a notebook that moves the change is warned only between its `Re_cr` and 4000. One more example (Re_D = 2500 laminar with Re_cr = 3000).
- Tests: 8 more in `tests/test_formulas.py` (135).

**Schema review, done 2026-12-23 (D72).** `valid` is `range` and `variants` is folded into `see_also` in all 46 built-in files; unknown fields name their new name or suggest a newer kiloJoule; `validate` checks `see_also`, which displays and docs pages now link. Tests: 5 more (140).

**Templates, done 2026-12-23.** `Formula.template(target=None, prefix="kj.formulas")` (`_code.template`) writes a call with a `...` placeholder for each argument, one a line, with its quantity and units in an aligned comment: the equation's symbols ("only when …" for a symbol only some cases' equations use), options with their choices, then commented out the defaults (written in, `qty(…)` with units) and the symbols only the range uses ("optional: checks L/D >= 10"). Another target, or a formula with no output, uses `evaluate("x", …)`. It returns `Code`, a `str` shown in a notebook as a Python block. The docs section shows it in place of the one-line call; a formula's display adds "`.template()` gives a call to paste" beside its Docs link. A `...` left in raises `TypeError` saying to replace it. Tests: 3 more (143).

**Coverage beyond the textbooks' heat transfer, built 2026-12-26.** 211 formulas, to 544: the `fluids` set grows from 36 to 125 and `thermo` from 17 to 63.

- **What went in.** View factors (rectangles of any offset, cylinders, concentric cylinders, a sphere, a small surface, crossed strings, cavities) and `kj.radiation.view_factor` for two flat polygons; ten more conduction shape factors; melting and freezing; the bioheat equation; thermoelectric modules; effective conductivity of mixtures; heat pipes; compact surfaces, fin efficiency around tubes and regenerators; flow boiling, condensation, void fraction and two-phase pressure drop; heat sinks and joints; solar geometry and collectors; fluid statics, Bernoulli and flow meters, pipe systems and pumps, exact laminar flows, drag and lift, open channels, compressible flow, porous media and turbomachines; ideal-gas processes and cycles, exergy, property relations and cubic equations of state, moist air, cooling towers and combustion; the standard atmosphere.
- **How each was checked.** A law or an exact solution has a test against an independent numerical solution or a conservation law (the Neumann solution against an enthalpy-method simulation, shock relations against the three balances, cubic equations at their critical points, view factors against quadrature and ray tracing). An empirical correlation's constants were confirmed against the source's text where one could be read: Manglik and Bergles's friction factor, Shah's boiling and condensation correlations, Gungor and Winterton's, Liu and Winterton's, the heat pipe limits and wick properties. The others rest on the published constants as recalled, with limit and consistency checks only, and are to be confirmed against the papers: Chang and Wang, Briggs and Young, Teertstra's developing-flow correction, the fits to Chen's F and S, Friedel, Müller-Steinhagen and Heck, Butterworth's void-fraction exponents, Lienhard and Dhir, the contact and gap conductance constants, Swinbank and Berdahl and Martin, the discharge coefficients, the sphere and cylinder drag fits and the bluff-body values, the weir and gate coefficients, Wen and Yu, and Pitzer's virial constants.
- **Left out for want of a source that could be read:** the Rouhani and Axelsson void fraction, a heat pipe's viscous limit (two sources disagree on its constant), the onset of nucleate boiling, P-NTU relations for J, G and H shells, plain fin-and-tube air-side correlations, and a table of fittings' loss coefficients (typical values are in `minor_loss`'s note).
- **Not built:** obstructions between the polygons of `kj.radiation.view_factor`; a Merkel integration for cooling towers on the humid air properties (the effectiveness method is in).
- **Figures (2026-12-26).** 486 of the 544 formulas show a figure, where 116 did. The 101 new drawings are functions in `tools/build_formula_figures.py`, drawn with `kj.figures` (D208–D211), and 370 formulas gained their first figure; four of the drawings are drawn for two sets (tube banks, duct sections, helical coils, packed beds), since a figure's file is in the set whose formulas show it. Each file has lettering as outlines, `id`s of its own (`kj-<name>-<n>`) and no date, so a rebuild changes nothing. They average 31 KB, six times a hand-written SVG, which made a search table of thirty formulas 400 KB; each therefore has a small PNG copy that the table shows in its place (D212). The 58 formulas without a figure are definitions of dimensionless groups, property relations and a few correlations with nothing to dimension. The 34 older figures, written by hand, were then redrawn the same way (2026-12-26, asked for by the user), so the tool draws every figure of the library: 135 drawings, 144 files (nine are drawn for two sets). Liquids have the water tint and moist air is empty (D211). A surface at the higher of two temperatures, or surface i of a view factor, keeps its red outline and the other its blue, the colors of heat and of flow, and each is named beside it.

### 16. Unit conversion factors

**Goal.** Show each unit conversion in the substituted form as a factor equal to one, as it's written on paper, so a reader can follow every number from the substituted line to the result. Asked for 2026-12-22.

**Today.** pint converts without saying so, and the result jumps:

```
w = v·(p₂ − p₁)
  = 0.001 m³/kg · (5 MPa − 100 kPa)
  = 4.9 kJ/kg                          .to('kJ/kg'): MPa·m³/kg → kJ/kg, ×1000
```

Conversions happen in four places: a `.to()` (or `to_base_units()`, …) ending the right side; a table column storing the value in its own units; one term of a sum converted into the other's units; and a math function (`np.log`) turning a ratio such as MPa/kPa into a plain number.

**Design (decided 2026-12-22: D55).**

```
w = 0.001 m³/kg · (5 MPa · (1000 kPa / 1 MPa) − 100 kPa) · (1 kJ / 1 kPa·m³)
  = 4.9 kJ/kg
h₂ = 250 kJ/kg + (30 m/s)²/2 · (1 kJ/kg / 1000 m²/s²) = 250.45 kJ/kg
p₃ = 100 kPa + 1000 kg/m³ · 9.81 m/s² · 10 m · (1 kPa / 1000 kg/(m·s²)) = 198.1 kPa
V₂ = √(2 · 250 kJ/kg · (1000 m²/s² / 1 kJ/kg)) = 707.11 m/s
r = ln(5 MPa · (1000 kPa / 1 MPa) / 100 kPa) = 3.912
```

- **The factor** is a fraction equal to one: the units converted to over those converted from, with the units both share cancelled (MPa·m³/kg → kJ/kg is (1000 kJ / 1 MPa·m³)). One side is 1, the other the simpler number, preferring one of at least 1: (1 kJ/kg / 1000 m²/s²), (3.6 kJ / 1 W·h), (1 ft / 0.3048 m), (1 lb/ft³ / 16.018 kg/m³). Units inside it are written inline (kJ/kg), not as nested fractions, and a side with nothing above its line moves below the other's: (60 s / 1 min), not (60 min⁻¹ / 1 s⁻¹). Units below the line on one side only move across too, so the ideal-gas factor is (1 kPa·m³ / 1 kJ), not (1 m³ / 1 kJ/kPa) (chosen 2026-12-22); they stay where they are when the other side is already "per" them, which makes the factor a rename: (1 kW / 1 kJ/s), (1 kPa / 1000 N/m²), (1 N / 1 kg·m/s²). A conversion constant is written exactly, up to 7 digits, whatever the value's significant figures (101.325 kPa / 1 atm). A unit renamed with no change of size is shown too, (1 kW / 1 kJ/s), since (1 kJ / 1 kPa·m³) is the one students most need. A substance's units only label a value (feature 5), so kg to kg_w is no conversion, and a factor is written without the labels, (1000 J / 1 kJ) for kJ/kg_a to J/kg; only a conversion through the molar mass keeps them, (18.01528 kg_w / 1 kmol_w). A ratio unit (%, ‰, ppm) gets a factor of its own, after the rest's (2026-12-24): a time from kJ over 40 % of a kW is (1 kW·min / 60 kJ) (100 % / 1), not (1 kW·min·% / 0.6 kJ); alone it's one factor, (1 / 100 %). An angle's degree is a radian's, not a ratio.
- **Where it goes.** The whole right side is wanted in the result's units: those of a conversion that ends it, of the table column it's stored in, or else its value's own. A part that reads in other units gets the factor right after it.
- **Sums (the user's choice, 2026-12-22: toward the result).** Every term of a sum is shown in one unit, each term in another unit with a factor. A sum the result needs in some units (the whole right side, a term of another sum) takes those. Any other sum takes whichever of its terms' units makes the factors after it simplest, pint's own (the first term's) on a tie. So `v*(p_2 - p_1)` converted to kJ/kg adds in kPa (a kPa·m³ is a kJ), and `m*v*(p_2 - p_1)`, left in MPa·m³, adds in MPa and needs no factor at the end. Considered: always pint's direction (sometimes two factors where paper has one), and the converted value inline without a factor (5000 kPa − 100 kPa).
- **A conversion inside an expression** (`p.to('kPa')*A`) shows the value before it, with a factor, where it showed the converted value (since 2026-12-12).
- **Square roots and plain numbers.** The argument of `sqrt` is wanted in the square of the units the root is wanted in, so the factor goes under the root. The argument of `log`, `exp` and their relatives is wanted as a plain number, and a ratio wanted as a plain number has its numerator converted to the denominator's units.
- **Temperatures get no factor.** An offset unit (°C) can't be multiplied, Δ°C is the size of a kelvin (and cancels against K inside a factor), and an absolute temperature is already shown in K where it's calculated with (feature 10).
- **On by default (the user's choice, 2026-12-22).** `params["display.conversion_factors"]` (in `[display]` of a config file or profile) turns it off for a notebook, and `#[factors=off]` or `#[factors=on]` decides for one statement. It applies to assignments, loop lines, the sides of a `==` or limit check, and (added 2026-12-22) lines with unknowns and `#=` equations. A line with an unknown shows its factors with its substituted form (`#[show=snr]`); an unknown with units, from its name or `Unknown("kPa")`, converts as a value does, (p_x · (1 MPa / 1000 kPa)). A `#=` line or `Equation(...)` takes them on its substituted form, each side in its own units, as a check does; `#[factors=off]` works there too. A sum with a symbol that has no units (a name a `#=` line introduces) can't be added up, so its known terms are shown in the first one's units: h_e − 250 kJ/kg + (30 m/s)²/2 · (1 kJ/kg / 1000 m²/s²).
- **Guideline 2 (no hidden surprises).** This removes one: a conversion is now on the page. The factor is worked out from the same units pint uses, and the value shown is pint's, so the display can't disagree with the calculation. Guidelines 1 and 3 aren't touched: it's display only.

**Done (2026-12-22).** `kilojoule/_showcalc/conversions.py`: a `Plan` for each expression, made before it's rendered, holds the factor after each part that needs one and the units each sum adds in. It reads a value only where that can't change anything: names, entries and constants, and expressions whose calls only calculate or are a kiloJoule object's methods (property lookups). `Renderer.plan` adds the factors to the substituted form (`with_factor`). `FormatCalculation` plans the right side in the units it's wanted in (`Plan.wanted_units`), and after the statement runs adds a last factor if the stored value's units still differ (`final_factor`). Anything the plan can't work out gets no factor, never an error. The marker option is `_markers._FACTORS_RE` (`DisplayOptions.factors`).

- Tests: 47 in `tests/test_showcalc.py` (the factor's form and side, inline units, each place a conversion happens, temperatures, the marker and the setting). The test for conversions inside an expression runs with factors off.
- **Golden corpus, all 250 notebooks**, replayed at the parent commit and with this work. With factors off (a config file's `conversion_factors = false`) all 250 match, so nothing else changed. With factors on, 188 change, by 587 factors (161 distinct; the most common are (1 kW / 1 kJ/s), (1 kJ / 1 kPa·m³), (1 kJ / 1000 J), (1 m³ / 1 kJ/kPa) and (100 kPa / 1 bar)), with no new errors and no `??`. The first replay found substance labels shown as factors ((1 kg⁻¹ / 1 kg_a⁻¹), 400 times), fixed as above. Re-recorded after the merge onto a6ef1e1 (2026-12-22): the 144 entries that change only by their factors. The 52 already stale there (they differ with factors off too) were re-recorded on their own the same day, at f270fe2, after a review of their diffs: substance labels, factors, `Column` in messages, reworded notes, enthalpy references (same differences), and one new error, Ex13.4, under D27. All 250 then match. The ideal-gas form (1 kPa·m³ / 1 kJ) changed 26 more (re-recorded 2026-12-22): every factor with units below the line on one side only, among them (5.403954 ft³·psi / 1 Btu), (10 cm²·m / 1 l) and (1 Btu·kg / 2.326 kJ·lb); renames such as (1 kW / 1 kJ/s) are unchanged.

### 17. Processes table

**Done 2026-12-22** (`kilojoule/organization.py`: `ProcessTable`, `ProcessColumn`, `PathColumn`, `ProcessRow`; `_setup.py`: `make_processes`, `configure_processes`, `process_units`; tests in `tests/test_processes.py`; user guide [tables.md](tables.md#processes)). Notebooks kept heat transfer and work in loose names, `q_2_to_3`, `w_1_to_2`, `Q_1_to_2`, `Wdot_c`, `Qdot_boiler`. A second table, `processes`, holds them next to `states`, so they're shown in a table and summed around a cycle.

- **IDs and columns (D57).** `q[2, 3]` is process 2→3; its ID is `'2-3'`, so `q['2-3']` is the same entry. A name, `Wdot['comp']`, is a process named for its equipment. `setup("thermo")` and `setup("humid air")` show `q`, `w`, `Q`, `W`, `Qdot` and `Wdot` (heat transfer rate is its own kind: kW, W, Btu/s); fluids and heat transfer show none, since their `q` is a heat transfer rate. `from kilojoule import *` binds the six names and `processes`. No course notebook indexes them; 38 assign them as plain names (`q = …`), which rebinds the name, as for `T`. Second-law columns (`s_gen`, `X_dest`, …) appear on first use.
- **Display.** Rows in natural order, `$1 \to 2$` in the table, then named processes; the `path` column first; caption "Processes" (`organization.default_process_caption`). `Summary()` shows it after `states`, and only once it has a process. `q[2, 3]` is written $q_{2\to3}$ in `%%showcalc` (`_render_subscript`, by the column's type) and in names (`index_to_latex`, by `organization.process_symbols`, so `A[1, 2]` keeps its comma).
- **Unknowns.** A process that isn't in the table is an unknown in `%%showcalc`, named `q[2,3]`. An undefined name with two states as its index (`Qdot_loss[2, 3] = …`) adds a column to `processes` (D6). An undefined name that starts like a shown process column (`q_in`, `w_net`) takes its units (`Qdot_…` in USCS: Btu/s, where it took the exergy rate's hp). `Summary` and `check_solutions` show a name that's still a whole column as an undefined name: the ME330 HW8 templates list `Wdot` before the student defines it, and showed the column's `repr`.
- **Net sums (D58).** `q.net(1, 2, 3, 4)` adds q₁→₂ + q₂→₃ + q₃→₄ + q₄→₁. Entries keep their signs. A process with no entry adds nothing, and `%%showcalc` writes the sum out with a 0 for it (`_render_net`). An entry an earlier line made unknown makes the sum unknown. ME321 notebooks keep magnitudes (`w_net = q_in - q_out`); `net()` suits them only once their entries are signed.
- **Paths for plots (D59).** `processes[2, 3, 'path'] = 'isentropic'` is optional. `Ts.plot_process(processes[2, 3])` draws from the process's states, along its path if it has one, else along the path its states show, as for two states. That inference now also takes two states with the same entropy and no other matching property as isentropic (it drew a dashed straight line). `processes.add('comp', 1, 2)` gives a named process its states.
- **Changes in state properties (D60, user, 2026-12-22).** With `setup("thermo")`, each states column with units (dimensionless ones excluded) has a `Delta_` column in `processes` (`organization.DifferenceColumn`; `_setup.DIFFERENCE_COLUMNS`, 27 names, bound by the star import). `Delta_h[2, 3]` is `h[3] - h[2]`, filled in for the table's processes whose states both have h. It's derived, not stored: read, iterated or shown, it's worked out again, so it follows the states across re-runs. A value set by hand holds until both states have the property, then the difference replaces it (as `fix()` does, D35). A temperature's change is in delta_degC/delta_degF when T is shown in °C/°F. A states column added later (`add_property`, D6) gets its `Delta_` column when the table is next read. Other presets keep the columns, unfilled (`ProcessTable.differences`); `setup("humid air")` fills them too since D65 (user, 2026-12-23). A substance's constants (M, R, c_v, c_p; `_setup.CONSTANT_PROPERTIES`) have no `Delta_` column: after an ideal-gas `fix()` their changes were zero or noise (user, 2026-12-22). Uses in course notebooks: `Delta_p` (17), `Delta_u` (4), `Delta_T` (3), `Delta_h` (2), all as plain names, none indexed. `Summary` shows a name that's still a column as an undefined name.
- **Golden corpus:** all 250 notebooks replayed against the parent commit: the same 51 stale entries differ at both, and one more, Ex14.4 Heating with Humidification, where an unknown `Qdot` in USCS now has Btu/s rather than hp; it was re-recorded (backup in `backups/golden-2026-12-22-processes`). Before `Summary` and `check_solutions` learned to treat a column as undefined, the ME330 HW8 templates (3 entries) showed `<kilojoule.ProcessColumn for Wdot>`. Replayed again with D60's `Delta_` names: no further change (199 of 250 match, the parent commit's 51 stale entries). After rebasing onto feature 16 (D55) and the formula library, replayed at both: 198 of 250 match at each, the same 52 stale entries, and the only difference in output is the re-recorded Ex14.4 line. No course notebook uses the table yet; `tests/test_processes.py` has 58 tests.

### 18. Mixtures, reactions and equilibrium

**Decided 2026-12-23 (D62–D68, user). D62–D66 and D67's `kj.equilibrium` built 2026-12-23** (see *Built* below); D67's extent-of-reaction method waits for the solver (4). The goal is to put chapters 13–16 (gas mixtures, gas–vapor mixtures, combustion, equilibrium) in the same tables as the rest of the course. A mixture's state goes in `states`, its species' values in a new `species` table, and a reaction is a process in `processes`. Equilibrium is solved in `%%showcalc`, not by `brentq` outside it. It builds on D19's rules 1, 2, 4 and 5 (feature 5), decided 2026-12-22.

**Today.**

- `idealgas.Properties` already evaluates mixtures with a fixed composition through `_nasa` (air from N2, O2, Ar and CO2), with `mole_fractions` and `mass_fractions`. A notebook can't declare one of its own.
- Humid air is a mixture whose composition is state data: ω is a states column. That one number is enough for two species; a general mixture needs one per species.
- `reactions.Reaction` parses an equation, holds `nu`, and gives Kp, ln Kp and the standard ΔH, ΔG and ΔS for any of 1,277 NASA gases (feature 11).
- Ex13.2 adds `y`, `M`, `mf` and `N` columns by hand and uses state IDs as species (`N['Ar']`, `N['He']`), so `N['mix'] = N['Ar'] + N['He']` needed D19's rule 2 (built 2026-12-23: 15 lbmol, plain). Ex15.4 keeps over 20 loose names (`ho_f_molar_CO2`, `h_molar_CO2_P`, …), each with a `set_latex` entry. Ex16.3 solves its Kp expression with `brentq(lambda x: …)` in a plain cell, so the step students write isn't shown.

**Decisions.**

1. **A mixture is a substance, `kj.Mixture` (D62).** `products = kj.Mixture({"CO2": 3, "H2O": 4, "N2": 18.8}, abbreviation="P")` declares the composition and the units once. It takes mole amounts or fractions, `basis="mass"` for mass fractions, and components in any form D14 allows. The abbreviation is required, so two mixtures (lean and rich products) can't share a subscript by accident; leaving it out raises an error that says so. It's registered as a substance under its name, as air is (no InChIKey, feature 5). The property modules evaluate it as they do a pure substance: `kj.idealgas.Properties(products)` or `kj.realfluid.Properties(products)`, or in one line `kj.Mixture({…}, abbreviation="P", model="idealgas")`, which returns the property object. A states row then works unchanged: `kj.states.fix('P', gas, T, p)`, with h in kJ/kg_P. Humid air keeps its own object (D18). Considered: a `Mixture` class in each module, which declares a mixture used with both models twice.
   - **Real-fluid mixtures are included** (user, 2026-12-23), through CoolProp. Only pairs with binary interaction parameters work; the combustion gases N2, O2, CO2 and H2O are covered by GERG-2008. Mixture flashes fail more often than pure-fluid ones, especially in two phases, and they're slower. `realfluid` raises its own clear error for a pair CoolProp lacks or a flash that fails. CoolProp's mixture strings (`"HEOS::Water[0.5]&Ethanol[0.5]"`) keep passing through.
2. **A `species` table (D63).** One row per state and species, shown in `Summary()` under each mixture state. Its entries are a second index on the states columns: `N[2]` is the state's amount, `N[2, 'CO2']` its carbon dioxide's; `y[2, 'CO2']` is in kmol_CO2/kmol_mix (D19 rule 4), `p_i[2, 'CO2']` is the partial pressure (rule 5), and `h_molar`, `s_molar` and `g_molar` give each species' values at the state's T and its partial pressure (the ones the second law and equilibrium need). `fix()` fills a mixture state's species rows as it fills its states row. `q[2, 3]` keeps meaning a process because `q` is a process column, so known names don't clash. An undefined name with two indices (D6): a second index that's a registry substance is a species, otherwise a state ID and so a process, and a state named after a substance (`'air'`) is an error that asks for another name. Considered: separate species names (`y_i[2, 'CO2']`), and values on the property object only. Shown species first, $y_{\mathrm{CO_2},2}$, as the textbook writes $p_{v,1}$, though the code puts the state first (user, 2026-12-23; considered: $y_{2,\mathrm{CO_2}}$ and $y_{\mathrm{CO_2}}^{(2)}$). A state shows its species rows once the notebook sets or reads any of its species entries, or a reaction or `kj.equilibrium` fills them (user, 2026-12-23), so the air states of a cycle stay one row each (considered: always for a declared mixture's states; only when asked).
3. **Composition as state data (D64).** A mixture state can take its composition from its species rows instead of a declaration, so a composition the notebook works out, or one that's unknown, still makes a state: `kj.Mixture(species='P')` reads `N['P', i]` at each use and so follows re-runs. An unknown N_i leaves the state's properties unknown (D26) until the solver (4) gives it. A declared mixture fills its species rows from its declaration. Humid air is the two-species case, with ω standing in for the rows.
4. **Processes with several inlets and outlets (D65).** `kj.processes.add('burner', ['F', 'A'], 'P')`, `kj.processes.add('mix', [1, 2], 3)` for a mixing chamber (Ex14.6), and two streams through a heat exchanger. This changes feature 17: `q[2, 3]` stays for one stream in, one out.
   - **Flow-weighted changes** (user, 2026-12-23). Every process, single-stream ones included, gets Σ out − Σ in, each state's value weighted by its own amount. They're filled, derived as D60's are, when every state has the amount, and empty otherwise. With each state's own amount, `Delta_U[1, 2] = m[2]*u[2] - m[1]*u[1]` is right both for a closed system and for a tank filling or emptying. The columns, one for every per-amount column plus the Gibbs function (user):
     - From m or N: `Delta_U`, `Delta_H`, `Delta_S` and `Delta_G` (kJ, kJ/K; kJ/kmol_fuel with amounts per kmol of fuel). From mdot: `Delta_Udot`, `Delta_Hdot`, `Delta_Sdot` and `Delta_Gdot` (kW, kW/K).
     - v, phi and psi, weighted, are states columns already: m·v is `Vol`, mdot·v is `Vdot`, m·phi is the exergy `X` and mdot·psi its rate `Xdot`. Their D60 `Delta_` columns take the weighted value for a state with no value of its own in the extensive column, so they need no new names.
     - The Gibbs function joins the states columns as `g` (kJ/kg, on first use, as the second-law columns do), with `g_molar` in the species table; D60 then gives it `Delta_g`. The property modules get `specific_gibbs_energy`, short name `g`, molar form `g_molar` (the full name is mine, after D21; realfluid maps CoolProp's `gmolar` already).
     - The sums are `H_in` and `H_out` (D66), and `Hdot_in` and `Hdot_out` from mdot (mine), so `Delta_H = H_out - H_in`. The per-amount columns (`Delta_h`) stay empty for a process with more than one inlet or outlet.
     - Considered: no `Delta_` values for multi-stream processes; single-stream processes only; U, H and S with rates for H and S only; flow-weighted columns for multi-stream processes only.
   - Path inference and `plot_process` stay single-stream.
5. **Reactions as processes (D66).** `kj.processes.add('burner', ['F', 'A'], 'P', reaction="C3H8 + 5 (O2 + 3.76 N2) -> 3 CO2 + 4 H2O + 18.8 N2")`, or a `kj.reactions.Reaction`. The reaction does the per-kmol-of-fuel bookkeeping (D19's second open question): it checks the element balance, then fills `N['F', 'C3H8'] = 1`, `N['A', 'O2'] = 5`, `N['P', 'CO2'] = 3`, … in kmol per kmol of fuel. Each reactant term, or group in parentheses, goes to the inlets in order and the products to the outlet. A helper balances complete combustion: `kj.reactions.complete("C3H8", air=1.5)` for 150% theoretical air, with the air–fuel ratio. A reacting process's Q and W are per kmol of fuel (kJ/kmol_fuel, D19 rule 6). Per-kg differences across a reaction compare different substances, which D8 refuses.
   - **The enthalpy sums are `H_in` and `H_out`** (user, 2026-12-23), process columns named for streams rather than for reactions, so mixing chambers and heat exchangers use the same names (D65). `%%showcalc` writes them term by term (Σ N_i h̄_i). For a reacting process they use the formation basis whatever the convention, as HHV and Kp do (feature 12); under `"standard"` the species' zeros are unrelated. `Q['burner'] = H_out['burner'] - H_in['burner']` for a burner with no work. Considered: `H_R` and `H_P`, as the textbook writes them, and `Delta_H` alone.
   - The adiabatic flame temperature is `T['P'] = Unknown('K')` and an energy-balance `==` statement for the solver (4). Considered: inlets named on the reaction (`inlets={'F': 'C3H8', 'A': 'air'}`), and reactions outside the processes table.
6. **Equilibrium, at two levels (D67).**
   - *Extent of reaction, as chapter 16 teaches it.* The student writes the Kp expression; kiloJoule gives Kp and the solver finds the extent. This needs only the solver, turned on for chapter 16 by the course profile or `%%showcalc --solve`, since it's off until 1.0 (D33):
     ```python
     %%showcalc
     x = Unknown("", bounds=(0, 1))
     K_p = kj.reactions.Kp('O2 <-> 2 O', T=T[2])
     K_p == (2 - 2*x)**2/x * (p[2]/p_0)/(2 - x)
     N[2, 'O2'] = x
     N[2, 'O'] = 2*(1 - x)
     ```
   - *Gibbs minimization, as NASA's CEA does it.* `kj.equilibrium('P', reactants=['F', 'A'], p=p['P'], T=…)`, or `h=` for the adiabatic case (CEA's "hp" problem), fills the species rows of `'P'` (and its T, given h). It minimizes the Gibbs function under the element balances (Gordon and McBride, NASA RP-1311), over the NASA gases made of the reactants' elements or a `species=[…]` list. Written natively on `_nasa`, whose data is already loaded; considered: Cantera, a large dependency with a second source of thermodynamic data. It's a black box: `%%showcalc` shows the problem and the composition, not steps. Condensed species (H2O(L), C(gr)) come later.
   - Phase equilibrium of mixtures (Raoult's and Henry's laws) goes in the formula library (15).
7. **When (D68): once, before Summer 2027** (user, 2026-12-23). ME321 isn't taught in Spring 2027 (the spring courses are ME325 and ME590); its next term is Summer 2027. So the D27 list and the chapter 13–16 notebooks are rewritten once, in ME321's notebook pass before the summer, on feature 18 with amounts in kmol, and feature 18 is built during the spring. Until then their golden entries keep the errors they record. Decided earlier the same day: twice, with kmol amounts before classes and again once feature 18 was built, which assumed ME321 ran in the spring.

**Built (2026-12-23): D62 and D63.** `kilojoule/mixtures.py`, the species entries in `organization.py`, tests in `tests/test_mixtures.py`; docs in `docs/substances.md` (Mixtures of your own) and `docs/tables.md` (Species). Choices made in the build, not by the user:

- **A mixture is a `Substance` subclass**, declared into the registry for the session (`substances.declare()`), with the id `mixture:<abbreviation>` and found by its abbreviation and `name=` (the abbreviation by default). The abbreviation may shadow a formula (P is phosphorus) but not a registry name, an abbreviation in use (w, a, da, ha) or one of its own components. Declaring the same abbreviation again with the same composition gives the same object; with another, it replaces it and warns (a cell edited and run again, or two mixtures meant), and the units stay the same. A component that is a mixture (air) adds its components; humid air is refused.
- **Zero of h and s:** the formation basis under every convention but `"legacy"`, as the conventions already gave any substance CoolProp doesn't have. `realfluid` adds its components' formation offsets weighted by mole fraction, which matches `idealgas` at low pressure (CoolProp's ideal-gas part adds by component). A reference-state entry for a real-fluid mixture raises.
- **Real-fluid errors:** the binary pairs are checked when the object is made (`AbstractState("HEOS", "A&B")`), naming the pair; a failed flash names the inputs and suggests T and p or `idealgas`.
- **Gibbs function:** `specific_gibbs_energy` (`g`) and `molar_gibbs_energy` (`g_molar`), h − T s, in `idealgas` and `realfluid`. The states column `g` (D65) was left for a decision, since `from kilojoule.symbols import *` would bind `g` and running the import cell again would replace a notebook's own `g` (gravity); decided with D64, below.
- **Species storage:** each column keeps a state's species values apart from its states (`Column.species`, keyed by state and substance), so `rows`, ranges and `Delta_` columns are unchanged. A states column's other two-part indices (`T[2, 3]`) now raise `KeyError` (breaking; before, they named a state `(2, 3)`).
- **Filling:** `fix()` records a mixture state's property object, and the species rows fill when the notebook first uses one (or at once if already shown), from the state's row at that moment: the same values as filling in `fix()`, without the cost for the air states of a cycle, which never show theirs. Filled: y, mf, M, p_i, the amounts from the state's N, m or mdot, and with `idealgas` the species' h̄, s̄ and ḡ at T and p_i. A value the notebook sets after `fix()` replaces the filled one. `realfluid` fills the composition only. Humid air's states aren't filled (ω stands for its rows).
- **The species' h̄, s̄ and ḡ are on the formation basis whatever the convention**, as D66 has a reaction's sums: they add up to a declared mixture's own values. For air under `"standard"`, they differ from the state's h by air's constant offset.
- **Columns:** `p_i`, `h_molar`, `s_molar` and `g_molar` are in every states table (`SPECIES_COLUMNS`) but no preset shows them until they hold a state's value, so `fix()` doesn't fill them for every state. `from kilojoule.symbols import *` binds them; their `Delta_` columns exist, except `p_i`'s. Ex0.1 and HW0 use `p_i` as a loose name (inlet pressure); rebinding it is harmless.
- **Display:** a species row is labeled by its species under its state (`$\quad \mathrm{CO}_{2}$` in HTML and PDF, indented in text, `2, CO2` in a DataFrame), components in the mixture's order. A species is written by its formula when it has one (H2O, not w). `p_i[2, 'CO2']` is written $p_{\mathrm{CO_2},2}$, the i being the species.
- **D6:** an undefined name with a state and a substance (`x_i[2, 'CO2']`) becomes a states column; if the second index is also a state of `kj.states`, the error asks for another state name.
- **Golden corpus:** Ex15.5 and HW8C changed: their undefined `s_molar_CO2_P` and the like now take kJ/(kmol·K) from their names, not kJ/(kg·K), since `s_molar` is a column. Re-recorded with `update`; the other 248 match.

**Built (2026-12-23): D64 and the `g` column.** `Mixture(species=...)` in `kilojoule/mixtures.py`, tests in `tests/test_mixtures.py`; docs in `docs/substances.md` (A mixture from a state's species rows) and `docs/tables.md` (Species).

- **`g` isn't exported** (user, 2026-12-23): `g`, the Gibbs function per unit mass, is a column of every states table, unshown until it holds a value, with `Delta_g`. Neither `from kilojoule.symbols import *` nor `from kilojoule import *` binds `g` (`_setup.UNEXPORTED_COLUMNS`), so re-running the import cell keeps a notebook's gravity `g`. The column is `kj.g`, and `g[2] = …` in a `%%showcalc` cell with no `g` of its own binds it (D6). `Delta_g` is bound, since nothing clashes with it.

Choices made in the build, not by the user:

- **The abbreviation is the state's name** unless `abbreviation=` gives another, and the mixture becomes the state's substance when declared (if the state has none or the same one). Components and `species=` together raise `TypeError`.
- **The source column** is the first of `N`, `y`, `m` and `mf` that has rows for the state; amounts and fractions are normalized, m and mf by each species' molar mass. `fix()` fills the other columns and never the source. Another composition column naming a species the source lacks, with a nonzero value, raises when the composition is read, rather than one of them winning silently.
- **Any species is allowed** in the state's own rows: they define the mixture. Each new species is added to D19's components for the mixture's units (`units.define_mixture`), so kg_CO2/kmol_P + kg_N2/kmol_P is kg_P/kmol_P.
- **Property objects rebuild** on a composition change (`idealgas` and `realfluid` compare `composition_key()` at each call); an object made before the rows exist works once they do. Real-fluid pairs are checked at the first call with a composition, not when the object is made. Its convention offset is recomputed with the composition.
- **No rows yet** is a `ValueError` that says to give them; zero or negative amounts raise too.
- **An unknown amount:** in `%%showcalc`, an entry like `N['P', 'N2'] = 3.76*a` with `a` unknown is a table unknown (a species key is now a `Cell`), and a line that uses the mixture's properties depends on it, so the cell carries on (D26). Outside a cell, `UnknownComposition` (a `ValueError`) names the amounts, until they're given.
- **A declared mixture** fills its state's rows through `fix()`, as built with D63. **Humid air** is unchanged: ω stands in for its two species' rows.
- **Golden corpus:** 239 of 239 match; nothing used `g` as a column.

**Built (2026-12-23): D65.** In `organization.py` (`ProcessTable.add`, `streams()`, `FlowColumn`, `weighted()`), `_setup.FLOW_COLUMNS` and `EXTENSIVE_KINDS`; tests in `tests/test_processes.py`; docs in `docs/tables.md` (Several inlets and outlets, Changes weighted by amount). Choices made in the build, not by the user:

- **Only a named process takes lists**: `add('mix', [1, 2], 3)`; `add([1, 2], 3)` raises, since `q[2, 3]` names one stream. A state can't be both an inlet and an outlet, and a list can't repeat a state. A process whose streams don't fit isn't added. `processes.streams(pid)` gives `(inlets, outlets)` for any process; `state_ids` stays the single-stream pair, `None` otherwise.
- **Single-stream behaviour stays as feature 17 had it**: paths, `ProcessRow.begin`/`.end` and `plot_process` raise for several streams, with a message that says they're for one stream in and one out.
- **Which `Delta_` columns add over streams**: those of kinds in `_setup.EXTENSIVE_KINDS` (mass, amount, volume, energy and their rates, dry air and water); the others (`Delta_h`, `Delta_T`) stay empty for several streams.
- **The amount** is the first of m_a, m_w, m and N (as N·M, M from the state's M or its substance), or mdot_a, mdot_w and mdot, whose product with the value converts to the column's units. m_a and m_w come first because a plain kg times kJ/kg_a converts too (D19), which would weight humid air's h by its total mass.
- **Units**: new kinds `entropy` (kJ/K, J/K, Btu/°R) and `entropy rate` (kW/K, W/K, Btu/s/°R); rates of energy use the `heat transfer rate` kind (kW, Btu/s), as `Qdot` does.
- **`Delta_G` and `Delta_Gdot` use h − T s** for a state with no `g` of its own (user, 2026-12-23; built first without it, which left them empty wherever `g` isn't shown). T is converted to K first, so a table in °C works. `Delta_g` (D60) still needs the states' `g`.
- **Shown**: the changes (`Delta_U` …) once filled, as D60's are; the sums (`H_in`, `Hdot_out` …) once the notebook reads or sets one. Shown once filled, every cycle with mdot got Hdot_in and Hdot_out per process, mdot·h of each state.
- **Humid air fills them too** (user, 2026-12-23): `setup("humid air")` turns on D60's `differences`, so a humid-air mixing chamber (Ex14.6) gets `Hdot_in`, `Delta_Hdot` and `Delta_Sdot`, weighted by mdot_a. Built first with it off, as D60 left it. No humid-air notebook in the golden corpus uses the processes table yet, so none changed.
- **Golden corpus:** Exam 2 Fa21 (Geothermal), Ex11.4 and HW5.2, whose states have mdot, now show `Delta_Udot`, `Delta_Hdot`, `Delta_Sdot` (and `Delta_Vdot`, from mdot·v) in their processes tables; re-recorded with `update` (backup `golden-2026-12-23-d65-streams`). The other 235 match. With h − T s, the Geothermal exam and HW5.2 also show `Delta_Gdot`; re-recorded (backup `golden-2026-12-23-d65-gibbs`), the other 236 match. Ex0.3 uses `Delta_U` in `#=` lines only, unchanged.

**Built (2026-12-23): D66, with amounts changed from per kmol of fuel to absolute.** Asked whether a reacting process should store its amounts and Q per kmol of fuel (kmol_CO2/kmol_C3H8, kJ/kmol_C3H8, as decided) or for a basis of 1 kmol of fuel, the user answered that the library should be equally useful for arbitrary reactions, not only combustion (2026-12-23). A fuel basis has no meaning for N2 + 3 H2 → 2 NH3, and the tables' N and Q columns (kmol, kJ) can't hold per-fuel values without a basis in every column, so the build fills absolute amounts: each species' coefficient in kmol, as written, or scaled by `basis=Quantity(1, 'kg_C3H8')` (any species on one side, in kmol or kg). Q comes out in kJ; per kmol of fuel, or of any species, is a division the notebook writes, `Q['burner']/N['F']`, in kJ/kmol_C3H8. This replaces "Q and W in kJ/kmol_fuel" in the decision above. In `organization.py` (`ProcessTable._react`, `species_terms`, `species_sum`), `reactions.py` (`parse_groups`, `complete`) and `_showcalc/render.py`; tests in `tests/test_reacting_processes.py` (29); docs in `docs/tables.md` (Reactions). Other choices made in the build, not by the user:

- **Streams:** a side with one state takes all its terms; otherwise the terms or parenthesized groups go to the states one to one, in order, and a count that doesn't match raises, suggesting parentheses. `add('combustion', 1, 2, reaction=...)` is a closed tank.
- **Substances:** a state with no substance becomes the species (one) or `kj.Mixture(species=state)` (several), named `mix2` for a state whose ID can't be in a unit's name. A state with a substance keeps it if it's the same species or the same composition (a declared mixture, or the state's own species-row mixture); otherwise the reaction raises before filling anything. A pure substance's state now takes its own species row (`N['F', 'C3H8']`; D63 had refused any species of a pure substance).
- **N rows and N:** the reaction fills both; run again with another reaction, it removes the rows it filled before. `ProcessTable.reaction(pid)` and `ProcessRow.reaction` give the reaction.
- **Sums across a reaction** (`H_in`, `H_out`, `Delta_U`, `Delta_H`, `Delta_S`, `Delta_G` and rates) add N_i times each species' molar value: the state's `h_molar`, `s_molar` or `g_molar` row if it has one (a textbook table value a student enters, or `fix()`'s), else the species' ideal gas on the formation basis at the state's T, and its partial pressure y_i·p for s̄ and ḡ. ū_i is h̄_i − R̄T. Rates scale the amounts to the state's mdot (kg/s over Σ N_i M_i).
- **Per-amount `Delta_`** columns across a reaction stay empty where pint refuses the difference (kJ/kg_mix2 − kJ/kg_mix1); `Delta_T` and `Delta_p` are filled.
- **`%%showcalc`** writes `H_in['burner']` and `H_out['burner']` of a reacting process term by term, N_{i,state}·h̄_{i,state}, in parentheses so `H_out - H_in` subtracts every inlet term; the rates and the `Delta_` columns are written as entries.
- **Reactions:** groups in parentheses, `Reaction.reactants` and `.products` (lists of {substance: coefficient}); species still ideal gases with NASA fits (a liquid fuel or H2O(L) product raises, as for Kp). `complete(fuel, air=1)`: C→CO2, H→H2O, S→SO2, fuel N→N2, excess as O2, air as O2 + 3.76 N2; `air` below 1 raises; coefficients exact (a fraction where a decimal isn't, so the reaction balances); `.AF` in kg_a/kg_fuel from O2 + 3.76 N2's mass, `.theoretical_O2`.
- **A failed store** no longer leaves a state's inferred substance behind (found while building: `N['P'] = Quantity(25.8, 'kmol/kmol_C3H8')` raised but made P propane).
- **Golden corpus:** 238 of 238 match.

**Built (2026-12-23): D67's `kj.equilibrium`; the extent-of-reaction method waits for the solver (4).** The solver isn't built: only its syntax is reserved (D31–D33), so `K_p == …` with `Unknown("", bounds=(0, 1))` is shown, not solved, until feature 4 lands. Gibbs minimization is built, as decided, for any reaction (user, D66): `kilojoule/_gibbs.py` (the iteration, numbers only) and `reactions.equilibrium` (the tables), as `kj.equilibrium`; tests in `tests/test_equilibrium.py` (28); docs in `docs/tables.md` (Equilibrium). Choices made in the build, not by the user:

- **The iteration** is RP-1311's for an ideal-gas mixture at fixed T and p: Newton's method on the Lagrange conditions in ln n_j, equations (2.18), (2.24) and (2.26), with its step limits (3.1)–(3.3) and convergence tests (3.5) and (3.6a), starting from 0.1/(number of species) kmol of each. One test is added: every species' ln n_j settled within 1e-4, unless it's a trace (mole fraction below 1e-8) that its step keeps one. Without it, (3.5) passed a species near zero that should grow (found in the build, when a warm start left CO and OH at e^-700 kmol, giving the flame temperature with no dissociation); with the stricter test for every species, a cooled stoichiometric flame never converged, since its major species alone balance the elements and the traces' amounts are undetermined.
- **Given h** (CEA's "hp" problem), T is found by Brent's method on the equilibrium mixture's H, each step starting from the last composition, over the range every species' fits cover (298.15 to 6000 K for the neutral NASA gases). h is the whole mixture's, in kJ (`H_in['burner']`), or kJ/kg of the reactants' mass. So the adiabatic flame temperature doesn't need the solver, as **Dependencies** below had assumed.
- **Atoms:** from the reactant states' N rows, else a state's substance (pure, or a mixture's components, so air brings Ar and CO2) and its amount, N or else m; humid air raises (its composition depends on the state). With no `reactants=`, the state's own atoms: a reaction's products shift to equilibrium where they are.
- **Species:** every neutral NASA gas whose elements are all the reactants' (160 for C, H, O and N), one per NASA species; ions are left out. `species=[…]` lists them instead; a species with an element the reactants lack raises, as does an element no species has. At fixed T, a species whose fits don't cover T is left out.
- **What it fills:** the species with a mole fraction of at least `trace=5e-6` (CEA's default for the species it prints), largest first; the state's earlier N, y, m and mf species rows go; N is their sum; T and p are set. A state with no substance becomes `kj.Mixture(species=state)` (`mix2` for a number), one that is that mixture keeps it, any other substance raises. The traces left out hold about 2e-5 of the enthalpy: for methane with theoretical air, `H_out - H_in` is −1.4 kJ of −74 600 kJ after `h=H_in['burner']`.
- **A reaction run again** (`processes.add(..., reaction=...)`) now removes every species row of its states, not only those it filled, so rows `kj.equilibrium` added don't outlive it.
- **The result**, an `Equilibrium`, is shown by `%%showcalc` (a bare call) or at the end of a cell as Markdown: the problem (state, T, p, T or h given, the reactant states, the elements, the method with its citation) and a table of species, N and y. It holds every species, traces too: `.N`, `.y`, `.T`, `.p`, `.elements`, `.iterations`.
- **Sources:** `kj.Sources()` lists Gordon and McBride (1994), NASA RP-1311 (new in `_bibliography.py`, key `Gordon1994`), as a formula, and NASA's thermodynamic data.
- **`kj.reactions` and `kj.equilibrium`** load on first use (a module `__getattr__`), since `reactions` imports SciPy.
- **Checks:** O2 ⇌ 2 O, N2 + 3 H2 ⇌ 2 NH3 and the dissociation of methane's products at 2500 K agree with `reactions.Kp` to 1e-5 or better. Adiabatic flame temperatures with theoretical air as O2 + 3.76 N2 from 298.15 K and 1 atm: CH4 2224.0 K, C3H8 2264.6 K, H2 2378.4 K (CEA, with air's argon: about 2226, 2267 and 2383 K).
- **Golden corpus:** 235 of 235 match; full suite 2853 passed.

**Dependencies.** D19's rules (decided 2026-12-22), built first. The species table builds on Refactor C's per-state substance column; D65 changes feature 17 (several inlets, flow-weighted columns); real-fluid mixtures go through CoolProp; the extent method needs the solver (4); `kj.equilibrium`, the adiabatic flame temperature included, needs `_nasa` (11) only.

**Course notebooks affected:** Ex13.1–13.4, HW6 (mixtures); Ex14.6 and the HVAC notebooks with mixing (D65 only); Ex15.1–15.5, HW8, HW8C and the Final Exam Q3 combustion versions; Ex16.1–16.3 and HW9.

### 19. Sources used by a notebook

**Goal.** One call at the end of a notebook lists every source its solution used: the equations and correlations, the property data and the software, each with what it was used for. Asked for 2026-12-23.

**Today (before this).** Every source kiloJoule cites is a `Reference` in `_bibliography.py` (feature 11), property objects have `.source` and `.references`, and formulas cite theirs (D54). Nothing records which of them a notebook used, and realfluid cited only CoolProp's paper, not the equation of state behind each fluid.

**Design (decided 2026-12-23, D73–D76, the user's choices).**

```python
kj.Sources()                   # last cell: equations, properties, software
kj.Sources(software="all")     # also Pint, NumPy, SymPy, SciPy, pandas, Matplotlib
print(kj.Sources().bibtex())   # BibTeX, for a .bib file
```

- **Name (D73).** `kj.Sources()`, a class shown like `kj.Summary()`, matching the property objects' `.source`. Considered: `kj.Bibliography()` (formal for homework), `kj.References()` (differs from the module `kj.references` only by case), `kj.references.used()`.
- **By property evaluated (D74).** kiloJoule keeps a record as the notebook runs; `kj.setup()` clears it, so a notebook run from the top lists what that run used. Every property class built on `aliases.PropertyNames` has its property methods wrapped when the class is made, and answers `_sources_for(name)`. Only the outermost call counts: a Prandtl number records the sources of μ, c_p and k once each, not the calls inside it. A failed lookup records nothing, and recording never stops a calculation. CoolProp fluids cite the papers CoolProp implements, read from the `CoolPropBibTeXLibrary.bib` it ships: water's equation of state is Wagner and Pruß (2002), its viscosity Huber et al. (2009), which is listed only if a viscosity was evaluated. Considered: every source a substance has, once its object is made; and the library only (CoolProp, NASA Glenn), with no per-fluid papers.
- **Software (D75).** kiloJoule always, its entry read from `CITATION.cff` (key: surname and release year, `Maddox2026`), plus CoolProp and PYroMat when they supplied values, each with its version and the paper its authors ask users to cite. `software="all"` adds the stack that's loaded; `software=None` none. A PYroMat gas is listed under Software only, since PYroMat is the source kiloJoule reads. Considered: the numerical stack by default; no software by default.
- **Author–year, no markers (D76).** Entries are sorted by first author within each section and cited author–year, as the notes under `%%showcalc` lines already are. Considered: numbered [1] markers in `%%showcalc` linking to a numbered list, whose numbers would change as a notebook changes.
- **Formulas.** A formula called (`__call__`, `evaluate`, `balance`), in `%%showcalc` or not, or shown by a `#= formulas.NAME` line, cites every source in `formula.citations`, a course set's included (D54). Displaying or searching formulas cites nothing.
- **Sections.** "Equations and correlations", "Properties", "Software", each left out when empty. Markdown in a notebook (publication in italics, links live, text escaped), `str()` as plain text, `.bibtex()`, `.references`.

**Done (2026-12-23).** `kilojoule/_sources.py` (the record, `Sources`, a small BibTeX reader for CoolProp's library), `_sources_for` in realfluid, idealgas, humidair, solid and the native liquids, the wrapper in `aliases._record_sources`, and the guide [sources.md](sources.md). `realfluid.Properties(...).references` and `.source` now include the fluid's own papers. Software references added to `_bibliography.py`: kiloJoule, Pint, NumPy, SymPy, SciPy, pandas and Matplotlib; a long author list ends in "et al." (BibTeX "and others"). Tests: `tests/test_sources.py` (22).

- The wrapper is one more frame between a notebook and a property method, so a warning from inside one must find the notebook's line with `skip_file_prefixes`, not `stacklevel` (humid air's `h_w` deprecation changed to it). `__init__` isn't wrapped: building an object calls no property methods today.
- **Humid air's μ and k (checked 2026-12-23).** CoolProp's HAPropsSI (`HumidAirProp.cpp`, `Viscosity()` and `Conductivity()`) mixes dry air (CoolProp's Air: Lemmon-IJT-2004) and water vapor (CoolProp's Water: Huber-JPCRD-2009, Huber-JPCRD-2012) by Wilke's rule, with the same interaction factors for conductivity, as in Tsilingiris (2008). Its source comment cites Tsilingiris as 2009, pp. 1098-1010; Crossref has 2008, 49(5), 1098-1110. Neither paper is in CoolProp's bibliography, so both are in `_bibliography.py` (`Tsilingiris2008`, `Wilke1950`). A reconstruction matches HAPropsSI exactly. HAPropsSI evaluates the water vapor's μ and k as saturated vapor at the total pressure (`PQ_INPUTS`, Q = 1), so at 1 atm always at 100 °C; with the vapor at T and its partial pressure instead, the mixture's μ and k change by 0.1 to 0.9% up to 40 °C and 2 to 3% for saturated air at 60 to 90 °C. kiloJoule keeps CoolProp's values (matching `HAPropsSI` matters more than 3%), and the note on `Tsilingiris2008` says so. `nu` cites the μ sources and RP-1485 (the density). Humid air's other properties cite ASHRAE RP-1485 (Herrmann et al. 2009).
- **Still open.** A value copied by hand from a table isn't recorded; a `kj.cite(...)` for those could come later. A Zenodo DOI for each release, if the user wants one, would go in `CITATION.cff`'s `doi`.
- **Used, or only in the states table (decided 2026-12-23: D77, D78; built the same day).** `states.fix()` looks up every column the table shows, so most of what it records was never used. Now each value it stores keeps its sources with it (`_sources.capturing`, `pending`: an attribute on the stored Quantity), and they're recorded only when the value is used (`_sources.used`). What's still pending on a value the table still holds is listed on a second line, "States table only", in the same entry (D77; considered: a separate section, and leaving them out unless `table=True`); a detail used for one state isn't "only" for another. Used (D78) is: read by the notebook's code (`Column.__getitem__`, `states[2, 'h']`, iterating a column or a `ColumnRange`, a `Delta_` entry's two states), or drawn on a property diagram (`plot_state`, `plot_process`: the axes). `_sources.from_notebook()` tells the notebook's code from kiloJoule's by the calling frame's file: in the package, or code kiloJoule compiled and ran itself (a table's LaTeX), isn't the notebook's; `<showcalc>` and cells are. Considered: `%%showcalc` reads only; reads without diagrams. A value replaced is a new object, so its old sources drop out without bookkeeping. `fix()` asking for a constant (`getattr(water, "M")` to see whether it's a method) records nothing. Cost: a read of a value without sources, 0.4 to 0.6 µs (it checks the value's `__dict__`, since pint's lookup of a missing attribute takes 2 µs). Tests: 8 more in `tests/test_sources.py`.
- **`CITATION.cff` (2026-12-23, the user's request).** At the repository's root, where GitHub ("Cite this repository") and Zenodo look for it: title, author, version and `date-released` of the latest release (0.6.1, 2026-12-14), license, repository, keywords; valid against schema 1.2.0 (`cffconvert --validate`). A comment notes the first release, 0.1.0 on 2021-01-23, since CFF has no field for it. `setup.py` (a `build_py` step, the only build setting pyproject.toml can't hold) copies it into the package; `kilojoule/_citation.py` reads the package's copy, else the repository's, with a small reader for the YAML a CFF file uses (checked against PyYAML in the tests), and gives kiloJoule's `Reference`. Checked: the sdist and the wheel `uv build` makes both carry it, and an unpacked wheel reads its own copy. With each release, `version` and `date-released` are updated by hand. Tests: `tests/test_citation.py` (6).

### 20. Student versions, worksheets and hand work

**Goal.** Make everything students get from the solution notebook, on this machine, with no upload to CoCalc: the student notebook, a printed or digital worksheet with the problem statement and a work page for each part, and, at grading time, each student's hand work placed part by part beside their notebook's code. What the student version leaves out should be visible while the solution is being written. Asked for 2026-12-23.

**Today (surveyed 2026-12-23).**

- **Student copies are made by CoCalc** when an assignment is handed out, from nbgrader cell metadata set in CoCalc's toolbar. 179 solution notebooks carry it (ME321 109, ME330 62, ME325 8): 1,044 cells marked `remove`, 100 `grade` + `locked` check cells, 240 `locked`, 17 cells with `BEGIN HIDDEN TESTS`, one `solution`. `remove` isn't in standard nbgrader's metadata, so standard nbgrader would leave those cells in. VS Code doesn't show cell metadata at all. The CoCalc copy deletes the `remove` cells and clears outputs. It writes locked and graded cells with `editable: false` and `deletable: false` and keeps their nbgrader metadata (285 cells), and drops the metadata from the rest. The course folders hold 151 CoCalc copies (`student/`).
- **Other notebooks use their own conventions.** ME321 Fa26 Exam 1 P1 marks its solution cells with an `#instructor` comment line. ME325's exams and examples and all of ME590 have no marks. Scaffold cells (`# Wdot_T = ...`) are written by hand beside each solution cell and are commented out.
- **The printed problem is a separate `.tex` file** (`engrpaper.sty`, `\problemstatementgivenfind{…}{…}`, then `\extrapage`s), copied by hand from the notebook. The two drift apart: part (b) of Fa26 Exam 1 P1 has a ΔT_air = 10 °C condition in the LaTeX that the notebook lacks. An exam's `.tex` includes each problem's PDF.
- **Grading packets** (`build_grading_packets`) put a student's paper pages for a problem before their notebook PDF for it. How many pages each problem takes on paper is typed into the driver notebook (`number_of_paper_pages`).
- **local-canvas** (August 2026) reaches the same goal from the other direction: a `*.problem.md` source with parts and answer variables (`{.solution kind=kilojoule vars="X[1] X[2]"}`) produces the LaTeX, the instructor and student notebooks and the rubrics. `ME321/bin/remove_solutions_from_ipynb.py` is a start on deleting `remove` cells.

**Proposal (D80–D93; D82, D84, D85, D91 and D92 decided by the user 2026-12-23, the rest open).**

#### The solution notebook is the source (D80)

The student notebook, the worksheet and the rubric are all generated from the solution notebook, as the rubric already is, so nothing is copied by hand. local-canvas's `lc course assignment build` would call these exporters instead of its own emitters. Its `problem.md` format would be retired, or kept only for courses that don't use kiloJoule.

#### Marking what students get (D81–D83; D82 decided 2026-12-23)

**Removed by default (D82, the user's decision).** A cell is in the student version only if it's part of the problem statement or marked to be kept. The instructor marks what students *keep*, not what they lose, so a new solution cell can't leak by being left unmarked.

```python
%%showcalc
#[student]
T[1] = Quantity(600, 'degC')
p[1] = Quantity(3000, 'kPa')
kj.states.fix(1, water, T, p)
```

```python
import kilojoule as kj                        #[student]
from kilojoule.symbols import *               #[student]
kj.setup("thermo", profile="me321")           #[student]
kj.set_latex({'Xdot_des': r'\dot{X}_\mathrm{des}'})   # instructor only: not marked
```

```markdown
<!--[student locked]-->
Use the property values in the table; don't look them up again.
```

- **Kept without a mark: the problem statement.** The title (the first heading), the Markdown cells of the Given and Find sections, and each part's heading cell (`### (a) Determine …`), which holds the question. Everything else is removed: all code cells, the Solution heading, and Markdown discussion.
- **The marker (D81).** `#[student]` alone on a code cell's first line (after a `%%` magic line) keeps the whole cell, and `<!--[student]-->` keeps a Markdown cell. At the end of a statement, `#[student]` keeps only that statement, so a cell that mixes student and instructor lines needs no split: its student copy holds the marked statements. There are no begin/end regions. `locked` adds a lock (D87): `#[student locked]`.
- **Seen in the notebook.** The marker is in the source, where VS Code shows it. Beyond that, showcalc draws a kept cell's output with a margin rule and a "student" label, a new role in [Styles by role](styles.md), and the solution's PDF leaves the label out.
- **nbgrader metadata is converted, not read (D83).** It marks the opposite way (what to remove), so reading it would mean two rules. A `kilojoule.migrate` rule converts it in each course's notebook pass: a cell without `remove` gets `#[student]` (`#[student locked]` if it's `locked` or `grade`), unless it's part of the statement, and the metadata is dropped. The 17 cells with hidden tests and the one `solution` cell are converted by hand in the pass. The export refuses a notebook that still has nbgrader metadata and points to the migrate rule.
- **Every export reports** what it kept and why (statement, cell marker, statement marker). It warns about a kept cell that holds a rubric item, a `find` marker or a `store_solutions` call, which would give the answer away.
- **Kept cells are cleaned.** Rubric markers, `#[student]` markers and hidden `<!--[…]-->` comments are stripped from every cell students get. This removes the risk the note in [rubrics.md](rubrics.md#markdown-cells) warns about.

#### Answers and scaffolds (D84–D86)

A part's answers are marked where they're calculated: `find`, a new rubric-marker option, on the line (`#[5 find]`, or `#[find]` with no rubric item). The word matches the problem's Find list (D84, the user's choice; considered: `answer`). In the student copy, each part's first removed cell is replaced by a scaffold:

```python
%%showcalc
Wdot_T = ...   # [MW]
```

- **The target is written as in the solution (D84):** `Wdot_T`, `T[2]`, `states[3, 'h']`. Its units are those of the value when the solution ran, saved in the cell's output metadata as the rubric data is, and written as a unit comment. A part with several answers gets one line for each, in order. A part that already has a kept cell assigning the answer gets no generated scaffold. Answers are filed under parts by the rubric's rules (the latest part heading, or `@c`).
- **A placeholder in showcalc (D85, decided by the user 2026-12-23).** `x = ...` assigns `Ellipsis` in plain Python, which is valid (guideline 1). In `%%showcalc` it would be a placeholder: shown as the target with a highlighted "?" in its units, listed in the cell's summary as still to do, and bound to nothing, as unknowns aren't (guideline 3). A later cell or a `kj.Summary()` that uses it sees an unknown. With this, scaffolds no longer need to be commented out.
- **Check cells (D86, built 2026-12-25 as feature 23's step 5).** Homework hashed answers with `store_solutions` in removed cells and checked them with `kj.check_solutions` in kept ones, both written by hand. The build now writes both: the hash file from the `find` answers (D137), and a locked check cell after each part's scaffold (feature 23, step 5).

#### The student notebook

```python
from kilojoule.assignments import export_student
export_student()                    # this notebook → student/<name>.ipynb
```

```
kilojoule assignments student "ME325 HW1.ipynb" --run
kilojoule assignments student Homework/ --run       # every solution notebook under a folder
```

- Keeps the statement and the marked cells and statements, cleans them, inserts scaffolds, clears outputs and execution counts, and copies only the attachments and linked figures that kept cells use.
- **Locks (D87).** The statement's cells and cells marked `locked` are written with `editable: false` and `deletable: false`, as CoCalc writes its locked cells, and Jupyter, JupyterLab and CoCalc honor it (VS Code doesn't). No nbgrader metadata is written. Considered: writing nbgrader metadata on locked cells, as CoCalc does, which only matters if nbgrader's autograder is used.
- The copy records its source and that file's hash (`metadata.kilojoule.generated_from`). Like `export_rubric()`, it won't replace a copy that was edited by hand unless `overwrite=True`.
- `--run` runs the copy from the top (nbclient, which nbconvert already brings). It must run without errors, with the placeholders as unknowns.
- **Checked against CoCalc.** The 151 CoCalc copies are the expected output for the notebooks they came from, apart from the intended differences (scaffolds, locks, cleaned markers), and become a test. It runs on each notebook after the migrate rule has converted its metadata, so it also tests the rule.

#### The worksheet (D88–D90)

```python
from kilojoule.assignments import export_worksheet
export_worksheet(pdf=True)          # → <name>-Worksheet.tex, .pdf and .json
```

- **Contents (D88).** The title (the first heading); the Given section's Markdown, with its figures (`<img>`/`<figure>` as well as Markdown images) and tables; the outputs of the Given section's kept code cells, such as the states table, as LaTeX, without their code; the Find list (the Find section, else the parts' headings). Then the work pages. It's built with pandoc (already required for rubrics) and a LaTeX template that ships with kiloJoule.
- **The course's look comes from its profile.** `kilojoule.toml` can name a class or style (`engrpaper.sty` for ME321) and its course fields (`\courseinfo`). A problem's worksheet holds no number, course or term, as a problem's rubric doesn't. The assignment adds those.
- **Hand layout when needed.** A raw cell with format `text/latex` in the Given section replaces the generated Given in the PDF (a `wrapfigure`, say), and is never shown in the notebook.
- **Work pages (D89).** Each part starts a page headed by its label, question and points, on the course's work-paper background. At the bottom is an answer line for each of its `find` targets: `\dot{W}_T = \underline{\qquad\qquad}\ \mathrm{MW}`. One page for each part by default; `pages=2` or `space=1/2` in the part heading's marker (`<!--[20 pages=2]-->`) changes it, and parts of half a page share one.
- **A page map (D90).** `<name>-Worksheet.json` lists each page's problem, part and page within the part. Every page has a footer ("P1 (a) 1/2") and a PDF page label. The map replaces `number_of_paper_pages`, and it's what lets hand work be split by part. QR codes, for scans that come back out of order, could come later.

#### An assignment from its problems (D91, decided 2026-12-23)

The assignment file that lists problem rubrics today would list problem notebooks, and one call would build the whole assignment from it: the student notebooks, the worksheet (a cover page with the text below the front matter, the problems numbered, appendix PDFs after them), the combined page map and the rubric. This breaks the rubric's `rubrics:` list, which becomes `problems:`, with each rubric found beside its notebook (the user accepted the break). Existing assignment files are converted when this is built. A problem without a notebook can still be listed by its hand-written rubric.

```markdown
---
title: ME321 - Fall 2026 - Exam 1
author: student_name
problems:
  - ME321-26Fa-Exam1-P1/ME321-Fa26-Exam1-P1.ipynb
  - ME321-26Fa-Exam1-P2/ME321-Fa26-Exam1-P2.ipynb
appendix:
  - ../ME321-Exam1-Resources.pdf
---

Instructions for the cover page.
```

```
kilojoule assignments build ME321-26Fa-Exam1.md
```

#### Hand work beside the code (D92, decided 2026-12-23)

**Combined when the notebook is exported (the user's decision):** `export_pdf` and `export_html` take the hand work and place each part's pages just before that part's heading, so (a)'s hand work is followed by (a)'s code, then (b)'s hand work.

```python
from kilojoule.export import export_html, export_pdf
export_pdf(handwork="HW3-Worksheet-annotated.pdf")     # a student, before submitting
export_html(handwork="HW3-Worksheet-scan.pdf")
```

- **The page map finds each part's pages.** The hand-work PDF is the worksheet, annotated on a tablet or printed and scanned, so its pages are the map's. One with a different page count is added at the start, whole, with a warning. Pages before the first part (the statement) go first.
- **In the PDF,** the LaTeX that `export_pdf` writes gets `\includepdf` of the part's pages before each part heading (pdfpages, already in TeX Live), so nothing is split afterwards and the PDF's bookmarks list each part's hand work and code.
- **In the HTML,** each page is placed as an image before the heading. Turning PDF pages into images needs a renderer: `pypdfium2` as an optional extra (`kilojoule[grading]`, beside pypdf), or poppler's `pdftoppm` when it's installed.
- **For grading,** the instructor's tools call the same combination for each student, from the notebook and the scan of their paper pages. `build_grading_packets` then takes each student's combined PDF as one piece and lists its parts on the contents page, from the bookmarks. This replaces its separate Paper and Code sections.
- **Considered:** image cells in the notebook (photos make notebooks large, and students would have to place them), and combining only in the grading packets (students couldn't submit one combined file).

#### Name (D93)

A new module, `kilojoule.assignments` (`export_student`, `export_worksheet`, `build_assignment`), with `kilojoule assignments`. The grading tools stay in `kilojoule.rubric`. Considered: adding these to `kilojoule.export`, which is about the solution's own HTML and PDF, and to `kilojoule.rubric`.

#### Step 1, done 2026-12-23: the student export

`kilojoule/assignments/` (`export_student`, `student_notebook`, `statement_cells`, `run_notebook`, `kilojoule assignments student`), the `student` and `locked` marker words in `rubric/_markers.py`, the `nbgrader` rule in `kilojoule/migrate.py`, and the guide [assignments.md](assignments.md). D81, D83, D87 and D93 are built as proposed, open to change.

- **The statement rule** keeps the title cell, the Markdown cells of `Given`, `Find` and `Problem Statement` sections (to the next heading at their level or above), and cells starting with a part heading or a `Question N`/`Problem N` heading. Question headings were added for homework, whose problems are `## Question 1` cells with the statement in them.
- **Kept code** keeps display-only markers and the display options of a rubric marker (`#[3 box]` becomes `#[box]`), with a warning for each rubric item. Statement-level markers keep the plain comment lines directly above the statement, and one blank line where the solution had any between kept statements.
- **Files**: figures and links kept Markdown cells show, `.solution_hashes` when kept code calls `check_solutions`, and `include=`. The `student` folder is self-contained, ready to hand out.
- **Replacing**: `metadata.kilojoule` records `generated_by`, the solution's name and SHA-256, and `cells_sha256`, a fingerprint of the student version's cell types and sources; a file without them (CoCalc's copies) or with a changed fingerprint isn't replaced without `overwrite=True`. Written in the solution's JSON style (`migrate._style`), cell keys sorted as Jupyter writes them.
- **`--run`** uses nbclient in a temporary copy of the student folder, going on past errors. `name_and_date()` refusing `Name = 'Jane Doe'` is expected and doesn't fail the run. ME325 HW1, migrated and exported in a scratch copy: 18 of 25 cells kept, runs clean apart from that.
- **The `nbgrader` rule** marks every cell CoCalc kept that isn't part of the statement (`locked` for locked and graded cells); a hidden-test cell gets a trailing `#[student locked]` on each statement outside the region; a statement cell marked `remove`, an nbgrader `solution` cell beyond the stub and a kept raw cell are left with their metadata, as problems. It runs even when the template rule gives up on a notebook. Dropping metadata means the file is rewritten whole, in its own JSON style.
- **Checked against CoCalc (2026-12-23):** for the 137 solutions with nbgrader metadata and a copy, the rule plus the export keep the same cells as the copy in 93. In the other 43, the differences are cells added, retagged or edited after the copy was made (71 untagged cells the copies lack, 18 copy cells no longer in the solution), plus cells the comparison couldn't match after CoCalc stripped hidden tests. ME321 Fa22 Exam 1 Q3 has part headings (d) and (e) marked `remove`, left for hand conversion. Of 1,339 kept cells in notebooks with as many cells as their copy, 1,240 have the same text; the other 99 are solutions and copies edited apart (the 9 multi-template notebooks' copies were migrated to `kj.`, their solutions not). No difference came from the cleaning. The script is a one-off, not a test: the copies are stale in places.
- **Not converted yet.** No course notebook has been migrated or exported for real; that happens in each course's notebook pass (step 6), starting with ME325's homework for the spring. ME325's examples and exams and ME590's notebooks have no nbgrader metadata and need their `#[student]` marks by hand.
- **Not built:** showcalc's "student" label on kept cells' output (D81). The marker in the source already shows which cells are kept, and the export's report lists them; the label waits until the user asks for it.
- Tests: `tests/test_assignments.py` (26).

#### Step 2, done 2026-12-23: `find`, the placeholder and scaffolds

`find` in `rubric/_markers.py` (`Marker.find`, `DisplayOptions.find`), the placeholder in `_showcalc/unknowns.py` (`Session.make_placeholder`, entries of kind `placeholder`) and `display.py`, and the scaffolds in `assignments/_student.py`. D84 and D85 are built as decided.

- **`find`** is a word of its own, like `student`: first in a marker (`#[find]`) or after a rubric item's tokens (`#[5 find @b]`). It isn't a display option, so the rubric doesn't warn about it in a plain code cell. It attaches to a statement as display options do; on a `#=` line or a loop in a body it's a marker problem.
- **What showcalc saves.** After a statement marked `find` runs, each target (tuples unpacked) and the units of its value go into the cell's output metadata beside the rubric data: `metadata.kilojoule.find = [{"target": "Wdot_T", "units": "kJ/s", "line": 3}]`. Units are pint's compact form in ASCII (`kJ/kg`, `degC` for a temperature shown in °C, `""` dimensionless), `None` for a value that isn't a quantity. A statement that assigns nothing is warned about.
- **The placeholder.** `x = ...` (any targets that are names or table entries) makes each target an unknown of kind `placeholder`: shown as the target equal to a highlighted ? with its units, and listed as "still to do" in the cell's unknowns (or "still to do, in an earlier cell" where a later cell uses it). Its units come from a unit comment ending the line (`# [MW]`, `# []`), which then isn't shown, else from its column or name; a unit comment pint can't read is warned about and ignored. It makes no equation for the solver, and isn't drawn again once solved. `--strict` and plain cells bind `Ellipsis`.
- **Scaffolds.** The export finds the targets of `find` statements by reading the code, and their units in the saved outputs; an answer with none saved gets no unit comment, with a warning. Answers are grouped by part: the latest part heading, reset at a question heading, or `@c` when part (c) has a heading in the same question (else a warning). Answers before any part heading are a group starting at the last statement cell before them. Each group's cell goes in place of its first removed **code** cell (a removed Markdown cell, such as discussion, isn't replaced), or after its last kept cell. Targets assigned by kept code are left out, target by target. Unit comments are lined up. A scaffold has an id (`find-a`) when the solution's cells have ids.
- **`student_notebook()`** returns a `StudentVersion` (a named tuple, now with `scaffolds`), and the report lists each scaffold.
- **End to end (scratch notebook):** a turbine solution with `#[5 find]` and `#[find]` run in the notebook kernel saved `Wdot_T` in kJ/s and `T[2]` in degC; the export put `Wdot_T = ...   # [kJ/s]` in part (a) and `T[2] = ...   # [degC]` in part (b), and `--run` gave no errors.
- Tests: `tests/test_assignments.py` (36), `tests/test_unknowns.py` (7 new).

#### Step 3, done 2026-12-23: the worksheet and its page map

`kilojoule/assignments/_worksheet.py` (`export_worksheet`, `worksheet_content`, `worksheet_latex`, `kilojoule assignments worksheet`), the layout `kilojoule/assignments/latex/kjworksheet.sty`, and `pages=` in `rubric/_markers.py`. D88–D90 are built as proposed, open to change.

- **How it's made.** The statement's pieces are Markdown converted by pandoc one at a time (`markdown+tex_math_dollars+raw_tex+raw_attribute-implicit_figures`, so no floats), then put into a `.tex` that only calls the layout's commands (`\kjstatement`, `\kjworkpage`, `\kjanswer`, `\kjpagelabel`), compiled twice with `TEXINPUTS` pointing at kiloJoule's `latex` folder, so nothing is copied beside the notebook but the outputs. pandoc's `longtable`s become `tabular`s (a statement on engineering paper is a box) and its `\pandocbounded` images are capped at a third of the page.
- **The Given**: the title cell's text below its heading, the Given (or Problem Statement) section's Markdown, and the saved outputs of its kept code cells: LaTeX and Markdown as they are (a calculation's `align`s unnumbered and merged into one), HTML tables and figures through `_pdf_export`'s converters, images embedded. Attachments and data-URI images go to `<name>-Worksheet-files/`. A raw `text/latex` cell in the section replaces all of it.
- **Parts** come from the part headings, by question (a title or `Question N` heading starts one); points from the rubric's reading of the notebook (`build_rubric`); answers from the student version's scaffolds, so they're the same targets and units, and the ones kept code already assigns get no line. Answers before any part, or a question without parts, get a `Work` page.
- **Style from the profile.** `[profiles.<name>.worksheet]` with `style` (a package loaded before the layout) and `preamble`; `setup()` accepts and ignores the table. The profile is found from the notebook's `setup(..., profile=...)` call, read from its code. With `engrpaper` loaded, `kjworksheet.sty` uses its `\problemstatementgivenfind`, `\probleminfo[title=…]` and center footer, and puts the work pages' boxes on white over the grid.
- **The page map** counted the statement's pages from the LaTeX log ("Output written on … (N pages)"), less the work pages; step 4 replaced that with the labels LaTeX writes as each page goes out. PDF page labels come from hyperref (`pdfpagelabels`, `hypertexnames=false`) with `\thepage` set to the label.
- **Checked:** a scratch turbine notebook in the default layout, a scratch ME321-style notebook with a figure, a states table, `pages=2` and an `engrpaper` profile, and a scratch copy of ME321 Fa26 Exam 1 P1 (its states-table cell isn't marked `#[student]` yet, so the table isn't in the Given; that's the notebook pass's).
- **Not built:** `space=1/2` (parts sharing a page), QR codes, and the problem number, course and term, which the assignment adds (step 4).
- Tests: `tests/test_worksheet.py` (13).

#### Step 4, done 2026-12-23: the assignment file and `build` (D91)

`kilojoule/assignments/_assignment.py` (`build_assignment`, `kilojoule assignments build`), `problems:` in `rubric/_render.py` (`problem_entries`, `rubric_for`, `problem_rubrics`, `is_assignment`), and the cover, problem and appendix commands in `kjworksheet.sty`. D91 is built as decided. Documented in [assignments.md](assignments.md#an-assignment) and [rubrics.md](rubrics.md#assignment-rubric).

- **`problems:` replaces `rubrics:`.** An entry is a notebook, whose rubric is `<notebook>-Rubric.md` beside it, or a hand-written rubric. A file with `rubrics:` gets a `ValueError` saying how to convert it; nothing reads the old key. `combine_rubrics`, `render_rubric`, the score sheet and `fill` all go through `problem_entries`. A notebook whose rubric hasn't been exported is a `FileNotFoundError` naming `export_rubric()` and `build`. The combined rubric drops `problems`, `appendix` and `profile` from its front matter.
- **Converted:** ME321 Fa26 Final Exam's assignment file, the only one in `Courses/` with `rubrics:` (its body is still the placeholder text, which now also prints on the cover).
- **What `build` writes.** For each notebook: the student version (`export_student`) and the rubric (`write_rubric`; one kiloJoule didn't write, or with scores typed in, is kept with a warning unless `overwrite`). Beside the file, named after it less `-Rubric`: one worksheet (cover, each problem's statement and work pages, appendix PDFs through pdfpages), its page map, and the rubric PDF (`render_rubric`). `run=True` runs each student version.
- **The cover**: title, date, a name line, the file's body (pandoc), and a table of the problems' points with the total, from the combined rubric's score rows (so hand-written rubrics count too). The body is the rubric's preface as well, as before; a note in the guide says to keep grading notes out of it. *Open:* a separate cover text (a front-matter key, or a marked section) if the two need to differ.
- **Numbering**: `\kjproblem{n}{title}` starts each problem's pages (a `\clearpage` first, so the previous page keeps its header). Plain layout: "Problem n: title" as the statement's heading. `engrpaper`: `\probleminfo[number=n, title=…]`, so the course preamble's header format shows it. Labels get a `P{n} ` prefix.
- **Cover and appendix under `engrpaper`**: in a group, the grid's background is switched off and the left header and footer emptied (the cover keeps the course id and its `Cover` label); appendix pages also lose the foreground, so they're as the PDF has them, labeled `Appendix` (`Appendix k` with several) in the PDF's page labels only.
- **The page map from LaTeX itself.** `kjworksheet.sty` writes each page's label to `\jobname.pages` in a `shipout/before` hook; `page_map` turns the labels into entries with `kind` (`cover`, `statement`, `work`, `appendix`), `problem`, `question`, `part` and `of`, using what each label stands for (`page_info`). This replaced step 3's page count from the log in `export_worksheet` too. A work label on more than one page (a question that doesn't fit) or a statement over a page is warned about. Without a PDF (`--no-pdf`) the map is predicted: one page a statement, appendix pages counted with pypdf if it's installed.
- **Figures in subfolders**: a problem's relative image paths (Markdown, `<img>`, `<figure>`) are made relative to the worksheet's folder, since problems sit in their own folders.
- **A PDF the driver can't read** (pypdf's blank pages crash xdvipdfmx) leaves no PDF; `compile_worksheet` now says so and keeps the log, rather than returning a stale or missing file.
- **Checked:** a scratch two-problem assignment (the ME321-style notebook with a figure, states table and `pages=2`, plus the turbine notebook) with an appendix, in the `engrpaper` profile and the plain layout: labels `Cover`, `P1 Statement` … `P2 (b)`, `Appendix`; the figure from `P1/attachments/` found.
- **Not built:** QR codes; a problem's points on its statement page (they're on the cover and each part).
- Tests: `tests/test_assignment_build.py` (7), `tests/test_rubric.py` (2 new).

#### Step 5, done 2026-12-23: hand work in exports (D92)

`kilojoule/assignments/_handwork.py` (`place_handwork`, `find_page_map`, `latex_with_handwork`, `html_cells`, `page_images`), `handwork=` and `page_map=` on `export_pdf` and `export_html`, `combine_handwork` and `build_grading_packets(combined=…)` in `rubric/_packets.py`. D92 is built as decided. Documented in [assignments.md](assignments.md#hand-work) and [rubrics.md](rubrics.md#grading-a-class).

- **The map travels with the student version.** `export_student` puts `metadata.kilojoule.worksheet = {"file", "problem", "pages"}` in it, from `<name>-Worksheet.json` beside the solution, or from `build`, which now writes the worksheet before the student versions so they carry the assignment's map with their problem number. The fingerprint covers cells only, so this doesn't count as an edit. `export_worksheet` warns when the student version beside it carries another map (not for an assignment's). Without metadata, the map is looked for beside the notebook, then as an assignment's `*-Worksheet.json` listing it, in its folder or the two above.
- **Matching**: page labels first (any order, pages missing: the k-th page with a label is the map's k-th), then position (the map's count, or less a trailing appendix, for a scan handed in without it), else the whole PDF at the start with a warning. pypdf reports an unlabeled PDF's labels as `1`, `2`, …, which never match the map's.
- **Placing**: statement pages, and the cover for problem 1 (or a single problem), at the start; work pages before their part's heading, found as the worksheet finds parts (by question); a `Work` page before its question heading; appendix pages and other problems' pages left out. A page for a part with no heading goes at the start, with a warning.
- **PDF**: a Markdown cell holding a placeholder line goes before each block's cell (raw cells don't survive `ClearMetadataPreprocessor`); in nbconvert's `.tex` (which indents it) each placeholder becomes `\includepdf` of the block's pages from a copy of the hand-work PDF in the build folder, with `\pdfbookmark` at the heading's level on the first page. pdfpages' `addtotoc` was tried first: its page is the included PDF's own page number, and it steps the section counters, which renumbered the notebook's headings. pdfpages is loaded before hyperref. Placeholder cells get an id in nbformat 4.5 notebooks.
- **HTML**: a Markdown cell with each page as a JPEG data URI (about 300 KB a page at 110 dpi), by pypdfium2 if installed, else `pdftoppm` with `-png` (TeX Live's is xpdf's, without `-singlefile` and naming files differently), converted to JPEG with Pillow. `export_html`'s copy-or-not condition became one flag.
- **Only the writing** (D222, built 2026-12-27, `kilojoule/assignments/_ink.py`): a page is compared with the worksheet's own, both as pictures at 100 dpi, and what isn't printed there was written. Writing less than 40 pt apart is one piece; a printed row it touches is kept whole. A scan is lined up first: a search over turns, sizes and shifts on small pictures, then a least-squares fit to how far off each 1.1 in tile is, within 0.1 pixel on made-up scans turned up to 2.6 degrees and scaled 94% to 101%. The background is removed by leaving out the page's own content when the ink is in annotations (it stays sharp), else from a 200 dpi picture. Not yet: removing it from scans, whose limits need real pages, with light pencil among them.
- **Grading**: `combine_handwork(students, problems, notebook=, handwork=, output=)` runs `export_pdf(handwork=…)` for each, collecting the placement warnings. `build_grading_packets(combined=…)` takes each combined PDF as one piece; the contents list its parts from the bookmarks (`Hand work…`, a part label, and `Notebook` where the notebook's first heading is), the layout allowing a different number of lines per student. `paper=`/`code=` stay for exams without worksheets; `combined` with either is an error.
- **Checked:** the scratch assignment from step 4: the worksheet itself as hand work (labels), and a scan copy without labels or appendix through `combine_handwork`, for the solution and student notebooks of both problems; bookmarks, numbering ("1.3.1 (a)") and page order checked; HTML with 3 images; packets for two students with one missing PDF.
- **Not built:** QR codes (scans out of order without labels still need the right order); `pypdfium2` isn't in an extra yet (pdftoppm covers it here). *Follow-up suggested by the formula-library session:* the nbgrader migrate rule marks an untagged cell `#[student]`, so a new answers cell left unmarked in a notebook that still has nbgrader metadata would be kept at migration; a warning for untagged solution-looking cells (a `#[find]`, showcalc assignments) would catch it.
- Tests: `tests/test_handwork.py` (12).

#### Step 6, started 2026-12-23: the notebook passes

ME325's eight homework solutions with nbgrader metadata (HW1, HW3.1, HW3.2-C, HW3.3-C, HW4.2C, HW7.1-C, HW7.2-C, HW8-C) are done: migrated (`#[student]` marks, no nbgrader metadata left), solution hashes regenerated from a scratch run, and their `student/` copies rewritten by `export_student(overwrite=True)`; each runs clean. Their placeholders were written by hand in kept prompt cells by the formula-library session, with `#[find]` on the answers, so no scaffold cells are added. Details, and the backup, in the spring plan note (`kilojoule/Notebook pass - Spring 2027.md`, outside the repo).

- `--run` now counts an export cell's "Could not determine the current notebook's filename" as expected (`RunError.why_expected`), as it does the Name placeholder.
- **Every example, homework and exam gets a student version and a worksheet** (the user, 2026-12-23). The eight homework solutions have worksheets beside them, and their student versions carry the page maps, with the worksheet PDF copied into `student/`. HW7.1-C, HW7.2-C and HW8-C got `#[find]` on their answers and `x = ...  # [units]` placeholders in place of commented ones, outputs refreshed from a scratch run. HW5.2C is a plain numpy student template, not a kiloJoule solution, and HW4.1's folder is empty: both are left out.
- What homework needed, built along the way:
  - a statement headed **Problem** from the question cells (and kept Markdown before the first part) when there's no Given section; a heading alone (`### Summary of Results`) is left out; no Find heading when there's nothing to list;
  - page labels by the question's own number (`## Question 3` gives `Q3 Work`);
  - answer lines for answers whose placeholders sit in kept cells (`answer_groups`), not only for scaffolds;
  - lists right after a paragraph, as Jupyter shows them (pandoc's `lists_without_preceding_blankline`); μ for a micro prefix (`um`) and ° for `delta_degC` in answer units, and `_units_text` writes `delta_degC` rather than `Δ°C`;
  - `find` on an assignment in a loop's or an `if`'s body (`DisplayOptions.find_rows`, `found_assignments`), with the units the value ends the loop with: HW8-C's `h_bar_i` is calculated in a `while` that iterates on the properties;
  - kjworksheet.sty's `\kj@number` test failed (a `\newcommand` macro is `\long`, `\@empty` isn't), so a problem's title read "Problem : …".
- **Examples: generated worksheets replace the hand-made ones** (the user, 2026-12-23: "pilot Ex7.2"). ME325's examples have hand-made engrpaper worksheets (`LaTeX/ME325-Ex7.2-….tex`, a statement page and grid pages, put together into a chapter packet by `Examples_Management.ipynb`), and no `#[student]` marks. The Ex7.2 pilot: the Given/Find code cell and `## Solution` marked `#[student]`; `### (a)`/`### (b)` part headings, its calculation split at the heat transfer, `#[find]` on F'_D and q'; the hand layout (statement wrapped around the schematic) as a raw LaTeX cell; worksheet with engrpaper, passed explicitly (`style=`, `preamble=`) since ME325's profile has no `[worksheet]` table yet. Built along the way: an `Unknown(...)` in a kept Find section doesn't stop a scaffold; the title cell's byline (an all-italic paragraph) is left out of the statement; an empty states table is left out and given values are unnumbered; kjworksheet.sty loads wrapfig.
- **ME325's worksheets are on engrpaper** (the user, 2026-12-23): `[profiles.me325.worksheet]` in its `kilojoule.toml`, the header the notebook's title; the homework and Ex7.2 worksheets were written again with it. With the `Unknown` rule, HW4.2C's student version gains a cell for `T_b_exact` and `T_b_nodal`.
- **The other ME325 examples done like Ex7.2** (the user, 2026-12-24): Ex7.1, 7.3, 7.4, 8.1–8.4 and 11.1–11.3 have `#[student]` on their Given/Find cell and Solution heading, `#[find]` on each answer, part headings carrying their questions where the problem has lettered parts (cells split at their `####` subheadings in Ex7.1 and Ex11.2; text under an existing part heading moved to a cell of its own, since a part heading is kept whole), and the Given as a raw LaTeX cell, written from the notebook's statement (not the old `.tex`) with the hand-made sheet's figure. Built along the way: an answer's units come from the Find section's `Unknown('…')` when it has one (as written, not pint's order), and from it alone when no units were saved (Ex8.3's answers come from a plain code cell); an image a kept cell shows from outside the solution's folder is embedded in the student version as an attachment.
- **ME325 Exam 2 P1 done like the examples** (the user, 2026-12-24): its part headings already held commented template cells and the solution sat in one cell below them; `## Solution` moved before the parts, the solution split into the parts' cells in place of the templates, `#[find]` on the five answers, and the Given as a raw LaTeX cell with the properties as a typed table.
- **ME590 Ex10.2 and HW10 done like the examples** (the user, 2026-12-24): one question each, so `#[student]` on the setup and Given/Find cells, a `## Solution` heading added, `#[find]` on V and ρ, and the statement as a raw LaTeX cell. HW10's statement, a copy of Ex10.2's, was written from its homework's item 2 (Gregory and O'Reilly), since its notebook uses their paper's Reynolds number; its title was Ex10.2's. ME590's profile has no `[worksheet]` table, so its worksheets are plain: the plain footer's page label moved to the left, since a long title at the right ran into it at the center.
- **Open (user):** the chapter in the footer: a profile is defined once, so a chapter folder can't add `\moduleinfo`; the pilot shows the notebook's title in the header and leaves the footer empty. The hand-made sheets' Bergman figure pages aren't carried over.
- **Still to do:** ME321 before the summer (with its exams' move to the new layout and their assignment files), ME330 before the fall.

#### QR codes and numbered copies (D115–D122, decided 2026-12-24)

**Asked for (the user, 2026-12-24).** QR codes on the worksheet so printed pages scanned back in are identified: in the footer for each page, or in the margins for half pages where parts share a page. Students can add pages of their own to the stack. The same codes make numbered copies of an exam: each copy has a number of its own on every page, as a QR code and as a printed number for backup, so pages can be graded without names and linked back to the student afterwards. The student writes their name on the cover, which carries the number. Perhaps two codes: one for the page, one for the student.

**Today.** Pages are matched by their PDF page labels, which an annotated copy of the worksheet keeps but a paper scan doesn't, or by position, which needs every page there and in order (step 5). Exams are graded with names on them (`build_grading_packets`). TeX Live has the `qrcode` package (LPPL, pure TeX, works with xelatex); nothing here decodes QR codes yet. engrpaper has corner and margin slots around its grid (`\thebottomrightmargin` and the rest); its `\middleleftmargin` and `\middlerightmargin` commands set a misspelled macro (`\themiddelleftmargin`), so those two slots can only be set directly.

**Two codes (D115).** As the user suggested:

- a **page code** on every page of every worksheet, homework included, saying which worksheet and which page it is;
- a **copy code** on every page of a numbered copy, saying which copy, with the number printed beside it.

The page code is the same on every copy, so a worksheet printed once (homework) needs only it, and the copy code is the same on every page of a copy. Each is small and can be read on its own: a page whose copy code is smudged is still placed by its page code, and the printed number is there when neither reads.

**What they hold (D116).** Short text, uppercase, so it fits QR's alphanumeric mode and the smallest code (21×21 modules) at about 12 mm:

- page code `KJ1/K7Q2MX/12`: format version, the **worksheet key**, and the page's number in the map (its label is in the map, and printed beside the code);
- copy code `KJ1C/K7Q2MX/48217`: the same key and the copy number.

The key is six base-32 characters hashed from the page map (problem, labels, kinds), written into the map. A scan therefore names the printing it came from: a worksheet rebuilt with a different layout gets a new key, and its scans are never matched against the wrong map. Considered: JSON in the code (larger codes, harder to scan), labels in the code (longer; the map has them).

**Where they go (D117).**

- **Page code:** bottom right corner, beside the page label. On engrpaper, the corner slot outside the grid, where the paper is white, so the code's quiet zone is clear; if 12 mm doesn't fit, the grid gives up a little at the bottom. Plain layout: right end of the footer, with the title moved to the left of it.
- **Copy code and number:** top right corner of every page, the number in large print below the code.
- **Cover:** the number large, the copy code, and the name line.
- Scanning at 300 dpi is recommended; 200 dpi should read a 12 mm code. To be checked on paper before it's relied on.

**Copy numbers (D118).** Four random digits and a check digit (Damm), five in all: unique within one exam, not in printing order and not tied to the roster, so a grader learns nothing from a number, and a misread or miswritten number fails its check. New numbers for each exam.

- **Names aren't printed** (the user: students write them on the cover). The list linking numbers to names is made from the scanned covers after the exam: the sorter writes a covers PDF, and a CSV of the numbers for the names to be typed in. It's kept with the course's FERPA files, never in the grading packets or a repository.
- *Option:* `roster=` prints each student's name on a cover and writes the list at printing time, for an exam where copies are handed out by name.

**Pages students add (D119).** A page with no page code goes after the coded page before it in the stack: the same copy and the same part, as `(b) +1`.

- `extra=N` adds N **extra-work sheets** at the end of each copy, and the sorter can print a loose stack. Each has an extra-page code (`KJ1X/K7Q2MX`, with the copy number on a numbered copy) and a "Part: ____" box.
- The sorter places a sheet after the coded page before it, and lists it with the part the student wrote, for the grader to check.
- A sheet that's out of place, or a plain sheet of paper, still lands beside a page of the right copy, since a copy's pages are scanned together.
- Considered: extra sheets printed for each part (too many to print).

**Parts sharing a page (D120).** For `space=1/2` (designed in D89, built in step 11), the page has one page code, and LaTeX records where each part starts on it (built with the engine's own `\pdfsavepos`, `\savepos` in LuaTeX, rather than `zref-savepos`) in the map. The sorter and the hand-work placement cut the scan at that line, using the page code's corners to correct for the scan's scale and skew.

- *Alternative (the user's suggestion):* a code in the margin beside each half. It adds codes and print area, and it's only needed if cutting by position turns out unreliable on real scans.

**Reading scans (D121).** `sort_scans(pdf, maps)` (command line `kilojoule assignments scan`):

- Each page is rendered (pypdfium2, else `pdftoppm`) and its codes read with **zxing-cpp** (Apache-2.0; wheels on PyPI for Windows, macOS and Linux, with no system libraries). Upside-down pages are turned.
- A whole class's stack, in any order, is sorted into one PDF per copy (or per student, for homework) in the map's order, with the map's page labels. Step 5's label matching then takes these PDFs unchanged.
- A report lists the pages it couldn't read (with the image, for the printed number to be typed in), missing pages, duplicates, and extra sheets.
- In an extra, `kilojoule[scan]`. Considered: pyzbar (needs the zbar DLL on Windows), OpenCV (large).

**Grading without names (D122).**

- Packets, score sheets and `fill` are keyed by copy number, and the covers are kept out of the packets.
- After grading, `link_scores(names)` joins the numbers to the names for the gradebook and for returning work.
- The anonymity holds only as long as nothing else in a packet names the student: the notebook PDF's own title cell and file name do. Their names would be replaced by the number in the packet.

**Decided (the user, 2026-12-24):** D115–D122 as proposed. A numbered copy is the same exam with a number of its own. Copies with different values, different questions drawn from a bank, or both are feature 22, which builds on these codes.

**Decided at step 10 (the user, 2026-12-24):** each numbered exam's notebook asks the student for their copy number.

**Steps.**

7. ~~**Page codes and the worksheet key**, in both layouts, for homework and exams; extra-work sheets.~~ (done 2026-12-24)
8. ~~**Reading scans** (`sort_scans`, the report), for worksheets without copies.~~ (done 2026-12-24)
9. ~~**Numbered copies:** copy codes and numbers, the cover, the covers PDF and its CSV, sorting by copy.~~ (done 2026-12-24)
10. ~~**Grading without names:** packets and score sheets by number, `link_scores`.~~ (done 2026-12-24)
11. ~~**Parts sharing a page** (`space=1/2`), with positions in the map, and cutting scans at them.~~ (done 2026-12-24)

#### Step 7, done 2026-12-24: page codes and extra-work sheets

`worksheet_key`, `page_code`, `with_codes`, `qrcode_available` and the extra-sheet helpers in `kilojoule/assignments/_worksheet.py`; `codes=` and `extra=` on `export_worksheet` and `build_assignment` (`codes:` and `extra:` in an assignment file; `--no-codes`, `--extra N`); `\kjcodes` and `\kjextrapage` in `kjworksheet.sty`. D115–D117 and D119 built as decided. Documented in [assignments.md](assignments.md#qr-codes-and-extra-work-sheets).

- **The key** is hashed from the worksheet's LaTeX before `\kjcodes{key}` goes in after `\usepackage{kjworksheet}`, so it's known before compiling, the same for a worksheet written again unchanged, and new when anything on it changes. The map has `key`, and each entry its `code`; the student version carries the key with the map (so a student version written before this warns as stale until it's exported again).
- **The code** is drawn in `shipout/foreground`: `KJ1/<key>/<n>`, n counted as pages go out, the same count as the map's; `KJ1X/<key>` on an extra-work sheet (a flag the sheet sets and the next work or appendix page clears). 12 mm (`\kjcodesize`), 5 mm from the edges (`\kjcodemargin`), on a white box 2.5 mm wider all round (`\kjcodequiet`) for QR's quiet zone, anchored by its bottom right corner (the `qrcode` box has depth, which put it 7.5 mm low at first). Level M. On engrpaper the box covers the grid's corner.
- **Without `qrcode.sty`** (checked with `kpsewhich`), no codes, with a warning; `\kjcodes` itself also warns in TeX if the package isn't loaded.
- **Extra-work sheets** come after the work pages (an assignment's: after the last problem, before the appendix), labeled `Extra 1` …, kind `extra`, headed "Extra work" with Problem (in an assignment) and Part boxes. Hand-work placement puts one after the page before it in the PDF, and leaves it out of a problem whose page that was not.
- **Checked:** the codes of a test worksheet, ME325 Ex7.2 (engrpaper, its grid) and ME590 HW10 (plain) read back with zxing-cpp at 300, 200 and 150 dpi, each page's code matching its map entry.
- Tests: `tests/test_worksheet_codes.py` (13; the PDF decode check runs when zxing-cpp is installed, which step 8 adds as an extra).

#### Step 8, done 2026-12-24: reading scans

`sort_scans`, `read_scan` and `load_maps` in `kilojoule/assignments/_scan.py`; `kilojoule assignments scan SCAN... --map MAP [--stack] [-o DIR] [--dpi N] [--dry-run]`; the `scan` extra (`pypdf`, `zxing-cpp`, `pypdfium2`; the last two also in `test`). D119 and D121 built for worksheets without copies. Documented in [assignments.md](assignments.md#sorting-scans).

- **Maps** by key, from page maps, student versions (their carried map) or folders. Maps from before step 7 have no key and are skipped.
- **Grouping:** one scan, one student; with `stack`, a new student where a page number comes again, taking the unread pages just before it when there are k of them and the page is k + 1 (the student's first pages didn't read). A change of key starts a new group either way. Each group is written as `<scan>.pdf` (`-01`, `-02` … for a stack or a scan of two worksheets) in `sorted/` beside the first scan, with `scan-report.txt`.
- **Order and labels:** the map's order, each page labeled with the map's label. A page the student added (an extra-work sheet, a page with no code, a second scan of a page) follows the coded page before it in the scan and is labeled `(b) +1`, or `+1` before any coded page. `place_handwork` now takes a label `<map label> +k` or `+k` as an extra-work sheet, so it goes with the page before it, and the sorted PDF is matched by labels.
- **Guessing:** pages with no code read take the missing numbers only when they fill a gap exactly; before the first or after the last coded page, only statement, work or cover pages are guessed (so a plain sheet at the end isn't taken for the appendix). Each guess is in the report.
- **Turning:** zxing's `rotation` (degrees clockwise) is undone with `/Rotate`; a page with no code read is turned like the coded pages on both sides when they agree, else like most of the group.
- **Blank pages:** no code and less than 0.02% of the area inside a 4% border darker than 128 (`blank=`); left out and listed. The threshold isn't checked on real two-sided scans yet.
- **Reading:** rendered by pypdfium2, else `pdftoppm` (TeX Live's xpdf one names its files differently; both handled); 200 dpi, and 300 dpi with denoising for a page with no code read.
- **Checked:** fake scans of ME325 Ex7.2's real worksheet (page images, blurred, JPEG at quality 40–60, at 100–200 dpi, skewed up to 10°, one page upside down) all read. A sheet skewed more than about 3° in a scan cut to the page size loses the code's corner, which is 5 mm from the edges (`\kjcodemargin`): a wider margin would allow more skew, to be decided with real scans.
- Tests: `tests/test_scan.py` (23; fake scans drawn with Pillow and zxing-cpp's QR writer, and one real worksheet printed with LaTeX).

#### Step 9, done 2026-12-24: numbered copies

`kilojoule/assignments/_copies.py` (`copy_numbers`, `valid_copy_number`, `damm_digit`, `copy_code`, `copies_latex`); `copies=` and `roster=` on `build_assignment` (`copies:` in the assignment file; `--copies N`, `--roster FILE`), `read_roster`; `\kjstartcopy[name]{number}` in `kjworksheet.sty`; copies mode in `sort_scans`. D115, D117, D118 and the sorting half of D119/D121 built. Documented in [assignments.md](assignments.md#numbered-copies).

- **One PDF of all copies**, `<name>-Copies.pdf`: the worksheet's LaTeX with its body repeated once per copy after `\kjstartcopy`, which sets the number (and name), restarts the page count for the page codes, and clears the extra-sheet flag and problem number. The copies share the worksheet's key, so one map sorts the worksheet's scans and the copies'. Compiled in one pass (labels come from `.pages`, which is right in one; only the PDF's page labels need a second), or two with engrpaper, whose TikZ grid is placed on the page by a second (fixed 2026-12-25: one pass left the pages blank): about 1 s a page with engrpaper, whose grid is drawn on every page, and under 1 s a copy plain. A faster grid (drawn once and reused) would be engrpaper's change.
- **The copy code** `KJ1C/<key>/<number>` at the top right, `\kjcodemargin` from the paper's edges, the number in bold below it, on a white box. On engrpaper the box hid the course id in the right header, so on a numbered copy `\therightheader` gets the code's width of space after it.
- **Numbers:** 4 random digits (1000–9999) and Damm's check digit, from the system's random source, all different. Written into the page map as `copies`; a rebuild with the same key keeps them (adding more when asked), a build without copies keeps them in the map, and a new key gets new ones.
- **Cover:** "Copy number: 48217" in large print under the name line, and "Write your name on this page only. The number at the top of every page is your copy's."
- **Roster:** a name per line, or a CSV's `name`/`student` column (Canvas's "Points Possible" row skipped), else its first. One copy per name, the name on the cover in place of the line. The copies' PDF and `<name>-Copies.csv` (copy, name) go beside the roster and the copies' `.tex` is deleted, so names stay out of the course's folders.
- **Sorting:** a scan with any copy code puts every scan into copies mode: all pages together, grouped by (key, copy), each group arranged as in step 8 (duplicates kept as added pages). A page without a valid copy code takes the copy of the nearest page with one scanned before it, or after it when the one before has that page number already and the one after doesn't (a copy's unread cover right after the last copy). Covers go to `covers.pdf` (labeled with the number) and `covers.csv` (`copy,name`, names empty), not into `<number>.pdf`; pages with no copy near them to `no-copy.pdf`. The report lists pages placed by neighbors (and copy numbers that failed their check), copies without a cover, copies not printed for that worksheet, and copies printed but not scanned.
- **Checked:** 3 copies built in both layouts (the cover, a work page, and real ME325 Ex7.2 as a copy with its "ME/AER 325" header looked at); the copies' codes read back; a shuffled stack of the 3 copies, split over two scans, some pages upside down and two copy codes painted out, sorted back with both pages placed right.
- Tests: `tests/test_copies.py` (20; one prints copies with LaTeX and sorts them back).

#### Step 10, done 2026-12-24: grading without names

`kilojoule/rubric/_anonymous.py` (`read_covers`, `anonymized_notebook`, `notebook_names`, `link_scores`, `LinkResult`); `copies=` on `combine_handwork`; `kilojoule rubric link`, and `sheet --students covers.csv`. D122 built. Documented in [rubrics.md](rubrics.md#grading-numbered-copies).

- **By number throughout:** packets, score sheet, `fill_rubrics` and `split_grading_packets` needed no change: they take any ids, and the copy numbers are passed as `students`. The covers are already out of the sorted copies (step 9).
- **The covers list:** `covers.csv` with the names typed in. `read_covers` checks numbers (Damm), copies listed twice, a name on two copies (case ignored), and missing names; `require_names=False` keeps unnamed copies (`""`), for a score sheet made before the names are typed in.
- **Notebooks:** `combine_handwork(copies=...)` takes `{student}` as the copy and `{name}` as the name for the patterns; each notebook is copied to `.kj-copy-<number>-<problem>.ipynb` beside it (relative figures still work; the PDF's metadata title comes from that name), with every case-insensitive occurrence of the names its `Name = '...'` cells give (not the `Jane Doe` placeholder) and the cover's name, each also as `First Last` for `Last, First`, replaced by `Copy <number>` in sources and text outputs (images untouched); exported; and deleted. Words of three letters or more of those names still found are listed by cell (`by J. Doe`).
- **Linking:** `link_scores` writes the totals by name (`name, copy, P1 …, total`, the `possible` row kept, sorted by name), and copies files `{student}` → `{name}`, prepending each copy's page from `covers.pdf` (found by its page label, the copy number) to PDFs when `covers_pdf=` is given. It warns about copies with scores and no name, and names with no scores or no file.
- **Checked:** 2 copies of a test assignment built, scanned, sorted; a submission whose notebook says "Janet Doe" in its Name cell and in a Markdown cell combined with its copy's scan by the real `export_pdf`: the PDF's text and metadata have no "Janet" or "Doe", and have "Copy <number>"; the hand work went before each part.
- **The copy number in the notebook** (decided by the user, 2026-12-24: students type it). `build_assignment` carries `numbered: true` to each student version with the map when the assignment has copies, and `export_student` then adds a cell, `Copy = 0  # your exam's copy number: …`, `from kilojoule.assignments import check_copy`, `check_copy(Copy)`, after the cell that sets `Name`, else before the first code cell (not when a cell sets `Copy` already). `check_copy` refuses 0 (`run_notebook` expects that error, as it does the Name placeholder's) and a number failing its check digit, and shows `Copy 48217`. `combine_handwork(copies=...)` reads the number typed (`notebook_copy`), lists a notebook without one or with another copy's, and finds a notebook by its typed number when the name finds none.
- Tests: `tests/test_grading_by_number.py` (12) and the copy-number tests in `tests/test_copies.py` (4).

#### Step 11, done 2026-12-24: parts sharing a page

`space=` in `kilojoule/rubric/_markers.py` (`parse_space`); `page_groups`, `read_positions` and the shared pages' map entries in `kilojoule/assignments/_worksheet.py`; `part_regions`, `page_box`, `split_pages` and the cutting in `place_handwork` (`_handwork.py`); `scan_pieces` and the cutting in `sort_scans` (`_scan.py`); `\kjsharedpage` and `\kjworkpart` in `kjworksheet.sty`. D89's `space=` and D120 built. Documented in [assignments.md](assignments.md#the-worksheet).

- **The marker:** `space=1/2` on a part heading, any fraction less than 1 (`1/3`, `0.25`; kept to twelfths), not with `pages=`. Parts in a row with `space=` share a page while their shares add up to 1 or less; a part with a share and none beside it gets a page of its own.
- **The page:** `\kjsharedpage{(a), (b)}`, then a `\kjworkpart` for each part: a box of its share of `\textheight` less `\kjpartgap` (8 mm), the part's heading at its top and its answer lines at its bottom, with a gray dashed line in the gap between parts. The page's label lists its parts (`P1 (a), (b)` in an assignment).
- **Positions:** `kjworksheet.sty` writes `\jobname.positions` as pages go out: the paper's size and the code's size, then each part's top and bottom, and the page code's bottom left corner, by `\pdfsavepos` (`\savepos` in LuaTeX) in a delayed `\write`. The `qrcode` box has depth, so the code's corner is recorded at the bottom of its box. `compile_worksheet(positions=True)` reads the file; the map's shared entry gets `parts` (each with `label`, `question`, `part`, `space`, and `top` and `bottom` in PDF points from the paper's top), `paper` and `qr` (the code's top left corner and size). The recorded code matched zxing's corners on the rendered page within 0.3 pt in xelatex, lualatex and pdflatex.
- **Cutting:** halfway between one part's bottom and the next part's top, each piece reaching 4 mm (`OVERLAP`) past the cut; by the parts' shares when the map has no positions (a worksheet not compiled).
- **Hand work:** `place_handwork` cuts each shared page it matches (by label, by position) into pieces, in a temporary copy of the PDF that lasts as long as the `Placement`, and places each piece before its part; `export_pdf` now copies `placement.pdf` rather than the hand-work file. Pieces already cut by the sorter are matched by their parts' labels, and a shared page is not missing when all its parts' pieces are there.
- **Scans:** `read_scan` keeps the page code's corners. `sort_scans` fits a turn, scale and shift (least squares) from the map's code corners to the scan's, maps each piece's rectangle through it, and crops the page to the rectangle's bounding box, in the page's own space whatever its `/Rotate`, before turning it upright. Each piece is labeled with its part's label. A shared page with no code read (guessed), or corners that don't fit a square, is kept whole and listed in the report.
- **Checked:** the shared page in both layouts looked at; the worksheet's own PDF as hand work cut at the dashed line; fake scans of the real worksheet (shrunk to 92–97%, turned 1.5–2.5°, shifted, one upside down) sorted into pieces that each hold their part's heading, answers and the dashed line.
- Tests: `tests/test_shared_pages.py` (16; fake scans drawn with Pillow, and a real worksheet printed with LaTeX in both layouts, sorted as a scan and placed).

#### Order

1. ~~**The student export:** the statement rule, `#[student]` markers, cleaning, locks, `--run`, the migrate rule for nbgrader metadata and the CoCalc comparison. This is enough to stop CoCalc making the copies, so it should be done before the spring term, for ME325's homework.~~ (done 2026-12-23)
2. ~~**`find`, the showcalc placeholder and scaffolds.**~~ (done 2026-12-23)
3. ~~**The worksheet and its page map**, one problem at a time.~~ (done 2026-12-23)
4. ~~**The assignment file and `build`.**~~ (done 2026-12-23)
5. ~~**Hand work in exports:** `export_pdf(handwork=…)`, `export_html(handwork=…)`, and grading packets built from the combined PDFs.~~ (done 2026-12-23)
6. **Each course's notebook pass** (started 2026-12-23: ME325 homework student versions and worksheets done) applies the migrate rule and turns hand-written scaffolds into `find` markers: ME325 and ME590 for spring, ME321 before the summer, ME330 before the fall.
7. ~~**QR codes and numbered copies** (D115–D122, decided 2026-12-24): page codes, reading scans, numbered copies, grading without names, parts sharing a page, as steps 7–11 above.~~ (done 2026-12-24)

### 21. Course files handed out with git

**Goal.** Courses hand out their files as a git repository instead of through CoCalc, so students don't need a subscription (the user, 2026-12-23). Students clone it once and set it up with uv: the course repository's `pyproject.toml` pins kiloJoule (a PyPI release) and Jupyter, so `uv sync` gives every student the same versions. Students then run and edit the notebooks in place, which makes a plain `git pull` of the instructor's later changes fail or ask for a merge.

**D104 (decided 2026-12-23, user): a kiloJoule command brings the copy up to date and never loses a student's work.** `kilojoule course update` (or `kilojoule.course.update()` in a notebook):

- a file only the student changed stays as it is; a file only the instructor changed is updated;
- a file both changed is updated, and the student's version is kept beside it as `name (mine).ipynb` (`(mine 2)` if that exists), as is a student's file where the instructor adds one of the same name;
- a deleted file the instructor changed comes back; commits the student made are reset into changes in the files (`git reset --mixed` to the merge base), so nothing is lost;
- a change to `pyproject.toml`, `uv.lock` or `requirements.txt` ends with a note to run `uv sync` and restart the kernel.

Considered: students working only in copies in an ignored folder (relies on them remembering), and plain `git pull` with `git stash` (a hurdle for students new to programming).

**D105 (decided 2026-12-23, user): work is turned in on Canvas**, as an exported HTML or PDF (with hand work once `export_pdf(handwork=…)` is built), with GitHub Classroom as an option for students who want it. Student work stays out of the course repository.

**Built (2026-12-23).** `kilojoule/course.py`; tests in `tests/test_course.py` (10, with real repositories: an instructor's, a bare remote and a student's clone); guide [course-files.md](course-files.md). The setup guide students read first is Module 0's (`docs/Teaching/kilojoule/Module 0/setup.md`, built into each course).

**Still to do.** A PyPI release for courses to pin (the user's, before the spring term; 0.7.0 prepared 2026-12-24). The build of each course's student repository was decided and built 2026-12-24 (D123–D126, below).

#### The problem folder, the course file and publishing (D123–D126, decided 2026-12-24)

The user decided these 2026-12-24, taking each recommendation of the proposal: one layout everywhere, release dates in the course file, a public repository per offering, and `-Solution` to match `-Worksheet` and `-Rubric`.

- **D123, the problem folder** (replaced by D145, 2026-12-25: the source at the top, and `Student/`, `Solution/` and `Instructor/` generated from it). A problem has one layout in a problem bank, a course folder and a student's clone. The top level is what students get, generated: `<name>.ipynb` (the student version), `<name>-Worksheet.pdf`, `.solution_hashes` and the files they show. `Solution/` holds the source, `<name>-Solution.ipynb`, with its figures, and everything only the instructor has: the rubric, the worksheet's `.tex` and page map, a LaTeX handout. The solution's PDF and HTML are made beside it, `<name>-Solution.pdf` and `.html`. Handing out a problem is a filtered copy: the top level, plus the `-Solution` notebook, PDF and HTML and the files it shows when solutions are handed out. Never the rubric or the worksheet's source.
- **D124, one build for any problem.** `kilojoule assignments build FOLDER` (`build_problem`) makes all of it from the solution: the worksheet, the student version (copying the worksheet's PDF and the files it shows to the top), the rubric when the notebook has rubric markers, and the solution's PDF and HTML. The same build serves a worked example, a homework problem or an old exam problem used again; nothing in it depends on what the problem is for. `export_student` and `export_worksheet` follow the layout by default for a notebook in it (`Solution/<name>-Solution.ipynb` gives `<name>.ipynb` and `<name>-Worksheet`), and an assignment file finds such a notebook's rubric as `<name>-Rubric.md`. `kilojoule assignments layout NOTEBOOK` moves an existing notebook into the layout with its files, rewriting its Markdown links and removing what was generated from it.
- **D125, the course file.** Markdown with YAML front matter, like an assignment file; its text becomes the repository's README. `contents:` maps each repository folder (`.` for its top) to a list of entries. An entry is a path relative to the file, or a mapping with `path:` and `title:`, `release:`, `solutions:`, `exclude:`; `release:` and `solutions:` at the top are the defaults, and `solutions:` is `true`, `false` or a date (homework solutions after the due date). A problem folder publishes as D123 says, an assignment file as a folder with its worksheet and its problem folders, anything else as it is. `kilojoule course publish FILE` copies what has been released into the repository's local clone (`clone:`, or a folder beside the file named after `repo:`), runs `uv lock` when `pyproject.toml` changed, and commits; pushing is the user's. A list of what it wrote (`.kilojoule-published.json`) lets it remove what's no longer listed and leave alone a file changed in the clone. `--on DATE` previews a later date, `--dry-run` writes nothing. PyPI's `pyyaml` is needed only to publish (`kilojoule[course]`). Considered: adding items to the file as they're handed out, which still works.
- **D126, the repositories.** Problem banks are private repositories by topic (thermodynamics, heat transfer, fluids), so a problem can serve several courses (feature 22). A course folder (the course file, exams, rubrics, grades) is private. Each offering of a course has its own public repository (`ME325-2027sp`), written only by `publish`, so each term starts clean. A public repository keeps every released solution in its history: reused homework stays answered there, which feature 22's varied versions will address; until then, `solutions: false` holds homework solutions back.

**Built (2026-12-24).** `kilojoule/assignments/_layout.py`, `_problem.py` (`build_problem`, `find_problem`), `_relayout.py` (`move_into_layout`), the `build FOLDER` and `layout` commands; `kilojoule/_course_publish.py` and `kilojoule.course.publish` (`kilojoule course publish`); tests in `tests/test_problem_folder.py` and `tests/test_course_publish.py`; guides [assignments.md](assignments.md#problem-folders) and [course-files.md](course-files.md#publishing-a-course).

### 22. Problem bank and varied versions

**Goal (the user, 2026-12-24).** Copies of an assignment that differ from student to student. Each student gets questions drawn at random from a bank, with given values that can differ too: numbers, materials, or geometric parameters. This generalizes how problems are written and how assignments are put together, beyond exams.

**What the user asked for.**

- **A problem stays a standalone folder** with a Jupyter notebook as its primary source. The notebook still generates the student version, the worksheet and the rubric (feature 20).
- **Variations** are given as acceptable ranges, or lists of discrete values, for the given values. They're defined in the notebook or in a separate `.toml` file.
- **Schematics** in the statement could be redrawn from the given parameters where possible.
- **Facets** on each problem for searching and sorting.
- **Problem IDs independent of course and term.** The bank will grow, variants of a problem may have similar names, and a problem may be used in more than one course.
- **Organized and searched like the formula library** (feature 15): some problems shipped in the public library, others local to the user or to a course folder.

**What it builds on.**

- the solver and `Unknown` (each copy's answers come from running its notebook with its values);
- feature 20's student versions, worksheets, page maps, rubrics, `build`, and the copy codes and copy numbers (D115–D122): a copy's number would also name the variant it got, so its key can be found;
- the formula library's sets, locations (package, user config folder, `formulas/` beside a `kilojoule.toml`), `applies_to` facets and search.

**Decided (the user, 2026-12-24): D127–D134 as proposed.** The terms used below:

- a **problem** is one folder in the D123 layout, with one ID;
- a **version** is one set of given values for it, named by a letter: `A` is the notebook as written, and `B`, `C` … are drawn;
- a **variant** is a different problem made from another one (other unknowns, another geometry), with an ID of its own.

- **D127, problem IDs.** Each bank has a short prefix, and its problems are numbered: `HT-0142`, `TD-0031`, `FL-0007`, and `KJ-0001` for problems shipped with kiloJoule. `kilojoule problems new` gives the next free number, and a number is never reused. The ID lives in the problem's `problem.toml`, not in its folder name or title, so either can change. A variant records `derived_from = "HT-0142"`, and search lists the two together. The ID is printed small in the worksheet's footer and on the rubric, so a page can be traced back to its problem.
  - *Recommended* because similar titles can't collide, a rename breaks nothing, and the ID is short enough to say aloud or write on a key.
  - *Considered:* dotted names like the formulas' (`heat_transfer.cylinder_in_crossflow`), which read better in an assignment file but collide and break on renames; and random keys like the worksheets', which are hard to remember. An assignment file can put the title in a comment beside the ID, and the build report lists titles.

- **D128, `problem.toml`.** It sits beside the source, as it's the instructor's (D145; in `Solution/` under D123), and holds:
  - the `id`, `title` and a one-line `description`;
  - `kind`: what the problem suits (`example`, `homework`, `exam`), for search only, since the build doesn't depend on it (D124);
  - `[applies_to]` facets, from the vocabulary in the bank's `bank.toml`, as a formula set's `set.toml` gives it;
  - `topics`, `minutes` (the time it takes a student), `derived_from`, `[vary]` (D129) and `require` (D132).

  The build fills in `formulas`, the library formulas the solution calls, so search can find "every problem using Churchill–Bernstein". `bank.toml` holds the bank's `prefix`, `title`, `description` and `[applies_to]` vocabulary.

- **D129, varied givens.** A given is varied by a marker on the line that sets it, in the line's units:

  ```python
  D = Quantity(25, 'mm')          #[vary=20..40 step=5]
  V = Quantity(15, 'm/s')         #[vary=5,10,15,20]
  T_s = Quantity(100, 'degC')     #[vary=60..120 step=10]
  air = kj.realfluid.Properties('Air')   #[vary=Air,Nitrogen]
  ```

  - **The line still runs as written.** Its value is version A, so the notebook stays valid Python with nothing hidden (guidelines 1–2).
  - **What a marker can say:** a range with a step, a list, or a list of strings; a range without a step rounds to 2 significant figures.
  - **`[vary]` in `problem.toml`** says the same things and more:
    - labels for the statement text (`Nitrogen = "nitrogen"`);
    - values that go together (`[[vary.sets]]`: a material and its emissivity);
    - a distribution other than uniform.
  - **One place per given.** The same name in both places is an error.

- **D130, how drawn values reach the statement.** A version is built from a copy of the solution notebook with the drawn values written in, so the student version, worksheet, rubric and solution PDF are made from it by the existing build, unchanged.
  - **Code:** the given lines' literals are rewritten (through the AST, as `migrate` does).
  - **Markdown:** `<!--[given D]-->` after a `$…$` span, or after a word, replaces that span or word with D's drawn value in the line's units. The instructor still sees version A's value in Jupyter, and the comment is invisible everywhere.
  - **A raw LaTeX statement:** `%[given D]` after the span does the same.
  - **Figures:** one drawn by code from the givens follows them already. An SVG schematic can label its dimensions `{D}`, and the build fills them in. (Built with version A's values in the labels instead: step 5.)
  - **A check:** the build warns when version A's value of a varied given still appears in the built statement's text, which catches a missing marker.

- **D131, versions and where they're used.** A version's values come from a seed made of the problem's ID, its letter and a salt kept in the course folder, so the same version is rebuilt the same and can't be predicted from the public files. Its values are recorded wherever it's used. They're used at three levels:
  1. **Per offering.** A course file entry takes `version: C` or `vary: offering` (a letter picked from the repository's name). Each term's public repository then has its own numbers, so last term's posted solutions don't answer this term's homework. This is the gap D126 left.
  2. **Per copy, for numbered exams.** An assignment file takes `versions: 4`, and the copies are dealt versions so that neighbours differ. The copy number already on every page (D117) names the copy's versions.
  3. **Per student, for homework (later).** Each student needs a file of their own, handed out on Canvas rather than in the shared repository, and answer checking keyed by version. This waits until the first two are in use.
  - *Recommended:* a few keyed versions per assignment rather than a fresh draw for every copy, so graders work from 4 keys rather than 40. `versions: per-copy` stays possible (`versions: unique` since step 6).

- **D132, checking a draw.** Each version's solution is run headless (`build --execute`'s kernel), and the draw is rejected and redrawn (up to 20 tries) when:
  - it raises an error;
  - a formula warns that it's out of range;
  - the solver doesn't converge;
  - an answer isn't finite or breaks its symbol's sign;
  - a `require` line in `problem.toml` fails (`require = ["T_s > T_inf + 20 delta_degC"]`).

  `kilojoule problems check HT-0142 --versions 30` draws 30 versions, lists the rejections by cause, and says which givens' ranges lead to them. It also warns when a varied given changes no answer. A solution that reads a chart by eye (Ex7.2's "C_D ≈ 1 from Figure 7.9") can vary only the givens that reading doesn't depend on, unless the reading becomes a lookup (the library's charts, feature 15).

- **D133, where problems are found, and search.** Banks are found in the formula library's four places (D50):
  - kiloJoule's own (`kilojoule/problems/`, a few public problems such as Module 0's practice problems);
  - installed packages (the entry point `kilojoule.problems`);
  - `problems/` in the user's config folder;
  - `problems/` beside a course's `kilojoule.toml`.

  Private banks (D126) are clones kept anywhere, listed in `kilojoule.toml` as `[problems] banks = ["~/Banks/heat-transfer"]`. A bank is a folder with `bank.toml` and problem folders, nested by topic as the author likes.
  - **From Python:** `kj.problems.search("cylinder", geometry="circular cylinder", kind="exam")` and `kj.problems.get("HT-0142")`.
  - **From a terminal:** `kilojoule problems search|list|new|check|validate`.
  - Search covers the title, description, topics, facets and the formulas used. A list of the offerings that used each problem and version, gathered from course and assignment files, is a later addition. Uses are recorded by hand meanwhile (D135).

- **D134, assignments drawn from the bank.** An assignment file lists a problem by ID or by path, and can draw some:

  ```yaml
  problems:
    - HT-0142                       # Cylinder in crossflow
    - draw: 1
      from: [HT-0150, HT-0151, HT-0157]
    - draw: 1
      where: {geometry: tube bank, kind: exam}
    - P4/Solution/P4-Solution.ipynb
  versions: 4
  copies: 40
  ```

  - **What a copy gets:** each copy is dealt its problems and their versions. The page map's `copies` records, for each copy number, its problems, their versions and values, and its page list when that differs from the others' (the sorter then uses that copy's list).
  - **One build:** the build keeps one key. `<name>-Copies.pdf` gets a different body for each copy.
  - **Keys and rubrics:** a rubric for each problem and version (`-Rubric-B.md`), and `<name>-Key.pdf`, with each version's given values and answers on a page of its own.
  - **For graders:** each copy's packet header names its versions, and packets can be ordered by version within a problem.

- **D135, who wrote a problem, its terms, where it came from and where it was used.** Decided at the user's request (2026-12-24: "metadata for provenance of the problem, author of the problem, license/copyright, where and when it has been used/distributed", in the `.toml` file); the field names are open to change.

  ```toml
  authors = ["Jane Doe"]            # these three: the bank's when not given
  copyright = "2026 Jane Doe"
  license = "CC-BY-4.0"             # an SPDX identifier, or "All rights reserved"

  [provenance]
  origin = "adapted"                # original, adapted, copied or unknown
  source = "Bergman et al. (2011), Example 7.4"   # what it's from; also reference = (a kilojoule.references key), url =, note =

  [[used]]                          # one each time it's used or handed out
  course = "ME321"
  term = "Spring 2023"              # sp23, Su26, 2023sp, Spring 2023 ... all read
  assignment = "Exam 1"
  kind = "exam"                     # example, homework, exam, quiz, project, practice
  version = "B"                     # optional: D131's version
  date = 2023-02-15                 # optional
  solutions = true                  # its solution was handed out too
  public = true                     # posted publicly (a public repository), not only to the class
  ```

  - **`bank.toml`** gives `authors`, `copyright` and `license` for all its problems; a problem's own override them.
  - **Uses** are recorded with `kilojoule problems used ID --course --term --as` (`kj.problems.record_use`), which appends a `[[used]]` table and skips one the file has. Recording them from `build`, `publish` and assignment files comes with D131/D134.
  - **Search:** `course=`, `term=`, `author=`, `license=`, `origin=`, `public=`, and `.unused(since="fa25", course="ME321")` (`--unused-since`), for picking exam problems that haven't been seen lately or posted.
  - **Checks:** origins, terms, kinds, dates and booleans, a source for an adapted or copied problem, a use given twice. `validate --strict` also lists problems without authors, a license or a provenance, and adapted or copied problems that were posted publicly (check the source's terms).
  - *Considered:* uses kept in a separate log beside the bank (one file to edit, but it parts a problem from its history when the folder moves); SPDX checking of `license` (left free, since "All rights reserved" and course-specific terms aren't SPDX).

**Steps.**

1. ~~**Banks and IDs** (D127, D128, D133): `bank.toml`, `problem.toml`, the four places and `kilojoule.toml`'s banks, `kj.problems` with `get` and `search`, and the `new`, `list`, `search` and `validate` commands.~~ (done 2026-12-24). Pilot done 2026-12-24: ME325's examples registered in place as bank `HT`.
2. ~~**Versions of one problem** (D129–D132): the `vary` marker and `[vary]`, seeded drawing, the rewritten copy, `<!--[given …]-->`, `build FOLDER --version B`, `problems check`.~~ (done 2026-12-25). Built in `kilojoule/problems/_vary.py`; see [versions of a problem](problems.md#versions-of-a-problem). Choices made in building it:
   - **The salt** is a file of its own, `.kilojoule-salt`, found in the problem's folder or above (`kilojoule problems salt FOLDER`), since a course's `kilojoule.toml` is published to students. Without one the build warns.
   - **A version folder** is `Versions/<letter>/`, a problem folder with the source's name, so the build and publishing need no change; `version.toml` records the values, the source's hash and the rejected draws.
   - **The checks** run in the same kernel as the notebook: a first cell notes formula and property range warnings, and a last one reports unsolved, non-finite and wrong-signed `find` answers, solver failures and `require` lines. Both are taken out before the copy is saved. A draw the same as version A's is drawn again without running.
   - **Signs** are the solver's default bounds (absolute temperature, pressure, density, mass, length ... positive; a quality 0 to 1).
   - **Not yet:** letters don't avoid each other's values (the check lists versions that came out the same), and SVG labels came with step 5.
3. ~~**Per offering** (D131): `version:` and `vary: offering` in the course file, before ME325's homework is published.~~ (done 2026-12-25). The offering's letter is B to Z from a hash of the repository's name (or the clone's folder name). Top-level `version:`/`vary:` are defaults, and a top-level `vary: offering` passes over problems without varied givens. A version that isn't built is skipped with a warning, never replaced by A, and a stale one is flagged against `version.toml`'s source hash. `kilojoule course versions COURSE_FILE [--build]` lists and builds them. An assignment file's problems stay as written (its own versions came with step 4). Recording uses from `publish` (D135) is still to come: the course file would need a course and term.
4. ~~**Assignments** (D134): `draw:` and `versions:`, copies with different bodies, per-copy page lists for the sorter, rubrics and keys by version, version names in grading packets.~~ (done 2026-12-25). Built in `kilojoule/assignments/_dealt.py` and `_key.py`; see [versions and drawn problems](assignments.md#versions-and-drawn-problems). Choices made in building it:
   - **One letter per copy**, printed on its cover, for all its problems, dealt in turn in printing order. A problem without varied givens is version A on every copy. `version: C` on an entry overrides the letter.
   - **`draw: N`** is N numbers, each with its own share of the pool, so a number's rubrics and score-sheet rows don't depend on the other's. Seeded by the assignment's name, the number and the salt.
   - **Listed by ID**, a problem's student version, rubric and answers go in `<name>-Problems/<ID>/` beside the assignment, titled as in the bank; the bank gets only the versions made. Listed by path, they're in its own folder as before.
   - **The key** (the worksheet's) also hashes the deal's rules and every problem dealt, so copy numbers are kept only while nothing dealt changes. A plain assignment's key is what it was.
   - **The score sheet** has one set of rows for a problem's versions and one per problem drawn for a number (`P1-2.a.3`).
   - **Copies on engineering paper** compile twice: engrpaper places its grid and boxes with TikZ's `remember picture`, and since step 9 of feature 20 the single pass had left their pages blank but for the codes (fixed 2026-12-25). Plain copies still take one pass.
   - **A figure's labels** with version A's values get a warning, read from the SVG. The HT examples' figures are matplotlib drawings embedded as PNG, with an SVG whose labels are shapes, so step 5 has to redraw them or replace the labels in the SVG, not only fill in `{D}`.
   - **Not yet:** recording uses from the build (D135). `score_checks` scores these assignments since feature 23's step 6.
5. ~~**Schematics**: SVG labels filled from the givens (D130), and a code-drawn schematic for one pilot problem.~~ (done 2026-12-25). Built in `kilojoule/problems/_figures.py`; see [drawings](problems.md#drawings). Choices made in building it:
   - **No `{D}` placeholders** (a change from D130): the source would show `{D}` in Jupyter and in version A. The drawing shows version A's values, as the statement does, and the build replaces them.
   - **Matched by symbol and value:** `$m$ = 0.35 kg` is `m`'s when version A's `m` is 0.35, comparing the symbol with the name's LaTeX (fonts and braces aside). Anything else needs the ID `given-NAME`, since a 25 may not be this given's 25.
   - **matplotlib's shapes:** with `svg.fonttype = path` each label is a group of glyphs under a comment with its text. The new label is drawn by matplotlib in the font the glyphs' IDs name, and put where the old one was: from the same left edge if another label shares it, else centered. The drawing's own script isn't needed.
   - **Inkscape** makes the PNG (at the old one's width) and PDF. It's a program only the computer that builds versions needs, not a dependency students would install, and its output matched matplotlib's own on the two drawings compared.
   - **Checked** on the 83 drawings of the HT examples and homework: with every given varied, 265 labels are filled as they are, and 138 values are in labels that would need an ID.
   - **`version.toml`** records each drawing's hash, so a changed drawing makes the version out of date.
   - **The pilot:** a three-copy exam in a scratch folder, with the travel mug and cold plate drawings filled, and a stove panel drawn to scale by a Given cell. A Given cell that was never run now gets a warning, since its figure is missing from the worksheet.
6. ~~**Per student** (D131, level 3): a different exam for every student, and a folder of files for each.~~ (done 2026-12-25, at the user's request: an option beside `versions: N`). `versions: unique` (`per-copy`, which only gave each copy its own letter, now means the same); see [a different exam for every student](assignments.md#a-different-exam-for-every-student). Choices made in building it:
   - **Different is a guarantee**, not a likelihood: letters are dealt in order, passing over one whose values an earlier copy of the problem has (`_unique_letters`). A problem that runs out of values is shared, with a warning, while the whole exams still differ; else the build stops. A version whose first draw is rejected has other values than it was dealt for, so the deal is planned again once the versions are made.
   - **Version A isn't dealt**: it's the bank's, and may have been seen.
   - **Copies added keep the others' numbers.** The page map records a hash of each copy's pages; if those of the earlier build are unchanged, its key is kept. With a roster, students keep their places in `<name>-Copies.csv` and new names go last, which now holds for any roster build.
   - **Handouts** (`_handouts.py`): `<name>-Handouts/<number>/`, or the student's name beside the roster, with the copy's PDF, split from the copies', and each problem's student version with `Copy = 48217` typed in. Publishing a course hands out these folders (`Copy 48217/`), or with names, none, with a warning.
   - **Answer checking keyed by version** needed nothing new: each folder has its own version's hash file (`checks: find`).
   - **The key** starts with a table a problem, a row a copy, and the build lists answers that copies share though their givens differ.
   - **Versions are made side by side** (`make_versions`), one kernel for every two processors.
   - **Pilot:** 20 copies of a scratch exam (HT-0003; one of HT-0037 and HT-0005 drawn), then 22: all different, each folder's PDF, notebooks and record agreeing, and the first 20 unchanged. 456 s for 20 from nothing, about 200 s of it compiling the copies.
   - **Not yet:** a way to pass over the letters an earlier term's exam used; the same exam built again deals the same values.

#### Step 1, done 2026-12-24: banks and IDs

`kilojoule/problems/` (`_bank.py`: `Library`, `Bank`, `Problem`, `ProblemList`, `new_problem`, `refresh_formulas`, `formulas_used`; `__init__.py`: `get`, `all`, `search`, `variants`, `banks`, `reload`, `validate`; `__main__.py`: `list`, `search`, `show`, `new`, `validate`, `banks`); `kj.problems` loads on first use; `[problems]` is a section the user's own `kilojoule.toml` may have (`TOOL_SECTIONS` in `_params.py`). D127, D128 and D133 built. Documented in [problems.md](problems.md).

- **Places:** the formula library's four, then the banks `[problems] banks` lists in each `kilojoule.toml` (the course's, folders up, and the user's own), relative to the file. A place is a bank or a folder of banks. A bank's problems are the `Solution/problem.toml` files under it (not inside a `Solution`, `student` or hidden folder, or a bank inside it); problem folders with a solution and no `problem.toml` are listed by `validate`.
- **IDs:** `PREFIX-NNNN`, prefix 2–4 capitals; `new` takes one more than the highest of `bank.toml`'s `last` and every number the bank's files use, and writes `last` back (before the file's first table, keeping the rest of the file as written). `get` forgives case and missing zeros. Two problems with one ID: the first found (folder order) is kept, the other skipped with a warning naming both files; `--renumber` fixes it.
- **Checks:** unknown fields, schema, kinds (`example`, `homework`, `exam`), positive `minutes`, `derived_from` that no bank has, facets and values the bank doesn't list; a bank without a valid prefix, or with another bank's, is skipped. Loading warns (`ProblemFileWarning`) and keeps what it can use; `validate` returns the same list without warning.
- **Formulas:** `formulas_used` finds `formulas.NAME(` and `formulas.SET.NAME(` calls in code cells and qualifies them through the formula library (library methods such as `search` and unknown names are skipped); `build_problem` writes them into `problem.toml` when it has one (`refresh_formulas`, only if they changed).
- **Titles:** `new` takes the solution's first heading without a course's numbering (`Example 7.2:`, `Ex7.2`, `HW 3.1 -`).
- **Checked:** on ME325 Ex7.2, `formulas_used` gives Churchill–Bernstein, Hilpert and Zukauskas, and the title "Cylinder in Crossflow".
- **`bank.toml`'s `exclude`** (added with the pilot): folders in the bank that aren't part of it. `new` writes `last` above any comment lines leading into the first table, and keeps a trailing comment on a line it updates.
- **Pilot (the user, 2026-12-24: register ME325's bank in place).** `Courses/ME325/Examples/bank.toml` (prefix `HT`, the `heat_transfer` formula set's facet vocabulary, `exclude = ["0-kiloJoule"]`, since Module 0's tutorials are shared by every course and built from kiloJoule's Module 0 source), listed by `Courses/kilojoule.toml` (`[problems] banks = ["ME325/Examples"]`). That file isn't published, unlike `Courses/ME325/kilojoule.toml`, and isn't the user's own settings file, which an older kiloJoule reads at import and would refuse with a `[problems]` section. `new` numbered the 48 examples HT-0001–HT-0048 in module order (modules 1–3, then the chapter 7, 8 and 11 examples), `kind = ["example"]`, titles from their first headings; facets filled only where the folder settles them (mode, flow and forced convection, the conduction topics, heat exchangers), geometry and the rest left to the user. `validate` finds nothing.
- Tests: `tests/test_problem_bank.py` (13).
- **D135, done 2026-12-24:** `Term` (parsed from many spellings, ordered in time, written `Spring 2023`), `Provenance`, `Use`, `Problem.authors/copyright/license/inherited/provenance/used`, `uses()`, `last_used()`; `Bank` defaults; `record_use` and `kj.problems.record_use` (by ID, problem or folder); `ProblemList.where` conditions and `unused()`; a "Last used" column when any problem has a use; `validate(strict=True)` and `rights_notes`; `used` command, `search --unused-since/--course`, `validate --strict`; the `new` template shows the fields commented out, with an empty `[provenance] origin`. Tests: 6 more (19).

### 23. Scoring answers automatically

**Goal (the user, 2026-12-25).** Rubrics fill in scores for correct answers by themselves, so the grader marks only what needs a person.

**What the user asked for.**

- **Every rubric item's values go into the solution hashes,** so they can be checked.
- **Find answers are checked by name:** the student's variable of the same name.
- **Other rubric items are checked against everything the student's notebook holds,** quantities and objects, for a match that may be a correct answer under another name.
- **Close matches are summarized in a note to the grader.**

**What it builds on.**

- rubric items from `%%showcalc` markers, with `find` marking the answers (feature 20);
- `solution_hash` (`hashq`: base units, 3 significant figures, and a first-figure check);
- the score sheet, mistake codes and `fill_rubrics()` scoring rules ([rubrics.md](rubrics.md#grading-a-class)), grading packets, and grading by copy number (D122);
- `build --execute`'s headless runner;
- D86 (open): generating the hash and check cells from `find` markers.

**Decided (the user, 2026-12-25): D136–D141 as proposed, with two hash files in D137** ("One is passed to the students and only contains the find values, the other is kept by the instructor and contains hashes for all intermediate tests").

- **D136, the values a rubric item records.** When a marked line runs in the solution, its item records what the line assigns: each target as the solution writes it (`T[2]`, `Wdot_T`), its value in base units, its display units, and whether it's a `find` answer.
  - A marked `kj.Summary` records its quantities. A marked `if` records its branch's assignments.
  - Items with no value are graded by hand as now: `#=` lines, text, `==` checks, Markdown items and loops.
  - Two new marker words:
    - `#[3 manual]` keeps a valued item out of automatic scoring, where the method earns the points;
    - `#[3 tol=5%]` widens "correct" for a value read from a chart.

- **D137, two hash files.** The build writes both from the solution's rubric items, replacing hand-written `store_solutions` cells (D86):
  - **The students' file,** `.solution_hashes` at the top of the problem folder, holds the `find` answers only, in the format `check_solutions` reads. An assignment's `checks: none` (the default for exams) leaves it out until the exam is over; `checks: find` is the default otherwise.
  - **The instructor's file** (in plain text as `Instructor/<name>-Answers.toml` since D146), `Solution/<name>-Hashes.json`, holds every valued item: its ID in the problem's rubric (`a.3`), its points, whether it's a `find` answer, and its targets' hashes in the same format, plus their values. It's the instructor's, like the rubric (D123), and never handed out.
  - **Grading reads the instructor's file.** Its hashes say "correct" as `check_solution` does; its values find close matches, which hashes can't.
  - *A caution:* a hash of a 3-figure value doesn't hide the value from a student who hashes every 3-figure number, which is about 50,000 tries, a second's work. That's why the students' file holds only the answers they're asked for.

- **D138, collecting a student's values.** `check_submissions(students, problems, notebook="Submissions/{student}/{problem}.ipynb", output="Checks")` works on each student's notebook (by copy number for numbered exams):
  - It runs the notebook headless in the course's kernel, in a temporary copy of its folder, with a time limit per cell.
  - It goes on past errors and records each one with its cell.
  - At the end it collects everything the namespace holds: names bound to quantities, numbers and arrays, and every entry of the states, processes and other quantity tables (`T[2]`, `q[2,3]`). These go to `Checks/<student>-<problem>.json`.
  - This runs students' code on the grader's computer, as nbgrader does, but in its own process.
  - *Considered:*
    - reading values from the saved outputs, which show rounded values and miss everything not printed;
    - checking in the student's kernel at submission, which trusts their environment.

- **D139, matching.** Each of an item's targets is compared with the student's values:
  - **By name:** the student's value of the same name. It's correct when it agrees at the stored significant figures, as `check_solution` decides (or within `tol=`).
  - **By value**, for a target not correct by name: any value of the same dimensions that agrees, which means "found under another name".
  - **Close:** within 2% (`grading.close`), or agreeing apart from a typical slip: the sign, a factor of 1000, a 273.15 offset (°C for K), or a plain number equal to the value in the solution's display units (units dropped).
  - **An item is correct** when all its targets are.

- **D140, what's scored automatically.**
  - An item correct by its own name gets full points: a `find` answer, and any other valued item whose variable has the solution's name.
  - A value found under another name, or a close one, is never scored, only listed for the grader.
  - Nothing ever loses points automatically: an item that isn't correct stays blank, so `fill_rubrics()`'s "a blank is not full credit" still holds.
  - Scores go into the score sheet's blank item cells only, so checking again never overwrites a grader's entry. Each gets a green fill and a comment saying what matched.
  - A grader's number replaces a score. A mistake code needs the item's cell cleared, since a number entered wins (as now); `fill_rubrics()` lists a code whose items all carry numbers.
  - Part and problem rows aren't filled; they add up from their items as now.

- **D141, the note for the grader.**
  - **In the grading packet:** a Checks page at the start of each student's section lists, by part:
    - the items scored, with the student's name and value;
    - values found under other names, beside the solution's name and value;
    - close values, with the difference and the likely slip;
    - items with nothing found;
    - cells that raised errors (values after them are missing, so look at the work).
  - **In the score sheet:** the same, item by item, as cell comments.
  - **For the class:** `Checks/summary.csv` (items by students: correct, renamed, close, none) shows items nearly everyone misses, which usually means a rubric or problem error.

- **Versions** (feature 22): each version has its own answers file (in the version's own `Instructor/` folder, not `-Answers-B.toml` as first planned), and each copy's version comes from the assignment's page map (D134).

**Steps.**

1. ~~**Values and hashes** (D136, D137): item values in the rubric payload, the two hash files, `checks:` for what students get, `manual` and `tol=`.~~ (done 2026-12-25)
   - ~~**The layout's three folders and the answers in plain text** (D145-D147, the user's, 2026-12-25).~~ (built 2026-12-25)
2. ~~**Collecting** (D138): `check_submissions()` and `kilojoule rubric check`.~~ (done 2026-12-25)
3. ~~**Matching and scoring** (D139, D140): auto scores in the score sheet's blank cells, with comments.~~ (done 2026-12-25)
4. ~~**The grader's note** (D141): the packets' Checks pages and the class summary.~~ (done 2026-12-25)
5. ~~**Generated check cells** (D86) in student versions, for the items `checks:` hands out.~~ (done 2026-12-25)
6. ~~**Versions**, with feature 22's assignments (step 4 there).~~ (done 2026-12-25)

Pilot: ME325 Exam 2 P1 (converted 2026-12-24), with made-up student notebooks (right, renamed, close and wrong answers), before a real class.

#### Step 1, done 2026-12-25: values and hashes

- **Recorded values** (`display.py`): a marked statement's values are read right after it runs (`_assigned`), so a name the cell assigns again later keeps the line's value; one still unknown then is read again when the payload is made (the solver's). A rubric item's payload gets `values` (`target`, `find`, `value`), and `manual` and `tol` when set. An `if` gives the assignments its branch ran (`_Shown.assigned`, outside loops); a `Summary`/`Quantities` of named quantities gives those (`Quantities.names`); loops, text, `#=` lines and `==` checks give none. `find` entries get `value` too.
- **A value's record** (`rubric/_answers.py`, `value_record`): its magnitude in base units (a list for an array), the base units in ASCII (`kg*m**2/s**3`) and its display units; text, objects, booleans and non-finite values have none.
- **Numbering:** the rubric builder carries values through `[+]` (added to the item before) and numbers each part's scored items as `score_rows` does (`RubricBuild.values`, `a.3`); a test checks every valued item's points against its score-sheet row.
- **Hash files** (`write_hashes`): the instructor's `<name>-Hashes.json` beside the rubric (schema 1: source, sigfigs, items with item, points, label, find, manual, tol and targets, each target's `hashes`, `first_sigfig_hashes`, `units`, `sigfigs` as `store_solution` writes them, plus `value` and `find`); the students' `.solution_hashes` with the `find` answers, keeping the entries of the solution's own `.solution_hashes` (hand-written `store_solutions` cells). A hash from a recorded base magnitude is the one `hashq` makes from the quantity, so `check_solution` reads the generated file unchanged (tested).
- **Builds:** `build_problem(checks="find")` and `build --checks find|none`; assignment files' `checks:` (default `none` with numbered copies, else `find`) and `build_assignment(checks=)`. `checks: none` removes a students' file written before, with a warning. The instructor's file is removed when the solution has no valued items left.
- **Markers:** `manual` and `tol=5%` (a percentage, 0–100) on rubric items only; `[manual]` alone is an ordinary comment. `flat_targets` moved to `rubric/_markers.py` for `display.py` and the student export.
- Not yet: generated check cells (step 5), and recording the version (feature 22).
- Tests: `tests/test_rubric_values.py` (9); `tests/test_unknowns.py`'s find tests check the new `value`.

#### The three folders and the answers, built 2026-12-25 (D145-D147)

The user asked, starting step 2: "The instructor solution provides a plain text solution file in place of the hash file. Add an Instructor folder to the build exports: ./Student: worksheet pdf, empty .ipynb; ./Instructor: rubric/, plain text solutions; ./Solution: worksheet pdf, solution notebook stripped of rubric/grading content and markers, solution hash, figures/, tables/, or relative files needed by the notebook", then "Add a .md notebook export to /Student, /instructor, Solution/". They chose the source at the folder's top and TOML for the answers.

- **Layout** (`assignments/_layout.py`): `in_layout(notebook)` (an `Instructor` folder or a `problem.toml` beside it), `student_path`, `solution_path`, `rubric_path`, `worksheet_folder`, `answers_path`, `source_of`. `ProblemFolder(folder, notebook, name)`: `.solution` is now the handed-out copy, `.notebook` the source. `find_problem` takes the folder, a generated folder, the source or a generated notebook; a folder in the older layout gets an error naming `layout`. A notebook outside the layout keeps the older defaults.
- **Build** (`build_problem`): makes `Instructor/` first, then the worksheet (LaTeX and map in `Instructor/Rubric/`, `\graphicspath` back to the source's folder for raw cells' figures), the student version (the worksheet PDF copied in by the student export from where the map's file is), the solution handed out, the rubric, the answers and hash files, the exports of the handed-out copy, and the three Markdown files.
- **The solution handed out** (`assignments/_solution.py`): markers out of code (`_clean_code`, display options kept), Markdown comments out (`_clean_markdown`), marker comments out of raw cells, cells calling `store_solutions`/`export_rubric`/`export_student`/`export_worksheet`/`build_problem`/`build_assignment`/`write_answers` left out, a cell left empty by that left out, `rubric` dropped from outputs' `kilojoule` metadata. `needed_files` (Markdown links, raw `\includegraphics`/`\input`, string literals in code naming files under the folder, outside the generated folders) is shared with the student export, which now copies the files kept code names too.
- **Answers** (`rubric/_answers.py`): `write_answers(notebook, answers=, hashes=[folders], remove=[folders])` replaces `write_hashes`; `answers_text`, `answer_line` (6 significant figures in the shown units, base value in a comment; an array as `{ value = [...], units = "..." }`; a dimensionless value as a number), `read_answers` (quantities back). `RubricBuild.values` now lists every scored item, valued or not. A `find` entry saved without a value (a notebook saved before step 1) is reported.
- **Markdown** (`assignments/_markdown.py`, `export_markdown`): front matter (title, source, generated_by); raw cells left out; `align`/`equation`/`gather` as `$$` display math (`aligned`, `gathered`), bare or wrapped; images and attachments to `<name>_files/`; links to files beside the source rewritten when the Markdown is elsewhere (`Instructor/`).
- **Elsewhere:** `rubric_for(entry, base)` and `write_rubric`'s default follow the layout; publishing copies `Student/` and, once released, `Solution/`; the bank reads `problem.toml` at the folder's top and skips `Student`/`Instructor`; `layout` moves a loose notebook to its folder's top, or a D123 folder's source up out of `Solution/` (keeping the hand-written `.solution_hashes`, replacing the older build's copies, removing CoCalc's `.sage-jupyter2` files).
- **Course folders** move with `layout FOLDER` and are built again; `Courses/tools/build.py` writes the new layout (done 2026-12-25, below).
- Tests: `tests/test_problem_folder.py` (rewritten, 19), `tests/test_rubric_values.py` (11), `tests/test_course_publish.py`, `tests/test_problem_bank.py`.
- **Course folders moved** 2026-12-25: `Courses/tools/build.py` writes the new layout; HT 1–4 and the ME325 and ME590 Module 0s rebuilt (answers unchanged against the backup), HT/Legacy moved only (deprecated), ME590 Ex10.2/HW10 moved and built. The old ME325 homework stays in the older layout until it's brought up to date.

#### Step 2, done 2026-12-25: collecting (D138)

- **`check_submissions(students, problems, notebook="Submissions/{student}/{problem}.ipynb", output="Checks", kernel_name=None, timeout=60, again=False)`** (`rubric/_check.py`): for each student and problem, the notebook the pattern finds (glob wildcards, as the packets' patterns), run with nbclient in the notebook's kernel, in a temporary folder with the notebook's own folder's files (only when the pattern gives each student a folder) over the problem's `Student/` files (a problem given by its folder), `allow_errors`, `interrupt_on_timeout` (a stopped cell is recorded as `Timeout`). `KILOJOULE_NOTEBOOK` names the copy. Cells calling `export_html`/`export_pdf` or the build's tools aren't run.
- **Collecting** (`rubric/_collect.py`): a last cell, `import kilojoule.rubric._collect as _kj_check; _kj_check.collected(globals())`, shows one output of type `application/vnd.kilojoule.check+json`: each name bound to a quantity, number or array (`value_record`, as the answers record them; an array over 10,000 elements by its shape), and each table entry by the name code writes (`Column.entry_index`, unparsed: `T[1]` for `T['1']`, `q[2, 3]` for `q['2-3']`), from columns bound to names and from tables' unnamed columns. Left out: `_` names, modules, functions, classes, and objects still the library's own (`pi` from the star import; a student's `pi = 3` is kept).
- **`Checks/<student>-<problem>.json`** (schema 1): student, problem, notebook and its SHA-256, when, the time limit, `failed` (a kernel that wouldn't start or died, a kernel without this kiloJoule), `errors` (cell, name, value, first line), `skipped_cells`, `values`, `tables` (entry -> column name), `skipped`. A check is run again only when its notebook changed (`again=True` runs it anyway). `read_check()` reads one back.
- **CLI:** `kilojoule rubric check --students FILE|covers.csv --problem P (repeatable) --notebook PATTERN -o Checks --timeout --kernel --again`.
- **A fix from the pilot** (`display.py`): a `find` answer still unknown when its line ran (assigned `Unknown(...)` and found by the cell's solve, as in HT 2.6a, 2.8a, 2.10b and 0.13b) is read again when the output's metadata is written, as rubric items' values were, so it gets its hash.
- **Pilot:** ME325 Exam 2 P1 (a scratch copy moved into the layout and built) with four made-up students: the solution as is, an answer renamed, one 1.5 % off, and one with a cell raising an error. Each collected 44–47 values in about 9 s; the renamed answer is there under its new name, the close one with its value, and the values after the error are missing, with the error recorded. The solution's export cell (`export_html`) failed in every run until export cells were left out.
- **Shorter paths** (from the course migration, the HT session's report): in the layout the worksheet's figures go to `Instructor/Rubric/Worksheet-files/` (`WORKSHEET_FILES`) and each folder's Markdown images to `Markdown_files/` (`MARKDOWN_FILES`, `export_markdown(files=)`), not `<title>-Worksheet-files/` and `<title>-Solution_files/`: the title twice took a figure's path past 220 characters, and ME325's publish dry run listed 6 paths over 160. An older build's long-named folder is removed.
- Not yet: running several notebooks at once.
- Tests: `tests/test_rubric_check.py` (14, one in a real kernel), `tests/test_solver.py` (the solved `find` answer).

#### Step 3, done 2026-12-25: matching and scoring (D139, D140)

- **Matching** (`rubric/_autoscore.py`, `match_target`, `match_items`): each value an answers-file item records (`read_answers`, then `value_record`) against the check's values. Names compare as `canonical()` writes them (`T['2']`, `T[2]` and `T[ 2 ]` alike; `q['2-3']` as `q[2,3]`). *Correct:* the same name, the same dimensions (pint's dimensionality of the base units), and each element equal after `hashq`'s rounding at 3 significant figures (`SIGFIGS`), with a 1% prefilter so most pairs aren't rounded; `tol=` replaces the rounding with a share of the solution's value. *Renamed:* another name that agrees (the first, and up to three more in `also`). *Close*, on the same name only: units dropped (a dimensionless value equal to the solution's in its shown units or in base units), then the sign, a factor of 1000 either way, ±273.15 for a value in K, then within `close`. *Wrong* (including a value too large to have been kept) and *missing*. Values are shown in their own units with pint's `~P` format (`7.29 W/Δ°C/m²`).
  - The answers file keeps 6 significant figures in the shown units, so a solution value within a few parts per million of a rounding boundary could round the other way from the solution's own; the hashes students check against are made from the saved notebook, not this file.
- **Scoring** (`score_checks(rubric, scores, checks="Checks", problems=None, close=None)`, `ScoreResult`): the rubric's problems come from an assignment file's notebooks or a problem rubric's place in `Instructor/Rubric/` (`rubric_problems`), else `problems=`; each problem's answers are checked against the sheet's rows and points (an item that differs is left out with a warning). For each student column and problem, the check file `check_path` names. An item correct under its own names and not `manual` gets its points in its cell if blank and no part or problem above it has an entry: green (`FILL`), with a comment by `AUTHOR` ("kiloJoule"). A cell with that comment and still the item's points is the checker's: refreshed when checked again, or cleared (value, fill and comment) when the item is no longer correct or a grader has since scored a part or problem above it. Anything else is the grader's.
- **`close`:** `close="5%"` or `0.05`, else `[grading] close` from the `kilojoule.toml` files (`close_setting`; `grading` joins `TOOL_SECTIONS`), else 2% (`CLOSE`).
- **`fill_rubrics()`** warns about a mistake code entered for a student whose items all have numbers entered (it takes nothing off), the case D140 names.
- **CLI:** `kilojoule rubric score RUBRIC SCORES --checks Checks --problem P --close 2%`.
- **Pilot:** the scratch ME325 Exam 2 P1 given point markers (16 items, 5 `find`, one `manual`, one `#=` with no values) and built; the step-2 students plus a sign slip, units dropped and an answer in other units. All 90 expected cells were scored; the renamed resistance, the 1.5% `hbar_o`, the negative `q` and the unitless `L` were listed as renamed and close; the student with an error had a wrong `hbar_i` and three values missing after it; the answer in kW/(m²·K) was correct.
- Tests: `tests/test_rubric_score.py` (30).

#### Step 4, done 2026-12-25: the grader's note (D141)

- **Checks pages** (`rubric/_notes.py`, `write_note`, `note_path`): `<student>-<problem>-Checks.pdf` beside the checks, drawn with matplotlib (DejaVu Sans, TrueType so the text can be searched; the packets' contents pages use the PDF base fonts, which have no Δ or ·). The title, the problem and notebook, the points scored automatically of those checked, cells not run, then the errors (cell, first line, exception), then each part (the score sheet's plain-text label) with its items grouped as scored, correct but `manual`, renamed, close, not matched and not found, each item's label cut to one line and each value's line from `TargetMatch.text()`. Lines wrap by each style's font size; long lists run onto more pages.
- **Summary** (`write_summary`): `summary.csv`, a row per valued item in rubric order with its points, label and `correct` count (`n/checked`, `manual` counted as correct), a column per student (blank for no check).
- **Score sheet comments** (`score_checks`): every valued item's cell gets a comment by `AUTHOR` when blank or already the checker's: "Scored automatically", "Correct, but marked manual: score it by hand" or "Checked automatically, not scored", then the values. A cell cleared keeps a "not scored" comment; a blank cell with someone else's comment is the grader's and left alone. The problem's row gets the errors. `notes=True` (CLI `--no-notes`) writes the pages and summary; `ScoreResult.notes`, `.summary`.
- **Packets** (`build_grading_packets(checks=PATTERN)`): the Checks page first in each student's section, stamped "Checks, for the grader", a "Checks" line in the contents and bookmarks (before a combined PDF's parts); the page index records `checks_pages` per student, and `split_grading_packets()` starts each student's pages after them (an older index has none).
- **Pilot:** the step-3 pilot's seven students: a Checks page each (two pages: 15 items in 5 parts), comments on all 105 valued cells (90 scores, 15 notes) and the error on Max's problem row, and a packet of three students with their Checks pages first.
- Tests: `tests/test_rubric_score.py` (35 with step 3's), `tests/test_grading_packets.py` (2 more).

#### Step 5, done 2026-12-25: generated check cells (D86)

- **`student_notebook(nb, checks="find")`** (`assignments/_student.py`, `_check_cells`, `CheckCell`): each part's `find` answers (grouped as the scaffolds are, kept code's included) get a cell `kj.check_solutions(["Wdot_T", "T[2]"])` under a one-line comment, locked (`editable`/`deletable` false), id `check-<part>`. It follows the part's scaffold, or else the part's last kept code cell (a hand-written scaffold); a part with neither gets none, with a warning. The call uses the alias kept code imports kiloJoule as (`import kilojoule as X`), else imports `check_solutions` itself. Kept code calling `check_solutions()` already means none are added, with a warning. `_part_range` is shared with the scaffolds.
- **Where it applies:** `build_problem(checks=)` and `build_assignment(checks=)` pass their checks to `export_student`, so numbered copies (`none` by default) get none; `export_student(checks=None)` and `student --checks none` stay as before by default. `StudentVersion` gained a sixth field, `checks` (the tests that unpacked five now unpack six), and `StudentExport.checks` and its report list them.
- **Pilot:** the scratch Exam 2 P1 built again: five check cells, one after each part's scaffold, `kj.check_solutions(["hbar_i"])` and so on; the solution's values check as correct against `Student/.solution_hashes`, 20% off as incorrect (L's as partial, its first figure matching), and a missing name as incorrect.
- Tests: `tests/test_assignments.py` (5), `tests/test_rubric_values.py` (the build's checks).

#### Step 6, done 2026-12-25: copies with different versions

- **`score_checks()`** reads the assignment's page map (`read_dealt`) and compares each copy with the answers file of each problem and version it was dealt (`_dealt_answers`), scored in that problem's rows (`P1-2.a.1` for the second problem number 1 is drawn from; `Dealt.row`). Each answers file is checked against the sheet's rows once. A column that isn't a copy, a version without an answers file and a version whose points differ are listed by version. `ScoreResult.versions` and the report say which each copy has. `problems=` is refused, since the page map says.
- **`check_submissions(dealt=)`** checks only the problems each copy was dealt, with its version's `Student/` files; `problems` may be left out. Checks are named as the problem was given (name, ID or `P1`), and `score_checks()` and the packets' `checks=` find any of them (`Hand.names`; for scoring the latest, if there are several).
- **`check_submissions(copies=)`**: notebooks of numbered copies are named for the students, so they're found by `{name}` and the number typed in, as `combine_handwork()` finds them. The student's name is replaced in the errors recorded, and the Checks page leaves out the notebook's file name, since it goes in the packet of a grader who doesn't see names.
- **A notebook of the wrong version** is compared with the copy's own version all the same: nothing loses points automatically, and which numbers the student should be graded on is the grader's decision. It's listed, and noted on the Checks page and the problem's row.
- **Checks pages** take their item labels from the copy's own rubric, so the calculation shown has its version's values. `summary.csv` gets a `by version` column.
- **CLI:** `check --copies covers.csv --dealt ASSIGNMENT`, with `--students` and `--problem` then optional.
- **Pilot:** a scratch exam of three HT problems given point markers (HT-0003; one of HT-0037 and HT-0005 drawn), three versions and six copies, with made-up notebooks run in real kernels: right, renamed, 1.5% off, wrong, one with an error and one of another version. All 58 answers that were right for their copy's version, under their own names, were scored, and no others.
- Tests: `tests/test_assignment_versions.py` (4 more).

### 24. An editor extension (VS Code)

**Goal (the user, 2026-12-25).** A VS Code extension that makes kiloJoule easier to use.

**What the user asked for.**

- **Formulas:** search with live filters, read a formula's docs, insert it into the notebook, in a floating window, a panel or a side bar.
- **Snippets:** templates for students to build from, such as plots.
- **Figures:** a helper side bar for the figures library.
- **Workflows:** a side bar that runs their stages one at a time or together: submitting, exporting, building, distributing, grading. General tools perhaps apart from the instructor's and the student's.
- **Settings:** a helper for the config files.

**What VS Code allows** (checked in VS Code 1.151).

| Place | How | Use |
|---|---|---|
| Side bar | a view under kiloJoule's icon; the user can drag it to the secondary side bar (beside the notebook) or the bottom panel | the default |
| Tab | the same page as an editor, beside the notebook | reading a formula with room |
| Window | an editor moved into a window of its own, kept on top | a second screen |

An extension can't open a page directly in a window or choose its size: it opens a tab and moves it (`workbench.action.moveEditorToNewWindow`).

**How it's built (step 1; D162–D165).**

- **kiloJoule answers, the extension asks** (D162). `python -m kilojoule.editor` runs in the notebook's Python and answers lines of JSON. So the view shows the formulas of the kiloJoule the notebook uses, a course's own among them, and the extension holds no copy to keep in step. It reads the notebook's `setup()` line for the textbook and profile, and never runs a cell.
- **Plain JavaScript in `vscode/`** (D163): no build step and no Node. `tools/build_vscode.py` packages the `.vsix`; `tools/test_vscode.py` runs its tests in a VS Code of its own.
- **Inserting** (D164): a call becomes a snippet, so Tab goes from argument to argument, each filled in with its symbol's name (`T_inf=T_inf`). An option not chosen is a list that starts at `...`, so none is chosen by accident. One chosen in the view leaves out the arguments only the others use, as does `template(geometry="sphere")`.

**The rest** (D165–D167 decided 2026-12-25, D168 2026-12-26).

- **D165, two extensions** (decided): `kilojoule` for everyone (formulas, snippets, figures, the student's workflow) and `kilojoule-instructor`, which needs the first and adds building, publishing and grading. Students never see grading buttons, and the instructor's can be installed from a file and never published. *Considered:* one extension with a role setting, simpler to release but with the instructor's tools in every student's copy.
- **D166, workflows as task lists** (decided: steps in a visible terminal): each workflow is a tree of steps for the folder in use, each with its state (up to date, out of date, not run) and a run button, and **Run all** on the workflow. Steps run the command lines that exist (`kilojoule.assignments`, `rubric`, `course`, `problems`) in a terminal, so what ran can be read, copied and run without the extension. Publishing shows its `--dry-run` first and asks. The states need a new `python -m kilojoule.editor` method that compares each output with its sources.
  - *Student:* set up the course (`uv sync`), update the files, check answers, export for submission.
  - *Instructor, a problem:* run, build, check versions, validate.
  - *Instructor, a course:* build what's out of date, versions, publish, push.
  - *Instructor, grading:* sort scans, check notebooks, score, packets, fill in rubrics, link names.
- **D167, snippets from kiloJoule** (built, step 2): each a notebook-tested file in the package (`kilojoule/snippets/`), listed with a picture of what it draws and inserted with Tab stops, so the tests run them and a course can add its own in a `snippets` folder beside its `kilojoule.toml`. *Considered:* a VS Code snippets file in the extension, which nothing would test and other editors couldn't use.
- **D168, settings** (built, step 4): a view of the `kilojoule.toml` files that apply to the notebook, in order, with what each sets; a JSON schema made from kiloJoule's own parameter list, for completion and checking as the file is edited; the same for `bank.toml`, `problem.toml` and course files. *Considered:* forms for every setting, a lot of interface for files edited a few times a term.

**Steps.**

1. ~~**Formulas** (D162–D164): the view, the window, inserting.~~ (built 2026-12-25)
2. ~~**Snippets** (D167): a first set of plots (a line, a property plot with states and processes, a parametric study), tables, a solver cell, an optimizer cell.~~ (built 2026-12-25)
3. ~~**Student workflow** (D166, D169–D171), before the spring term.~~ (built 2026-12-25)
4. ~~**Settings** (D168, D172).~~ (built 2026-12-26)
5. **Instructor's extension** (D165, D166, D198–D201, D203–D207): ~~building and publishing~~, ~~grading~~ (built 2026-12-26).
6. **Figures:** ~~`figstyle.py` becomes `kilojoule.figures`~~ (D208–D210; built 2026-12-26), ~~then a gallery of its parts and `kilojoule.schemdraw`'s, inserted as the formulas are~~ (D217; built 2026-12-26).

#### Step 1, built 2026-12-25: formulas

- **`kilojoule/editor.py`:** `hello`, `context`, `formulas.find` (on `Browse`, the widget browser's state), `formulas.show`, `formulas.call`, `formulas.python`. `read_cells` finds the import's name and the last `setup()` whose arguments are written out.
- **`Formula.template(**options)`**, and `formulas/_code.py`'s `call_parts` (`Call`, `Argument`), which the template and the snippet share. The 1,810 templates without options are unchanged.
- **`vscode/`:** `src/backend.js` (finds Python: the setting, the Python extension's, a `.venv`), `src/notebook.js` (the notebook used last, inserting), `src/formulas.js` and `media/` (the page). VS Code's own Markdown and KaTeX draw the formulas.
- **Found by drawing all 288 formulas:** `exact_series_heat_transfer`'s cases table lost a `\left(` (`_brackets_match`), and an option's `_` wasn't escaped in `\text{}` (`lumped_radiation_time`). Both fixed.
- Not yet: charts (`.charts`) in the view; publishing to the Marketplace (the user's account); JupyterLab, which `kj.formulas.browse()` serves.
- Tests: `tests/test_editor.py` (20), `vscode/test/suite.js` (10, in VS Code).

#### Step 2, built 2026-12-25: snippets

- **`kilojoule/snippets/`:** 24 TOML files in `library/` (plots, diagrams, tables, solving, design, data), each with VS Code's Tab stops and the example data it runs with. `kj.snippets.search()` and `get()` show them in any notebook. A course's own go in a `snippets` folder beside its `kilojoule.toml`, the user's beside their settings file; one with the same file name replaces kiloJoule's.
- **What each gives** is a picture or Markdown in `outputs/`, made by `tools/build_snippet_outputs.py`. Run it after changing a snippet.
- **Inserting:** the imports the notebook doesn't have are added, `kj.` becomes the name the notebook uses, and the example data goes in a cell above if asked for. Among other code it's one piece, without `%%showcalc`.
- **The extension** (0.2.0): `src/view.js` and `media/page.js` hold what the views share, so a third view needs only its own search, drawing and inserting.
- **Found on the way:** math functions of a `kj.Variable` raised an error outside an equation (`SubstanceQuantity.__array_ufunc__` now makes them expressions); a notebook hidden while a window opened was no longer the one inserted into.
- Not yet: special functions (`erf`, `J_0`) of a `kj.Variable`; saving a cell as a snippet.
- Tests: `tests/test_snippets.py` (each snippet runs in a kernel), `tests/test_editor.py`, `vscode/test/suite.js` (16).

#### Step 3, built 2026-12-25: the student's workflow

- **`kilojoule/homework.py`** (D169): `check` and `export`, on the command line and in Python. They run a copy in a fresh kernel in the notebook's folder, so its `kilojoule.toml` and data are found, and add a cell of their own that asks `.solution_hashes` how each answer is. Export cells are skipped, as `kilojoule.rubric`'s check does.
- **`Submission/`** (D170) holds the notebook as it ran and its PDF or HTML, as `[homework] format` in the course's `kilojoule.toml` says, in the notebook's folder or the assignment's. An assignment leaves out notebooks not started (their cells are as they were handed out), solutions, and the `(mine)` copies an update keeps.
- **States** (D171): each run leaves a fingerprint of the cells' sources in `.ipynb_checkpoints/<name>.kilojoule-homework.json`. Running cells doesn't put a check out of date; changing one does. `homework.show` and `course.show` in `kilojoule/editor.py` give them to the extension. The course's software is asked of `uv sync --check` by the extension itself, as there may be no Python yet.
- **The extension** (0.3.0): `src/steps.js` is the list of steps, with states, the terminal and **Run all**, which the instructor's extension can use; `src/homework.js` is the student's. kiloJoule's own Python stops while `uv sync` runs, because Windows won't replace files that are open.
- **Tried for real:** a clone with no `.venv`, then one whose instructor added a package: **Run all** installed, updated, and installed again.
- **Fixed on the way:** a published assignment's hand work went at the start of every problem, whole, as the notebooks carry only their own problem's map; `export_html(show_code=True)` hid the code.
- **Turning in** (D202, built 2026-12-26): `turn-in` and the view's step open the `Submission` folder and the page the course's `kilojoule.toml` names, `[homework] turn_in` or the assignment's own in `[homework.pages]`. The student uploads. Work changed since its files were made stops it. `lc course assignment create`, in local-canvas, makes the Canvas assignment and prints the line for `[homework.pages]`.
- Not yet: Module 0's setup guide and pages on turning in work teach the commands.
- Tests: `tests/test_homework.py` (18), `tests/test_course.py`, `tests/test_editor.py`, `vscode/test/suite.js` (24).

#### Step 4, built 2026-12-26: settings files

- **`kilojoule/settings.py`:** `files`, `check`, `schema`, `complete`, `hover` and `template`, in Python and as `kilojoule settings`. `check` runs the checks kiloJoule makes when it reads a file, so the two can't disagree, and adds what's passed over without a word: a `[display]` section in a course's file, a misspelled key in `[homework]`.
- **`kilojoule/_toml.py`** says where each key and value is in a file, finished or not. `tomllib` gives no positions. The two agree on the 992 TOML files of the package and the courses.
- **`kilojoule/_settings_schema.py`** makes the JSON Schemas from `kj.params`: each check function in `_params.py` carries the schema of what it takes (`_takes`).
- **`problems/_bank.py`** gives each message the keys it's about, so it can be marked in the file.
- **The extension** (0.4.0): `src/settings.js`, on step 3's `src/steps.js`, and colors for the three files, as VS Code knows no TOML by itself. A notebook hidden by its settings file is still the one in use.
- Not yet: course and assignment files (Markdown with YAML front matter), which `kilojoule.course publish` and `kilojoule.assignments build` check. They go with the instructor's extension.
- Tests: `tests/test_settings.py`, `tests/test_toml.py`, `tests/test_editor.py`, `vscode/test/suite.js` (29).

#### Step 5, first part, built 2026-12-26: building and publishing

- **`kilojoule/assignments/_record.py`** (D199): what a build read and wrote, and `problem_status`, `assignment_status`. A folder built before there was a record is judged by its student version, which names its source's SHA-256.
- **`kilojoule/_course_build.py`** and `kilojoule course build` (D200): everything a course file publishes, in order, building only what's out of date; `course_status` for the editor, with the clone's commits to push and the dates ahead.
- **`kilojoule/_course_check.py`** (D201): `settings.check` for course and assignment files, by the code that publishes and builds them, which now collects every mistake with its place.
- **`vscode-instructor/`** (0.1.0): the Build and Course views, on the first extension's `StepsView`, `Checker` and `Kilojoule`, which it gets from that extension's `activate()` (`api: 1`). `tools/build_vscode.py` packages both.
- Not yet: completion in course and assignment files.
- Tests: `tests/test_course_build.py`, `vscode-instructor/test/suite.js` (9).

#### Step 5, second part, built 2026-12-26: grading

Documented in [grading.md](grading.md).

- **`kilojoule/grading/`** (D203, D204): a grading folder and its `grading.toml` (`_folder.py`), what each step does (`_steps.py`, on the functions of `kilojoule.rubric` and `sort_scans`), and how each stands (`_status.py`), which the command line and the view both show, so they agree. `.kilojoule-grading.json` has each step's inputs by SHA-256.
- **Late work:** `check` and `combine` do only new and changed notebooks and scans; `sheet` adds columns (`rubric.add_students`). `rubric.sheet_progress` counts who's finished.
- **Marked packets** (D205) aren't built again.
- **Every assignment is graded as dealt:** `Grading.given()` makes a `Dealt` for a class that all has the same problems, so there's one path for one problem, an assignment, numbered copies, and copies that differ.
- **The view** (`vscode-instructor/src/grade.js`, 0.2.0) uses the assignment's Python, since the folder is kept apart from the course. Names are picked from the class list (D206).
- **Fixed on the way:** sorting again blanked the names typed into `covers.csv`; an answer in percent was written as a fraction of one, and never scored.
- Not yet: returning the PDFs and scores through Canvas.
- **Several exports at once** (D221, built 2026-12-27, `kilojoule/rubric/_exporting.py`): `export_pdf` works in the notebook's folder, the whole process's, so a few Python processes each take one after another. All the notebooks are found first, since an export writes files beside them. One notebook handed in by two students is exported once at a time, and one that fails is tried again by itself. Measured with 3 problems' solutions as made-up students' work: 24 s a PDF one at a time, 6 s with six at once (12 processors, others in use), about 350 MB each, the same pages.
- Tests: `tests/test_grading_folder.py`, `vscode-instructor/test/suite.js` (14).

#### Step 6, first part, built 2026-12-26: the figures module

- **`kilojoule/figures.py`** is the prototype `figstyle.py` with its tokens and parts unchanged. New: `drawing()`, `save()` for a schemdraw drawing, powers of ten in `qty()`, a warning when `use_style()` wasn't called, and an error that lists the materials for one that isn't there. It no longer switches matplotlib to `Agg`, which would stop a notebook's plots from showing.
- **Checked:** the 147 figures of the 15 `figures.py` files that use the prototype, drawn with it and with the module: every SVG and PNG identical.
- **`kilojoule.schemdraw.thermo`:** a `Pipe` replaced the dictionary schemdraw's `params` look through, so it never saw its drawing's settings; and its state circles were sized for the padding older schemdraw put around text. An ME321 cycle diagram changes only in its circles.
- **Pictures** for [figures.md](figures.md): `python tools/build_figure_docs.py`. Tests: `tests/test_figures.py`.
- **Next:** the prototype's `figstyle.py` becomes a few lines that hand over to this module, once it's in the course's kiloJoule; then the gallery.
- **Decided by the user 2026-12-26 (D209, D210), built the same day:** gray fluids, ANSI section lines, one large heat arrow, PDF with `.pgf` as an option, and the style as the cycle components' default. The identical-figures check above was made before these; course figures change when they're next drawn.

#### Step 6, second part, built 2026-12-26: the figures gallery

- **`kilojoule/gallery/`** (`kj.gallery`): 40 parts in `parts.toml`, each with the code around it in its picture. `Part.whole()` is a cell that draws the picture and `Part.alone()` is the part for a figure already started, both in the notebook's own names and without what it already has.
- **Pictures:** `python tools/build_gallery.py [ID ...]`, 80 kB in all, so a search sends them with its answer.
- **`kilojoule/editor.py`:** `figures.find`, `figures.show`, `figures.insert`. A cell that isn't valid Python yet, such as a `with` block with nothing in it, is now read a line at a time for its imports, for snippets too.
- **The Figures view** (0.6.0): the list is a grid of pictures. In the JupyterLab extension too since 2026-12-27 (asked for by the user): the same page, tried by `tools/test_lite.py --only views`, which runs the figure it inserts.
- Tests: `tests/test_gallery.py` (every part draws, and every part of `kj.figures` and `thermo` is in the gallery), `tests/test_editor.py`, `vscode/test/suite.js`.

#### In a browser, built 2026-12-26: a JupyterLite site

Documented in [lite.md](lite.md). Not one of the steps above: it came from asking where else kiloJoule's interface could run.

- **Two fixes in kiloJoule:** `nbconvert` and `ipynbname` aren't required where `sys_platform` is `emscripten` (they need tornado and pyzmq, which have no browser builds; only `export.py` uses them, lazily), and `solver._timed` does the work itself when no thread can start, with no time limit.
- **`tools/build_lite.py`:** the wheel, four notebooks made from `kj.snippets`, and `jupyter lite build` with a `pyodide-lock.json` that has kiloJoule, so there's no `%pip install` cell. Pyodide comes from its CDN; the site is 27 MB. ipywidgets is loaded as the kernel starts, since no cell imports it.
- **Found on the way:** Pyodide 314.0.8 ships sympy 1.14 with mpmath 1.4.1, which sympy's metadata refuses (`mpmath<1.4`), so the lock is resolved with an override; `jupyter lite build`'s `--pyodide-lock-wheels` option doesn't take a value on the command line (0.9.0), so the script writes `jupyter_lite_config.json`.
- **`tools/test_lite.py`** runs the site's notebooks in a browser with Playwright.
- **`.github/workflows/lite.yml`** publishes the site to GitHub Pages on each release. Two repository settings are needed first (lite.md).
- Not yet: Firefox and Safari; a `kilojoule.toml` beside a notebook; CoolProp's slow start in Pyodide (about 80 s), not reported to Pyodide; a JupyterLab extension for the formulas and snippets views, on a kernel comm.
- Tests: `tests/test_browser.py` (6), `tests/test_solver.py`.

#### In JupyterLab, step 1 built 2026-12-26: the Formulas and Snippets views

Documented in [jupyterlab.md](jupyterlab.md). The choices below are for review; they have no decision numbers yet.

- **One page, two hosts.** `vscode/media/page.js` asks a host for what it used to ask VS Code: its elements, messages, kept state and drawing (`window.kjHost`, VS Code's webview when there's none). The pages' HTML moved from `vscode/src/` to `vscode/media/skeleton.js`, which both extensions read. `page.css` is unchanged: JupyterLab's copy is nested in `.kj-page`, its `@media` rules made container queries, and `jupyterlab/static/lab.css` names each `--vscode-*` color after a `--jp-*` one.
- **The kernel answers, over a comm** (as recommended before this was built: no server extension, so it works in JupyterLite and where the kernel's Python is another). `kilojoule.editor.listen()` registers the comm's target; the extension runs it unseen before opening the comm. `Session(live=True)`: `context` there reads what the notebook set up and changes nothing, where VS Code's own process runs `setup()` and moves to the notebook's folder.
- **Plain JavaScript, no Node** (as D163): `jupyterlab/static/remoteEntry.js` is the module-federation container written by hand. It takes JupyterLab's own copies of `@jupyterlab/notebook`, `rendermime`, `apputils`, `ui-components` and `@lumino/widgets` from the share scope. *Considered:* the usual TypeScript template, which needs Node to build and a second package to publish.
- **In kiloJoule's wheel** (`[tool.setuptools.data-files]`), so `pip install kilojoule` is all there is to it. *Considered:* a package of its own with no requirements, lighter where JupyterLab's Python isn't the kernel's; it can be split off later.
- **Drawing:** JupyterLab's own Markdown and MathJax, as a notebook's Markdown cell.
- **Tried in** JupyterLite (JupyterLab's and Jupyter Notebook's interfaces, `tools/test_lite.py`), and by hand in a JupyterLab 4.7 server and Jupyter Notebook 7.7: the views, inserting, a restarted kernel, a notebook without kiloJoule in its cells.
- Not yet: settings for the `Comments` and `%%showcalc` defaults; the views in a tab of their own; what the views remember after a reload; a test in a JupyterLab server in CI.
- Tests: `tests/test_jupyterlab.py` (7), `tests/test_editor.py` (the comm), `tools/test_lite.py --only views`.

#### In JupyterLab, step 2 built 2026-12-26: Tab stops

Asked for by the user 2026-12-26. Documented in [jupyterlab.md](jupyterlab.md#using-it). The choices are for review, with no decision numbers yet.

- **`jupyterlab/static/stops.js`, written here.** `parse()` reads a snippet as `kilojoule/snippets/_syntax.py` does; the rest is a CodeMirror state field holding each stop's place, moved with the text as it's typed. It needs `@codemirror/state` and `@codemirror/view` only, which JupyterLab shares. *Considered:* CodeMirror's own `snippet()`, which is in `@codemirror/autocomplete`: JupyterLab doesn't share that module, and it has no lists to pick from.
- **A stop written twice** is selected in both places at once, so one typing fills both (JupyterLab's editors allow several cursors).
- **A list to pick from** is shown under its stop. The arrow keys write the choice before or after in the cell at once; Enter or a click keeps it and goes on. *Considered:* JupyterLab's completer, which is another extension's to open and would list the kernel's completions too.
- **The keys are taken in the editor**, ahead of its own. JupyterLab (4.1 and later) gives a key to the editor first and to its own key bindings after, so a binding for Tab never sees a Shift+Tab the editor used to take an indent off. The same three commands are also bound for a JupyterLab that looks at its bindings first (4.0); that path was not tried.
- **Escape** ends the stops and stays in the cell, as in VS Code; the next one leaves the cell.
- **At the cursor in a block**, the code's later lines start as the cursor's line does.
- **The setup cell** the views offer is VS Code's now, with the presets as a list.
- Tried in JupyterLite (both interfaces), a JupyterLab 4.7 server and Jupyter Notebook 7.7, with Chromium. `tools/test_lite.py --only views` presses the keys, and reads every snippet and every formula's call with `parse()` beside what the kernel reads of it.
- Not tried: Firefox, Safari, a composing keyboard (the keys are left alone while one composes), JupyterLab 4.0.

#### In JupyterLab, step 3 built 2026-12-27: the Homework and Settings views

Asked for by the user 2026-12-26. Documented in [jupyterlab.md](jupyterlab.md#checking-and-turning-in-homework). The choices are for review, with no decision numbers yet.

- **One list, two extensions.** What the two views list moved out of `vscode/src/homework.js` and `settings.js` into `vscode/media/groups.js`: groups, steps, states, notes and tooltips, with what a step does written as data (`run: {module, args, cwd, save, confirm}`, `act: {do: "show", file, line}`). VS Code turns a `run` into a command line for its terminal and JupyterLab into a request to the kernel, so a change to the words or the rules is one change. VS Code's suite passes unchanged. *Considered:* the same lists written again for JupyterLab, which would drift; and built in Python by `kilojoule.editor`, which pytest could check, but which would put the two views' wording in a third place and need times formatted for the reader's own clock.
- **A step runs beside the kernel** (`run`, `run.read`, `run.stop`): the kernel starts `python -P -m kilojoule.homework …` with its own Python, a thread collects what it writes, and the page asks for it a few times a second. So it needs no terminal and nothing on the server, the Python is the notebook's by construction, and the kernel stays free for cells. Only `kilojoule.homework` and `kilojoule.course` can be started. *Considered:* JupyterLab's terminal, which a hub may turn off, has no way to say a command ended or how, and needs a shell's quoting; and sending each line over the comm from the thread, which rests on a kernel's comms being safe from other threads.
- **Two names for a file.** `notebook.place` gives the notebook's path in the kernel and the folder JupyterLab shows, worked out from the path JupyterLab knows it by; the extension turns paths one way or the other from that. A file outside that folder (your own settings file, usually) can't be opened in JupyterLab, and the view says where it is.
- **In a kernel, `settings.show` reads what is.** The kernel's folder and the `setup()` line as written are kept at each `context`; what's applied is what the kernel's settings are, so before the setup cell runs nothing is listed as set.
- **Left out here:** **Set up the software** (`uv sync` would replace the files of the Python JupyterLab is running in; `uv run jupyter lab` does it at the start); the user's own choice of what to make (no settings of JupyterLab's yet); checking, completing and explaining a settings file as it's written (the file editor has no place for marks without `@codemirror/lint`, which JupyterLab doesn't share).
- **In JupyterLite** the Settings view works on the browser's files; the Homework view says a browser's Python can't start another.
- **A command opens its view alone**, the others folded, so four views share one side bar.
- Tried by `tools/test_lab.py` (new) in a JupyterLab 4.7 server and Jupyter Notebook 7.7 with Chromium: a check, a change seen, Run all, the files made, hand work chosen in JupyterLab's dialog and taken out, the settings listed, a file opened at a line, one written wrong and saved, your own made. `tools/test_lite.py --only views` tries what the two show in JupyterLite. Tests: `tests/test_editor.py` (the kernel's new methods), `tests/test_jupyterlab.py`.
- Not tried: a course folder's **Get the latest files** and an assignment's steps in JupyterLab (their rules are the ones VS Code's suite tries; the clicks here aren't), **Turn them in…**, a hub, Jupyter Notebook's file editor, a kernel other than ipykernel.

#### The Properties view, built 2026-12-27, in both extensions

Asked for by the user 2026-12-27: "a section in the extensions for material properties: finding a substance, loading the properties or looking up a state interactively in the sidebar, example code to use the library". Documented in [editor.md](editor.md#finding-a-substances-properties). The choices are for review, with no decision numbers yet.

- **One list for every property module** (`kilojoule/_property_finder.py`): realfluid's 137 fluids, each with its ideal gas where idealgas has one (**as** chooses), humid air, realfluid's liquids, solid's materials and surfaces, and the gases only NASA has, last. 1,565 in all; the first 300 are listed and the rest found by typing, since 1,200 gases of little use to a course would bury the fluids. *Considered:* a view for each module, which asks the reader to know where a substance lives before finding it.
- **Search** takes names, formulas, synonyms and CAS numbers, spacing aside, with a name or formula that is the words first (`CO` is carbon monoxide, then cobalt).
- **A state looked up in the view** (`properties.state`): the properties each model takes are fixed in a table (a fluid: two of T, p, x, v, h, s, u, rho), and what comes back is every property the model gives there, in the notebook's units, with the sources. It's worked out beside the notebook's values and changes none. A property that can't be had at a state is left out; if none can, the view says why.
- **Two things to insert:** the line that loads the properties, or the lookup as typed in the view, with the property under **find**. The lookup's state number is one Tab stop, mirrored, so `T_1`, `x_1` and `h_1` are renamed together. *Considered:* `kj.states.fix(1, water, …)` as a third; the example code shows it, and it can be added.
- **Example code** is written in the substance's own name with values of the reader's (`T_1`, `p_1`), since no one state suits every fluid. The tests run each kind's with values.
- **A page asks for more than the list and the one picked** through one new pair of messages (`ask`, `answered`), which both hosts pass to the view's own `answer()`.
- **Humid air's state is three values** (asked for by the user 2026-12-27): its pressure, a row of its own that starts at 1 atm, and two of its properties. The lookup passes `p=` with them, which `humidair`'s methods take, so it's right whatever pressure the notebook's object was loaded with; a pressure left blank is left out. *Considered:* the pressure as one of three rows to choose, which would let a state be given with no pressure at all.
- Tried in VS Code's suite (2 tests), in a JupyterLab 4.7 server with a fluid's state, and in JupyterLite with a solid's (`tools/test_lite.py`, `tools/test_lab.py`). Tests: `tests/test_property_finder.py` (19; every one listed loads), `tests/test_editor.py`.
- Not yet: mixtures of your own, the diffusion pairs, incompressible solutions (CoolProp's `INCOMP::`), a property diagram with the state marked, a state sent to the states table, and a picture of the view for the extension's readme.

#### The Plots view, built 2026-12-27, in both extensions

Asked for by the user 2026-12-27: "Add a section for plotting." Taken as a view of its own, beside Properties, since the sections asked for so far are each a view. Documented in [editor.md](editor.md#drawing-a-plot). The choices are for review, with no decision numbers yet.

- **Three kinds in one list** (`kilojoule/_plot_finder.py`): a fluid's six property diagrams and the psychrometric chart; one property of any substance or material against temperature; and the Snippets view's own plots and diagrams, shown and inserted as they are there. *Considered:* the builders alone, which would leave "a line plot" out of the section for plotting; and a plotting part inside Properties, which has no place for plots of the notebook's own data.
- **What's typed is a few boxes** the plot declares (`fields`), drawn by the page with no knowledge of the plot, so another kind of plot is a table entry and not a page.
- **Drawn in the view first** (`plots.draw`): the same calls the notebook would make, into a figure of matplotlib's own and not pyplot's, so no figure of the notebook's is touched and none is left open. The chart's progress display is caught. In VS Code the extension's own Python draws it, with the Agg backend.
- **The notebook's states are marked only where its table is:** in a kernel (JupyterLab), the states named are read from `kj.states` and drawn; VS Code's Python has no table, and says the notebook will mark them. *Considered:* running the notebook's cells to get them, which the views never do.
- **A property's range** is what's typed, or else where its values start and end, rounded inward to a round number, since a correlation's last value is often its poorest.
- **The code** is the library's own idiom: `Ts = water.Ts_diagram()` and `Ts.plot_state(kj.states[i])` in a loop, or a line plot of `property(T=T_plot)`. The line that loads the properties and the imports are left out when the notebook's cells have them.
- Not yet: processes between states and lines of constant property in the view; a plot of the notebook's own variables chosen from a list (a kernel could name them; VS Code would read the cells); a diagram's units.

### 25. Matrices, vectors and tensors

Asked for by the user 2026-12-25: matrix notation and equations, then index (Einstein) notation and vector calculus. Four steps:

1. ~~**Matrix notation**~~ (built 2026-12-26)
2. ~~**Matrix equations in the solver**~~ (built 2026-12-26)
3. ~~**Index notation**~~ (built 2026-12-26)
4. ~~**Vector calculus**~~ (built 2026-12-26)

#### Steps 1 and 2, built 2026-12-26

- **`kilojoule/_matrix.py`:** `vector`, `matrix`, `inv`, `det`, `norm`, `dot`, `cross`; the mark that makes an array a vector (D179); `MixedArray`, an array of quantities (D180).
- **Shown:** `render.py` (`_render_matrix_product`, `_render_matrix_call`, `_render_elements`) and `display.array_latex`. On a line that calculates with matrices, any 1-D array is a column.
- **Solved:** an unknown vector is a quantity whose array holds a symbol for each element (`d[0]`). The registry has one entry, `d`, and a matrix equation is one `Relation`. `solver.expand` makes an equation of each element just before the equations are matched to the unknowns, and `_gathered` puts the vectors back together for the report. `_linear` solves a linear block by elimination, scaled for elements in different units.
- **Checks:** `equations.scale` counts the size of a product's terms, |K| |d|, so rounding next to a 0 element isn't a difference.
- Not yet: matrix equations in the optimizer (it says so); eigenvalues in notation; sparse matrices.
- Tests: `tests/test_matrix.py`.

#### Step 3, built 2026-12-26

Documented in [matrices.md](matrices.md#index-notation).

- **`kilojoule/_index.py`:** `Index`; `Indexed`, an array with the name of each dimension's index, which `sigma[i, j]` gives; `tensor`, `kronecker`, `levi_civita`. A product sums its repeated indices as it's worked out, and a sum lines its terms up by index. An `Indexed` with no index left becomes a quantity (D185). A Kronecker delta is kept aside until another array gives its size (D188).
- **Lines:** `_showcalc/indices.py` reads and checks a line, and writes the sums out. `t[i] = …` runs as `t = kj.tensor(…, i)` (D186), and an error shows the line as written.
- **Solved:** `unknowns._indexed_vectors` makes an undefined array from the equation it's in. The solver lines the two sides up by index, then treats the equation as a matrix equation.
- **Shown:** `render._render_indexed`; the values are matrices with their indices as a subscript, and 3 or more dimensions only the symbol.
- Not yet: upper and lower indices; index notation in the optimizer.
- Tests: `tests/test_index_notation.py`.

#### Step 4, built 2026-12-26

Documented in [matrices.md](matrices.md#vector-calculus).

- **`kilojoule/_fields.py`:** `Cartesian`, `Cylindrical` and `Spherical` (D191), and `grad`, `div`, `curl` and `laplacian` on a quantity whose magnitude is an expression of `kj.Variable`s. A known field's derivatives are simplified, and float noise from terms that cancel is dropped, so that the curl of a gradient is 0 and not 1e-17. An unknown function's stay unevaluated, for the solver.
- **Shown:** `_showcalc/nabla.py`, which has the tables of each operator's scale factors for `#[expand]` (D193).
- **Index notation:** `kj.d(V[i])/kj.d(X[j])` (D194), in `_index.derivative`.
- **Points:** `calculus.at` takes several variables, vectors and arrays (D195).
- **Checked against:** the Cartesian operators at the same point, for a scalar and a vector field, in both curvilinear systems; the curl of a gradient; the harmonic functions of each system.
- Not yet: partial differential equations in the solver; line, surface and volume integrals; fields solved numerically.
- Tests: `tests/test_fields.py`.

### 26. Guides for the core

**Started 2026-12-27 (asked for by the user).** A review of the docs as Read the Docs would build them found guides for the newer parts and none for the core: the cell magic itself, units, `kj.setup()`, property diagrams, humid air, how a name becomes a symbol, and exporting. The cell's flags and markers were explained only in the rubrics guide.

- **Written:** [Calculations with `%%kilojoule`](calculations.md) (the cell, its flags and its markers in one place), [Units and quantities](units.md), [Setting up a notebook](setup.md) (with every setting, listed from `kj.params` itself), [Names and symbols](names.md), [Property diagrams](property-diagrams.md), [Humid air](humid-air.md) and [Exporting a notebook](exporting.md). The docs' contents start with them, under "Start here".
- **Moved:** shown equations, display forms, checked equations, equation labels, raw LaTeX and text with live values, from the rubrics guide to [Equations and text](equations.md). The rubrics guide keeps what a rubric adds and points there.
- **The examples are run.** `tools/build_guides.py` runs each page's code blocks in a kernel, as a notebook run from the top, and writes what each gives into the page between two comments, as an `> [!example] Output` callout. So a page is plain Markdown that reads in Obsidian, on GitHub and in the built docs, and its outputs can't drift from the library: `--check` fails when a page isn't what a build would make it. A block that raises or warns stops the build, unless the page says that's the point. The docs' older guides still have outputs typed by hand; they can take the same comments.
- **Left out on purpose:** `--comments` and `--passes`, deprecated under D224.
- **Added 2026-12-27:** [Installing kiloJoule](install.md) and [Your first notebook](first-notebook.md), first in the contents. The install steps were each run in a fresh folder with this checkout's wheel in place of the release: uv, pip in a virtual environment, and conda. The tutorial's cells are run by `tools/build_guides.py`, like the other guides', and were also run as a notebook in the freshly installed environment.
- **Added 2026-12-27:** the [reference](reference/index.md), written by hand in place of the page sphinx-apidoc made for every module. Twelve pages, grouped by what a notebook does, each a table of its names with a link to the guide and then each name's signature and docstring, which autodoc takes from the code. It has the names the generated pages had no entry for (`kj.setup`, `kj.params`, `kj.solve`, `kj.minimize`, `kj.Sources`, `kj.matrix`: each lives in a private module) and leaves out the internal and the deprecated modules, whose pages were most of the old reference. As a docstring is read for the docs, a starred argument (`:param **kwargs:`) is escaped, and a decision's number (`(D35)`, `(roadmap feature 14, D29)`) is left out, so the docstrings stay as they read best in the code (`docs/conf.py`). `tests/test_reference.py` fails when a page names something that's gone, or when a name on `kj` isn't on any page.
- **Docstrings for the user (2026-12-27, asked for by the user).** What the reference shows, 376 functions, classes and members in 62 files, has docstrings in one style: a summary with no period at its end; what else there is to know, with an example; then the fields, every argument in the signature's order (`:param name:`, or `:ivar name:` for what a result holds), `:returns:` and `:raises:`. A default isn't repeated: "(default: ...)" says what leaving an argument out means when the signature doesn't. What's for whoever works on the code (which helper does it, a decision's number) is a comment by the code now.
  - **Type hints** are on every one of those signatures. A module that has them starts with `from __future__ import annotations`, as 50 modules already did, so a hint is never evaluated when the module loads or by `inspect.signature`: a name that can't be imported there (a class another module needs first) can't break `help()`. `help()` and a notebook's `?` show the hints as text.
  - **In the reference**, each argument's type is beside its description and the signature stays short (`autodoc_typehints = "description"`). kiloJoule's `Quantity`, which Pint names `pint.SubstanceQuantity`, goes by its own name there.
  - **The rest of the library:** the fourteen docstrings in Google's or NumPy's layout (`common`, `friction`, `schemdraw.thermo`) are fields too, so one layout is used everywhere. The public functions the reference doesn't show got type hints later (2026-12-27: 1,226 functions, written from the types the test suite passes and checked against them; a test keeps every public function hinted). Their docstrings weren't rewritten.
  - **Kept so by tests** (`tests/test_reference.py`): hints on everything the reference shows, every argument described and in order, the style's rules, and no other layout anywhere in the library.
- **The heat transfer formulas' page, split by topic (2026-12-27, asked for by the user).** One page of 327 formulas was 3.9 MB with 3,828 pieces of math. A set's `set.toml` can now list pages, `[[pages]]`, and the rules that put a formula on one, `[[page_rules]]`: by its ID, or by what it applies to (a value, a list, or `true` for any value), the first rule it fits ([Formulas](formulas.md#pages-by-topic)). A set's own page lists its pages and every formula, each linked to its section, and keeps the sections of the formulas that fit no rule.
  - `heat_transfer` has twelve pages of 10 to 48 formulas, the largest 0.6 MB: steady conduction; fins; conduction in two and three dimensions; transient conduction; convection basics; external, internal, and free and mixed convection; boiling and condensation; heat exchangers; radiation; heat pipes and thermoelectric modules. The rules place 321 of the formulas from what they already apply to, and six are listed by ID. A test fails when a formula fits no page.
  - A formula's address follows its page (`Formula.docs_url`, through `FormulaSet.page_of` and `page_url`), so search results, a formula's own display and the editor's views need no change. Nothing was published at the old addresses.
  - The pages' anchors are HTML (`<a id="...">`), which Obsidian and GitHub take, and MyST warned about every link to one: about 3,200 warnings a build. The Sphinx extension now tells MyST of them as each generated page is read (`kilojoule.formulas._sphinx.Anchors`).
  - Checked in Edge and Chrome: every page's math, pictures and links. The single page hadn't finished its math after a minute; a topic page has in 1 to 15 s. Playwright's bundled test browser (its headless shell) crashes on three of the pages, as it did on the single page, where a wide formula's display math meets the theme's scripts; the installed browsers, of the same Chromium version, don't. Check a formula page with `channel="msedge"` or `"chrome"`.
  - `fluids` (125 formulas, 1 MB as one page) has eight pages of 8 to 31 formulas (2026-12-27, asked for by the user): basic relations and dimensionless groups; statics; flow in pipes and ducts; pumps, turbines and flow meters; external flow; open-channel flow; compressible flow; two-phase flow and porous media. Rules place 108 from `flow`, `phase` and `equipment`; the 17 that apply to no one kind of flow (Bernoulli, the Reynolds number, the dimensionless groups) are listed by ID, 16 on the first page and the Mach number with compressible flow. Friction in a heat exchanger's passages is with pipes and ducts; tube banks are with external flow.
  - Not split: `thermo` (63 formulas).
- **Found while writing, not fixed:** a line of constant property on a diagram (`plot_isobar`, `plot_isotherm`) draws a stray straight segment; a humid-air lookup given a plain number for a temperature or a humidity ratio fails with `'float' object has no attribute 'to'`; the humid-air states table showed two columns headed φ (`phi` and `rel_hum`; one since feature 27).
- Tests: `tests/test_guides.py`.

### 27. Nomenclature

**Asked for by the user 2026-12-27, built the same day (D229–D238, for review).** Every quantity kiloJoule defines has a full name, and a nomenclature links each full name to the symbol a course writes for it. The guide is [Nomenclature](nomenclature.md); property lookups by symbol are in [Property names](property-names.md).

- **Full names (D229).** Each table column has a full name (`kilojoule._setup.FULL_NAMES`): `temperature`, `specific_enthalpy`, `mass_flow_rate`, `heat_transfer_rate`, `Delta_specific_enthalpy`, `enthalpy_rate_in`. `from kilojoule.symbols import *` gives every column under its full name and its default short name, and both are the same object: `kj.temperature is kj.T`. The tables keep their own keys (the default short names) and answer to every name: `states[1, "temperature"]`, `states[1]["temperature"]`, `states.fix(1, water, temperature=…, quality=1)`.
- **The table (D230).** `kilojoule/nomenclature.toml` has kiloJoule's symbol for every full name: the properties of `kilojoule.aliases.NAMES`, the columns, and the totals over a process. It's the settings section `params["nomenclature"]`, entries `full_name = "short_name"` or `{ symbol = …, latex = … }`. `kj.setup()` reads it in the order formula sets are found in: the defaults, the user's own file, each course file from the farthest folder above the notebook to its own, the profile (`[profiles.<name>.nomenclature]`), then `setup(nomenclature=…)`. A course file's `[nomenclature]` applies without a profile, unlike its display sections (D16), because the user asked for the formulas' order; `kj.setup()`'s line lists what changed and which files it came from.
- **Short names in code (D231).** The star import gives the default short names. `kj.setup()` binds the nomenclature's short names on the package, in `kilojoule.symbols`, in the tables and in the notebook (`kilojoule._setup.bind_names`). In the notebook it binds a name only where there is none or it's one of the tables' columns, so a notebook's own value is kept, and the printed line says which. A name that is kiloJoule's own (`kj.d`, the math `e`) is left alone.
- **Shown as the symbol (D235).** `name_to_latex` writes a name that starts with a full name as its short name would be written: `density[1]` is ρ₁, `specific_enthalpy_in` is h_in, `Delta_temperature` is ΔT. The start must end at an underscore, so `temperatures` is a word of its own.
- **LaTeX of its own (D234).** An entry's `latex` replaces the rules for names, for the full name and the short name, with subscripts after it. `[names]` and `set_latex` are read first.
- **A lookup (D232, D233).** `density[1] = water.density(temperature=temperature[1], pressure=pressure[1])` is shown as ρ₁ = density over water (T = T₁, p = p₁) = ρ over water (T = 20 °C, p = 101.33 kPa) = 998.21 kg/m³. A keyword can be a full name, a symbol of the nomenclature, or a keyword the modules read (`aliases.keywords`).
- **Aliases (D239).** An entry can be a list, the symbol then aliases, or have `aliases`: `pressure = ["p", "P", "pres"]`. An alias is one more name for the column, the property and the keyword, and it's shown as the symbol. The older spellings of `kilojoule.aliases.NAMES` (`cp`, `d`) stay apart: they name a property only.
- **In a notebook (D240).** `kj.nomenclature.alias(pres="pressure", lam="k")` adds an alias after `kj.setup()`, moves one to another full name, or removes it (`pres=None`), and binds the notebook's names as `kj.setup()` does.
- **Property objects (D237).** `PropertyNames` no longer sets short names as class attributes: a name is resolved when used (`aliases.canonical`), in the order full name, the object's own shortcuts, the session's, the nomenclature's symbols, the other spellings. `k`, `gamma` and `epsilon` left `aliases.DEFAULTS` for the nomenclature; `conductivity` and `emissivity` stay shortcuts.
- **Shared symbols (D236).** `phi` is the specific exergy and the relative humidity. The short name goes to the full name a course changed, else to the column the preset shows (or the property the object has). The humid-air preset lost its second φ column: `phi` there is the `rel_hum` column.
- **Presets (D238).** `kj.setup("fluids")` writes velocity as V and volume as a script V through the nomenclature. The separate `volume` column is gone: `volume` is the full name of `Vol`. `rho` is a name for the `density` column.
- **Docs.** The guides' examples use full names for columns, lookups and keywords; the property-names page shows the short names. Left as they were: the migrating guide (old notebooks), and pages whose `T[i]`, `x[i]` are arrays (conduction, matrices, radiation, combustion tables).
- **Not done:** the Courses notebooks and the golden recordings still use short names, which work unchanged. The lookup line's new form changes most golden entries, which need recording again when this is merged. The VS Code and JupyterLab property views still insert short names.
- Tests: `tests/test_nomenclature.py`.

### 28. Uncertainty

**Built and merged 2026-12-27 (asked for by the user); the choices are for review (D241–D255).** A value carries its uncertainty through calculations, a property value has its source's, and a notebook shows each value to its last certain digit, with the ± where a setting says. The guide is [Uncertainty](uncertainty.md).

- **A value is still a plain number** (D241). The uncertainty is kept beside the magnitude, on the quantity (`kilojoule/_uncertainty/_core.py`, `Spread`): for each *cause* of uncertainty, how much the value changes with it, with its sign. So every result is the same float as before (solution hashes, comparisons, CoolProp, numpy and scipy see no difference), and what two values share is known: `x - x` is exactly zero, and two enthalpies from one equation of state differ by less than either is uncertain. Pint's own way, a `Measurement` whose number is one of the `uncertainties` package's, was tried first: `np.log`, `np.sqrt` and `np.exp` raise, a property lookup raises, `float()` raises and `==` is false.
- **Carried two ways** (D242): `+ - * / **`, conversions, signs and indexing by the first-order rules Pint and `uncertainties` use (checked against `uncertainties` in the tests); everything else by sequential perturbation, f(x + u) and f(x − u) for each input: numpy's functions and array methods, the special functions, property lookups, formulas, and any function given to `kj.propagate`. One side is used where the other is out of a function's range.
- **As typed** (D243, D244): a number written out in `Quantity(...)` with a decimal point is uncertain by one in its last digit, and one without is exact. The digits are read from the source text of the call (`_infer.py`), since `2.50` and `2.5` are the same float.
- **Property sources** (D247–D249): `kilojoule/_uncertainty/data/reported.json` holds what 205 sources report (1,041 figures), with where each was read. `_properties.py` matches a figure to the state, and estimates where there is none (`ESTIMATES`), noting each estimate in `kj.Sources()`.
- **The solver** (D250) gives its values the uncertainty of the equations' values, from the equations' own spreads and ∂F/∂x at the solution; **formulas** (D251) by perturbation of the whole evaluation; **the optimizer's** picks are exact.
- **Shown** (D245, D246, D252–D254): `display.significant_figures = "auto"`, `display.uncertainty`, `display.uncertainty_form`, `display.uncertainty_digits`, the markers `#[uncertainty=...]` and `#[sigfigs=...]`, and the style `styles.uncertainty` with a new `size`.
- **Not done:** the accuracy of the formula library's correlations (a Nusselt number correlation is good to 10–25 %, which isn't followed); `kj.Mixture`, the legacy tables and `fluids`, whose values have only their inputs' uncertainty; an uncertainty column in the states table; a larger figure near a critical point; uncertainties of the constants and molar masses.
- **The recorded notebooks** were re-recorded after the merge (2026-12-27, asked for by the user; the corpus before is `backups/golden-2026-12-27-before-uncertainty`). 215 of the 262 changed (66 of the 79 core ones): 4,600 places where a number has other digits, six `plus_minus` lines that now end with the value as it's shown from there on, and nothing else of this feature's; no value changed and no cell's error. The first recording caught two defects, fixed before the second: a formula reported a value raised or lowered for the uncertainty as outside its range, and a gas above its critical temperature (air, nitrogen at room conditions) wasn't given the figure its source states for the gas.
- **For review, seen in those notebooks:** numbers typed with one or two digits carry far (in HT Ex7.1 a velocity typed `0.1` is 0.1 ± 0.1 m/s, so `Re` = 1161 is shown as 1×10³ and the Nusselt number as 2×10²); and a quality typed `Quantity(0.0, "")` is ±0.1, which makes a saturated liquid's volume more uncertain than its value, so the states table shows it as 0 (ME321 Design Project, Part 2). `x = 0` (no decimal point) or `exact=True` is exact. In code with no source text to read (run from a string), a float passed by name is read like a typed one.
- **Matrices and calculus** (D265–D267, built 2026-12-28, asked for by the user: "fix the @ and kj.dot bug, and make derivatives, integrals, ODEs and matrices carry uncertainty on their own"). Until then these dropped it without saying so, and `@` on uncertain arrays stopped with an error or gave a wrong uncertainty.
  - *Matrices* (D265): `@` has its own rule, δ(A @ B) = δA @ B + A @ δB for each cause (`_core.multilinear`, which index notation's sums and traces use too); `kj.matrix`, `kj.vector` and `kj.tensor` gather their elements' spreads, so a value in several elements stays one cause; `kj.inv` and `kj.det` go by perturbation, for a matrix of mixed units too; the solver follows a matrix equation's unknown vector as it does scalars.
  - *Expressions* (D266): a value whose magnitude is a sympy expression (a function of a `kj.Variable`, or one with an unknown in it) has its numbers already in it, so they can't be raised and lowered afterwards. It keeps instead, for each cause, how it changes: an expression of its own, in the value's units (`kilojoule/_uncertainty/_symbolic.py`, kept in `__dict__["_changes"]`). Sums, products, powers, conversions and the functions of a variable (`exp`, `sin` ...) give the changes by the same first-order rules as for numbers; a derivative's are the changes' derivatives, an integral's their integrals, and `kj.at` puts the point in, with the slope there times the point's own uncertainty. A `SolvedFunction` has them as `changes`, worked out when first needed for an antiderivative and for a formula's function (which is made again with each given value raised and lowered).
  - *Differential equations* (D267): each equation keeps how its residual changes with each cause (`Relation.changes`). A block of unknown functions is solved again, numerically, with each cause raised and then lowered (the residuals moved by their changes, the values that conditions read by name moved where they're read), and half the difference of the two solutions is that cause's part of the function's `changes`, and of any unknown found with it. About 0.05–0.1 s for each uncertain value in a first-order problem, after scipy is loaded.
  - Not done: a condition of a numerically solved equation whose typed number multiplies the unknown function (`2.0*T(t_0) == ...`), where only named values are followed; `kj.propagate` remains the way for anything else that takes the numbers out.
- Tests: `tests/test_uncertainty.py`.

### 29. Conceptual questions

**The format was asked for by the user 2026-12-27; built the same day, its choices for review (D258-D264).** Multiple choice, select all that apply, blanks, tables, matching, short responses, essays and drawings, from one Markdown file, scored automatically where they can be. The guide is [Conceptual questions](questions.md).

Every way of asking (paper, Canvas, a notebook) is to read the same file and give back the same response CSV, so there's one scorer.

- **Built:** `kilojoule/questions`: reading, the student copy, the key, scoring and the review list; `kilojoule questions`.
- **Possible next steps, none decided:** Canvas quizzes (its classic quizzes have every type but drawing; `local-canvas` has a `*.quiz.md` format with choice, select and essay only, never connected to an upload, which this could replace); a printed answer sheet with bubbles, scored from the scans `sort_scans` reads; widgets in a notebook, with a curve drawn on the axes; questions in problem banks and assignment files, and shuffled copies.
- Tests: `tests/test_questions.py`.

## Refactoring

### A. showcalc pipeline and the AST

**Before the refactor.** `FormatCalculation` walked the AST and built LaTeX strings as it evaluated. Sub-expression values came from re-evaluating sliced source text. Variable names went through regex substitutions and sympy (until 2026-12-13, see phase 2). `display.py` used the third-party `regex` and `rich` packages.

**Proposal.**

1. **Golden-output tests first.** Record the current LaTeX for a few hundred statements taken from course notebooks. The refactor must reproduce them, or change them on purpose. `tests/test_display.py` has 3 tests today.
   **Done (2026-12-11).** `tools/golden_outputs.py` replays a notebook's code cells in a fresh process and records every LaTeX, Markdown and HTML output, cell by cell. `tests/test_golden_outputs.py` replays them again and shows any difference.
   - Recorded from `Courses/`: 250 of 488 notebooks that use showcalc replay cleanly. Together they hold 3,845 showcalc statements in 1,320 cells, and every one gave the same output on two runs. One of the 250, `ME321 HW1 8.40 Unrestrained Expansion.ipynb`, couldn't be read at first: its file was missing a comma (invalid JSON), and it was repaired. Of the rest, 181 have fewer than 3 statements and about 54 raise an error inside a showcalc cell; the reasons are in the corpus's `survey.json`.
   - Routine test runs replay a core set of 58 notebooks (1,220 statements, about a minute). It's chosen greedily to cover all 155 features found in the full set: statement and node types, operators, called functions and methods, showcalc flags, and kilojoule imports. `KILOJOULE_GOLDEN=all` replays all 250, which takes about 4 minutes.
   - The recorded set stays outside the repository, in `golden-outputs` next to it (or `$KILOJOULE_GOLDEN_DIR`), because it contains worked course solutions. Without it the test is skipped, so CI doesn't run it.
   - After a change that is meant to alter the output, `python tools/golden_outputs.py update NAME …` re-records those notebooks. After a syntax change, an entry whose code no longer runs is updated by hand or dropped; the course notebooks aren't migrated to keep the corpus running (2026-12-17).
2. **Split into parse → evaluate → render** (diagram above).
   - The evaluate stage compiles sub-expressions from AST nodes (`compile(ast.Expression(node), …)`) instead of slicing strings.
   - Each statement's value still comes from running the original statement, so displaying intermediate values can never change a result.

   **Phase 1 done (2026-12-11).** It restructures the code and changes no output on purpose, except for the fixes listed below.
   - The new package `kilojoule._showcalc` holds the three stages:
     - `parse.py`: a `Cell` of `Statement`s, with their comments and rubric markers.
     - `evaluate.py`: an `Evaluator` that compiles a sub-expression's AST node when the renderer asks for its value, and caches the result.
     - `render.py`: a `Renderer` that builds the symbolic and substituted LaTeX.
   - `display.py` went from 1,654 to 1,009 lines. All 250 golden notebooks give the same output, except two whose change is one of the fixes below.
   - Fixed along the way:
     - The substituted value of `x.to('')` was wrong (2.0354 for 0.020088), and `x.to(units)` on an expression showed `??`.
     - `%showcalc` as a line magic crashed, and so did two statements on one line.
     - A `Summary` after a cell that raised an error no longer displayed.
     - Passing an empty namespace (`{}`) used the caller's namespace instead.
   - Modernized:
     - An error in a showcalc cell carries the statement as an exception note (`add_note`) instead of printing it.
     - `%%showcalc -v` turns on `logging` at debug level for that cell, replacing the debug `print`s. The same day, the rest of the package moved its debug `print`s to `logging` too (`kilojoule._logging`): `verbose=True` on a function shows its module's messages for the call, and `kilojoule.debug_logging()` shows them for a block. The prints left are output on purpose (`export_rubric`'s report and the command-line tools).
     - `match` replaces the `isinstance` chains, and a `ContextVar` replaces the flag that told `Summary` it was inside a showcalc cell.
     - `re` replaces `regex`. `set_latex` patterns now use `re` syntax; a pattern that doesn't compile is reported once, with a warning.
   - Dependencies dropped: `regex`, `rich`, `emoji`, `icecream` and `seaborn`. Kept for now:
     - `pytz`: `zoneinfo` needs the `tzdata` package on Windows.
     - `sigfig`: replacing it could change solution hashes.
     - `uncertainties`: pint's `Measurement` needs it.
   - `tests/test_showcalc.py` tests the stages directly (15 tests).

   **Phase 2, done 2026-12-13.** Phase 1 kept these quirks so that the golden outputs match. Each fix was a separate change, with its golden diffs reviewed and re-recorded:
   - **Done (2026-12-12):** `get_node_source` cut every line of a node after the first at the node's starting column, and read the ast's column offsets, which count UTF-8 bytes, as character positions. It now uses `ast.get_source_segment`. No golden output changed. The cases it fixes don't occur in the corpus: `label = "Δp"; dp = p_1 - p_2` assigned `p`, and a statement after a semicolon that continued onto the next line raised `SyntaxError`.
   - **Done (2026-12-12):** Comments are found with `tokenize`, by the rubric scanner's `find_comments`. The parse stage gives `Cell.parts`, the statements in order with a `CommentBlock` for the comment text around them; a trailing comment is a block of its own after its statement. This fixed the line repeated after the last statement, the comment dropped from the cell's last line, a decorator shown as a comment, and the byte offsets in the three functions that found comment text, which are removed.
   - **Done (2026-12-12):** Each output is a Markdown block of its own, with a blank line after it (`Calculations._add_markdown`). Outputs were joined by a single newline. With `--comments` (19 cells in the corpus) the text between statements supplied the blank line, but without it (every other cell) two strings ran into one paragraph, text ran into the equation after it, and a heading after a state table (HTML) showed as `####` text. That is why course notebooks write `"\n#### State 2\n"` and put `""` after `states.fix(...)`. Both still work and change nothing. Two related changes: a string written in the cell is indented like a docstring (`inspect.cleandoc`), so indented text in `"""..."""` isn't a code block, and a `None` result (`x.ito('kW')`, `store_solutions(...)`) shows nothing. Multi-line strings at the start of a line have worked since the 2023 rewrite to `ast`; the line-based splitter before it couldn't handle them.

     197 of 250 golden notebooks changed, all reviewed by rendering the old and new Markdown with CommonMark (`markdown-it-py`): whitespace only in 186 (paragraphs split from equations, and 9 outputs where `####` text now renders as a heading), a `None` line removed in 30, and in one (`--comments`) the repeated comment line gone. No consecutive strings in the corpus continue one sentence, so none of the new paragraph breaks split one.
   - **Done (2026-12-12):** `.to()` converted the shown value only when called on a plain name, and took the units from the argument's code, so `.to(units)` or `.to(ureg.kPa)` showed `??`. Inside an expression, `T[0].to('K') * S_gen` substituted 20 °C for 293.15 K. A conversion now shows its own value, from the evaluator. A conversion that ends the right side is shown by the result, so the substituted form has the value before it, for a plain name too (`T_5 = T_2 = 20 °C = 293.15 K`, as `T[2]` already showed). An expression being converted (`(P*t).to('kJ')`) is shown substituted as written, which is right in any units. `to_base_units()` and pint's other conversion methods are shown the same way instead of as a function. 17 golden notebooks changed (40 equations): 22 conversions ending a right side now show the value before it, and 18 values inside expressions are the converted ones, among them `T_0` in the exergy examples (Ex8-1, Ex8-3) and in Exam 1 Q1 (Fa24).
   - **Done (2026-12-12):** Sums and products are rendered as reductions: a table (`_REDUCTIONS` in `render.py`) maps `sum`, `math.fsum`, `np.sum` and `x.sum()` to `\sum`, and `math.prod`, `np.prod` and `x.prod()` to `\prod`. One sequence renderer handles every form of the argument. A comprehension or generator shows its index (`\sum_{i \in \mathrm{comps}} y_i`, or `\sum_{i=1}^{n}` for a `range`; a condition is shown as written). A list written out is shown as its terms (`a + b + c`). Anything else is shown as `\sum m`. The substituted form is the terms' values joined by `+` or `·`, the first and last only past three. Before, only `sum([... for ...])` was handled: `sum(x)`, a generator, a list, `np.sum` and `x.sum()` rendered empty, more than three terms came out as `[a+\ldots+z]`, and products were shown as a function. `min` and `max` of a sequence would each be one more row in the table. A sum is in parentheses as a factor (`2·(0.78 + 0.21 + 0.01)`). List comprehensions share the index and value code, so their string values are shown as text instead of evaluated as code. 2 golden notebooks changed (6 sums in HW6 and Ex13-1): `i \in \mathrm{comps}` for `i=\mathrm{comps}`, and spaces around `+`.
   - **Done (2026-12-13):** Variable names are written as symbols by kilojoule (`symbol_to_latex` in `display.py`) instead of `sympy.latex(sympy.sympify(name))`.
     - sympify read each name as sympy code, so a name that sympy also uses came out as sympy's object: `beta` as B, `E` as e, `max` as Max, and `Q`, `N`, `S` and `Lambda` as object text. `kilojoule/__init__.py` and `fluids` set `gamma`, `Gamma`, `N` and `Q` with `set_latex` to work around this; those entries are removed.
     - The `Delta_` difference becomes the product `Delta*T`, which sympy sorted (A Δ for `Delta_A`, T δ for `delta_T`) or couldn't build (`Delta*S`).
     - sympy also renamed capital Greek letters that look Latin (`Eta` as H, `Nu` as N, hence the `Nu` placeholder) and read name endings such as `hat`, `abs` and `mag` as accents (`what` as ŵ, `Pabs` as |P|).
     - The corpus's 1,534 names use little of sympy's printer: `_` for subscripts, Greek letters, the `dot`, `ddot`, `bar` and `prime` endings, and trailing digits as a subscript (`CO2`). The new code does just that, and every corpus name renders as before.
     - The `Nu`/`Le`/`Ge`/`Ne` placeholders are gone. A `molar` subscript is handled in the symbol, which fixed a stray comma (`h_f_molar`). The prime rules no longer give `T'_\{1}`.
     - Quoted indices in `Summary` and `check_solutions` are shown as text, as in showcalc. Anything else that isn't a name is shown as code.
     - The first showcalc cell no longer loads sympy (0.7 s). sympy stays a dependency because course notebooks import it (6 in the corpus).
     - 16 golden notebooks changed: quoted indices in 14. In the other 2 (Practice Exam, Exam 1 Alt), hidden tests pass a prefixed key as the name (`check_solution('Exam 1 T[2]', …)`); the result was broken LaTeX and is now the key as code.
   - **Done (2026-12-13):** kilojoule's own name rules moved from regex tables into the symbol step, where they match whole parts of the name between underscores (`_MODIFIER_PARTS`, `_JOINING_PARTS`, `_DIFFERENCES` and the other tables in `display.py`).
     - Accents and primes written as parts (`x_bar`, `T_prime_1`) change the part before them, the base or a subscript, so the prime placeholders are gone. `to` and `equals` between two parts join them; subscripts are joined with commas directly; `inf`, `infty` and `infinity` are ∞; `dimensionless` is dropped; `Delta_` and `delta_` before a part that starts with a letter make a difference, and `rel_hum` at the start is φ.
     - The regexes matched text anywhere, so `x_barrier` became `xbarrier`, `T_primed` showed the placeholder, `T_Delta_x` had a stray comma, and `theta_dimensionless` left an empty subscript. Those are fixed, and so are `T_prime_prime`, `Delta_1` and `inf_x`.
     - The tables are renamed `pre_latex_substitutions` and `post_latex_substitutions` (the old names refer to the same dicts) and hold only `set_latex` rules. `kilojoule.fluids` is the only user in the package; its post rules see the same text as before (`Density_{water,in}`, `dudx_{s}`). A pre rule that turns a name into LaTeX is used as is rather than shown as code.
     - All 1,576 names in the corpus render as before, and no golden notebook changed. A modifier after a base with digits applies to the digits (`T2_prime` -> `T_{2'}`, as before, but `T2_bar` -> `T_{\overline{2}}`); no corpus name has that form.
   - **Done (2026-12-13):** The renderer handles every kind of expression (`render.py`).
     - Comparisons, `and`/`or`, conditional expressions, tuples, sets, dicts and slices were shown as their source text, and `//`, `%`, `@`, `not`, unary `+` and `~` rendered as a space. Now `//` is ⌊a/b⌋, `%` is `\bmod`, `@` is the factors side by side, and the bit operators (`&` on numpy masks, ...) have symbols. A comparison or `and`/`or` is in parentheses, with `==` as `\overset{?}{=}` so it isn't read as a step of the equation. A conditional expression is a `cases` block (a chained `else ... if` adds rows) and makes the equation multi-line.
     - `A[i, j]` renders each index, and a tuple target (`a, b = ...`) is a tuple. A dict's string keys are code text in quotes, so `{'methane': methane}` doesn't show the same word twice.
     - What is still shown as written (lambdas, f-strings, set and dict comprehensions, `:=`) goes through `_code_latex`, so it can't break the LaTeX, and a value that can't be found shows `??` instead of raising from the renderer.
     - Two fixes on the way: the minus of a sum lost its parentheses (`-(w_12 + w_34)` showed as `-w_12 + w_34`, a wrong sign in Ex9.5 and Ex8.3), and a negative number written in the code was substituted as `-\left( 2 \right)`.
     - `numeric_to_string` shows `True`, `False` and `None` upright, and the items of a tuple, dict or set formatted like other values (exact types only, so a named tuple keeps its field names).
   - **Done (2026-12-13):** `x.plus_minus(u)` renders `x \pm u`, then the measurement from the values, `(300 ± 0.5) K` (`_render_plus_minus`). `u` can be any expression, a quantity in other units (converted as pint does) or `error=`. With `relative=True` it is `x ± 2.5%` for a number and `x (1 ± u)` otherwise. Values with an uncertainty (pint's `Measurement`, or a quantity whose magnitude is an `uncertainties` number) were shown as text, `(30.100 +/- 0.753) foot` and `-994.97+/-0.10`; `numeric_to_string` formats them with `.2uL`.
     - 17 golden notebooks changed across these two items: tuple targets in 6 (ME330 `symbols(...)`), negative numbers in 5, the two units tutorials (`plus_minus` and the values calculated from it), HW4.2C (`A[0,1]`), HW6 (the dict), and the two sign fixes.
3. **Use what Python has added since the library started:**

| Python | Feature                                                          | Use in kilojoule                                                                                              |
| ------ | ---------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| 3.8    | `ast.get_source_segment`                                         | replaces `get_node_source` and `source_between_nodes`                                                         |
| 3.9    | `ast.unparse`                                                    | canonical code for sub-expressions instead of hand-built strings                                              |
| 3.10   | `match` with class patterns                                      | replaces the long `isinstance` chain in `_process_node`                                                       |
| 3.10   | `NameError.name`                                                 | lenient evaluation in nested scopes (feature 3)                                                               |
| 3.11   | exception groups, `add_note()`                                   | report every problem in a cell at once; attach the formatted equation to an error instead of printing it      |
| 3.11   | `tomllib`                                                        | settings files per course or notebook (styles, defaults)                                                      |
| 3.12   | f-strings in the grammar (PEP 701)                               | `tokenize` sees inside f-strings, so a `#` in an f-string is never read as metadata                           |
| 3.14   | template strings, `t"…"` (PEP 750)                               | text with live values (feature 7)                                                                             |
| 3.14   | `ast.compare()`, readable `repr()` of AST nodes                  | golden-output tests and the migration script compare code structurally; replaces the `_ast_to_string` debug helper |
| any    | `tokenize`, `symtable`, `contextvars`, `difflib`, `re`           | comment metadata; which names a statement reads; lenient-mode scope; typo suggestions; replacing `regex`      |
| 3.15   | `lazy import` (PEP 810)                                          | not available yet; would replace hand-written lazy imports (feature 9)                                        |

   Phase 1 uses `match`, `add_note()`, `contextvars` and `re`; the rest are for phase 2 and the features. The dead `ast.Index` branch (deprecated since 3.9) is removed. `ast.Num` and the other legacy node classes are removed in 3.14.
4. **Minimum Python: 3.14** (D1, decided). CoCalc runs 3.14. Locally, the notebook kernel's `.venv` was rebuilt on Anaconda's Python 3.14.6 on 2026-12-09 (the old one is kept as `.venv-313` until the new one is proven), and the full test suite passes there. Since 2026-12-11 `pyproject.toml` requires 3.14 and CI tests only 3.14. The repo's `.venv` was rebuilt on uv's Python 3.14.7 the same day (editable kilojoule with the `test` and `grading` extras, plus ipykernel), and the tests pass there too. Moving to 3.14 turned up one real bug: since Python 3.13 (PEP 667), a function's `frame.f_locals` is a `FrameLocalsProxy` that `eval` rejects, so `get_caller_namespace()` broke every display call made from inside a function. It now copies the proxy to a dict. CoolProp 8.1 ships a Windows wheel that covers 3.14 (`cp312-abi3`), and pyromat is pure Python. Python 3.14.7 is installed through uv. Compiling kilojoule's source on it gave 10 warnings for invalid escape sequences such as `"\cdot"` in non-raw strings (6 in `display.py`, 2 in `tables/Cengel.py`, 1 in `magics.py`, 1 in `schemdraw/thermo/pipe.py`), which a future Python will make errors. They're fixed (2026-12-11): the source now compiles with warnings treated as errors.

### B. Symbolic quantities

**Idea.** Define every quantity as a sympy symbol with a numeric value, so showcalc works with objects rather than strings.

**Proposal.** Use sympy only where symbols are needed, rather than changing every Quantity:

- Known values stay plain pint Quantities. numpy, scipy, matplotlib, CoolProp, and pandas keep working, and numeric results are exactly what plain Python gives (guideline 1).
- Unknowns are pint Quantities with sympy magnitudes (feature 3). Units and dimension checks carry through the algebra without a new Quantity class.
- The displayed form is built from the AST, not from sympy expressions. sympy reorders and simplifies (`b + a` prints as `a + b`, `x*x` as `x^2`), and the display should match what the user typed.
- sympy is used for solving and for showing a rearranged form when asked. Names are converted to LaTeX without it (since 2026-12-13).
- The evaluate stage hands the renderer the value object of every sub-expression, which gives the benefits of "working with tokens as objects" without changing what variables hold.

If a Quantity subclass is wanted later, pint supports one through a custom registry class, which preserves pint's behavior. Nothing in features 1–5 needs it.

### C. QuantityTable on pandas

**Proposal.** Wrap a DataFrame instead of subclassing it. pandas' own documentation points to accessors or composition first, because subclasses have to manage `_constructor` and `_metadata` and break in subtle ways.

- pandas 3.0 (3.0.5 is installed) makes copy-on-write the default, so a column taken out of a DataFrame and modified doesn't write back. The column objects users index (`T[1] = …`) must stay kilojoule objects that write into the frame. The user-facing syntax doesn't change.
- Units are per column, via pint-pandas (already a dependency).
- A parallel mask records unknown and solved cells, so the table can highlight them (features 3 and 4).
- Each state can have its own substance (feature 5). **Done 2026-12-21**, on today's dict-based table, below.
- Gains: display and export through pandas (Styler, `to_latex`), slicing, CSV and Excel.
- The indexing syntax can stay the same, so the internals can move to pandas during the semester without breaking notebooks. The table's API should be settled before January, especially if feature 5 changes the table's shape.

**Table columns per state, done 2026-12-21** (`kilojoule/organization.py`, `units.to_keeping_substance`, `units.tag_lookup`; tests in `tests/test_substance_units.py`). The table's shape doesn't change: a column still has one unit (kJ/kg), and each state's value keeps its own substance in it. Each state records its substance, in a `substance` column (decided 2026-12-21).

- **A value keeps its substance:** it's converted to the column's unit in its own substance. Water's h stays kJ/kg_water and air's kJ/kg_a, and Btu/lb_water becomes kJ/kg_water. A column whose unit names a substance (the humid-air preset's kJ/kg_a, kg_w/kg_a) converts as before, and `set_units` keeps each value's substance. So `h[2] - h[1]` across a water state and an air state raises, as it does for the property results themselves.
- **The substance column** (`SubstanceColumn`, shown first, by the substances' names) gets a state's substance from, in this order:
  1. setting it, `states[1, 'substance'] = 'water'` (a name, formula or property object), which replaces one it had
  2. a property lookup stored in the state: property objects mark their results (`units.tag_lookup`, the `lookup_substance` attribute; arithmetic and `.to()` drop it), and `fix()` uses its property source's substance, as any lookup does (decided 2026-12-21)
  3. otherwise, the first value whose units name one substance; a lookup of another substance replaces it
- **Once a state has a substance,** its plain values take it on, including those stored before (`mdot[1] = 2 kg/s` holds 2 kg_water/s), and a value of another substance raises `DimensionalityError` with a note. A humid-air state also holds dry air's and water's values, and its plain values stay plain, since a plain kg could be dry air or humid air.
- **Headers show the column's unit without its substance** (`h [kJ/kg]`, also for a column in kJ/kg_a), whatever substance the entries are in: the substance column says which each state is. A unit that names two substances keeps them (`omega [kg_w/kg_a]`). Both decided 2026-12-21.
- **Golden corpus, 250 notebooks**, replayed against a copy re-recorded at the commit before this work: 136 unchanged; 103 differ only by substance subscripts in calculations and the new substance column; 5 mixtures notebooks lose the doubled molar mass (`M_Ar = 39.948 lb_Ar/lbmol_Ar`); 5 refrigeration–power cycle exams give the mass-flow ratio with units, `mdot_R/mdot_P = 23.059 kg_R134a/kg_w`, where it was a plain number (the COP still comes out dimensionless, and the solution checks pass); and 2 now fail a line. The 74 changed entries that weren't already stale were re-recorded; 40 were stale before this work.
  - Ex8.3 Heat Exchanger Analysis: `mdot[4] = mdot[1]` gives an air flow rate to a water state. The notebook means `mdot[3]`; the table caught a bug.
  - Ex13.2 Mixing Gases: `N['mix'] = N['Ar'] + N['He']` adds argon to helium now that the states' plain amounts take on their substances. That's the mixtures rule (D19, decided 2026-12-22: generic lbmol, rule 2). Built 2026-12-23: it runs again, with no `.to()`.
  - Both join the notebook pass's list (feature 5, D27).
  - Dropping the substance from single-substance headers changed the humid-air preset's tables (`h [Btu/lb_a]` is now `h [Btu/lb]`; `omega [lb_w/lb_a]` is kept): 16 HVAC and psychrometrics entries, re-recorded.
- Fixed on the way: `fix()` without a property source raised `UnboundLocalError` instead of using the table's.

#### The table API (decided 2026-12-21: D34–D37; done 2026-12-21)

**Done 2026-12-21** (`kilojoule/organization.py`: `fix`, `FixReport`, `ColumnRange`, `_Columns`, `_id_range`; `display.Quantities` and `solution_hash.str_to_sol_list` take ranges; tests in `tests/test_organization.py`; user guide [tables.md](tables.md)). Items 1–7 below are in.

- `fix()` gives the properties it was given in the call's order (positional, then by name), where it put keywords first.
- A column answers `1 in h` (it used to index from 0 and raise `KeyError: '0'`). Iterating a column (`for v in h`, `max(T)`) gives its values in the table's order of states, as a range (`h[1:4]`) does; `h.items()` gives `(state, value)` pairs and `h.states` the IDs (D39, done 2026-12-22). As with a pandas Series, `in` asks about states while iterating gives values.
- **Golden corpus, all 250 notebooks**, replayed at the parent commit and with this work: 205 unchanged, 45 changed. 43 are fix reports only ("from $p_1$ and $x_1$" in place of "using previously defined values", symbols written as the renderer writes them, the given properties in the call's order). In 8 humid-air notebooks the report listed `h_w` and `s_w` as not found, until they left the humid-air preset (2026-12-22, below). The two Part 2 Bottom Cycle copies raise `TypeError` at `states.fix(12,p,x,water)` (D34; on the rewrite list). The 37 that weren't already stale were re-recorded (backup in `backups/golden-2026-12-21-table-api`); 8 were stale from earlier commits and were left.

**Goal.** Settle what notebooks write to fill, read and show a `states` table before the spring term, so the internals can move to pandas later without changing it.

**Today.** A survey of the 556 notebooks under `Courses/` (2026-12-21):

| Use | Calls | Notebooks |
| --- | ---: | ---: |
| `T[1]`, `h['2s']`: a column indexed by state (int 9,629, string 1,532, name 136, expression 60) | 11,357 | 249 |
| `states.fix(…)` | 886 | 125 |
| `plot_process(states[1], states[2], …)`, `plot_state(states[i])` | 2,210 | — |
| `Summary(…)` / `check_solutions(…)`, often naming entries by string (`[f'h[{i}]' for i in range(1, 5)]`) | 952 / 313 | — |
| `states.display()` | 42 | 15 |
| `states.add_property(…)` | 23 | 11 |
| `states.dict['T']` (the column) / `for property in states.properties` | 21 / 8 | 9 / 1 |
| `T.set_units('degF')` | 77 | 30 |
| `QuantityTable(…)` written out | 9 | 3 |
| a slice, `states['1':'4']` | 1 | 1 |

`fix()` takes its arguments in any order and sorts them by type:

| Form | Calls |
| --- | ---: |
| `fix(4, water)`: from what the state already has | 308 |
| `fix(1, air, T, p)`: columns | 199 |
| `fix(2, air, p[2], h=h[2])` / `fix(4, water, T[4], p[4])`: values, by units or keyword | 142 / 132 |
| other keyword mixes (`T=T[1], rel_hum=phi[1]`) | 45 |
| the source after the properties, `fix(12, p, x, water)` | 49 |
| the state last, `fix(air, p, h, 2)` | 2 |

What it does that guideline 2 warns about (checked 2026-12-21):

- Given properties, it **overwrites** every other column it can look up, so a value the notebook set (h = 999 kJ/kg) is silently replaced.
- A property it can't find (out of range, not enough known properties, a column the source doesn't have) is **skipped without a word**: `fix(2, water)` with only T known fills nothing and says nothing.
- With no properties given it picks a pair itself (T and p last) and doesn't say which.
- It returns its report as a string. `%%showcalc` shows it; a plain cell shows the string's repr.

Other rough edges: `del T[1]` raises `KeyError` (the column stores the key as `'1'`). A slice by ID leaves out its end (`states['3':'5']` is 3 and 4) and switches to positions when an ID isn't found. `for name in states` gives every column the table holds, hidden ones included, while `states[1]` is a state.

**Proposal.**

1. **Keep** what most notebooks write: `T[1] = …` and `T['2s']`, with the state ID as text (`T[1]` is `T['1']`); `states[1, 'T']`; `states[1]` as a state's row for plots; the columns `setup()` names; `add_property`, `set_units`, `display()`.
2. **`fix(state, source=None, *known, **known)`** (D34): the state first, then the property object (or the table's), then the known properties as columns (`T, p`), values found by their units (`T[4]`), or keywords (`h=h[2]`). Other orders raise `TypeError` with the call written the right way. The 51 calls in other orders are rewritten in the notebook pass.
3. **`fix()` and values a state already has** (D35): given properties, it recomputes every other column it can look up and replaces what was there, as today. (Considered: fill only empty cells and check the rest, as `==` statements are; or replace and list what changed.)
4. **`fix()` says what it did:** with no properties given, which pair it used ("from p and h"); and each property it couldn't find, with the reason ("x: T and p fix a two-phase state only with x"). It returns an object that displays as its report in a plain cell too (`_repr_markdown_`).
5. **A table iterates its states** (D36): `for state in states`, `len(states)` and `'2s' in states` are about states, as `states[1]` is. `states.columns` becomes a mapping of the shown columns, so `states.columns['T']` replaces `states.dict['T']`, and `for name in states.columns` replaces `states.properties`.
6. **Ranges of states by ID, ends included** (D37): `states[1:4]` gives states 1 to 4 in the table's order, as pandas' `.loc` does, and an ID that isn't in the table is an error, not a position. A column's range, `h[1:4]`, is a view that `Summary` and `check_solutions` take in place of strings: `Summary(h[1:4], n_col=4)` instead of `Summary([f'h[{i}]' for i in range(1, 5)], n_col=4)` (one of the two items parked for the API review).
7. **Removing:** `del T[1]` and `del states[1]` work; `T[1] = None` removes the entry.

Class names (D40, done 2026-12-22): `PropertyDict` is now `Column`, and its old alias `QuantityDict` is gone; the 3 copies of `me321project.py` that imported them now import `Column` (fixed 2026-12-22). `QuantityTable` stays: `states` is the only table `setup()` makes, but the class also suits a table of processes, with columns such as work, heat transfer and changes in enthalpy. Not in this pass: `T_0 = T[0] = …` (still parked).

#### Humid air's water methods (deprecated 2026-12-22)

`humidair.Properties`' `h_w`, `s_w` and `v_w` gave liquid or vapor water's properties, for a stream of condensate or spray water. With substance units, a `realfluid` water object's values say they're water's, so the user deprecated them (2026-12-22); they're removed at 1.0. The warning names the replacement, `realfluid.Properties("water")`, with the humid air's convention when it has one, so h and s keep one zero.

The user chose (2026-12-22) to write the water stream as a state of its own: `states.fix('w', water, T, x=0)` or `h['w'] = water.h(T=T['w'], x=0)`. For that, the humid-air preset's `v`, `h`, `s`, `psi`, `c_p` and `c_v` columns are generic, as in the thermo preset, and its `h_w` and `s_w` columns are gone (so are the `…, dry air` and `…, water` kinds they used, apart from masses and flow rates). Cost, accepted: a plain value typed into `h` at a humid-air state stays plain, where the column's kJ/kg_a took it as dry air's.

Course notebooks that use them (16, rewritten in the notebook pass): the HVAC exam problems (Exam 2 Fa21, Su23 and its archive copy, Su24; Final Exam Q2 Fa21, Fa22, Fa24 and its v1 and v2, Su23, Su23-alt, Su24, and the Final Su23 archive copy), Ex14.4 Heating with Humidification, Ex14.5 Cooling with Dehumidification, and HW7 HVAC. Most write `h_w['w'] = air.h_w(T[2], x=0)`.

- **Golden corpus, all 250 notebooks**, replayed against the run for the table API: 235 unchanged, 15 changed, all humid-air notebooks, none already stale, and no new errors. The `h_w` and `s_w` columns are gone from their tables, with the "Not found" notes for them; in 7, `fix()` had filled them at humid-air states with liquid water's h and s at the air's T and p. In Ex14.5, `h_w['w'] = air.h_w(...)` now adds a column through `%%showcalc`, in the method's kJ/kg_water. The 15 were re-recorded (backup in `backups/golden-2026-12-22-humidair-water`). The deprecation warning goes to stderr, which the corpus doesn't record.

### D. One `kilojoule` command

**Built (2026-12-27, asked for by the user).** Each command line was a module's: `python -m kilojoule.course update`, `python -m kilojoule.assignments build`, some 45 forms across nine modules. So the docs taught the package's layout, and a module couldn't move without its command changing. Now there is one command, `kilojoule`, installed with the package (`[project.scripts]`), and the docs, help and messages spell every command the same way: `kilojoule course update`.

- **`kilojoule/_cli.py`** only says which module answers to which name. Each module still reads its own arguments, so no command's options changed. `kilojoule` alone lists the commands and their steps, and a step typed without its command (`kilojoule update`) is answered with the command meant.
- **`python -m kilojoule ...`** is the same command, for a Python whose programs aren't on the path.
- **The module forms still work** (D225). None was in a release, so the docs don't mention them.
- **`kilojoule course update`** reads its arguments as the other steps do (`--help` used to be taken for a folder), and `kilojoule course` alone shows a usage in place of the module's description.
- **Tests** (`tests/test_cli.py`): the steps `kilojoule --help` lists are the ones each command takes, and no docs page or message spells a command as a module's. The roadmap's and the changelog's older entries were respelled once, and aren't held to it.

## Sequencing

| When                          | Work                                                                                                                                           | Breaking |
| ----------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- | -------- |
| This week                     | ~~Remaining decisions~~; ~~lazy imports and pint registry cache (feature 9)~~ (done); 3.14 environments (~~notebook `.venv`~~ done, repo `.venv` left); ~~golden-output tests~~ (done) | no       |
| Mid to late December          | ~~Refactor A~~ (done); ~~feature 1~~ (metadata; done: `hide`, `box`, `show=`, `eq:` labels, `tex.*`, `emph`); ~~loops and branches (13)~~ (done); ~~styles by role~~ (done); ~~feature 3~~ (unknowns, `Unknown`; done); ~~feature 2~~ (done: `#=` lines, in bodies too, `Equation`, `==`); ~~`setup()` and presets (9) on the parameter store (12)~~ (done); ~~temperature display units (10)~~ (done); ~~t-strings (7)~~ (done); ~~substance registry and native NASA backend as new modules (11)~~ (done) | yes      |
| Late December – early January | ~~substance units (5) on the registry~~ (done; mixtures decided 2026-12-22, D19, built with feature 18); ~~table API (C)~~ (done); ~~reserve solver and optimization syntax (`Design`, `maximize`, `minimize`, `target`, `tradeoff`, limits)~~ (done); ~~registry behind idealgas, realfluid and humidair, with conventions (11, 12)~~ (done); ~~template shims~~ (done); release 0.7 before classes | yes      |
| Before classes                | formula library (15), steps 1–3, with a first set of formulas and the file format fixed; ~~`import kilojoule as kj` and `kilojoule.symbols` (D56), ahead of the notebook pass~~ (done, notebooks migrated); notebook pass for the spring courses, ME325 and ME590: fix, then formula-library calls and `#=` lines where they help teaching; their `kilojoule.toml` and templates; student copies regenerated from the solutions, by kiloJoule's student export (20, step 1, built 2026-12-23) rather than CoCalc, after the `nbgrader` migrate rule | —        |
| Spring term                   | Formula library (15): more formulas through the term (step 4); solver (4: steps 1–4 done 2026-12-23, D94–D99); optimization (14), after the solver; pandas internals (C); in-place display updates; numbering polish; PYroMat parity test, then drop it (D17); ~~mixture rules (D19)~~ (done), then mixtures, reactions and equilibrium (18: D62, D63 done), before ME321's notebook pass (D68); student versions (20): ~~scaffolds, worksheets with page maps, assignment builds, hand work by part~~ (steps 2–5 done 2026-12-23), then each course's notebook pass (step 6) | no       |
| Before the summer term        | ME321 notebook pass (Summer 2027), with chapters 13–16 on feature 18 and kmol amounts (D27, D68) and the old `Notebooks/Exams` moved to the new exam layout | —        |
| Before the fall term          | ME330 notebook pass (Fall 2027) | —        |

Migration: `kilojoule migrate notebook.ipynb` rewrites old syntax and shows a diff first (first version 2026-12-14, `docs/migrating.md`). It works on each cell's text, so comments and formatting survive. Its rules so far cover `--repeat-for`/`--repeat-n` and the template imports. New breaking changes don't need a rule (2026-12-17); one may be added where it saves time in the notebook rewrite.

## Decisions

| #   | Decision                                                                                                           | Status                                                                                                                                                                                                                                                      |
| --- | ------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| D1  | Minimum Python version                                                                                             | **Decided:** 3.14, using its new features (CoCalc runs 3.14)                                                                                                                                                                                                |
| D2  | `lhs == rhs` statements as equations                                                                               | **Done** (2026-12-17): shown like a calculation and checked (✓ or the residual) when every value is known, to `display.check_tolerance` of the largest term; symbolic with unknowns, for the solver later |
| D3  | Display-only equations as `#=` comments plus an `Equation("…")` function                                           | **Decided:** adopt                                                                                                                                                                                                                                          |
| D4  | Extend the `#[…]` grammar as in feature 1, including `eq:` labels                                                  | **Decided:** adopt. `hide`, `box`, `show=`, `passes=` and `eq:` labels done (2026-12-17), `tex.*` (2026-12-18), `emph` (2026-12-21) |
| D5  | Unknowns on by default in showcalc, with `--strict` to turn them off                                               | **Decided:** adopt                                                                                                                                                                                                                                          |
| D6  | `name[i] = …` with an undefined `name` adds a column to `states`                                                   | **Done** (2026-12-17): in showcalc, for a known value, with a note that gives the plain-Python line; `setup()` takes the columns away again                                                                                                                  |
| D7  | Remove a cell's stale names when it re-runs                                                                        | **Decided:** remove when the editor sends a cell ID (VS Code, JupyterLab); warn only on CoCalc, which doesn't (details below)                                                                                                                               |
| D8  | Substance units: separate dimensions or labels; before January or after 1.0                                        | **Decided:** separate dimensions for everything from property objects and tables, defined on first use (`kg_R134a`); one dimension per substance by InChIKey; one display abbreviation per substance, settable on the property object; plain kg and kmol are generic and take on a substance. Mixtures: D19 |
| D9  | Version for the spring release                                                                                     | **Decided:** 0.7 with the syntax frozen for the term; 1.0 once the solver has landed and the syntax has held up for a semester                                                                                                                              |
| D10 | Function-call display (feature 6)                                                                                  | **Dropped for now** (2026-12-22) |
| D11 | `from kilojoule import *` plus `setup(preset, units=…, T=…)` (feature 9)                                           | **Decided:** adopt; template shims through the spring term, removed at 1.0. The import line changes under D56                                                                                                                                              |
| D12 | Temperatures stored as absolute values with a °C/°F display unit; no `autoconvert_offset_to_baseunit` (feature 10) | **Done** (2026-12-17): differences are Δ°C in the value; property temperatures are absolute, shown in °C; `SI_C`/`kSI_C`/`USCS_F` are the absolute systems with a display unit |
| D13 | Template strings for text with live values, `{x}` and `{x=}` (feature 7)                                           | **Done** (2026-12-17): in showcalc and with `Text(t"…")`; format spec `.N` and a unit |
| D14 | How substances are named (feature 11)                                                                              | **Decided:** names, formulas (a default isomer, with `AmbiguousSubstanceWarning` when ambiguous), CAS numbers, InChI and InChIKey; no SMILES                                                                                                                |
| D15 | Default property reference state (feature 12)                                                                      | **Decided:** `"standard"`, fixed in code: the steam tables' zero for water and one zero per substance in every module; `"formation"` is an option. Air's zero is the psychrometric one, dry air h = 0 at 0 °C                                               |
| D16 | Parameter store, conventions and profiles (feature 12)                                                             | **Decided:** defined in files, applied only when a notebook names them, in `setup()` or on one object; an unknown name is an error. Display settings (`[display]`, `[styles]`, `[names]`, `[matplotlib]`) in the user's own config file apply automatically |
| D17 | PYroMat (feature 11)                                                                                               | **Decided:** keep for now; drop it once native code covers everything kilojoule uses it for (parity test)                                                                                                                                                   |
| D18 | Merge humidair into realfluid (feature 11)                                                                         | **Decided:** no; three modules over one shared core for arguments, units, sources and reference states                                                                                                                                                      |
| D19 | Substance units for mixtures (feature 5) | **Decided** (2026-12-22): the draft rules 1 and 3–7, with rule 2 changed: amounts of different substances add to a generic amount (kg, kmol), which is a mixture's only when the denominator names it (kg_N2/kmol_p + kg_CO2/kmol_p = kg_p/kmol_p); a component's ratio to its mixture cancels next to quantities with no mass or mole units (y·p in kPa); plain fractions take on units from the species table (D63). Built 2026-12-23, `kj.Mixture` and the species table with feature 18 the same day |
| D20 | Loops and branches in showcalc (feature 13) | **Decided:** a loop shows its equation once and a line per pass, shortened past 5 passes (`#[passes=…]` changes it); a branch shows only the branch that ran, introduced by "Since …:" with the condition's values; `--repeat-for` and `--repeat-n` removed; a loop in a loop shares its display, each shortened on its own (2026-12-18) |
| D21 | Property names (features 11 and 12) | **Decided (2026-12-14):** every property method is named in full, the same in every module (`thermal_conductivity`, `heat_capacity_ratio`, `electrical_conductivity`, `specific_enthalpy`, …); fixed short names (`T`, `p`, `rho`, `h`, `heat_ratio`, …) always mean the same property; adjustable shortcuts default to `k` and `conductivity` → thermal conductivity and `gamma` → heat capacity ratio in every module, and a notebook can change or add them for the session or one object (`kilojoule.aliases`, docs/property-names.md) |
| D22 | The humid-air object under `setup()` (feature 9) | **Decided (2026-12-16):** the notebook creates it, `air = humidair.Properties()`; the migration adds that line and renames the notebook's `humidair.` calls |
| D23 | Units of property objects created after `setup()` (feature 9) | **Decided (2026-12-16):** they follow `setup()`'s units unless given `unit_system=`; before `setup()` each module keeps its default. Migrated notebooks that add per-K values to °C temperatures are fixed by hand |
| D24 | The thermo table's ratio of specific heats (feature 9) | **Decided (2026-12-16):** the column is `gamma`; the migration renames `k[...]` in notebooks that used a thermo template |
| D25 | USCS columns (feature 9) | **Decided (2026-12-16):** every column in US units (lb/s, ft³/s, lb/lbmol, lbmol, Btu/(lb·°R)), where the USCS templates left some in SI |
| D26 | What a line with unknowns gives and shows (feature 3) | **Decided (2026-12-17):** its target is an unknown of its own (`h`), not a partial expression; a line that can't be worked out with symbols does the same; the line shows its symbolic form only by default, with `#[show=…]` and a notebook-wide setting for the substituted form and the result; a name that held a value and is now unknown is removed from the namespace, with a note. A table entry (`T[2] = …`) is the same: it's remembered with its right side for the solver and never added to the table, and a value the table held from an earlier run is removed, with a note |
| D27 | Plain-number coefficients times one substance's per-amount values (feature 5): `a*hf_CO2 + b*hf_H2O`, `3*M_C + 8*M_H` | **Decided** (2026-12-21): they raise, as D8 says; the 16 affected course notebooks get amounts in kmol in the notebook pass (list in feature 5, step 2) |
| D28 | Optimization (feature 14): `Design(…, bounds=… or values=…)` for design variables, `maximize`/`minimize` for the objective, inequality statements as limits | **Proposed** (2026-12-21; `maximize`/`minimize` built as step 1 on 2026-12-25, branch `optimizer-step1`, for review): a name separate from `Unknown`, since a design variable is one the equations leave free; one objective per call; runs when called even with the solver off (D33); exported by `from kilojoule import *` (no sympy or numpy clash) |
| D29 | More than one objective (feature 14) | **Decided** (2026-12-21; built 2026-12-25, step 4): both. `maximize`/`minimize` take one objective, and goals can be combined in a formula (`minimize(C_capital + C_energy)`). `tradeoff(maximize=…, minimize=…)` returns the Pareto front as a table, by ε-constraint over ranges and by filtering over lists, and fixes no design variable |
| D30 | Target values (feature 14) | **Decided** (2026-12-21; built 2026-12-25, step 3): `target(expr, value)` comes as close as the ranges and lists allow, reports the miss, and raises if more than one design meets it; in `tradeoff`, `target=(expr, value)` is an objective whose miss is minimized |
| D31 | Assigning a value to a name that's an unknown from an earlier line (feature 4) | **Decided** (2026-12-21): both lines are equations; the solver uses the earlier one with the new value (`h = c_p*(T_2 - T_1)`, then `h = 100*kJ/kg`, solves for `T_2`) and lists every line it combined |
| D32 | How the solver's report refers to equations (feature 4) | **Decided** (2026-12-21): by an `eq:` label's number, else by line (and cell); no automatic numbering |
| D33 | The solver on by default when it lands mid-term (feature 4) | **Decided** (2026-12-21): no; `solver.enabled` (default off) and `%%showcalc --solve`/`--no-solve`, reserved in 0.7; on by default at 1.0 |
| D34 | `fix()`'s arguments (Refactor C) | **Decided** (2026-12-21): a fixed order, `fix(state, source, *known, **known)`; other orders raise `TypeError` with the call written the right way; 51 course calls are rewritten in the notebook pass |
| D35 | `fix()` and values a state already has (Refactor C) | **Decided** (2026-12-21): it recomputes and replaces them, as today |
| D36 | What iterating a table gives (Refactor C) | **Decided** (2026-12-21): its states (`for state in states`, `len`, `in`); `states.columns` is a mapping of the shown columns, replacing `states.dict[…]` and `states.properties` |
| D37 | Ranges of states (Refactor C) | **Decided** (2026-12-21): `states[1:4]` and `h[1:4]` by ID, both ends included; `Summary` and `check_solutions` take a column's range in place of strings |
| D38 | How the solver solves (feature 4) | **Decided** (2026-12-21): symbolic first, then numeric, by default (`solver.method = "auto"`); `"symbolic"` only or `"numeric"` only for a notebook (setting, profile) or a cell (`--solve METHOD`). The same choice will apply to differential and integral equations |
| D39 | What iterating a column gives (Refactor C) | **Decided** (2026-12-22): its values, in the table's order of states (`for v in h`, `max(T)`); `h.items()` gives `(state, value)` pairs and `h.states` the IDs; `1 in h` still asks about states, as for a pandas Series |
| D40 | The table classes' names (Refactor C) | **Decided** (2026-12-22): `PropertyDict` becomes `Column` (`QuantityDict` removed); `QuantityTable` stays, since a table can hold processes (work, heat transfer, changes in enthalpy) as well as states |
| D41 | Display forms on `#=` lines (feature 2, richer `#=` lines) | **Decided** (2026-12-22): calls known by name and never looked up: `cancel`, `d`/`delta`/`partial` (derivatives are differentials divided, `d(T, 2)/d(x)**2` for higher orders), `at` (also between bounds), `underbrace`/`overbrace`, `tex.NAME(…)` (arguments not substituted), and sympy's `Sum`, `Product`, `Integral`, `Limit`; `(expr)[T]` is a subscript (a property held constant). Only on `#=` lines. The d is upright (ISO 80000-2) by default; `display.differential = "italic"` (setting, profile, `setup()`) changes it |
| D42 | Raw LaTeX in `#=` lines | **Decided** (2026-12-22): both an inline `$…$` atom in a side and a whole line `#= $…$` that takes markers; neither is substituted, so `show=n` on a whole line warns |
| D43 | What the `n` row shows for a canceled term | **Decided** (2026-12-22): left out (0 in a sum, 1 in a product), or the value given in `cancel(x, v)` |
| D44 | How a term that cancels to a value is drawn | **Decided** (2026-12-22): `\overset{v}{\cancel{x}}` in the notebook and the PDF alike, since KaTeX has no `\cancelto` |
| D45 | The display function for shown equations (`Equation("…")`) | **Partly decided** (2026-12-22): it shows the same grammar as a `#=` line, D41–D42 included, and stays display only. Open: its name. It may become `DisplayEquation` (or similar) to leave `Equation` for the equation objects being designed with feature 15, or merge with them; decide with D47 and D49, which use `Equation(formula, …)` |
| D46 | `~=` for ≈ in `#=` lines | **Decided** (2026-12-22): a split point like `=`. `~=` is a syntax error in Python, so it can't be misread; `<`, `<=`, `>`, `>=` already work inside a side |
| D47 | Ready-made formulas (feature 15) | **Proposed** (2026-12-22): one `Formula` class for laws, definitions and correlations (kind is metadata); the library `formulas`, exported; show, `solved_for`, call for the output, `evaluate` for any symbol, `check`, `code` |
| D48 | How a formula is defined | **Decided** (2026-12-22, after both formats were compared for Hilpert): one TOML file per formula (standard library, data not code), equation in kiloJoule's grammar, with symbols, units, ranges, cases, facets, references and examples; the same fields as `Formula(...)` keywords. Alternatives: a Python module each; Markdown with YAML frontmatter |
| D49 | Showing a formula versus using it | **Proposed** (2026-12-22): `#= formulas.NAME(…)` only shows it (a display form); a calculation, a `==` statement or a bare call giving every symbol uses it, expanded, so the solver sees inside it; `Equation(formula, sym="name")` shows it in a plain cell and stays display only (D3) |
| D50 | Where formulas come from | **Proposed** (2026-12-22): sets from kiloJoule, installed packages (entry point), the user's config folder and a course folder by `kilojoule.toml`; all loaded lazily; IDs qualified by set, the short name only when unique, never a silent override; `extends` adds references and notes only |
| D51 | A value outside a formula's range | **Decided** (2026-12-22): warns by default, as a note on the showcalc line; `formulas.out_of_range = "ignore"` turns it off (`"error"` also available) |
| D52 | Coefficients that depend on conditions | **Proposed** (2026-12-22): chosen by value automatically and shown (Hilpert's Re ranges); chosen by a required option otherwise (Dittus–Boelter `process=`), with no default |
| D53 | Finding a formula | **Proposed** (2026-12-22): `formulas.search(text).where(**applies_to, **values)`, whose display lists the remaining `applies_to` keys with counts and the call that narrows them; their vocabularies declared by sets (named `facets` until D69); an ipywidgets `browse()` later, optional |
| D54 | Citations for built-in formulas | **Proposed** (2026-12-22): the original papers, in `_bibliography.py`; textbook equation numbers in a course set through `extends` |
| D55 | Unit conversions in the substituted form (feature 16) | **Done** (2026-12-22): a factor equal to one, (1 kJ / 1 kPa·m³), after each part that reads in other units; a sum adds in the units the result needs, or else those that make the factors after it simplest; on by default (`display.conversion_factors`, `#[factors=off]`) |
| D56 | `import kilojoule as kj` (feature 9) | **Decided** (2026-12-22): two lines, `import kilojoule as kj` and `from kilojoule.symbols import *`; names used inside calculations come in bare, everything else is reached as `kj.<name>` (`kj.setup`, `kj.states.fix`, `kj.Summary()`, `kj.maximize`); a bare name is the same object as `kj.<name>`; `kj.Summary()` finds `kj.states` and `kj.processes` itself. `kilojoule.symbols` (a module, name kept) gives the math, the constants, `Quantity`, `qty`, `Unknown` and every column; `from kilojoule import *` gives the same without the columns, as `from sympy import *` gives no `x`; both take the math from a private `_math.py`. No subsets by topic (dropped: the templates' many import lines, the preset chosen twice). No API names in either star import. `np` and `plt` aren't bare. Clashes with sympy (`N`, `Q`, `gamma`, 14 math names) go by import order. `moody_friction_factor` becomes a formula (`kj.formulas.moody_friction_factor`, aliases Moody, Colebrook, Colebrook–White). **Built** 2026-12-23 (devel 5ecdb0e; any name for the package works); `kilojoule.friction` kept, unimported, until the notebook pass; course notebooks migrated 2026-12-23 |
| D57 | A table of processes (feature 17) | **Decided** (2026-12-22): `processes`, made by `setup()`; `q[2, 3]` for process 2→3 (ID `'2-3'`, so `q['2-3']` too) and text for a named process (`Wdot['comp']`); thermo and humid air show `q`, `w`, `Q`, `W`, `Qdot`, `Wdot`, other columns appear on first use |
| D58 | Sums around a cycle (feature 17) | **Decided** (2026-12-22): `q.net(1, 2, 3, 4)` adds signed entries around the cycle; a process with no entry counts as zero, and `%%showcalc` writes every term, 0 included |
| D59 | A process's path for plots (feature 17) | **Decided** (2026-12-22): optional, `processes[2, 3, 'path'] = 'isentropic'`; `processes.add('comp', 1, 2)` gives a named process its states; without a path, a plot infers it from the states |
| D60 | Changes in state properties over processes (feature 17) | **Decided** (2026-12-22): with `setup("thermo")`, `Delta_h[2, 3]` = `h[3] - h[2]` for each states column with units other than a substance's constants (M, R, c_v, c_p), filled in from the states wherever both have a value, worked out each time it's read; a value set by hand holds until the states give one |
| D61 | A short name for `Quantity` (feature 9) | **Decided** (2026-12-22): `qty`, a second bare alias of `kj.Quantity` from `from kilojoule import *`, also taking one string (`qty("300 K")`); `Q_` (pint's alias) reads as heat beside `Q[1, 2]`; units times numbers fail for °C and °F; bare unit names and strings into tables rejected. showcalc matches the object, not the name `Quantity`. **Built** 2026-12-23 with D56 |
| D62 | Mixtures (feature 18) | **Decided** (2026-12-23): a substance, `kj.Mixture({…}, abbreviation=…)`, abbreviation required; mole amounts or fractions by default, `basis="mass"`; evaluated by `kj.idealgas.Properties(mix)` or `kj.realfluid.Properties(mix)`, or `model=` for one line; CoolProp real-fluid mixtures included, with clear errors for missing pairs and failed flashes. Built 2026-12-23 |
| D63 | Values for each species of a mixture state (feature 18) | **Decided** (2026-12-23): a `species` table, its entries a second index on the states columns (`N[2, 'CO2']`, `y[2, 'CO2']`, `p_i[2, 'CO2']`, `h_molar[2, 'CO2']`); an undefined name whose second index is a registry substance is a species, otherwise a process; shown species first ($y_{\mathrm{CO_2},2}$); a state's species rows show once used or filled. Built 2026-12-23 |
| D64 | A composition the notebook works out or doesn't know yet (feature 18) | **Decided** (2026-12-23): `kj.Mixture(species='P')` reads the state's species rows at each use; an unknown amount leaves the state unknown until the solver gives it. Built 2026-12-23 |
| D65 | Processes with several inlets and outlets (feature 18) | **Decided** (2026-12-23): `kj.processes.add('burner', ['F', 'A'], 'P')`; `q[2, 3]` stays for one stream; every process gets Σ out − Σ in with each state's own amount: `Delta_U`, `Delta_H`, `Delta_S`, `Delta_G` from m or N, the `…dot` forms from mdot, and `Vol`, `Vdot`, `X`, `Xdot` from v, phi and psi; a `g` states column (built 2026-12-23, `kj.g`, not bound by the star imports, which would replace a notebook's gravity `g`; `Delta_g` bound); per-amount `Delta_` empty for several streams. Built 2026-12-23 |
| D66 | Reactions as processes (feature 18) | **Decided** (2026-12-23): `reaction=` on a process; the reaction checks the element balance and fills the species amounts, by inlet order; sums `H_in` and `H_out`, on the formation basis whatever the convention; `kj.reactions.complete(fuel, air=…)`. Amounts changed in the build (user, 2026-12-23: equally useful for any reaction) from per kmol of fuel to each coefficient in kmol, or `basis=`; Q in kJ, per kmol of a species by division. Built 2026-12-23 |
| D67 | Equilibrium (feature 18) | **Decided** (2026-12-23): the extent-of-reaction method through the solver, as taught; `kj.equilibrium(state, reactants=…, p=…, T= or h=)` by Gibbs minimization, written natively on the NASA data (no Cantera). `kj.equilibrium` built 2026-12-23; the extent method waits for the solver (4) |
| D68 | When the mixture, combustion and equilibrium notebooks are rewritten (feature 18) | **Decided** (2026-12-23): once, in ME321's notebook pass before Summer 2027, on feature 18 with kmol amounts (D27). Changed the same day from twice (kmol amounts before classes, again after feature 18), which assumed ME321 ran in the spring |
| D69 | The formula field `facets` | **Decided** (2026-12-22): renamed `applies_to` (formula files, `set.toml`, `Formula(applies_to=…)`, `formula.applies_to`), matching the search table's column "Applies to". Alternatives: `facets` (the search-software term), `tags` (implies a flat list), `classification`/`category` (imply one tree), `properties`/`conditions`/`options`/`attributes` (each already means something in kiloJoule) |
| D70 | Figures of a formula (feature 15) | **Built** (2026-12-22, open to change): `[[figures]]` tables with `file` (SVG, PNG or JPEG inside the set's folder, relative to the formula file), `caption`, `alt`, `credit`; several per formula, shared between formulas; `extends` can add them. `formula.figures` shows them; the formula's own display puts them under its general form; a search result's `.figures` shows each once, headed by the formulas using it, and the table says when there are any; docs pages copy them into `_figures/`; `%%showcalc` never shows them. A figure's `symbols` (2026-12-23) lists the symbols and options it shows; the symbol table and option lines say "(Figure 2)", a link to the figure's anchor (`formula-SET-ID-figure-N`) on docs pages; figures are always numbered, except a search result's, headed by their formulas. Thumbnails (2026-12-23): in a notebook (`_repr_markdown_` only, not `markdown()`, `str()` or the docs), a Figure column after Formula with each figure as an inline `<img>` holding its data, 72 px high (a height, so rows match), the caption on hover, stacked when there are several; `params["formulas.thumbnails"]` (default True) turns them off; checked in nbconvert's HTML, not yet in VS Code or JupyterLab |
| D71 | Links from search results to the docs (feature 15) | **Built** (2026-12-22): each name in a search table links to its section (`formula.docs_url`, anchor `formula-SET-ID`), and a formula's display ends with a Docs link; built-in sets at `params["formulas.docs_url"]` (default `https://kilojoule.readthedocs.io/en/latest/`, to confirm), a user's set when its `set.toml` gives `docs` |
| D72 | Schema 1 review before the freeze (feature 15) | **Decided and built** (2026-12-23): `valid` renamed `range`, matching the range warning, `formulas.out_of_range` and the search table's Range column (`formula.range`, "**Range:**" in displays, `# Range:` in `code()`); `variants` folded into `see_also`, since it was shown nowhere. A field kiloJoule doesn't know is still an error (it catches misspellings), and the message names a renamed field's new name (`RENAMED`: valid, variants, facets) or says a file for a newer kiloJoule needs that kiloJoule, with the version. `validate` checks each `see_also` entry is found (an ID in the formula's set, else `set.id` or any set) and isn't the formula itself; a formula's display and the docs pages list them as links. Additive and left for the term: interpolated coefficient tables (tube banks' C₂, fin efficiency), option defaults, absolute example tolerances, more functions (Bessel, `erf`). |
| D73 | A list of the sources a notebook used (feature 19) | **Decided** (2026-12-23): `kj.Sources()`, for the last cell, shown like `kj.Summary()`; considered `kj.Bibliography()`, `kj.References()`, `kj.references.used()` |
| D74 | What a property cites (feature 19) | **Decided** (2026-12-23): by property evaluated, from a record `kj.setup()` clears; CoolProp fluids cite the papers CoolProp implements for each (equation of state; viscosity and conductivity only when evaluated); only the outermost property call counts. **Built** 2026-12-23 |
| D75 | Software in the list (feature 19) | **Decided** (2026-12-23): kiloJoule, and CoolProp and PYroMat when they supplied values, with versions; `software="all"` adds the loaded stack, `software=None` none. **Built** 2026-12-23 |
| D76 | Citing in the text (feature 19) | **Decided** (2026-12-23): author–year, as the notes under `%%showcalc` lines already are, the list sorted by author; no numbered markers. **Built** 2026-12-23 |
| D77 | Properties only in the states table (feature 19) | **Decided** (2026-12-23): listed in the same entry, on a second line, "States table only"; considered a separate section, and hidden unless asked for. **Built** 2026-12-23 |
| D78 | What counts as using a table value (feature 19) | **Decided** (2026-12-23): read by the notebook's own code (calculations, `%%showcalc`, prints, iterating, `Delta_` entries) or drawn on a property diagram (its axes); kiloJoule's displays don't count; considered `%%showcalc` reads only, and reads without diagrams. **Built** 2026-12-23 |
| D79 | Textbook equation numbers (feature 15) | **Decided and built** (2026-12-23, user; revised the same day): a textbook's equation numbers ship with kiloJoule, so instructors don't write them, in the built-in set `textbooks`, one subset per book and edition (`textbooks.bergman7`; a new edition is a sibling, `bergman8`, since its numbers differ), each an `extends` file per formula with the book in `kilojoule._bibliography` (`Bergman2011`). **Opt-in:** a notebook cites a book only after `kj.setup(..., textbook="bergman7")` (a list for several; `params["formulas.textbooks"]`, default none), so a course with another book never sees Bergman's numbers; `setup` checks the name against the books found and its line says "equation numbers from bergman7". The gate is on what a textbook subset's `extends` add (sources, notes, figures, instructions), checked when they're read, so changing the setting needs no reload; other sets' `extends` always apply. The docs pages list every book's number under each formula ("In textbooks"), apart from its sources. A profile names the book too (`textbook = "bergman7"` under `[profiles.<name>]`, user 2026-12-23), checked when `setup` reads it; `textbook=` replaces the profile's. ME325's profile names `bergman7`, so its notebooks write only `kj.setup("heat transfer", profile="me325")`. Sets can have subsets: a folder in a set's folder, named `parent.own`, reading its parent's `applies_to` and references; a folder of subsets with no `set.toml` joins a set of its name loaded earlier, so a course's `formulas/textbooks/cengel6/` adds to the built-in set; a set skipped for a clashing name takes its subsets with it. `set.id` splits at the last dot. The built-in sets' `extends` reach the docs pages, a set's page lists its subsets and a book's page the formulas it numbers; the index lists sets that aren't subsets. Numbered so far, from course materials: Eqs. 7.23, 7.36, 7.52, 7.53, 7.54, 8.20; the other correlations wait for the user's numbers. |
| D80 | Where student materials come from (feature 20) | **Proposed** (2026-12-23): the solution notebook; the student notebook, worksheet and rubric are generated from it. local-canvas calls these exporters, and its `problem.md` is retired or kept only for courses without kiloJoule |
| D81 | Marking what students keep (feature 20) | **Built** (2026-12-23, as proposed, open to change): `#[student]` on a code cell's first line, `<!--[student]-->` on a Markdown cell's, keeps the cell; at the end of a statement, that statement; `locked` adds a lock; no regions. showcalc labels kept cells. Considered: Jupyter cell tags, nbgrader metadata (neither shows in the source) |
| D82 | What the student version removes (feature 20) | **Decided** (2026-12-23, user): everything by default, except the problem statement (title, Given and Find sections, part headings); the instructor marks what to keep. Every export lists what it kept and why. Considered: marking what to remove, and rubric items implying it |
| D83 | nbgrader metadata (feature 20) | **Built** (2026-12-23, as proposed, open to change): converted by a migrate rule in each course's notebook pass (cells without `remove` get `#[student]`, `locked`/`grade` add `locked`), not read by the export, which refuses a notebook that still has it |
| D84 | A part's answers (feature 20) | **Decided** (2026-12-23, user: `find`, matching the Find list; considered `answer`): a `find` option on the line that calculates it (`#[5 find]`, `#[find]`); the student copy gets `target = ...   # [units]` in place of the part's first removed code cell, units from the value the solution saved. **Built** 2026-12-23 |
| D85 | `x = ...` in `%%showcalc` (feature 20) | **Decided** (2026-12-23, user): a placeholder, shown with a highlighted ? in its units, listed as to do, bound to nothing (an unknown); plain Python binds `Ellipsis`. Units from a unit comment (`# [MW]`), else its column or name. **Built** 2026-12-23 |
| D86 | Generated check cells (feature 20) | **Built** (2026-12-25, feature 23 step 5; open since 2026-12-23): with checks `find`, a locked `kj.check_solutions([...])` cell after each part's scaffold (or its last kept code cell), the part's `find` answers as the solution writes them; none if kept code checks answers itself. The hashes come from the build (D137), not an assignment prefix in `setup()`. Considered: one check cell at the end |
| D87 | Locks in the student copy (feature 20) | **Built** (2026-12-23, as proposed, open to change): the statement's cells and cells marked `locked` written `editable: false`, `deletable: false`; no nbgrader metadata written. Considered: writing it on locked cells, as CoCalc does |
| D88 | How the worksheet is made (feature 20) | **Built** (2026-12-23, as proposed, open to change): pandoc with a template shipped with kiloJoule, the course's style and fields from its profile; Given Markdown, the Given code cells' outputs, the Find list; a raw `text/latex` cell overrides the Given for hand layout. Built with `kjworksheet.sty`; the profile's `worksheet` table gives `style` and `preamble` |
| D89 | Work space for each part (feature 20) | **Built** (2026-12-23, as proposed, open to change): a page per part by default, `pages=` or `space=` in the part heading's marker; the part's question at the top and an answer line for each answer, with units, at the bottom. `pages=` built; `space=` built 2026-12-24 (step 11) |
| D90 | Page map (feature 20) | **Built** (2026-12-23, as proposed, open to change): `<name>-Worksheet.json` with each page's problem, part and page; a footer and PDF page label on every page; replaces `number_of_paper_pages`. QR codes later, if scans come back out of order. Page labels are the footers; no problem number until the assignment adds it |
| D91 | Assignment file (feature 20) | **Decided** (2026-12-23, user): lists problem notebooks (`problems:`, replacing the rubric's `rubrics:`, breaking; existing files converted) and appendix PDFs; `build` makes the student notebooks, the worksheet with a cover page, the page map and the rubric. **Built** 2026-12-23 (step 4) |
| D92 | Hand work beside the code (feature 20) | **Decided** (2026-12-23, user): combined when the notebook is exported, `export_pdf(handwork=…)` and `export_html(handwork=…)`, each part's pages before its heading, found by the page map; grading packets built from the combined PDFs. Considered: image cells in the notebook, combining only in the packets. **Built** 2026-12-23 (step 5) |
| D93 | Module name (feature 20) | **Built** (2026-12-23, as proposed, open to change): `kilojoule.assignments` (`export_student`, `export_worksheet`, `build_assignment`, `kilojoule assignments`); grading stays in `kilojoule.rubric`. Considered: `kilojoule.export`, `kilojoule.rubric` |
| D94 | Where solved values go (feature 4) | **Decided** (2026-12-23, user): into the namespace or their table as ordinary values, tagged with the relations and cells they came from, and cleared when one of those cells runs again; guideline 3's working rule makes them its exception. Considered: the registry only, seen by `%%showcalc` cells and not by plain ones. **Built** 2026-12-23 |
| D95 | Which equations a cell's solve uses (feature 4) | **Decided** (2026-12-23, user): its own and those still waiting from other cells; a value solved with another cell's equations is cleared when either cell runs again, with a note naming the other. Considered: each cell's own only. **Built** 2026-12-23 |
| D96 | What an earlier line shows once its unknowns are solved (feature 4) | **Decided** (2026-12-23, user): drawn again as a full calculation (symbolic, substituted, result), solved values in the `solved` style; the report stays where the solve happened. Considered: the line as first shown, with the value noted under it. **Built** 2026-12-23 |
| D97 | Which earlier lines are drawn again (feature 4) | **Decided** (2026-12-23, user): those in the cell that solves, for now; earlier cells keep their unknowns. Considered: earlier cells too, through display handles. **Built** 2026-12-23; earlier cells added by D98 (step 3) |
| D98 | Earlier cells' lines drawn again (feature 4) | **Decided** (2026-12-23, user chose it as step 3; the rules here were proposed with it): a later cell's solve updates an earlier cell's output in place (display handles), with a note naming the cell; put back when the values are cleared; drawn with the values the line read. Considered: earlier outputs left as first shown. **Built** 2026-12-23 |
| D99 | A method per group of equations (feature 4) | **Decided** (2026-12-23, user chose it as step 4; the rules here were proposed with it): a `#[solve=METHOD]` marker on one equation chooses for its group, over the cell's method; equations of one group asking for different methods leave it unsolved, with a note; `solver.time_limit` a setting. **Built** 2026-12-23 |
| D100 | Derivatives in solver equations (feature 4) | **Decided** (2026-12-23, user): `kj.d(T)/kj.d(t)`, the `#=` lines' spelling with `kj.`; `kj.d(T, 2)/kj.d(x)**2`; integrals `kj.Integral(f, (t, a, b))`. Considered: `kj.Derivative(T, t)`, `T.diff(t)` |
| D101 | Declaring an unknown function (feature 4) | **Decided** (2026-12-23, user): `t = kj.Variable("min")`, `T = Unknown("degC", of=t)`. Considered: `kj.Function(...)` |
| D102 | Initial and boundary conditions (feature 4) | **Decided** (2026-12-23, user): equations, `T(t_0) == T_0`, `kj.at(kj.d(T)/kj.d(x), x=x_0) == 0`. Considered: `Unknown(..., initial=(t_0, T_0))` |
| D103 | The range of a numeric solution (feature 4) | **Decided** (2026-12-23, user): a solved function is a function; an initial-value problem is integrated as far as it's evaluated; a boundary-value problem between its boundary points. Considered: a range required on the variable |
| D104 | Updating a course's files (feature 21) | **Decided** (2026-12-23, user): `kilojoule course update` fast-forwards the student's clone; a file both changed keeps the student's version beside it as `name (mine).ext`; student commits are reset into file changes; nothing the student wrote is lost. Considered: working in ignored copies, plain `git pull`. **Built** 2026-12-23 |
| D105 | Turning in work (feature 21) | **Decided** (2026-12-23, user): Canvas upload of the exported notebook (with hand work once D92 is built), GitHub Classroom as an option. Considered: GitHub Classroom only |
| D106 | Solved functions in expressions (feature 4) | **Decided** (2026-12-23, user): a solved function in arithmetic is a function of its variable, so a line reads the same before and after it's solved; replaces step 5b's refusal. Considered: only `T(t)` in integrands |
| D107 | Integrals (feature 4) | **Decided** (2026-12-23, user): `kj.Integral(f, (t, a, b))` a value (numeric when known, sympy's `Integral` for the solver with unknowns); `kj.Integral(f, t)` a function of t, 0 at t = 0. Considered: definite only |
| D108 | Implied unknown functions (feature 4) | **Decided** (2026-12-23, user): a name assigned an expression of unknown functions is an unknown function of the same variable, no declaration. Considered: `Unknown(..., of=t)` required |
| D109 | Equations with no derivative (feature 4) | **Decided** (2026-12-23, user): eliminated symbolically into the differential equations; one sympy can't rearrange is reported; numeric solving at each step later. Considered: both now |
| D110 | Call forms make unknown functions and variables (feature 4) | **Decided** (2026-12-24, user): `T(t)` makes t a variable and T a function, `q(r=R_o)` a point; `T(t_0)` with no T is an error suggesting `T(t=t_0)`. Considered: positional values as points |
| D111 | Units of call forms (feature 4) | **Decided** (2026-12-24, user): functions by name, else the first equation's (as D108: the equation's when the name's don't fit); variables by their first point, else `solver.variables`. Considered: a unit comment; variables declared |
| D112 | Derivatives make functions and variables (feature 4) | **Decided** (2026-12-24, user): `kj.d(T)/kj.d(t)` makes both; partial for T(t, x). Considered: only call forms |
| D113 | Functions of more than one variable (feature 4) | **Decided** (2026-12-24, user): made and shown, partial derivatives with ∂, reported as not solved yet. Considered: one variable only for now |
| D114 | Call forms and table columns (feature 4) | **Decided** (2026-12-24, user): the function or variable replaces the column, with a note; `T[2]` explains. Considered: both, column kept for bare T |
| D115 | Two QR codes on worksheet pages (feature 20) | **Decided** (2026-12-24, user, as the user suggested): a page code on every page, a copy code on every page of a numbered copy. Considered: one code holding both |
| D116 | What the codes hold (feature 20) | **Decided** (2026-12-24, user): `KJ1/<key>/<page>` and `KJ1C/<key>/<copy>`, the key hashed from the page map. Considered: JSON, labels in the code |
| D117 | Where the codes go (feature 20) | **Decided** (2026-12-24, user): page code bottom right beside the label (engrpaper's corner slot), copy code and number top right, both about 12 mm; the cover has the number large |
| D118 | Copy numbers (feature 20) | **Decided** (2026-12-24, user): four random digits and a Damm check digit, unique within an exam; names written by students, the list made from the scanned covers. Option: `roster=` prints names |
| D119 | Pages students add (feature 20) | **Decided** (2026-12-24, user): an uncoded page follows the coded page before it; `extra=N` extra-work sheets with an extra-page code and a "Part" box. Considered: sheets for each part |
| D120 | Half pages (feature 20) | **Built** (2026-12-24, step 11; decided 2026-12-24, user): one page code, part positions in the map, scans cut at them, corrected by the page code's corners. Considered (user's suggestion): a margin code beside each half |
| D121 | Reading scans (feature 20) | **Decided** (2026-12-24, user): `sort_scans` with zxing-cpp in `kilojoule[scan]`, one PDF per copy with the map's page labels, and a report. Considered: pyzbar, OpenCV |
| D122 | Grading without names (feature 20) | **Decided** (2026-12-24, user): packets and score sheets by copy number, covers kept out, names replaced in the notebook PDFs, `link_scores` after grading |
| D123 | The problem folder (feature 21) | **Replaced** by D145 (2026-12-25). Built 2026-12-24, user: one layout in bank, course and clone; generated student files at the top, `Solution/<name>-Solution.ipynb` the source with the instructor's files; `-Solution` like `-Worksheet`. Considered: the bank keeping the solution at the top |
| D124 | One build for any problem (feature 21) | **Built** (2026-12-24, user): `build FOLDER` makes the worksheet, student version, rubric and the solution's PDF and HTML; `layout` moves an existing notebook in |
| D125 | The course file (feature 21) | **Built** (2026-12-24, user): an assignment file's format; `contents:` folders of entries with `release:` and `solutions:` dates; `publish` copies what's released to a local clone and commits, never pushes. Considered: adding entries as they're handed out (still works) |
| D126 | Repositories (feature 21) | **Decided** (2026-12-24, user): private problem banks by topic, a private course folder, a public repository per offering (`ME325-2027sp`). Considered: one public repository per course, reused |
| D127 | Problem IDs (feature 22) | **Decided** (2026-12-24, user): a bank prefix and a number (`HT-0142`) in `problem.toml`, never reused, separate from the folder name and title; `derived_from` for variants. Considered: dotted names like the formulas', random keys |
| D128 | `problem.toml` (feature 22) | **Decided** (2026-12-24, user): in `Solution/`: id, title, description, kind, `applies_to` facets from the bank's `bank.toml`, topics, minutes, `derived_from`, `[vary]`, `require`; `formulas` filled in by the build |
| D129 | Varied givens (feature 22) | **Built** (2026-12-25, step 2; decided 2026-12-24, user): `#[vary=20..40 step=5]`, a list or strings on the given's line, in its units, the line's own value being version A; `[vary]` in `problem.toml` for labels, values that go together and distributions; one place per given |
| D130 | Drawn values in the statement (feature 22) | **Built** (2026-12-25, step 2; decided 2026-12-24, user): a version is a rewritten copy of the solution notebook built as usual; `<!--[given D]-->` in Markdown and `%[given D]` in raw LaTeX replace the span before them; SVG labels that name the given or have the ID `given-D` filled (2026-12-25, step 5; not `{D}` placeholders, which version A would show); a warning when version A's value is left in the text or a drawing |
| D131 | Versions (feature 22) | **Built** (2026-12-25, steps 2–4 and 6; decided 2026-12-24, user): letters seeded by ID, letter and a course-folder salt; used per offering (course file), per copy (`versions: N`, neighbours differ) and per student (`versions: unique`, no two exams the same); a few keyed versions recommended over a draw per copy |
| D132 | Checking a draw (feature 22) | **Built** (2026-12-25, step 2; decided 2026-12-24, user): run each version headless, redraw on errors, formula range warnings, solver failure, non-finite answers or failed `require` lines; `problems check ID --versions N` reports causes and givens that change no answer |
| D133 | Where problems are found (feature 22) | **Decided** (2026-12-24, user): the formula library's four places, plus banks listed in `kilojoule.toml`; `kj.problems.search`/`get` and `kilojoule problems` |
| D134 | Assignments from the bank (feature 22) | **Built** (2026-12-25, step 4; decided 2026-12-24, user): problems by ID or path, `draw: N` `from:` IDs or `where:` facets, `versions: N`; per-copy problems, versions, values and page lists in the map; rubrics by version and a key PDF |
| D135 | Authors, license, provenance and uses (feature 22) | **Built** (2026-12-24, at the user's request; names open): `authors`, `copyright`, `license` (bank defaults), `[provenance]` origin and source, `[[used]]` course, term, assignment, kind, version, date, solutions, public; `problems used`, search by use, `validate --strict`. Considered: a separate usage log |
| D136 | Values of rubric items (feature 23) | **Built** (2026-12-25, step 1; decided 2026-12-25, user): a marked line's item records its targets' values (base units, display units, `find`); Summary and `if` items too; `#[3 manual]` and `#[3 tol=5%]` |
| D137 | Two hash files (feature 23) | **Built** (2026-12-25, step 1; decided 2026-12-25, user: two files; the instructor's file is plain text since D146): students' `.solution_hashes` with the `find` answers only (left out with `checks: none`, the exams' default); the instructor's `Solution/<name>-Hashes.json` with every valued item's hashes and values. Considered: one file with every item, `checks: all` |
| D138 | Collecting a student's values (feature 23) | **Decided** (2026-12-25, user): run each submission headless (time limit, past errors), collect names, arrays and table entries into `Checks/<student>-<problem>.json`. Considered: saved outputs, checking at submission |
| D139 | Matching (feature 23) | **Built** (2026-12-25, step 3; decided 2026-12-25, user): by name at the stored significant figures (or `tol=`), by value under another name (same dimensions), close (2%, sign, ×1000, 273.15, units dropped) |
| D140 | Automatic scores (feature 23) | **Built** (2026-12-25, step 3; decided 2026-12-25, user): full points for items correct by their own name; other-name and close matches only noted; never takes points off; blank cells only, green with a comment |
| D141 | The grader's note (feature 23) | **Built** (2026-12-25, step 4; decided 2026-12-25, user): a Checks page per student in the packets, cell comments in the score sheet, a class summary |
| D142 | `maximize`/`minimize` outside `%%showcalc` (feature 14) | **Built** (2026-12-25, step 1; for review): the call checks its arguments, warns that the optimizer searches only in a `%%showcalc` cell, and changes nothing, as an equation does nothing outside one. Considered: searching over the objective's sympy expression alone, which can't follow property calls |
| D143 | How an optimized design variable is shown (feature 14) | **Built** (2026-12-25, step 1; for review): in the `design` style wherever its value is shown, in redrawn lines and the report; values solved on the way in the `solved` style |
| D144 | Running the optimizer's cell again (feature 14) | **Built** (2026-12-25, step 1; for review): clears the values it wrote and makes the design variables design variables again; other cells' equations stay, unlike the solver's stale rule (D95), since running the call's cell doesn't change them |
| D145 | The problem folder's three folders (features 21, 23) | **Built** (2026-12-25, user): the source `<name>.ipynb` at the folder's top with its files and `problem.toml`; `build` writes `Student/` (student version, worksheet PDF, find hashes, what it shows or reads), `Solution/` (the source less rubric and grading content, its exports, worksheet PDF, hashes, the files it needs) and `Instructor/` (answers, `Rubric/` with the rubric and the worksheet's source and map). Students get `Student/`, and `Solution/` when released. Replaces D123. Considered: the source inside `Instructor/`, or in `Source/` |
| D146 | The answers in plain text (feature 23) | **Built** (2026-12-25, user: TOML): `Instructor/<name>-Answers.toml` in place of the instructor's hash file: every scored item by its ID, with points, label, `find`, `manual`, `tol`, and each value in the shown units (`value.Qdot = "1.23 kW"`); grading reads it; the find hashes also go in `Solution/`. Considered: a Markdown table, JSON without hashes |
| D147 | Markdown of each notebook (feature 21) | **Built** (2026-12-25, user): `Student/<name>.md`, `Solution/<name>-Solution.md` and `Instructor/<name>.md` (the source, markers and all), to read in Obsidian, VS Code or GitHub; outputs as display math, HTML and images |
| D148 | What `#[table]` lists (feature 14) | **Built** (2026-12-25, step 2; for review): every listed value or combination, the grid's points and the optimum; the local search's other points are counted in the caption, not listed. Considered: every point evaluated, as first proposed, where Brent's 17 points near the optimum look the same at the table's precision and bury the grid |
| D149 | Where `#[plot]` and `#[table]` go (feature 14) | **Built** (2026-12-25, step 2; for review): in the cell's own Markdown output, after the report: the plot as an HTML figure with a PNG, the table as a Markdown pipe table. Considered: a display of their own after the cell's, which a later cell's in-place update (D98) would leave behind the output it belongs to; an HTML table, whose `$…$` headers VS Code doesn't typeset |
| D150 | What `#[plot]` draws (feature 14) | **Built** (2026-12-25, step 2; for review): the objective against the design variable over a range (with lists alone, the first one listed), a curve per combination of the other lists' values, up to 10; over two ranges or more, no plot and a note. Considered: a contour plot over two ranges, left for later |
| D151 | `target`'s `tol=` (feature 14) | **Built** (2026-12-25, step 3; for review): a plain number is a fraction of the target, a quantity an amount in the objective's units (a temperature as a difference: `Quantity(1, 'degC')` is one degree); default `display.check_tolerance` times the target, as `==` checks. Considered: always a fraction, which can't say "within 0.5 kPa" of a target near 0 |
| D152 | What counts as one design meeting a target (feature 14) | **Built** (2026-12-25, step 3; for review): over one range, each crossing of the target between grid points, and each run of grid points within the tolerance, is one meeting; two meetings, or two designs from lists, or a closest design tied from the other side, are an error naming them (D30). Over two ranges or more, grid points on both sides of the target mean a curve: an error; a target touched at one point (a minimum of 0) is met there |
| D153 | What `tradeoff` returns (feature 14) | **Built** (2026-12-25, step 4; for review): a `kj.Front`, a small table class: a column per design variable and goal (and a target's miss), indexed by name (a quantity array) or row number (a dict), `to_pandas()` for analysis, shown as the cell's table. Considered: a pandas DataFrame, which loses the units and adds a hard dependency; a `QuantityTable`, keyed by state, not by row |
| D154 | How many points a trade-off finds (feature 14) | **Built** (2026-12-25, step 4; for review): `points=` (default 11) levels between the single-goal optima, ends included; with three goals or more, `points` levels for each goal after the first and every combination, capped by `optimize.max_combinations`. Considered: a fixed count of searches shared among the goals, which leaves a three-goal front too thin to see |
| D155 | `#[plot]` and `#[table]` for a trade-off (feature 14) | **Built** (2026-12-25, step 4; for review): the plot draws the goals against each other, a panel per pair, with the other designs evaluated and each goal's best alone; the table lists every point, "on the front" or "dominated". Considered: the goals against a design variable, which hides the trade itself |
| D156 | When the optimizer works symbolically (feature 14) | **Built** (2026-12-25, step 5; for review): first, by default, when the objective works out to a formula in the design variables over at most three ranges: where the gradient is zero inside the box and on its faces, each candidate worked out by the model and the formula checked across the ranges; otherwise numerically with no note (a property call, a corner, a nested root, a symbolic optimum outside the limits). Considered: symbolic only for one range, which leaves out the two-intercooler compressor |
| D157 | `method=` for one optimizer call (feature 14) | **Built** (2026-12-25, step 5; for review): `"auto"`, `"symbolic"`, `"numeric"`, as the solver's methods (D38), with the `optimize.method` setting; `"symbolic"` never falls back. Considered: scipy's method names, which tie a notebook to one library's choices |
| D158 | Past `optimize.max_combinations` (feature 14) | **Built** (2026-12-25, step 5; for review): `maximize` and `minimize` use seeded differential evolution over the lists' positions and the ranges, then refine the ranges for the best combination, with a note that it's a heuristic and how many combinations it tried; `target` and `tradeoff` stop with an error, since a target met by one design and a front need every combination. Considered: an error for all, as before |
| D159 | Plot and table after a symbolic search (feature 14) | **Built** (2026-12-25, step 5; for review): the grid a numeric search starts from is evaluated for them, and the report counts those points apart. Considered: drawing the formula itself, which a search with listed values or a limit doesn't have for every point |
| D160 | `tol=` for `maximize` and `minimize` (feature 14) | **Built** (2026-12-25, step 5; user chose the objective's tolerance): how near the best value counts as the optimum, in `target`'s form (D151): a fraction of the optimum or an amount in the objective's units. It stops the local search and sets what counts as a tie. Considered: a tolerance on the design variables, a fraction of each range, simpler but unlike `target`'s |
| D161 | The derivation of a symbolic optimum (feature 14) | **Built** (2026-12-25; user asked for the derivative step; the form is for review): before the result, the objective as a formula in the design variables with the known values substituted, its derivative set to zero (a target's formula set equal to it), where that holds in and outside the range, the formula's units, and the candidates compared. Considered: the formula in the knowns' names (`c_p T_1 ((p_x/p_1)^k - 1)`), which the equations' symbolic values don't keep once their values are put in |
| D162 | Where an editor's answers come from (feature 24) | **Built** (2026-12-25, step 1; for review): `python -m kilojoule.editor` in the notebook's Python, asked in lines of JSON. Considered: a formula list packed in the extension, which would fall out of step and miss a course's own; asking the notebook's kernel, which has to be running and idle, and needs the user's permission |
| D163 | How the extension is built (feature 24) | **Built** (2026-12-25, step 1; for review): plain JavaScript in this repository's `vscode/`, packaged by a Python script. Considered: TypeScript and a bundler, which need Node and a build; a repository of its own, where the two could drift apart |
| D164 | What inserting a formula gives (feature 24) | **Built** (2026-12-25, step 1; for review): a snippet with a Tab stop per argument, filled in with its symbol's name; options not chosen are lists starting at `...`; a new cell starts with `%%showcalc`. Considered: `...` for every argument, as `template()` gives |
| D165 | One extension or two (feature 24) | **Decided** (2026-12-25): `kilojoule` for everyone and `kilojoule-instructor` on top of it. Considered: one with a role setting |
| D166 | Workflows in the editor (feature 24) | **Decided** (2026-12-25): a tree of steps with their states, each running the existing command line in a visible terminal, and **Run all**; publishing previews and asks first. Considered: running them unseen in the background |
| D167 | Snippets (feature 24) | **Built** (2026-12-25, step 2): tested files in the package, and a course's own. Considered: a VS Code snippets file |
| D168 | Settings files in the editor (feature 24) | **Decided** (the user, 2026-12-26): a view of the files that apply, with checking and completion as a file is edited. Considered: forms for every setting |
| D169 | How a notebook is checked (feature 24) | **Built** (2026-12-25, step 3; for review): `kilojoule homework` runs a copy from the top in a fresh kernel and never writes to the student's file. Wrong answers and errors are reported, and don't stop an export. Considered: running it in the open notebook's kernel, where cells already deleted still count |
| D170 | What's turned in (feature 24) | **Decided** (the user, 2026-12-25): a `Submission` folder with the notebook as it ran and a PDF for the user's courses, the format each course's own choice: `[homework] format` in its `kilojoule.toml`, HTML if it doesn't say, since a PDF needs LaTeX. Considered: a setting of each student's; the files beside the notebook, among the others |
| D171 | Where a step's state is kept (feature 24) | **Built** (2026-12-25, step 3; for review): a small file in `.ipynb_checkpoints`, with a fingerprint of the cells' sources. Considered: file times, which running a cell changes; the notebook's metadata, which would change the student's file |
| D172 | What checks a settings file in an editor (feature 24) | **Built** (2026-12-26, step 4; for review): kiloJoule itself, with the checks it makes when it reads the file. The JSON Schema is for other editors. Considered: the schema with a TOML extension, one more for every student to install, and it can't say that a section does nothing in a course's file, or that a textbook or profile isn't there |
| D173 | How plain Python gives the solver an equation (features 4, 14) | **Built** (2026-12-25, asked for by the user; the form is for review): as text, or an `Equation`, which keeps its text. Considered: pairs of expressions, `(x + y, L)`: the unknowns have no names there, so results can't be given by name, and a property call with an unknown fails before the solver sees it |
| D174 | Whether `Equation(...)` feeds the solver (D3, D45) | **Built** (2026-12-25; the user's idea; for review): only when asked, `kj.solve(eq)` or `solve=True`. Considered: every `Equation`, which would hand the solver each equation a notebook only shows |
| D175 | Where a plain call's values go (D94) | **Built** (2026-12-25; for review): to their names, as a cell's do, and in the `Solution` it gives; in a function, only the `Solution`. Considered: only the `Solution`, which leaves `x` an unknown after it's solved |
| D176 | A function as the optimizer's objective (feature 14) | **Built** (2026-12-25; for review): called with what its arguments' names hold, and searched numerically only: worked out with symbols, a branch such as `if D == 0.5` would be taken wrongly, without an error |
| D177 | `cancel(…)` in a calculation (features 2, 4) | **Built** (2026-12-25, asked for by the user; the rules are for review): the line runs without its canceled terms (D43's rule), and its symbolic form strikes them through. The solver has the same reduced equation. What's canceled isn't read, so it can be undefined. In plain Python `kj.cancel` gives the value, or an object that adds nothing and multiplies by 1. Considered: 0 always, which is wrong in a product |
| D178 | A right side canceled whole, with no value (D177) | **Built** (2026-12-25; for review): an error that asks for the value, `cancel(x, 0)`, since 0 or 1 would be a guess. A whole side of a `==` statement is 0, as D43 has it on a `#=` line |
| D179 | Which arrays are vectors (feature 25) | **Built** (2026-12-26; for review): those made by `kj.vector` or `kj.matrix`, or by arithmetic on them, and any array on a line that calculates with matrices. A `Quantity` holding a list stays a list of values, in a row. Considered: every array a column, which would change every parametric study |
| D180 | Elements with units of their own (feature 25) | **Built** (2026-12-26; for review): an array of quantities, made when the units given differ, with the units checked by row and column. Considered: leaving it out, which rules out beams and frames |
| D181 | An undefined name in `K @ d == F` (D31, feature 25) | **Built** (2026-12-26; for review): a vector of the matrix's size, in units from the equation's other terms. A table column's name has to be declared first. Considered: always `Unknown(units, size=n)` |
| D182 | Indices shown from 0 or 1 (feature 25) | **Built** (2026-12-26; for review): from 0, as in the code; `display.index_start` 1 changes only the display. Considered: from 1 by default, as textbooks do, which wouldn't match `d[0]` in the same cell |
| D183 | How vectors' symbols look (feature 25) | **Built** (2026-12-26; for review): plain by default; `display.vectors` for bold or arrows. An element's symbol is always plain |
| D184 | Names of the matrix functions (D56, feature 25) | **Built** (2026-12-26; for review): only with `kj.`, not in `from kilojoule import *`, as `inv`, `norm` and `matrix` are names a notebook uses |
| D185 | How index notation is worked out (feature 25) | **Built** (2026-12-26; for review): a subscript with a `kj.Index` in it gives an object that sums a repeated index in a product, so it works in plain Python too. Considered: strings, `kj.einsum("ij,j->i", sigma, n)`, which isn't how it's written; undeclared `i` and `j`, which clash with a loop's |
| D186 | `t[i] = …` with no `t` (feature 25) | **Built** (2026-12-26; for review): on a `%%showcalc` line it makes the whole array, new each run. That isn't valid Python by itself when `t` is undefined, so plain Python has `t = kj.tensor(…, i)`. Considered: only `kj.tensor`, which hides the notation |
| D187 | `t = sigma[i, j]*n[j]` (feature 25) | **Built** (2026-12-26; for review): an error that gives the form to write, since which index is which dimension isn't said |
| D188 | Names and size of δ and ε (feature 25) | **Built** (2026-12-26; for review): `kj.kronecker` and `kj.levi_civita`, as `delta` is a difference and `epsilon` an emissivity or a strain in a notebook. δ takes the size of the arrays it's used with, else 3; ε is 3 by 3 by 3 |
| D189 | Writing the sums out (feature 25) | **Built** (2026-12-26; for review): `#[expand]` on the line, after the notation and its matrices, without the terms δ or ε makes 0. Considered: always, which is 9 long rows for $\sigma_{ij}$; a cell flag |
| D190 | Upper and lower indices (feature 25) | **Built** (2026-12-26; for review): no difference, Cartesian components only |
| D191 | How an operator knows its coordinates (feature 25) | **Built** (2026-12-26; for review): they're given, `kj.grad(T, xy)`, `xy` a system made once. Considered: inferred from the variables' names, or the last system made, which would give a wrong value without a word when a cell has two |
| D192 | Names and order of the spherical angles (feature 25) | **Built** (2026-12-26; for review): (r, θ, φ), θ from the z axis (ISO 80000-2 and the heat transfer textbooks). Mathematics courses often swap them; the variables can have any name |
| D193 | Writing an operator out (feature 25) | **Built** (2026-12-26; for review): with `#[expand]`, the marker index notation has (D189), as a row after the ∇ form. Considered: a second function, `kj.laplacian(T, xy, expand=True)` |
| D194 | A derivative in index notation (feature 25) | **Built** (2026-12-26; for review): `kj.d(V[i])/kj.d(X[j])`, as every other derivative is written, `X` the coordinates. Considered: the comma form, `V[i, "j"]` |
| D195 | A field at a point or on a grid (D102, feature 25) | **Built** (2026-12-26; for review): `kj.at(q, x=…, y=…)`, which takes arrays too, for a plot. Considered: calling the field, `T(x=…)`, which an expression isn't made for |
| D196 | An undefined name in `kj.laplacian(T, xy) == 0` (D110, feature 25) | **Built** (2026-12-26; for review): an unknown function of the coordinates, as in `kj.d(T)/kj.d(x)` |
| D197 | The curl's size (feature 25) | **Built** (2026-12-26; for review): always three components, so a plane flow's vorticity is `[2]`. Considered: a scalar in two dimensions |
| D198 | The instructor's extension beside the students' (D165, feature 24) | **Built** (2026-12-26, step 5; for review): its own icon and its own Python process, so looking a course over doesn't hold up the formulas; its views' code is the first extension's. Considered: more views under the first icon, six or more in one column |
| D199 | How kiloJoule knows a build is out of date (feature 24) | **Built** (2026-12-26, step 5; for review): a record each build leaves, with the SHA-256 of every file it read. Considered: file times, which copying, syncing and git change |
| D200 | Building a whole course (feature 24) | **Built** (2026-12-26, step 5; for review): `kilojoule.course build`, only what's out of date, released or not, without running the notebooks. Considered: building as a part of `publish`, which would make a quick look slow and hide what a build says to check |
| D201 | Checking course and assignment files as they're written (feature 24) | **Built** (2026-12-26, step 5; for review): `kilojoule.settings check` with the code that publishes and builds them, underlined in the editor. Considered: a schema with a YAML extension, which can't say that a folder isn't there |
| D202 | How students turn in work (feature 24) | **Built** (2026-12-26, asked for by the user; the form is for review): kiloJoule opens the page and the files, and the student uploads them. Considered: uploading with each student's own Canvas key, which Canvas's API policy doesn't allow an application to ask for; that needs a developer key from the university |
| D203 | Where grading happens (feature 24) | **Built** (2026-12-26, step 5; for review): one folder for each assignment, with a `grading.toml` that says what's graded, and fixed names for what the steps make. It's kept apart from the course, since it holds student records. Considered: a `grading:` section in the assignment file, which would put paths to student records in the course's files; settings for every name |
| D204 | Commands for grading (feature 24) | **Built** (2026-12-26, step 5; for review): `kilojoule grading STEP`, run in that folder, over the functions there were. Considered: the view passing every path to `kilojoule.rubric`, whose commands would be too long to type or check |
| D205 | Packets that have marks (feature 24) | **Built** (2026-12-26, step 5; for review): never built again, as marks are matched to students by page; work that comes later is marked by itself. Considered: building a second packet for late work |
| D206 | Names of numbered copies (feature 24) | **Built** (2026-12-26, step 5; for review): the view asks for each copy's, picked from the class list, and **Run all** waits for them; `covers.csv` can still be typed in. Considered: reading the handwriting |
| D207 | Answer checks and exam problems (feature 24) | **Built** (2026-12-26, asked for by the user for the Build view; the form is for review): when nobody says, a problem whose `problem.toml` says only `kind = ["exam"]` gets `checks: none`, in every kind of build, and changing `kind` puts its build out of date. If the file can't be read the build stops. Considered: a switch in the Build view, which leaves the command line and the course build as they were |
| D208 | Where the figure style lives (feature 24) | **Built** (2026-12-26, step 6; for review): `kilojoule.figures`, one module, reached as `kj.figures` and loaded on first use. `use_style()` is called by the figure's author and changes matplotlib's defaults for the session; drawing without it warns. Considered: applying the style at import or in `canvas()`, which would change a notebook's other plots without being asked |
| D209 | The cycle components and the style (feature 24) | **Decided** (2026-12-26, user): the figure style is their default. Importing `kilojoule.schemdraw.thermo` puts it in schemdraw's settings, except those already changed, so notebooks' plain `schemdraw.Drawing()` has it at the next run, with 12 pt labels (10 pt looked small in the components); `schemdraw.config()` goes back. Considered: only drawings made with `figures.drawing()` |
| D210 | The style's open choices (feature 24) | **Decided** (2026-12-26, user): fluids gray unless hot versus cold is the point of the figure (changed by D211); ANSI section lines for metal (steel, pairs) and masonry (brick, single); one large heat arrow, and a row of them only for a uniform flux; a label over a pattern sits on see-through gray with round corners and a hairline black border (it was white, square and without a border); LaTeX documents include the PDF, and `save(..., pgf=True)` writes a `.pgf` too. Considered: a tint for every fluid, matplotlib's hatches, several small arrows, always writing the `.pgf` |
| D211 | Fluid tints by fluid (feature 24) | **Decided** (2026-12-26, user): water always has its own blue tint, air is empty, and any other fluid is gray. Exception: a figure with the same fluid at two temperatures uses the hot and cold tints (`FLUID["hot"]`, `FLUID["cold"]`), because the fluid's own tint couldn't tell the sides apart. Considered: the hot and cold tints wherever a figure has both (D210), and no exception |
| D212 | A figure's small copy for search tables (feature 15) | **Built** (2026-12-26; for review): a PNG named as the figure in a `thumbnails` folder beside it (`figures/thumbnails/nozzle.png`, 144 pixels high for the 72 it's shown at) is what a search table's thumbnail holds; without one the thumbnail holds the figure itself, as before. By convention and not a `[[figures]]` field, so the formula files don't change and a figure of one's own needs nothing. Considered: a `thumbnail` field in each entry (170 entries to keep in step with their files); shrinking the SVGs (lettering as text needs the fonts on the reader's computer); leaving the tables at 400 KB |
| D213 | Default styles by role (feature 2) | **Decided** (2026-12-26, user): black, with a mark under the symbol in place of a colored box. A `?` under an unknown, an open diamond under a design variable, a black double underline for emphasis. Considered, each drawn in six renderers: smaller marks, colored marks, open and filled shapes for every role, marks over or ahead of the symbol, the old colors with marks, and color alone |
| D214 | Values that were found (feature 2) | **Decided** (2026-12-26, user): unmarked by default, since a found value is an ordinary value. One switch, `styles.mark_resolved`, marks them: a check under what the solver found, a filled mark under what the optimizer picked. **Built** (for review): the switch applies where `styles.solved` or `styles.optimized` sets no style, so a style set for either role is used as given |
| D215 | A role for an optimized design variable (feature 2) | **Decided** (2026-12-26, user): a design variable and the value the optimizer picked for it have different symbols. **Built** (for review): a seventh role, `optimized`, with the design variable's diamond filled in (`\blacklozenge`); the declaring line and the report's range and derivation keep the `design` style |
| D216 | Where a solved line is drawn (feature 4) | **Decided** (2026-12-26, user): a second way beside redrawing in place, with the equations left in symbolic form where they are and their solved form after the note on which equations were used. **Built** (for review): `solver.solved_lines`, `"in place"` (default) or `"in report"`; the optimizer's lines follow its report too |
| D217 | The figures gallery (feature 24) | **For review** (built 2026-12-26): a view of its own, showing each part's picture; **Insert cell** makes a whole figure like the picture, and at the cursor or copied it's the part alone, on `ax` or `d`. kiloJoule's parts only: a course adds a figure of its own as a snippet. Considered: a category of the snippets, which would give a part without a figure to go in, and a checkbox to choose whole or alone |
| D218 | The solved form in the report (feature 4) | **Decided** (2026-12-27, user): for a variable solved symbolically, its symbolic solution, not the original equation printed again. **Built** (for review): the unknown alone, as an expression of the names, then with their values, then its value; written only when a root of the equations as written gives the solver's value; otherwise (numeric, more than three unknowns, a cubic or higher equation with the unknown in more than one term, matrices, differential equations, an unknown inside a call) the values and the equations drawn with them |
| D219 | Marks on the original equation (feature 4) | **Decided** (2026-12-27, user): with marks on found values off, the original equation loses its marks once its unknowns are solved. **Built** (for review): in the report's mode a solved line is redrawn in its place in symbolic form, each name in the style it has now, so with `styles.mark_resolved` on it has a check there; an earlier cell's output is updated for it |
| D221 | Exporting a class's work (feature 24) | **Built** (2026-12-27, asked for by the user; the number at once is for review): one export for every two processors, up to 6, by processes that stay for the next one. Considered: a process for each export, which takes seconds to import kiloJoule; `multiprocessing`, which runs a user's script again in each process unless it's guarded; `export_pdf` without its working folder, a larger change to code every notebook uses |
| D222 | Hand work without the empty space (feature 20) | **Built** (2026-12-27, asked for by the user; the limits are for review): `crop=` and `remove_background=`, off by default, a course's choice in `[homework]`; never in grading, where the whole page is evidence of what was handed in. A page that can't be compared is shown whole and said. Considered: one rectangle for each page, which keeps nearly everything, as the work is at the top and the answers at the bottom; finding ink by its color, which takes faint pencil for the grid |
| D223 | The cell magic's name (feature 9) | **Decided** (2026-12-27, user): `%%kilojoule`, since the cell is more than a display and the name should say whose it is. **Built**: `%%kilojoule` with `%%kj` as a short form; `%%showcalc` works until 1.0 and warns; migrate rule `kilojoule-magic`. For review: a warning at every run, not once a session |
| D224 | Two of the cell magic's flags (feature 9) | **Decided** (2026-12-27, user): `--comments` goes, since a string in the cell shows text, and `--passes` goes, since a loop written in the cell has its own `#[passes=N]`. **Built**: both still work until 1.0 and warn, and are out of the magic's help; migrate rules `comments-flag` and `passes-flag`. For review: working until 1.0 instead of removed now; `Calculations`' `comments` and `passes` arguments, left as they are |
| D226 | What `kj.` lists (feature 9) | **Decided** (2026-12-27, user): `kj.` holds kiloJoule's own names only; `kj.Image` is removed with `kj.np`, `kj.plt`, `kj.scipy` and `kj.kilojoule`. **Built**: `dir(kj)` (Tab completion in Jupyter) leaves out the modules behind the API, which stay importable, and lists the names that load on first use; `kj-namespace` writes `from IPython.display import Image`. For review: the modules are hidden, not renamed |
| D228 | Marks that keep a line's height (feature 2) | **Decided** (2026-12-27, user): what has no value yet is gray with a small solid mark raised ahead of it, an orange dot (the logo's `#E07A2F`) for an unknown and a smaller blue diamond (`#3B82C4`) for a design variable; D213's marks under the symbol added too much height. **Built**: `Style(mark_color=, mark_position=)` and `"#RRGGBB"` colors, rewritten for LaTeX in kiloJoule's PDF routes. For review (my choices): a style with a mark and no `mark_position` still puts it below, so `styles.mark_resolved`'s check and filled diamond stay under the symbol (a check ahead of a symbol reads as a root sign); plain `jupyter nbconvert --to pdf` fails on the default colors |
| D225 | One command for every command line (refactoring D) | **Built** (2026-12-27, asked for by the user): `kilojoule COMMAND STEP`, the commands named as their modules were (`course`, `homework`, `settings`, `assignments`, `problems`, `rubric`, `grading`, `migrate`, `formulas`) and each read by its module. `python -m kilojoule` is the same command, and `python -m kilojoule.course` still works, undocumented. For review: the names, and the grouping in `kilojoule --help`. `kilojoule.editor`, which only the extensions start, stays a module's. Considered: a second, shorter name (`kj`), left out until asked for; steps without their command (`kilojoule update`), which clash, as five commands have a `check` |
| D227 | Symbolic steps for differential equations and integrals (feature 4) | **Decided** (2026-12-27, user): the solver shows more symbolic steps when it solves differential and integral equations. **Built** (the choices are for review): `kilojoule/_showcalc/steps.py` reads the equations again with a symbol for each known name, in base SI units, and writes the integrations, the separated variables or the characteristic equation, the general solution, each condition, the constants and the solution with them; an integral's antiderivative between its limits; an integral equation's unknown. Checked against the solver's result, left out where they don't give it. On by default in both `solver.solved_lines` modes, `solver.steps` turns them off. For review: on by default; a name that is 0 and only a point or a limit is written as 0; the words in the notes; no steps for a numeric solution; no cosh/sinh form for a fin |
| D241 | How a value carries its uncertainty (feature 28) | **Built** (2026-12-27, my choice, for review): beside the magnitude, as its change with each cause, signed; the magnitude stays a plain float. Not Pint's `Measurement`, which breaks numpy's functions, property lookups and `float()`. `x.plus_minus(u)` gives such a quantity too, no longer a `Measurement` |
| D242 | What carries it (feature 28) | **Built** (2026-12-27, asked for by the user): first-order rules where Pint has them (arithmetic, conversions), sequential perturbation for the rest. For review: an array with more than 200 uncertain elements of its own is perturbed all at once with random signs (200 draws) in a function that mixes them (`np.sum`), which gives the right size but treats the result as independent of the elements |
| D243 | The uncertainty of a typed number (feature 28) | **Built** (2026-12-27; the rule is the user's, the size mine, for review): a number written out in `Quantity(...)` with a decimal point is uncertain by **one in its last digit** (2.5 is ±0.1), so that it's shown again as it was typed; `uncertainty.typed = "half digit"` makes it ±0.05, and `"exact"` none. No decimal point (`300`, `1e-3`) is exact, as asked. A name or an expression has no digits and is exact. Text counts: `"2.50 m"` |
| D244 | Reading the digits (feature 28) | **Built** (2026-12-27, my choice, for review): from the source text of the call, found from the caller's frame as a traceback finds it, only for calls from the notebook's own code (not kiloJoule's, Pint's or numpy's). `%%kilojoule` compiles its statements with a name the text is kept under. Where there's no text (code run from a string), the digits Python writes the number with are used, which has no zeros at the end: 2.50 is read as 2.5. Low risk: it can only make an uncertainty larger |
| D245 | Significant figures from the uncertainty (feature 28) | **Built** (2026-12-27, asked for by the user): `display.significant_figures = "auto"` is the default; a number (1–15) overrides it for every value, and `#[sigfigs=4]` for a line. For review: an exact value still shows 5 figures; the uncertainty is rounded to 1 digit (`display.uncertainty_digits`, 1 or 2) and the value to the same place, halves away from zero as on paper; a table entry shows no more decimals than its uncertainty allows |
| D246 | Where the ± is shown (feature 28) | **Built** (2026-12-27; the three choices are the user's, the default mine, for review): `display.uncertainty` = `"none"` (default), `"results"` (a value typed in and a calculation's result), `"all"`; `display.uncertainty_form` = `"absolute"`, as (2.50 ± 0.01) m, or `"relative"`, as 2.50 m ± 0.40 %. A temperature in °C or °F and a zero are always absolute. Markers: `#[uncertainty=results]`, `#[uncertainty=relative]`, one of each kind together |
| D247 | A property's uncertainty (feature 28) | **Built** (2026-12-27, asked for by the user): what the source reports, by property, phase and range of T and p, read by six research agents from the papers, their abstracts or publications quoting them (each entry says which); where a range is stated the larger end is used. For review: spot checks agree with the well-known figures (IAPWS-95, Span–Wagner CO2, nitrogen, R-134a, air), but 67 entries rest on an abstract and 27 on a secondary source (74 on the paper itself, and 37 sources state nothing), and the whole file wants a pass by someone who knows the sources |
| D248 | One cause for each kind of property of a substance (feature 28) | **Built** (2026-12-27, my choice, for review): every density of water is off the same way, every viscosity of R-134a the same way. So `rho*v` is exactly 1 and a property difference isn't made more uncertain than the property. Enthalpy, internal energy and entropy are taken to be off by the heat capacity's figure (the middle of those stated), of the value measured from the source's zero, so that a difference is off by that fraction of itself whatever the convention. A value found backwards (`T(p, s)`) gets the input property's uncertainty too |
| D249 | Estimates where a source states none (feature 28) | **Built** (2026-12-27, asked for by the user; the figures are mine, for review): `ESTIMATES` in `_properties.py`, e.g. 0.5 % density and 2 % heat capacity for an equation of state, 1 % heat capacity for NASA's ideal-gas fits, 10 % conductivity and 5 % heat capacity for a solid, ±0.05 emissivity. Each is noted in the value's budget and listed by `kj.Sources()` under "Estimated uncertainties" |
| D250 | The solver's values (feature 28) | **Built** (2026-12-27, my choice, for review): the search runs without uncertainties; at the solution, the equations' own spreads and ∂F/∂x give the unknowns' (the same as solving again with each value raised and lowered, to first order). Not for unknown functions (differential equations) or vector unknowns yet. The optimizer's designs are exact |
| D251 | Formulas (feature 28) | **Built** (2026-12-27, my choice): the whole evaluation is perturbed, since a formula's functions take plain numbers and a symbol can be a root found numerically. The correlation's own accuracy isn't included |
| D252 | The uncertainty's style (feature 28) | **Built** (2026-12-27, asked for by the user): a role, `styles.uncertainty`, gray and small by default; `Style` has a `size` (`"small"`, `"smaller"`: `\scriptstyle`, `\scriptscriptstyle`, which LaTeX, MathJax and KaTeX all draw); `None` sets it as the value is set. The ± is the cue that doesn't depend on color |
| D253 | Printing (feature 28) | **Built** (2026-12-27, my choice, for review): `str(x)` follows the display settings for a value with an uncertainty (`2.50 m`, `(2.50 ± 0.01) m`); a format of one's own (`f"{x:.3f~P}"`) is unchanged, and so is an exact value |
| D254 | What the ± means (feature 28) | **Built** (2026-12-27, my choice, for review): uncertainties are taken as given and combined as the root of the sum of squares; kiloJoule doesn't convert between a standard deviation and an expanded uncertainty, except that a figure a source calls one standard deviation is doubled. The guide says to give them all the same way |
| D255 | Where the switches go (feature 28) | **Built** (2026-12-27, my choice): `uncertainty.track`, `uncertainty.typed` and `uncertainty.properties` change what a result's uncertainty is, so they're profile-only, like the solver's; the display settings go in one's own `kilojoule.toml` |
| D256 | Unknowns declared again in another cell (features 4 and 14) | **Built** (2026-12-27, a fix asked for by the user; the rule is mine, for review): a cell that declares an unknown or a design variable again starts it over. The relations and limits that gave it a value go out of use (`Relation.closed`), and so do other cells' relations and limits whose unknowns have all been started over in this cell (declared again, or given by an assignment whose own unknowns have). After a search is written back, its relations and limits are closed too. Closed relations come back when their cell, the search's or the one that closed them runs again; their lines aren't drawn again or put back. Kept: equations split over cells are still solved together (D31, D95), and a declaration of a name an earlier cell used undeclared only gives it its units. Considered: dropping every relation that mentions a name declared again, which would break a model in one cell and its search, with a new range, in the next. A search's report warns about a value worked out by an earlier search from a variable it searches (an equation left out of the copy). Left: on CoCalc, which sends no cell IDs, a copy edited to leave out its declaration can mix with the first cell's equations, and stops with an error. Tests: `tests/test_starting_over.py` |
| D257 | Digits past the last certain one (feature 28) | **Built** (2026-12-27, asked for by the user for the heat transfer course: five figures, with the digits after the last certain one gray): a style role, `styles.uncertain_digits`, none by default, used when `display.significant_figures` is a number; in values, arrays and the tables of states. A role and not a switch is my choice |
| D258 | Where a question's type goes (feature 29) | **For review** (built 2026-12-27, my choice): a marker in its heading, `<!--[choice]-->`, always written, since a list with one tick could be either choice or select. Hidden in Obsidian, Jupyter and GitHub, like the rubric's markers |
| D259 | Where the answers go (feature 29) | **For review** (built 2026-12-27, my choice): in place: ticked boxes, `{{ }}` blanks, `=>` pairs, and an `[!answer]` callout. An answer under a heading with no type is an error, so it can't reach students |
| D260 | Credit for select, blanks and tables (feature 29) | **For review** (built 2026-12-27, my choice): equal shares; a wrong pick in select takes a share away, never below zero. `credit=all` for all or nothing |
| D261 | Text not in the key (feature 29) | **For review** (built 2026-12-27, my choice): scored zero and listed, a near spelling pointed out but never accepted by itself (endothermic is spelled like exothermic) |
| D262 | Short responses (feature 29) | **For review** (built 2026-12-27, my choice): phrases found give suggested points; a person decides, unless the question says `auto` and every line's phrases are there |
| D263 | Drawings (feature 29) | **For review** (built 2026-12-27, my choice): a curve given as points is checked against the rubric: through, above, below, rising, falling, level. A drawing on paper is a person's |
| D264 | The review list (feature 29) | **For review** (built 2026-12-27, my choice): each different answer once, without names, except a drawing on paper, which is listed for each student; the points typed into it are used for everyone who gave it, and kept |
| D265 | Uncertainty through matrices (feature 28) | **Built** (2026-12-28, asked for by the user; how is my choice): `@` by the rule of a product with its sums kept, a matrix made of values keeps what its elements share, `kj.inv`/`kj.det` by perturbation |
| D266 | Uncertainty of an expression (feature 28) | **Built** (2026-12-28, asked for by the user; how is my choice): a function of a variable keeps, for each cause, its change as an expression; derivatives, integrals and values at a point follow from those by the first-order rules, with no evaluation again |
| D267 | Uncertainty of a solved function (feature 28) | **Built** (2026-12-28, asked for by the user; how is my choice): by sequential perturbation, the block solved again numerically with each cause raised and lowered, whichever way the solution itself was found; it costs a solve cell about 0.1 s for each uncertain value |

**D7 on CoCalc (checked 2026-12-09).** A `pre_run_cell` hook printed `cell_id: None`. The execute request's metadata is empty (`{}`), and its header carries only a `msg_id` such as `execute_e4c663f2-…`, which changes with every run and every edit. So CoCalc gives kilojoule no way to recognize a re-run cell, and it gets the warn-only fallback.
| D229 | Full names for the table columns (feature 27) | **Decided** (2026-12-27, user): every value the symbols import defines has a full name, and the docs use full names. **Built** (for review): the full names in `kilojoule._setup.FULL_NAMES`, each bound to the same column object as its short name; the tables keep their keys and answer to every name. Considered: keying the tables by full name, which touches every module that reads a column by key |
| D230 | The nomenclature and where it's read (feature 27) | **Decided** (2026-12-27, user): defaults for every full name; a course's or a profile's entries over them, a missing name falling back to the default; read in the order of the other searches for files, such as formulas. **Built** (for review): `[nomenclature]` in a course file applies without a profile, which D16 doesn't allow for other sections; `kj.setup()`'s line lists the changes and their files |
| D231 | How short names reach the notebook (feature 27) | **Decided** (2026-12-27, user): the star import gives kiloJoule's default short names, and `kj.setup()` rebinds. Considered: `kj.setup()` binding them all, and `kj.<short>` only. **Built** (for review): a notebook's own value is never replaced; a name of kiloJoule's own (`kj.d`, `e`) is left alone; a short name a course dropped stays bound in the notebook |
| D232 | A property lookup's line (feature 27) | **Decided** (2026-12-27, user): by its full name, the lookup is named over the substance with symbols as arguments, then written as its symbol with the values. **Built** (for review): the name in words with spaces (`specific enthalpy`); keywords shown as symbols in both steps; a lookup by a short name or another spelling is its symbol in both steps |
| D233 | Keywords of a lookup (feature 27) | **Decided** (2026-12-27, user): the full name is always accepted, and a keyword that isn't recognized is looked up in the nomenclature. **Built** (for review): a course's changed symbol is tried before the modules' own keywords, so `nu=` is the specific volume in a course that says so |
| D234 | LaTeX of its own (feature 27) | **Decided** (2026-12-27, user): an entry can carry raw LaTeX, shown for the full name, the short name and aliases unless overridden. **Built** (for review): `{ symbol, latex }`; `[names]` and `set_latex` override it; other spellings (`cp`, `d`) show it in lookups only, since as plain names they are a notebook's own (`d` a diameter) |
| D235 | A full name at the start of a name (feature 27) | **For review** (built 2026-12-27): `specific_enthalpy_in` is shown as `h_in` is, and `Delta_temperature` as ΔT. A notebook's own name that starts with a full name is shown the same way (`quality_factor` as x with a subscript). Considered: whole names only |
| D236 | A symbol two full names share (feature 27) | **For review** (built 2026-12-27): it goes to the full name a course changed, else the column the preset shows or the property the object has, else the first. `phi` is the relative humidity in a humid-air notebook, whose table now has one φ column |
| D237 | Property objects' short names (feature 27) | **For review** (built 2026-12-27): resolved when used, not set as class attributes, so the nomenclature in effect decides; `k`, `gamma` and `epsilon` are the nomenclature's, `conductivity` and `emissivity` stay shortcuts of `kj.aliases`. `setup(aliases={"k": …})` still works and comes before the nomenclature |
| D238 | Presets and the merged columns (feature 27) | **For review** (built 2026-12-27): the fluids preset gives velocity and volume LaTeX of their own (V and a script V), also for `Vel` and `Vol`; `volume` is `Vol`'s full name, not a second column; `rho` and `Delta_rho` are names for the density columns, so a name starting `rho` takes density's units in the solver |
| D239 | Several short names for a full name (feature 27) | **Decided** (2026-12-27, user): more than one alias can map to a full name. **Built** (for review): `full_name = ["symbol", "alias", …]` or `{ symbol, aliases, latex }`; the first is the symbol shown, and an alias written in code is shown as the symbol too; a name that is one entry's symbol and another's alias goes to a course's changed entry first, then to the symbol's. Considered: moving the older spellings (`cp`, `d`, `viscosity`) into the default nomenclature as aliases, which would show a notebook's own `d` as ρ and bind `d`, `a`, `c` and `w` as columns |
| D240 | A command for an alias in a notebook (feature 27) | **Decided** (2026-12-27, user): a notebook can add or change an alias with a command. **Built** (for review): `kj.nomenclature.alias(alias="full_name", …)`, the full name by its symbol too, `None` to remove; an alias has one full name, so giving it another moves it; it lasts until the next `kj.setup()` and running it again changes nothing; a symbol isn't changed this way. Considered: `kj.alias(…)` at the top level, and letting it change symbols |

## Parked for the API review

Noticed in the Fall 2026 final exam notebook; to be picked up in the API review. (`.to('K')` and the template imports moved to features 10 and 9.)

- `T_0 = T[0] = Quantity(30, 'degC')` assigns twice to get both a scalar and a table entry.
- `Summary([f'T[{i}]' for i in range(1, 6)])` names variables by string.
