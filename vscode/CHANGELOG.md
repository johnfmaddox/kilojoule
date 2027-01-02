# Changelog

## 0.6.0

The first release. It needs kiloJoule 0.7.

- The Formulas view: search, narrow, read and insert kiloJoule's formulas, in the side bar, a tab or a window. `kilojoule.docs.inEditor` opens a formula's **Docs** page in a tab beside the notebook, not in your browser.
- The Snippets view: code to start from (plots, property diagrams, tables, solver and optimizer cells), with what each gives, inserted with its imports and, if you like, example data. A course's own are listed too.
- The Properties view: find a fluid, an ideal gas, a liquid, a solid or a surface by its name, formula or CAS number, look up a state of it in the view, and insert the line that loads its properties or a lookup at the state you typed. Properties have their full names (`specific_enthalpy`), in the view and in what's inserted, with the course's symbols beside them.
- The Plots view: a fluid's property diagrams, the psychrometric chart, and a property of any substance or material against temperature, each drawn in the view from what you type and inserted as code. Fluid flow has thirteen more: a flow field from its velocity components, a nozzle at a back pressure, the oblique shock chart, a duct's Fanno or Rayleigh line, a pump on a pipe line (its curve over the line's, and the grade lines), an open channel's water surface and specific energy, the force on a pipe bend, a non-Newtonian liquid's velocity across a pipe, the law of the wall, and the velocity across a pipe in turbulent flow.
- Compressible flow calculators in the Properties view: isentropic flow, a normal shock, an oblique shock, an expansion fan, the shock on a cone, Fanno flow and Rayleigh flow. Any one of a row's values finds the others, and the code that finds the same goes into the notebook.
- Forty-one snippets for fluid flow, in a category of their own: flow fields, potential flow, compressible flow, pipe systems with their pumps, open channels, forces on bends, liquids that aren't Newtonian, the law of the wall, and dimensional analysis.
- The Figures view: a picture of each part of a schematic or a cycle diagram. Insert one as a figure in a new cell, or add the part alone to a figure you've started.
- The Homework view: set up a course's software, get its latest files, check a notebook's answers, add hand work, make the files to turn in, and open the page to turn them in on. `kilojoule.homework.show` leaves the view out.
- The Settings view: the profile and settings a notebook uses, the `kilojoule.toml` files they come from, and what's wrong with those files. Click a line to go to it. What calculations show, the solver and optimizer, and uncertainty have their own groups: pick a value from a list, and it's written into the notebook's `setup()` line.
- Symbols in a table's headings are set as math, as JupyterLab shows them. VS Code alone leaves `$T$` as it's written in an HTML table, such as the states table.
- `kilojoule.toml`, `bank.toml`, `problem.toml` and `grading.toml` are checked as they're edited, with the sections, settings and values that can go at the cursor, what each is for, and colors.
- Equation numbers run through the notebook, in its Markdown cells and its outputs. VS Code alone starts each block of equations again from (1). An equation with a label is numbered with the others, and `\eqref{eq:name}` shows its number, in a Markdown cell too.
- Footnotes in Markdown cells: `[^name]` is a mark, and its note is listed at the end of the cell, with the symbols, letters or numbers that the notebook's `display.note_marks` asks for. The note can be in another Markdown cell. VS Code alone has no footnotes.
