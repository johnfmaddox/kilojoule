# kiloJoule for VS Code

Search [kiloJoule](https://github.com/johnfmaddox/kilojoule)'s formulas, snippets, figure parts and substances, read about them, and insert them into a Jupyter notebook. Check a course's homework, make the files to turn in, and edit kiloJoule's settings files.

![The Formulas view beside a notebook: a search for a cylinder in cross flow, the Churchill–Bernstein correlation, and the cell it inserted, with its calculation shown](images/formulas.png)

- **Find a formula:** the kiloJoule icon in the activity bar, or **Find a Formula** in a notebook's toolbar. Type words, and open **Narrow the list** to choose a flow, a geometry and so on, or to give a value: only formulas whose range admits it stay.
- **Read about it:** its equation, figures, range, assumptions, symbols and sources, with your course's textbook equation numbers when the notebook's `kj.setup()` names a textbook or a profile that does.
- **Insert it:** **Insert cell** (or Enter) puts a call in a new cell below the one selected. **At cursor** (or Ctrl+Enter) puts it where you were typing. Tab goes from one argument to the next, each filled in with its symbol's name. Pick an option, such as the geometry, before inserting and the arguments it doesn't need are left out.

![The Snippets view beside a notebook: the snippet for a T-s diagram of a cycle, with a picture of what it draws, and the diagram in the notebook](images/snippets.png)

- **Start from a snippet:** the **Snippets** view has plots, property diagrams, tables, and solver and optimizer cells, each shown with what it gives. **With example data** adds the values it needs to run as it is. A course can add its own.

- **Draw a figure:** the **Figures** view shows the parts of schematics and cycle diagrams: solids, fluids, arrows, dimensions, turbines, pipes. **Insert cell** makes a figure, and **Part at cursor** adds to it.

![The Properties view beside a notebook: water found, its properties at 3000 kPa and 400 °C looked up in the view, and the lookup in the notebook](images/properties.png)

- **Find a substance's properties:** the **Properties** view lists every fluid, ideal gas, liquid, solid and surface kiloJoule has. Type the values you know to look up a state there, then insert the line that loads its properties, or the lookup itself. Its compressible flow calculators give a gas table's row from any one of its values: isentropic flow, shocks, an expansion fan, Fanno and Rayleigh flow.

![The Plots view beside a notebook: a T-s diagram of water drawn in the view, and the cell that draws it with the notebook's four states](images/plots.png)

- **Draw a plot:** the **Plots** view draws a fluid's T-s or p-h diagram, a psychrometric chart, a property against temperature, a flow field's streamlines, or a nozzle with the shock inside it, from what you type, and inserts the code that draws it in the notebook.

![The Homework view beside a notebook: the course's files are up to date, 3 of 3 answers are right, and the files to turn in are made](images/homework.png)

- **Turn in homework:** the **Homework** view gets a course's software and latest files, checks a notebook's answers, and makes the files to turn in, your hand work among them. Each step is a command that runs in the terminal, with a mark that says whether it's done or out of date, and **Run all** does the ones that aren't.
- **See and edit the settings:** the **Settings** view shows the profile a notebook uses and the `kilojoule.toml` files it reads. Pick what calculations show, how the solver works and where uncertainty is shown from lists, and the choice is written into the notebook's `setup()` line. As you edit one of these files, mistakes are underlined, and Ctrl+Space lists what can go there.
- **Read the equation numbers:** they run through the notebook, from its first equation to its last, where VS Code alone starts each block again from (1). A reference to a labeled equation, `\eqref{eq:first-law}`, shows its number, in a Markdown cell too. There's nothing to turn on.
- **Write footnotes:** `[^name]` in a Markdown cell is a mark, and its note, `[^name]: ...`, is listed at the end of the cell, as in a `%%kilojoule` cell's output. The note can be in another Markdown cell. VS Code alone shows them as they're written.
- **Keep it in view:** drag the kiloJoule icon to the secondary side bar or the bottom panel, or use **Open Formulas in a Window** (or the same for the snippets, figures, properties or plots) for a floating window that stays on top.

## What it needs

- The Jupyter and Python extensions, for notebooks.
- For a course's files, [git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/).
- Python 3.14 with kiloJoule in it (`pip install kilojoule`). The extension uses the Python chosen with **Python: Select Interpreter**, or a `.venv` in the notebook's folder or one above it. To use another, set `kilojoule.pythonPath`.

It runs that Python to search the formulas, so it works only in a trusted folder. Searching and inserting never run your notebook's cells. **Check my answers** and **Make the files to turn in** run a copy of it, in a kernel of their own.

## Settings

| Setting | What it does |
|---|---|
| `kilojoule.pythonPath` | the Python that has kiloJoule, if not the one chosen |
| `kilojoule.insert.comments` | an argument on each line, with its meaning and units (on), or the call on one line |
| `kilojoule.insert.magic` | start a formula's new cell with `%%kilojoule` |
| `kilojoule.homework.show` | show the Homework view (on); off where there's nothing to check or turn in, such as an exam taken on a server |
| `kilojoule.homework.format` | what **Make the files to turn in** makes: what the `course` takes, `html`, `pdf` (needs LaTeX) or `both` |
| `kilojoule.window.alwaysOnTop` | keep a view's window above VS Code's |
| `kilojoule.docs.inEditor` | open a formula's **Docs** link in a tab of VS Code, beside the notebook (off: in your browser) |
