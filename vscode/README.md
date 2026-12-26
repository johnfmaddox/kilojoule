# kiloJoule for VS Code

Search [kiloJoule](https://github.com/johnfmaddox/kilojoule)'s formulas and snippets, read about them, and insert them into a Jupyter notebook.

- **Find a formula:** the kiloJoule icon in the activity bar, or **Find a Formula** in a notebook's toolbar. Type words, and open **Narrow the list** to choose a flow, a geometry and so on, or to give a value: only formulas whose range admits it stay.
- **Read about it:** its equation, figures, range, assumptions, symbols and sources, with your course's textbook equation numbers when the notebook's `kj.setup()` names a textbook or a profile that does.
- **Insert it:** **Insert cell** (or Enter) puts a call in a new cell below the one selected. **At cursor** (or Ctrl+Enter) puts it where you were typing. Tab goes from one argument to the next, each filled in with its symbol's name. Pick an option, such as the geometry, before inserting and the arguments it doesn't need are left out.
- **Start from a snippet:** the **Snippets** view has plots, property diagrams, tables, and solver and optimizer cells, each shown with what it gives. **With example data** adds the values it needs to run as it is. A course can add its own.
- **Keep it in view:** drag the kiloJoule icon to the secondary side bar or the bottom panel, or use **Open Formulas in a Window** or **Open Snippets in a Window** for a floating window that stays on top.

## What it needs

- The Jupyter and Python extensions, for notebooks.
- Python 3.14 with kiloJoule in it (`pip install kilojoule`). The extension uses the Python chosen with **Python: Select Interpreter**, or a `.venv` in the notebook's folder or one above it. To use another, set `kilojoule.pythonPath`.

It runs that Python to search the formulas, so it works only in a trusted folder. It never runs your notebook's cells.

## Settings

| Setting | What it does |
|---|---|
| `kilojoule.pythonPath` | the Python that has kiloJoule, if not the one chosen |
| `kilojoule.insert.comments` | an argument on each line, with its meaning and units (on), or the call on one line |
| `kilojoule.insert.showcalc` | start a formula's new cell with `%%showcalc` |
| `kilojoule.window.alwaysOnTop` | keep a view's window above VS Code's |
