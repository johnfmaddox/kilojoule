# The VS Code extension

kiloJoule's extension for VS Code puts formulas and ready-made code in the notebook you're writing. It has two views:

- **Formulas** does what [`kj.formulas.browse()`](formulas.md) does without a cell for it, and it can insert.
- **Snippets** has code to start from: plots, property diagrams, tables, solver and optimizer cells.

## Installing it

It isn't on the Marketplace yet. From a clone of kiloJoule's repository:

```bash
python tools/build_vscode.py
code --install-extension dist/kilojoule-0.2.0.vsix
```

or choose **Install from VSIX…** in the Extensions view's `…` menu.

It needs the Python and Jupyter extensions, and a Python with kiloJoule in it. It uses the one chosen with **Python: Select Interpreter**, or a `.venv` in the notebook's folder or one above it, as a [course folder](course-files.md) has. To use another, set `kilojoule.pythonPath`.

## Finding a formula

Click the kiloJoule icon in the activity bar, or **Find a Formula** in the notebook's toolbar.

- **Words** search names, descriptions, symbols and sources, as `kj.formulas.search()` does.
- **Narrow the list** has a drop-down for each way the formulas differ (the flow, the geometry …), and takes a value: `Re_D = 2e4` keeps the formulas whose range admits it.
- The formula picked is shown below, with its equation, figures, range, assumptions, symbols and sources. A formula under **See also** opens there too.

If the notebook's `kj.setup()` names a textbook, or a profile that does, the sources give that book's equation numbers. A course's own formulas are listed with the rest.

## Inserting it

| Button | Keys | What it does |
|---|---|---|
| **Insert cell** | Enter, or a double click | a new cell below the one selected, or the one selected if it's empty |
| **At cursor** | Ctrl+Enter | where you were typing, in a cell or a Python file |
| **Copy** | | the call, to paste |
| **Copy as plain Python** | | the formula as code that runs without kiloJoule |

Each argument is filled in with its symbol's own name, `T_inf=T_inf`. Tab goes from one to the next. An option, such as a geometry, is a list to pick from. If you pick it in the view before inserting, the arguments that choice doesn't use are left out. **find** changes which symbol the call works out.

**Comments** puts each argument on its own line with its meaning and units. **%%showcalc** starts the new cell with it.

## Starting from a snippet

Open **Snippets** under the formulas, or click **Find a Snippet** in the notebook's toolbar. Each snippet is shown with what it gives, its code, and the data its example uses.

- **Insert cell**, **At cursor** and **Copy** work as they do for a formula. Tab goes from one part to fill in to the next. A name or a unit used twice, such as a plot's units and its axis label's, is filled in once.
- **With example data** puts a cell above it that defines the example's values, so it runs as it is. Run it, see what it does, then put your own names in.
- The imports it needs are added if the notebook doesn't have them.

In any notebook, without the extension, `kj.snippets.search("plot")` lists them and `kj.snippets.get("line_plot")` shows one to copy.

### Your own snippets

Put a file for each in a `snippets` folder beside the course's `kilojoule.toml`, or beside your own settings file:

```toml
name = "Report plot"
category = "Plots"
description = "A plot as the lab report asks for it."
imports = ["matplotlib"]          # numpy, matplotlib or pandas; kilojoule is seen from the code
before = '''
x = Quantity([0, 10, 20], 'mm')
T_x = Quantity([80, 65, 57], 'degC')
'''
code = '''
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(${1:x}.to('${2:mm}').magnitude, ${3:T_x}.to('${4:degC}').magnitude, 'k-')
ax.set_xlabel('${5:Position} (${2:mm})')
plt.show()$0
'''
```

- `code` is what's inserted. `${1:x}` is a part to fill in, starting as `x`; the same number again repeats it. `${2|left,right|}` is a list to pick from, and `$0` is where the cursor ends. Write a `$` as `\$`.
- `before` is the example data. Leave it out if the code runs without any.
- `order = 1` puts it first in its category.
- A picture with the same name beside it (`report_plot.png`) is shown as what it gives.
- One with the same file name as one of kiloJoule's replaces it.

A file with a mistake in it is left out, and the view says what's wrong with it.

## Where they go

The views open in the side bar, one above the other. Click a view's title to fold it away. To see them beside the notebook, drag the kiloJoule icon to the secondary side bar, or to the bottom panel. The button at the top of a view opens it in a window of its own, which stays on top (`kilojoule.window.alwaysOnTop`), and its `…` menu opens it in a tab.
