# The JupyterLab extension

In JupyterLab and Jupyter Notebook, kiloJoule puts its formulas and ready-made code beside the notebook, as the [VS Code extension](editor.md) does there. It has three views:

- **Formulas** does what [`kj.formulas.browse()`](formulas.md) does without a cell for it, and it can insert.
- **Snippets** has code to start from: plots, property diagrams, tables, solver and optimizer cells.
- **Figures** has the parts of a schematic or a cycle diagram, each shown as it's drawn.

They are the VS Code extension's own pages, so they look and work the same. The Homework and Settings views aren't here yet.

## Getting it

It comes with kiloJoule: `pip install kilojoule` in the Python that runs JupyterLab, then start JupyterLab again. It needs JupyterLab 4 or Jupyter Notebook 7. The [site that runs in a browser](lite.md) has it too.

Where JupyterLab and the notebooks' kernels have different Pythons, as on some hubs, kiloJoule goes in both: the views come from JupyterLab's, and what they show from the kernel's.

## Using it

Click the **kJ** icon in the right side bar, or choose **Find a Formula**, **Find a Snippet** or **Find a Figure Part** in the command palette (Ctrl+Shift+C). In Jupyter Notebook, the same commands open the right side bar.

The views follow the notebook you used last and ask its kernel, so they show that kernel's kiloJoule: a course's own formulas and snippets, and the equation numbers of the textbook the notebook's `kj.setup()` names, once that cell has run. Searching, narrowing the list and picking work as [in VS Code](editor.md#finding-a-formula).

| Button | Keys | What it does |
|---|---|---|
| **Insert cell** | Enter, or a double click | a new cell below the one selected, or the one selected if it's empty |
| **At cursor** | Ctrl+Enter | where you were typing in a cell |
| **Copy** | | the code, to paste |
| **Copy as plain Python** | | a formula as code that runs without kiloJoule |

In **Figures**, **Insert cell** makes a whole figure, and **Part at cursor** and **Copy part** give the part alone, to add to it ([Drawing a figure](editor.md#drawing-a-figure)).

What's inserted has parts to fill in, as [in VS Code](editor.md#inserting-it): the name a formula assigns and each of its arguments, a snippet's names and units. Each is outlined, and the first is selected, so typing replaces it.

| Keys | What they do |
|---|---|
| Tab | go to the next part. After the last, the cursor is at the end of the code and Tab is the editor's own again |
| Shift+Tab | go back one |
| ↑ and ↓ | where a part has a list under it, such as a formula's geometry: change it to the choice before or after |
| Enter | in a list: keep the choice and go on. A click on a choice does both |
| Escape | leave the parts as they are. A second Escape leaves the cell |

A name written in two places, such as a plot's units and its axis label's, is typed in both at once. Moving the cursor anywhere else also ends it. While JupyterLab's own list of completions is open, the keys are that list's.

**Snippets** and **Figures** start folded, under **Formulas**. Click a heading to open its view, and again to fold it away. Drag the side bar's edge to give them room: wide enough, the list and the one picked go side by side.

## What's different from VS Code

- **The kernel answers.** While a cell runs, the views wait for it. The first time a notebook's views are used, kiloJoule is imported in its kernel, if the notebook hasn't done so yet. Nothing is added to the notebook's names, and its `setup()`, tables and folder are left as they are.
- **A list to pick from changes the code as you go.** VS Code shows the list and writes the choice when you accept one. Here the arrow keys write each choice in turn.
- **A restarted kernel** is asked again by itself. **Try again**, in a view's message, asks again by hand.

## How it's made

`jupyterlab/` has the extension: two files of plain JavaScript and a stylesheet that names VS Code's colors after JupyterLab's. There's no build step and no Node. The pages themselves are `vscode/media/`'s files, and the wheel puts both where JupyterLab looks (`share/jupyter/labextensions/kilojoule`).

`jupyterlab/static/stops.js` is the Tab stops: it reads a snippet as VS Code writes one and keeps its parts' places in the cell's editor, with JupyterLab's own CodeMirror. An editor that isn't CodeMirror's gets the code as text.

The extension runs `kilojoule.editor.listen()` in the kernel, then opens a comm named `kilojoule.editor`. Each message is a request of [the same kind VS Code sends](editor.md) (`formulas.find`, `snippets.show`, …), and each answer a message back. So it needs nothing on the Jupyter server, and works where there is none.

To try a change: `python tools/build_lite.py`, then `python tools/test_lite.py --only views`, which tries the views and the Tab stops, keys pressed, in JupyterLab's interface and in Jupyter Notebook's.
