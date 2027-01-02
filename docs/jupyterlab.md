# The JupyterLab extension

In JupyterLab and Jupyter Notebook, kiloJoule puts its formulas, ready-made code and homework steps beside the notebook, as the [VS Code extension](editor.md) does there. It has seven views:

- **Formulas** does what [`kj.formulas.browse()`](formulas.md) does without a cell for it, and it can insert.
- **Snippets** has code to start from: plots, property diagrams, tables, solver and optimizer cells.
- **Figures** has the parts of a schematic or a cycle diagram, each shown as it's drawn.
- **Properties** finds a substance or a material, looks up a state of it in the view, and writes the code that loads it. It has the compressible flow calculators too.
- **Plots** draws a fluid's property diagrams, a property against temperature, and the fluid flow plots in the view, and writes the code for the notebook.
- **Homework** checks the notebook's answers and makes the files to turn in.
- **Settings** shows which settings files apply to the notebook and what each sets.

The first five are the VS Code extension's own pages, and the other two list the same steps in the same words, so they look and work the same.

![The Formulas view beside a notebook in JupyterLab: a search for "cylinder cross flow", and the Churchill-Bernstein correlation inserted and calculated](../jupyterlab/images/formulas.png)

## Getting it

It comes with kiloJoule: `pip install kilojoule` in the Python that runs JupyterLab, then start JupyterLab again. `jupyter labextension list` shows it as `kilojoule`, with kiloJoule's own version. It needs JupyterLab 4 or Jupyter Notebook 7. The [site that runs in a browser](lite.md) has it too.

Where JupyterLab and the notebooks' kernels have different Pythons, as on some hubs, kiloJoule goes in both: the views come from JupyterLab's, and what they show from the kernel's.

## Using it

Click the **kJ** icon in the right side bar, or choose **Find a Formula**, **Find a Snippet**, **Find a Figure Part**, **Find a Substance's Properties**, **Find a Plot**, **Show the Homework Steps** or **Show the Settings Files** in the command palette (Ctrl+Shift+C). In Jupyter Notebook, the same commands open the right side bar. A command opens its view with the others folded; click a heading to open another beside it.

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

![The Properties view beside a notebook in JupyterLab: water found, a state looked up in the view, and the lookup inserted and calculated](../jupyterlab/images/properties.png)

In **Properties**, the list, the state you look up and what's inserted work as [in VS Code](editor.md#finding-a-substances-properties). In the [site that runs in a browser](lite.md), a fluid's first lookup waits a minute or more for CoolProp to load; solids, surfaces, liquids and ideal gases answer at once.

![The Plots view beside a notebook in JupyterLab: a T-s diagram of water with the notebook's four states marked, in the view and in the notebook](../jupyterlab/images/plots.png)

In **Plots**, a diagram is drawn by the notebook's own kernel, so the states you name are marked in the view's picture once the notebook has them in its states table. One it doesn't have yet is named under the picture. See [Drawing a plot](editor.md#drawing-a-plot).

**Snippets**, **Figures**, **Properties** and **Plots** start folded, under **Formulas**. Click a heading to open its view, and again to fold it away. Drag the side bar's edge to give them room: wide enough, the list and the one picked go side by side.

## Checking and turning in homework

**Homework** lists what to do with the notebook you're working on, as [in VS Code](editor.md#checking-and-turning-in-homework): **Check my answers**, **Add hand work…**, **Make the files to turn in**, then **Show the files** and **Turn them in…**. A notebook that's one of an assignment's has **The whole assignment** too, and one in a course folder cloned with git has **Get the latest files**. The mark beside a step says how it stands:

| Mark | Meaning |
|---|---|
| green check | done, and nothing has changed since |
| yellow ! | it ran, and there's something to look at: an answer that isn't right, a cell that stops |
| yellow arrow in a circle | something has changed since it ran |
| empty circle | not run yet |
| red cross | it didn't finish: what it wrote says why |

Click a step to run it. What it writes is shown under the list as it runs, with **Stop** to end it. **Run all**, beside a heading, runs the steps that aren't done, in order, and stops if one doesn't finish. Your notebook is saved before a step reads it, and only you change what's in it.

- **Add hand work…** opens JupyterLab's own dialog, so the PDF has to be in the folder JupyterLab shows: upload it there first.
- **Show the files** goes to the `Submission` folder in JupyterLab's file browser. From there, right-click a file and choose **Download** if JupyterLab runs on another computer than yours.
- **Turn them in…** does the same and opens the page to upload them to, if [your course says where](homework.md#what-a-course-takes).

The steps run with the Python of the notebook's kernel, so they check with the kiloJoule the notebook uses. The [site that runs in a browser](lite.md) can't start one, and the view says so there.

## Settings files

**Settings** shows which profile the notebook's `setup()` line names and the file it's from, and what each `kilojoule.toml` above the notebook sets, with what's wrong in one listed first. Click a line to open its file there.

Between them are the settings to pick a value for: **What calculations show**, **Solver and optimizer** and **Uncertainty**, as [in VS Code](editor.md#settings-files). Click one and pick from the list. What you pick is written into the `setup()` line, and the setting says so until that cell runs again. **Run the cell**, in the message above the list, does that.

**Make one for this folder…** and **Make my own…** write a file to start from, never over one that's there. See [Settings files](settings.md).

Your own settings file is outside the folder JupyterLab shows, unless JupyterLab was started in your home folder. The view says where it is, to open in another editor.

## Footnotes

JupyterLab has no footnotes: a Markdown cell with `[^name]` in it shows that, as it's written. With the extension, it has a mark, and its note is listed at the end of the cell, as [a `%%kilojoule` cell's is](equations.md#footnotes). The note can be [in another Markdown cell](equations.md#in-markdown-cells). There's nothing to turn on, and the side bar needn't be open.

The marks are the ones `display.note_marks` names, once the notebook's `setup()` cell has run. Until then they're the same as in the outputs saved with the notebook, or symbols if it has none with footnotes.

## What's different from VS Code

- **The kernel answers.** While a cell runs, the views wait for it. The first time a notebook's views are used, kiloJoule is imported in its kernel, if the notebook hasn't done so yet. Nothing is added to the notebook's names, and its `setup()`, tables and folder are left as they are.
- **A list to pick from changes the code as you go.** VS Code shows the list and writes the choice when you accept one. Here the arrow keys write each choice in turn.
- **A step's output is under the list**, not in a terminal: JupyterLab may have none (a hub can turn them off), and the kernel has the right Python.
- **No Set up the software step.** JupyterLab is running in the course's software already. To update it, stop JupyterLab, run `uv sync` in the course folder, and start it again (`uv run jupyter lab` does both).
- **The settings shown are the kernel's.** A setting's value is the one the kernel has now, and one written in `setup()` since that cell ran is marked as waiting. Before the cell has run at all, settings are at their defaults. VS Code works them out from the line itself.
- **A settings file isn't checked as you type.** What's wrong with it is listed in **Settings** when you save it. Completion and hovering in the file aren't here.
- **Files to turn in are what the course takes** (`[homework] format`). There's no setting of your own for it here.
- **A restarted kernel** is asked again by itself. **Try again**, in a view's message, asks again by hand.

## How it's made

`jupyterlab/` has the extension: three files of plain JavaScript and a stylesheet that names VS Code's colors after JupyterLab's. There's no build step and no Node. The pages themselves are `vscode/media/`'s files, and the wheel puts both where JupyterLab looks (`share/jupyter/labextensions/kilojoule`).

`jupyterlab/static/stops.js` is the Tab stops: it reads a snippet as VS Code writes one and keeps its parts' places in the cell's editor, with JupyterLab's own CodeMirror. An editor that isn't CodeMirror's gets the code as text.

The extension has kiloJoule's version. In the repository its `package.json` and `remoteEntry.js` say 0.0.0; `setup.py` writes the release's into both as the wheel is laid out (0.7.0, or 0.6.1-dev.350 for a build between releases). The extension asks for its other files by that version, so a browser doesn't keep an earlier release's.

The extension runs `kilojoule.editor.listen()` in the kernel, then opens a comm named `kilojoule.editor`. Each message is a request of [the same kind VS Code sends](editor.md) (`formulas.find`, `snippets.show`, …), and each answer a message back. So it needs nothing on the Jupyter server, and works where there is none.

`jupyterlab/static/views.js` is the Homework and Settings views. `vscode/media/groups.js` says what they list, for this extension and VS Code's: each group, each step, how it stands and what a click does, written as data. Each extension draws the list and does the steps its own way. Here, a step that runs is one of kiloJoule's command lines (`kilojoule homework check …`), which the kernel starts beside itself with its own Python and reads back as the page asks (`run`, `run.read` and `run.stop` in `kilojoule.editor`). The kernel goes on running cells meanwhile.

The kernel names files by their paths on its computer, and JupyterLab by their paths from the folder it shows. The kernel says where the notebook is (`notebook.place`), and the extension turns one name into the other from that.

`vscode/media/footnotes.js` writes the footnotes, for this extension and VS Code's: it's given a cell's Markdown and the notes of the others, and gives back Markdown with the marks and the list. JupyterLab gives each notebook a copy of its renderers, so the extension puts its own in place of the Markdown one as JupyterLab starts. `tests/footnotes.json` has cells and what each shows, which the exports' tests use too.

To try these in a JupyterLab server: `python tools/test_lab.py --jupyter PATH/TO/jupyter`, with the `jupyter` of a Python that has JupyterLab. It starts a server with this checkout's extension and kiloJoule, checks a homework notebook, makes its files, opens its settings and draws a notebook's footnotes.

The pictures on this page are taken by `python tools/lab_pictures.py --jupyter PATH/TO/jupyter`, and the VS Code extension's by `python tools/vscode_pictures.py --code PATH/TO/Code.exe`: take them again when a view's look changes.

To try a change: `python tools/build_lite.py`, then `python tools/test_lite.py --only views`, which tries the views and the Tab stops, keys pressed, in JupyterLab's interface and in Jupyter Notebook's.
