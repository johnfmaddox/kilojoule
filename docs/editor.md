# The VS Code extension

kiloJoule's extension for VS Code puts formulas and ready-made code in the notebook you're writing, and takes homework from the course's files to what you turn in. It has five views:

- **Formulas** does what [`kj.formulas.browse()`](formulas.md) does without a cell for it, and it can insert.
- **Snippets** has code to start from: plots, property diagrams, tables, solver and optimizer cells.
- **Figures** has the parts of a schematic or a cycle diagram, each shown as it's drawn.
- **Homework** has the steps for a course's homework, each run with a click.
- **Settings** shows the `kilojoule.toml` files that apply to the notebook, and helps to write them.

In JupyterLab and Jupyter Notebook, the first three come with kiloJoule itself: see [the JupyterLab extension](jupyterlab.md).

To see them in use, step through [the tour](vscode-tour.md).

## Installing it

It isn't on the Marketplace yet. From a clone of kiloJoule's repository:

```bash
python tools/build_vscode.py
code --install-extension dist/kilojoule-0.6.0.vsix
```

or choose **Install from VSIX…** in the Extensions view's `…` menu. The same command makes `kilojoule-instructor-0.2.0.vsix`, a second extension for instructors: see [building and publishing](#building-and-publishing).

It needs the Python and Jupyter extensions, and a Python with kiloJoule in it. It uses the one chosen with **Python: Select Interpreter**, or a `.venv` in the notebook's folder or one above it, as a [course folder](course-files.md) has. To use another, set `kilojoule.pythonPath`.

## Finding a formula

Click the kiloJoule icon in the activity bar, or **Find a Formula** in the notebook's toolbar.

- **Words** search names, descriptions, symbols and sources, as `kj.formulas.search()` does.
- **Narrow the list** has a drop-down for each way the formulas differ (the flow, the geometry …), and takes a value: `Re_D = 2e4` keeps the formulas whose range admits it.
- The formula picked is shown below, with its equation, figures, range, assumptions, symbols and sources. A formula under **See also** opens there too.
- **Docs**, under a formula, opens its page in these docs in your browser, or, with the `kilojoule.docs.inEditor` setting on, in a tab beside the notebook.

If the notebook's `kj.setup()` names a textbook, or a profile that does, the sources give that book's equation numbers. A course's own formulas are listed with the rest.

## Inserting it

| Button | Keys | What it does |
|---|---|---|
| **Insert cell** | Enter, or a double click | a new cell below the one selected, or the one selected if it's empty |
| **At cursor** | Ctrl+Enter | where you were typing, in a cell or a Python file |
| **Copy** | | the call, to paste |
| **Copy as plain Python** | | the formula as code that runs without kiloJoule |

Each argument is filled in with its symbol's own name, `T_inf=T_inf`. Tab goes from one to the next. An option, such as a geometry, is a list to pick from. If you pick it in the view before inserting, the arguments that choice doesn't use are left out. **find** changes which symbol the call works out.

**Comments** puts each argument on its own line with its meaning and units. **%%kilojoule** starts the new cell with it.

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

## Drawing a figure

Open **Figures** under the snippets, or choose **Find a Figure Part** in the command palette. It shows a picture of each part [`kj.figures`](figures.md) draws: solids and fluids, arrows, labels and dimensions, and the turbines, pumps and pipes of a cycle diagram. The first few are whole figures to change into yours.

| Button | Keys | What it does |
|---|---|---|
| **Insert cell** | Enter, or a double click | a new cell that draws the figure in the picture |
| **Part at cursor** | Ctrl+Enter | the part alone, in a figure you've started |
| **Copy part** | | the part alone, to paste |

So start with **Insert cell**, then put the cursor on the next line of that cell and add parts with **Part at cursor**. Tab goes from one place or label to fill in to the next.

A part alone is drawn on `ax`, the canvas, or added to `d`, the cycle diagram, as in the cells **Insert cell** makes. If your figure calls them something else, change the name. The names your notebook has for kiloJoule and `kj.figures` are used, and imports it doesn't have are added.

In any notebook, without the extension, `kj.gallery.search("arrow")` lists the parts and `kj.gallery.get("tube")` shows one to copy.

## Finding a substance's properties

Open **Properties** under the figures, or choose **Find a Substance's Properties** in the command palette. It lists everything kiloJoule has properties for, in one place: the fluids of [`kj.realfluid`](substances.md), each with its ideal gas where [`kj.idealgas`](substances.md) has one, humid air, the [liquids, solids and surfaces](heat-transfer-properties.md) of heat-transfer problems, and the gases only NASA's database has.

Type a name, a formula or a CAS number (`water`, `R134a`, `CO2`, `7732-18-5`), or a material (`stainless 304`, `black paint`). **kind** keeps the list to one kind. The list shows the first 300; the others are found by typing.

The one you pick shows what it is, code that uses it, and where its values come from. For a substance with both, **as** chooses between the real fluid and the ideal gas.

**To look up a state in the view**, choose the properties you know, type their values and units, and press **Look up** (or Enter). A fluid takes two of `temperature`, `pressure`, `quality`, `density` and the specific volume, enthalpy, entropy and internal energy. An ideal gas takes a temperature, and a pressure for what depends on it. A liquid, a solid or a surface takes a temperature. Humid air takes three: its `pressure`, which starts at 1 atm, and two of its others, such as `temperature` and `relative_humidity`. The table under it lists each property at that state by its full name, its [symbol](nomenclature.md) in the course, and its value in the notebook's units. A state that can't be, or units that don't fit, are said there.

**insert** chooses what the buttons put in the notebook:

| insert | What goes in |
|---|---|
| **the line that loads its properties** | `water = kj.realfluid.Properties("water")`, with the name a part to change |
| **a property at the state below** | the values you typed, each on a line, then the property under **find** looked up from them: `h_1 = water.specific_enthalpy(temperature=T_1, quality=x_1)` |

The lookup has each property's full name. The variables that hold the values are named by the course's symbols.

Humid air's lookup gives the pressure with the state, `humid_air.humidity_ratio(temperature=T_1, relative_humidity=phi_1, pressure=p_1)`. Clear the pressure's value to leave it out, and the lookup is at the pressure the properties were loaded with.

The lookup's state number is one part, typed once: change the `1` and every name in the cell follows. **Insert cell**, **At cursor** and **Copy** work as they do for a formula. A lookup in a new cell starts with `%%kilojoule`, unless you turn that off.

The view never touches your notebook's values: what it looks up is worked out beside them, with the same kiloJoule.

### Compressible flow calculators

The same list has seven calculators, under **Compressible flow**: isentropic flow, a normal shock, an oblique shock, an expansion fan, the shock on a cone, Fanno flow and Rayleigh flow. Each is what a gas table at the back of a textbook gives, without the interpolation. Type `shock`, `Fanno` or `gas tables` to find them, or choose the kind.

- **The form** has the ratio of specific heats, which starts at 1.4, and one or two values. Any value of a row finds the others: a normal shock from the Mach number ahead of it, the Mach number behind it, its pressure ratio or its loss of stagnation pressure. A value that fits two flows is listed twice: the area ratio of a subsonic flow, and of a supersonic one.
- **Calculate** shows every value of the row. What can't be is said there: a deflection too large for an attached shock, a subsonic Mach number ahead of a shock.
- **An oblique shock** has two solutions, chosen under **as**: the weak shock and the strong one.
- **Angles** are typed with their units, `deg` unless you change them.

| insert | What goes in |
|---|---|
| **the lines that find its values** | the values you typed, the tool of [`kj.compressible`](compressible.md) solved with them, and each of its values read from it: `shock = kj.compressible.NormalShock(gamma, Ma=Ma_1)`, `p_ratio = shock.p_ratio` |
| **one value, from those below** | the same, with only the value under **find** read |

Fanno and Rayleigh flow are written with the library's formulas, `kj.formulas.fanno_flow_ratio(...)`, since their tools solve a whole duct. Where the tool doesn't take the value you typed (a normal shock from its pressure ratio), the code has the Mach number the calculator found, with a comment that says what it was found from.

## Drawing a plot

Open **Plots** under the properties, or choose **Find a Plot** in the command palette. It lists the plots kiloJoule draws:

- **Property diagrams:** a fluid's T-s, p-v, p-h, h-s, T-v and p-T diagrams, and the psychrometric chart.
- **Properties:** one property of a substance or a material against temperature, such as a metal's conductivity or an oil's viscosity.
- **Fluid flow:** a flow field from its two velocity components, a nozzle at a back pressure, the oblique shock chart, a duct's Fanno or Rayleigh line, a pump on a pipe line (its curve over the line's, and the grade lines), an open channel (its water surface, and its specific energy with a jump or an alternate depth), the force on a pipe bend, the velocity of a liquid that isn't Newtonian across a pipe, the law of the wall, and the velocity across a pipe in turbulent flow, each drawn by its tool of [`kj.flow`](flow.md), [`kj.compressible`](compressible.md), [`kj.pipes`](pipes.md), [`kj.channels`](channels.md), [`kj.rheology`](rheology.md) or [`kj.wall`](wall.md).
- **Diagrams** and **Plots:** the plots of the [Snippets](#starting-from-a-snippet) view, listed here too: a cycle on a T-s diagram, a line plot, curves to compare, a log plot, a bar chart.

For the first three, type what to draw in the boxes above the buttons, and press **Draw** (or Enter in a box) to see it in the view:

| Box | What goes in it |
|---|---|
| **fluid**, **substance** | a name or formula, as the [Properties](#finding-a-substances-properties) view lists them. A gas only NASA has is drawn as an ideal gas |
| **states** | the IDs of states in the notebook's states table to mark: `1, 2, 3` |
| **pressure** | a value with its units, `85 kPa`: the psychrometric chart's, or the pressure a fluid's property is plotted at |
| **property** | a property's name, `thermal_conductivity`, or its symbol, `k`. The code has the full name |
| **from**, **to**, **units** | the temperatures to plot over. Left blank, the plot covers where the property's values start and end |
| **u**, **v** | a flow field's velocity components, as expressions of `x` and `y` in numbers: `8 + 3*x`, `-3*y`, `sin(pi*x)`. They're read as mathematics, with `+ - * / **` and a few functions. **velocity units** and **length units** say what the numbers are in |
| **x from, to**, **y from, to** | a flow field's window: two numbers each, `0, 10` |
| **gas** | a gas's name, taken as an ideal gas, or its ratio of specific heats, `1.4` |
| a nozzle's, a shock's or a duct's values | each with its units, `300 K`, `10 cm^2`, `10 deg`. A nozzle with no **exit area** only converges |

What can't be drawn is said under the button: a fluid kiloJoule doesn't have, a property the material doesn't have, a range that runs backward, a shock that would stand off its wedge. Under a fluid flow plot is a line on what it shows: a nozzle's regime and flow rate, where a duct's shock stands, whether a field has vorticity.

**Insert cell**, **At cursor** and **Copy** give the code that draws it, with what you typed. The line that loads the properties is left out if the notebook has one, and so are imports it has. The states are drawn from the notebook's table by the notebook itself, so the view's picture shows the diagram without them. [In JupyterLab](jupyterlab.md), where the view asks the notebook's own kernel, they're in the picture too.

## Checking and turning in homework

Open **Homework** under the other views, with the notebook you're working on open. Click a step to run it. It runs in the terminal, where you can read what it did. ([In JupyterLab](jupyterlab.md#checking-and-turning-in-homework), the same steps run beside the notebook's kernel.) The mark beside a step says how it stands:

| Mark | Meaning |
|---|---|
| green check | done, and nothing has changed since |
| yellow triangle | it ran, and there's something to look at: an answer that isn't right, a cell that stops |
| clock | something has changed since it ran |
| empty circle | not run yet |
| red cross | it didn't finish: the terminal says why |

**Course files**, when the notebook is in a [course folder](course-files.md):

- **Set up the software** installs what the course uses (`uv sync`), and marks itself out of date when your instructor changes it.
- **Get the latest files** brings in what your instructor has added or changed, and keeps your work.

**The notebook:**

- **Check my answers** runs a copy from the top, and says which cells stop and which answers are right.
- **Add hand work…** takes a PDF of the worksheet with your hand work on it. Its X takes it out again.
- **Make the files to turn in** checks the notebook the same way, then puts it, and a PDF or a page anyone can open, in a `Submission` folder. [The course says which](homework.md#what-a-course-takes), or you can, with `kilojoule.homework.format`. A PDF needs LaTeX, and the step says so if it isn't there.
- **Show the files** opens that folder, to upload them from.
- **Turn them in…** opens the folder and the web page to upload them to, such as the assignment's on Canvas, if [your course says where](homework.md#what-a-course-takes). You upload them there, signed in as yourself.

**The whole assignment**, when the notebook is one of an assignment's, makes the files for every problem you've started.

**Run all**, beside each heading, runs the steps that aren't done, in order, and stops if one doesn't finish. Your notebook is saved before a step reads it, and only you change what's in it. [Checking and turning in homework](homework.md) says more about what the last steps do, and how to run them yourself.

Where there's nothing to check or turn in, such as an exam taken on a server, the `kilojoule.homework.show` setting, turned off, leaves the view out.

To get a course's files the first time, choose **Clone the Course's Files** in the empty view, or **Git: Clone** in the command palette, and paste the address your instructor gave you. Then open a notebook in the folder, and **Run all** under **Course files**. The step needs [uv](https://docs.astral.sh/uv/getting-started/installation/), and says so if it isn't there.

## Settings files

Open **Settings** at the bottom of the side bar. It shows which profile the notebook uses, the settings to pick a value for, and what each `kilojoule.toml` above the notebook sets.

**To change a setting for this notebook**, click it and pick from the list. The groups are:

| Group | What's in it |
|---|---|
| **What calculations show** | the [stages of a calculation](calculations.md): the symbolic equation, the numbers substituted and the result; significant figures; how vectors are written; what a name that isn't defined does, and how much of an error is shown |
| **Solver and optimizer** | whether [the solver](solver.md) works in every cell, its method and its time limits, where the solution is written, and how [the optimizer](optimizer.md) searches |
| **Uncertainty** | where [uncertainties](uncertainty.md) are shown, how they're written and drawn on a plot, how uncertain digits are colored, and which values have one: typed numbers, property values, correlations, a differential equation's solution |

Beside each is its value now and what gives it: `setup()`, the profile, or your own file. What you pick is written into the notebook's `setup()` line, and it applies when that cell runs again, which the message offers to do. `setup()` empties the states and processes tables, so run the cells below it again too. The list also has **Take it out of setup()**, for a setting written there, and a way to the file and line, for one that's from a file.

A `setup()` line whose arguments are worked out as the notebook runs, such as `kj.setup(**mine)`, has to be changed by hand.

**This notebook** lists the profile and any other setting that isn't at its default. Click a line there, or under a file, to go to it.

A line with a yellow triangle or a red cross has something wrong with it, and pointing at it says what. **Make my own…** starts a settings file of your own, for how results look in every notebook, and **Open My Settings File** in the command palette opens it.

While you edit a `kilojoule.toml`, a problem bank's `bank.toml` or `problem.toml`, or a grading folder's `grading.toml`:

- mistakes are underlined, and the message says what to write instead
- Ctrl+Space lists what can go where the cursor is
- pointing at a setting says what it's for, and its default

[Settings files](settings.md) says what goes in each.

## Equation numbers

VS Code starts each block of equations again from (1), so a `%%kilojoule` cell with three calculations shows three equations numbered (1). With the extension, the numbers run through the notebook in order, over its Markdown cells and its outputs, kiloJoule's or not. Run, add, move or delete a cell and the numbers below it follow. A calculation has one number, on its first line; [a setting](equations.md#equation-numbers) numbers every line instead, or only the equations with a label.

An equation with [a label](equations.md#equation-labels) is numbered with the others, and what refers to it shows the same number: `\eqref{eq:first-law}` in a `%%kilojoule` cell's text or in a Markdown cell, and the solver's report ("Solved (9) and (10) for T"). An equation shown a second time, such as one the solver checks with its values, keeps the number it had.

The numbers change as the notebook does, so refer to an equation by its label, not by typing its number.

## Footnotes

VS Code has no footnotes: a Markdown cell with `[^name]` in it shows that, as it's written. With the extension, a Markdown cell's footnotes look as [a `%%kilojoule` cell's do](equations.md#footnotes):

```markdown
The wall is thin.[^bi]

[^bi]: The Biot number is below 0.1, $Bi = hL/k$.
```

- The mark is a symbol, † for a cell's first note, and the notes are listed at the end of the cell. The marks are letters or numbers in a notebook whose `setup()`, profile or settings file sets `display.note_marks`.
- The note can be [in another Markdown cell](equations.md#in-markdown-cells), and a `%%kilojoule` cell's text can refer to it too. Change the note, and every cell that has its mark follows.
- A note with no mark in its own cell is also shown where it is, small and as it's written, so you can find it to edit it. The exports leave it out there. A mark with no note is shown as it's written.

## Tables

The headings of kiloJoule's tables have their symbols as math, such as `$T$ [K]` in the [states table](tables.md). JupyterLab sets them, and VS Code alone shows them as they're written. With the extension, VS Code sets the math in a table's headings, cells and caption too, in any output or Markdown cell. There's nothing to turn on. A price, such as `$5`, stays as it is.

## Building and publishing

A second extension, **kiloJoule for Instructors**, builds what students and graders get, publishes it, and helps [grade what comes back](#grading). It has its own icon in the activity bar, so students never see its buttons. Install it after the first one, from its own `.vsix`.

Its steps work as the Homework view's do: click one to run it in the terminal, the mark says how it stands, and **Run all** does those that are out of date. Your open files are saved before a step reads them.

**Build** is about the notebook or assignment file you used last:

- **This problem**, for a notebook in a [problem folder](assignments.md#problem-folders): **Build it** makes the student version, worksheet, solution, rubric and answers. What the build found to check is listed under it. **Run it from the top, then build** runs the notebook first, and saves it. For a notebook alone in a folder that isn't a problem folder yet, **Run it, and build it as a problem** makes it one.
- **Versions**, for a problem with [varied givens](problems.md#versions-of-a-problem): each one made so far, and **Make another version…**.
- **The assignment**: each [assignment](assignments.md#an-assignment) that lists the problem, with its problems, its own build, and **Numbered copies for a class list…**.

**Course** follows a [course file](course-files.md#publishing-a-course). It finds the one in or above the folder you're working in, or choose another with the button at the top.

- **Build what's out of date** builds everything it lists that needs it. **Out of date**, below, has each one with the reason, to build by itself.
- **Get a copy of the students' repository** clones it, the first time.
- **See what would be published…** lists it for a date you choose, and writes nothing.
- **Publish** says how many files it would add, update and remove, and asks. It writes to the copy on your computer, and commits it there.
- **Push to the students** asks, then sends that copy to the web. Until then, students get nothing.
- **Coming up** lists the release dates ahead. Click one to go to its line in the course file.

Mistakes in a course file or an assignment file are underlined as you write it: a folder that isn't there, a date that can't be read, a misspelled option. Until a course file's errors are fixed, the view shows them and nothing else.

Everything it does is a command you can type: [`kilojoule assignments build`](assignments.md#from-a-terminal), and [`kilojoule course build` and `publish`](course-files.md#building-whats-out-of-date).

## Grading

The instructor's extension also has a **Grade** view, which follows a [grading folder](grading.md) from students' scans and notebooks to a PDF for each to get back.

To start one, choose **Start Grading** in the empty view, or the **+** at the top. It asks for the assignment file or problem, then for the folder to grade in, and writes a `grading.toml` there. The folder holds student records, so choose one apart from the course's files. If it's in a git repository, the view says so.

After that, put the scans in `Scans` and the notebooks in `Submissions/<student>`, and work down the list:

- **Get it ready:** sort the scans, check the notebooks, make the score sheet, score the correct answers, and build a packet for each problem. **Run all** does those that need it, and stops at one that fails.
- **Type in the names…**, for numbered copies, opens the covers and asks for each copy's name. With a class list, type part of a name and pick it. **Run all** stops here until every copy has one.
- **Mark:** click **Mark the packets** or **Enter the scores** to open the files in the programs you use for them. The view counts what's finished when you come back to VS Code.
- **Give it back:** fill in the rubrics, make the PDFs to return, and put the names back.

What a step found to check is listed under it. When a student's work comes in late, the steps it changes are marked out of date. **Open…**, at the end of a group, has the files its steps made.

The view follows the `grading.toml` you opened last, or the one above the file you're working in. The folder button at the top chooses another.

## Where they go

The views open in the side bar, one above the other. Click a view's title to fold it away. To see them beside the notebook, drag the kiloJoule icon to the secondary side bar, or to the bottom panel. The button at the top of Formulas, Snippets, Figures, Properties or Plots opens it in a window of its own, which stays on top (`kilojoule.window.alwaysOnTop`), and its `…` menu opens it in a tab.
