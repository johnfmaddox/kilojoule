=========
Changelog
=========

Version 0.7.0
=============
kiloJoule can now find unknowns: write the equations as they come from
the problem, with the unknown anywhere in them, and it does the algebra
or calculus, or solves them numerically where that can't be done. Until
now each line had to be rearranged by hand to give its result. This
release also carries uncertainty through a calculation, and has a formula
library, matrices, tools for making and grading coursework, extensions
for VS Code and JupyterLab, and new docs. It changes how a notebook
begins, and needs Python 3.14.

**Updating a notebook.** A notebook starts with ``import kilojoule as
kj``, ``from kilojoule.symbols import *`` and ``kj.setup(...)``, which
can take a course's settings from a ``kilojoule.toml``. The cell magic is
now ``%%kilojoule``, or ``%%kj`` for short; ``%%showcalc`` still works,
with a warning, until 1.0. ``kilojoule migrate NOTEBOOK.ipynb --write``
rewrites an older notebook (docs/migrating.md). Some of what changes by
hand or in results:

- ``k`` is thermal conductivity everywhere; the ratio of specific heats
  is ``gamma``.
- ``kj.np``, ``kj.plt``, ``kj.scipy`` and ``kj.Image`` are gone: import
  them themselves.
- ``--repeat-for`` and ``--repeat-n`` are gone: write the loop in the cell.
- Subtracting a temperature in K from one in °C is an error unless it's
  clear whether the K value is a temperature or a difference.
- Amounts of different substances don't add: ``1*h_CO2 + 2*h_H2O`` is an
  error, and ``Quantity(1, 'kmol')*h_CO2 + Quantity(2, 'kmol')*h_H2O``
  gives kJ.
- Çengel's and Bergman's tables no longer ship and are deprecated, in
  favor of public sources (``realfluid``, ``kilojoule.solid``,
  ``tables.combustion``).

**Calculations**

- A solver, which finds the unknowns in one equation or several at once,
  and solves differential equations and integrals, and partial
  differential equations in time and one direction, such as conduction in
  a wall that cools, or steady in two directions, such as conduction in a
  bar, or in time and two directions, such as the cross section of a bar
  as it cools. With constant properties, a wall, a cylinder or a sphere,
  solid or hollow, a thick solid or a rectangle gets its exact solution,
  derived step by step, and so does a bar or a short cylinder that
  changes with time and has its sides insulated or at one temperature,
  as the product of a solution in each direction; the others are solved
  numerically. An unknown in them, such as the
  convection coefficient, is found from a measured temperature. With more
  measurements than unknowns, on lines marked ``#[fit]``, the unknowns
  are fitted to all of them by least squares, in any kind of equation: a
  cooling curve gives a convection coefficient, and scattered data the
  constants of a correlation. The scatter of the measurements is the
  fitted values' uncertainty. ``--fit``, or ``solver={"fit": True}`` for
  a notebook, fits every equation that has a list of measurements, with
  no marker. A system of differential equations can be written with
  vectors, ``kj.d(X)/kj.d(t) == A @ X``. The derivative of an unknown
  that isn't a function is an error. The
  equations stay in symbols, and the solution is written out after a note
  of which lines it combined (docs/solver.md).
  ``Unknown(..., complex=True)`` and ``kj.Variable(..., complex=True)``
  keep a complex solution, for a potential flow, a vibration or an AC
  circuit; an unknown is real otherwise.
- A derivative is written ``d(T)/d(t)``, and time and position need no
  declaration in one: ``t``, ``x``, ``y``, ``z`` and ``r`` are independent
  variables where a cell uses them as one, in a derivative, an integral or
  an unknown's ``of=``, and what they always were anywhere else. The
  ``solver.variables`` setting has the names and their units. ``d`` by
  itself is still a name of your own, such as a diameter (docs/solver.md).
- An optimizer, which picks the best values for a design, with targets and
  trade-offs (docs/optimizer.md). Both work in plain Python too.
- Uncertainty carried through a calculation, from what you state, from the
  digits a value is typed with and from what property sources report
  (docs/uncertainty.md; the method and its sources are in
  docs/uncertainty-theory.md). Each result shows its ±, which holds 95 %
  of its distribution; ``display={"uncertainty": "hide"}`` leaves it out.
  A number typed with a decimal point is uncertain by what rounding it
  loses, as the GUM has it: 2.5 is ±0.057. ``uncertainty.typed`` can be
  ``"last digit"``, ``"half digit"`` or ``"exact"`` instead. A standard
  uncertainty is converted to a 95 % interval, given as
  ``standard_uncertainty=`` or by the ``uncertainties`` package. It can
  be turned off for a course or a notebook (``uncertainty.track``), a
  cell (``--no-uncertainty``) or a line (``#[uncertainty=off]``), and
  ``uncertainty.slow``, ``--uncertainty quick`` and
  ``#[uncertainty=quick]`` leave out the ones that take solving again,
  such as a differential equation's. ``kj.correlated`` takes values
  with their covariance, and ``kj.Calibration`` is an instrument's
  calibration, given or fitted to data, whose offset and scale are shared
  by every reading. A correlation of the formula library adds the
  scatter its source states, shown as a ± of its own, or says that none
  was found (``uncertainty.correlations``, ``--correlations``,
  ``#[correlations=combined]``). The digits an uncertainty reaches are
  gray, and those only a correlation's reaches orange, as each ± is;
  ``display.digit_style``, ``--digit-style`` and ``#[digit_style=plain]``
  choose another look, in the tables of states and processes too.
  ``display.table_uncertainty`` puts each value's ± in those.
  Where a ± that's shown is a poor estimate, since the result curves or
  jumps over its inputs' uncertainties (a friction factor at the
  transition to turbulence), a warning says so (``uncertainty.check``,
  ``--check-uncertainty``, ``#[check_uncertainty=off]``). Monte Carlo
  finds the range of such a result, for a notebook
  (``uncertainty.monte_carlo``), a cell (``--uncertainty monte-carlo``)
  or a line, with ``uncertainty.trials`` and ``uncertainty.level``.
  Text with digits in parentheses, ``"2.50(5) m"``, gives a standard
  uncertainty, as the GUM, NIST and CODATA write one, so its ± is 0.10 m.
  It also follows an uncertainty that reaches farther one way than the
  other, given by its two sides: ``uncertainty=(+0.05, -0.02)``.
- ``display={"no_color": True}`` puts a notebook's output, plots and
  figures in black and grays, with underlines, marks and dashes where
  colors told things apart (docs/styles.md).
- Error bars on plotted points and bands on plotted curves, for quantities
  with an uncertainty, on property diagrams and with Matplotlib's ``plot``
  and ``scatter``. The bars lean where one value of a point follows the
  other, so a saturated state's lie along the saturation line.
  ``display.error_bars``, or ``error_bars=`` for one diagram, point or
  plot, draws them as a ``"cross"`` or an ``"ellipse"``, or hides them.
  They're gray; ``display.error_bar_style`` or ``error_bar_style=`` takes
  Matplotlib's keywords for another look.
- Matrices and vectors with units, index notation, and gradient,
  divergence, curl and Laplacian (docs/matrices.md).
- Loops, ``if`` statements, limits and unit conversions shown as they'd be
  written on paper, and terms struck through with ``cancel(x)``.
- Footnotes, on a line (``#[note="..."]``) or in text (``[^name]``), listed
  at the end of a cell's output and at the bottom of the page in the PDF
  (docs/equations.md). A note in a Markdown cell can be referred to from
  any cell, in VS Code and JupyterLab with kiloJoule's extensions, and in
  both exports.
- Styles for an export: ``style="report"`` is in black, and
  ``"publication"`` has no boxes either, in ``export_html()``,
  ``export_pdf()``, ``display.export_style`` and ``--export-style``
  (docs/exporting.md). An export looks as its notebook does by default.
- Full names for every table column, with symbols and aliases a course can
  set (``kj.nomenclature``, docs/nomenclature.md).
- A formula set for dynamics, with 32 entries on the motion of a
  particle: along a line, along a curved path in rectangular, normal and
  tangential, and polar components, projectiles, relative motion and
  particles joined by a rope, each with a figure, and each of its four
  topics with an introduction and a worked example. ``kj.dynamics.Motion``
  finds the other two of a particle's position, velocity and acceleration
  from the one given as a function of time, or an acceleration or a
  velocity given as a function of position or of velocity, with the
  instants it stops and the distance it travels, and takes a graph in
  straight pieces or measured positions too; ``kj.dynamics.Path`` finds
  the velocity and the acceleration of a particle on a curved path from
  its position vector, with their parts along the path, toward its center
  of curvature, and along and across the line from the origin;
  ``kj.dynamics.Curve`` does so for a road given by its shape and a speed;
  ``kj.dynamics.Projectile`` finds a projectile's flight from its launch, or the launch angle or
  speed that reaches a range or a target. Each draws itself, shows its
  steps and carries uncertainty (docs/dynamics.md).
- The rate of change of an equation: ``kj.d(2*s_A + s_B == l)/kj.d(t)`` on a
  line of its own gives ``2*v_A + v_B == 0``, with the rates' names from the
  positions' under ``kj.setup("dynamics")`` and a dot on the others.
- A preset for dynamics, ``kj.setup("dynamics")``: ``t``, ``s``, ``v``,
  ``a``, ``theta``, ``omega`` and ``alpha`` are the time, position,
  velocity, acceleration, angle, angular velocity and angular acceleration
  at an instant or a point, with the change between two instants in the
  processes table (``Delta_s[1, 2]``). A point's entry can be a vector,
  and ``v["B", "A"]`` is B as seen from A, shown as v with the subscript
  B/A. An undefined ``x_B``, ``h``, ``L`` or ``R`` is a length, which may
  be negative, and vectors are written with unit vectors. The other
  presets' names, ``x``, ``h``, ``T`` and ``rho`` among them, are a
  notebook's own there (docs/setup.md).

**Formulas and properties**

- A library of 921 formulas in heat transfer, fluid mechanics, solid
  mechanics, dynamics, thermodynamics and mass transfer, each with its
  source and range, most with a figure (``kj.formulas``, docs/formulas.md).
- The formulas' docs teach as well as list. Each topic's page opens with
  an introduction to its physics, a table that leads to the right formula
  and a worked example, and each concept the formulas share (the Reynolds
  number, a boundary layer, thermal resistance) has a page of its own that
  every formula using it links to, with figures of their own such as a
  Moody chart and the saturation dome. Any of these pages plays as slides,
  and a course's own sets can have them too (docs/formulas.md).
- The stiffness and strength of 46 solids at room temperature, for
  alloys, carbon steels and woods: ``E()``, ``G()``, ``nu()``, ``S_y()``,
  ``S_ut()`` and others on ``kj.solid.Properties``. A metal's strengths are
  minimums for design, and ``source`` names the product form they are for.
- 158 solids and 62 real surfaces (``kilojoule.solid``), diffusion
  coefficients of gases (``kj.diffusion``), and surface tension in
  ``realfluid``.
- The thermal expansion coefficient of a real fluid,
  ``air.beta(T=T_f, p=p_atm)``, for the Grashof and Rayleigh numbers of
  free convection.
- A table of processes beside the states, mixtures, reactions and chemical
  equilibrium.
- Conduction on a grid (``kj.conduction.Grid``), radiation in an
  enclosure (``kj.radiation.Enclosure``) and heat exchangers
  (``kj.exchangers.HeatExchanger``).
- ``kj.Sources()`` lists the sources a solution used, and the software
  that worked it out.

**Working in a notebook**

- Extensions for VS Code (docs/editor.md) and JupyterLab
  (docs/jupyterlab.md), with views to search and insert formulas,
  snippets, properties and plots, and to check homework. JupyterLab's
  comes with kiloJoule.
- Snippets to start from (``kj.snippets``), and one style for schematics
  and plots, with a gallery of their parts (``kj.figures``,
  ``kj.gallery``).
- kiloJoule runs in a browser, with nothing to install (docs/lite.md).

**Teaching**

- Student versions, worksheets and hand work, made from a solution
  notebook (docs/assignments.md), and problem banks with versions of a
  problem (docs/problems.md).
- Conceptual questions, with their key and scoring, from one Markdown file
  (docs/questions.md).
- Grading from one folder, with rubrics, score sheets and automatic
  scoring of correct answers (docs/grading.md).
- Walkthroughs, which play a solution a step at a time, from markers in its
  notebook or from a Markdown file (docs/walkthroughs.md). A built page is one
  file that needs no internet: it carries MathJax, which sets its equations,
  and one too wide for its panel or the PDF's page goes on over several lines.
- Course files handed out with git, and updated by students with
  ``kilojoule course update`` (docs/course-files.md).

**Docs.** An install page, a first notebook, guides to the core of
kiloJoule, and a reference written by hand. A page for instructors
(docs/instructors.md), a reading path for each kind of reader
(docs/start.md) and a glossary, and a term a guide uses links to the
page that explains it. Every function and class in the reference has an
example.

The lists below give the details, by what they change for a notebook
written for 0.6: what to change, what looks or calculates differently,
what's new, and what's fixed.

**Changes to make in a notebook**

``kilojoule migrate NOTEBOOK.ipynb`` shows most of these as a diff, and
makes them with ``--write`` (docs/migrating.md).

- kiloJoule needs Python 3.14 or later.
- A notebook starts with ``import kilojoule as kj`` and ``from
  kilojoule.symbols import *``, then ``kj.setup("thermo", units="kSI",
  T="degC")``, in place of a template import. ``kilojoule.symbols`` has the
  math functions, ``Quantity`` (``qty`` for short), ``Unknown`` and a name
  for every table column; everything else is ``kj.<name>``: ``kj.states``,
  ``kj.realfluid``, ``kj.Summary``. ``from kilojoule import *`` gives the
  math, ``Quantity``, ``qty`` and ``Unknown`` only. ``setup()`` empties the
  tables, so running its cell again starts clean.
- Deprecated, and removed in 1.0: the template modules. Each still works,
  and warns with the lines that replace it. The ``ht`` template no longer
  imports ``Bergman``.
- Deprecated, and removed in 1.0: the name ``%%showcalc``, now
  ``%%kilojoule`` or ``%%kj``; and its ``--comments`` flag. Write text as a
  string on a line of its own instead of a comment.
- Removed: ``%%showcalc --repeat-for`` and ``--repeat-n``. Write the loop
  in the cell, which now shows it.
- ``k`` is the thermal conductivity in every module and table, and
  ``gamma`` the ratio of specific heats. ``air.k(T)`` of an ideal gas is an
  error that says so. idealgas's ``e``, for the internal energy, is gone.
- ``states.fix()`` takes the state, then the property object, then the
  known properties, as columns, values or by name. Another order is an
  error that shows the call written the right way.
- ``states.columns`` is a mapping of names to columns, and iterating
  ``states`` gives the states' IDs. A second index of a column is a
  species, ``N[2, 'CO2']``.
- ``moody_friction_factor`` is ``kj.formulas.moody_friction_factor``, with
  the arguments ``Re_D``, ``epsilon`` and ``D``. ``properties_dict`` is gone: a
  column's units are ``kj.states.dict[name].units``.
- ``kilojoule.organization.PropertyDict`` is now ``Column``.
- ``set_latex(..., pre=True)`` and ``post=True`` take patterns for Python's
  ``re``, not the ``regex`` package.
- ``export_pdf()``'s first arguments are ``filename`` and ``output``. Give
  ``show_code`` by name.
- Deprecated: ``tables.Cengel`` and ``tables.Bergman``. kiloJoule no longer
  reads the textbooks' tables. Importing either warns with what replaces
  it, and most lookups are answered from public data
  (docs/combustion-tables.md, docs/heat-transfer-properties.md).
- Deprecated: humid air's ``h_w``, ``s_w`` and ``v_w``, for liquid water or
  steam. Use a ``kj.realfluid.Properties("Water")`` object, whose state can
  be in the same table.
- Regenerate stored solution hashes: names and values both change.

**Results that change**

- Enthalpy and entropy are zero in one place for each substance, the same
  in ``idealgas``, ``realfluid`` and ``humidair``, so most ideal gases'
  values, and real-fluid air's, move by a constant. Differences such as
  h₂ − h₁ don't change. ``convention="formation"`` puts them on the
  formation basis, and ``"legacy"`` keeps 0.6's zeros
  (docs/conventions.md).
- Ideal gases come from NASA's 2002 data, evaluated by kiloJoule, in place
  of PYroMat's 1993 data: results differ in the fourth or fifth
  significant figure. ``X`` and ``Y`` are keyed by the gases' names
  (``"nitrogen"``, not ``"ig.N2"``).
- Some ideal gases start at a higher temperature. NASA's 2002 data for
  many fuels, refrigerants and radicals starts at 298.15 K, where PYroMat's
  started at 200 K. For 17 of them, propane, ethane, n-butane and benzene
  among them, CoolProp's equations of state give the values below that.
  They do for 32 more as well, such as isobutane, propylene, R32 and
  sulfur dioxide, which didn't go below 298.15 K before.
  For 131 others, such as acetaldehyde and 2-propanol, a temperature
  below 298.15 K is now an error (docs/substances.md).
- A formula several gases share means the usual one, with a warning that
  names the others: ``"C2H2"`` is acetylene, ``"C3H6"`` propylene and
  ``"C5H12"`` n-pentane. They were vinylidene, cyclopropane and neopentane.
- Mass and mole quantities carry their substance (kJ/kg_water). Adding
  values per amount of different substances is an error, and so is
  ``1*h_CO2 + 2*h_H2O``: write ``Quantity(1, 'kmol')*h_CO2 + Quantity(2,
  'kmol')*h_H2O``. Plain kg and kmol take on a substance, and ``.to()`` with
  plain units drops it (docs/substances.md).
- Temperatures are stored absolute and shown in the unit you choose, and
  specific heats, entropies and conductivities are per K or °R. A value in
  K subtracted from one in °C is an ``AmbiguousTemperatureError`` unless
  kiloJoule knows it's a temperature; the error gives both readings and how
  to write each. It was read one way or the other without a word.
- USCS tables have US units in every column.
- A radian is dropped from a product or a quotient with another unit:
  ``omega*r`` is in m/s, not m·rad/s, and a torque times an angular speed
  converts to W with nothing left over. Degrees, revolutions and rpm are
  converted to radians first, so ``Quantity(30, "deg")*r`` is an arc
  length. An angle alone or with time keeps its unit, and so do units you
  type or ask for with ``.to()`` (docs/units.md).
- 1 Hz is 2π rad/s and 60 rpm. It converted to 1 rad/s. Between Hz and
  1/s nothing changes.
- Results show their uncertainty and are rounded where it is, to two digits
  of it, not always to five figures: ``Quantity(2.5, "m")*Quantity(1.25,
  "m")`` shows 3.125 ± 0.072 m². The value itself is unchanged.
  ``kj.setup(..., display={"uncertainty": "hide"})`` leaves out the ±, and
  ``display={"significant_figures": 5}`` shows five figures for all of
  them (docs/uncertainty.md).
- A five is rounded up, as by hand, wherever a value is shown: 318.15 K
  to four figures is 318.2 K. It was 318.1, since Python rounds the binary
  number nearest it.
- A property lookup that can't be answered is an error that says why: an
  ideal gas whose properties don't fix its state (it gave ``nan``), and a
  value whose units match no property (it was ignored). A real fluid above
  the range of its equations warns.

**The** ``%%kilojoule`` **cell** (docs/calculations.md, docs/equations.md)

- A name with no value yet is an unknown, not an error: the lines that use
  it are shown with symbols, and the cell ends with a list of its unknowns.
  ``--strict`` stops at the first one, as 0.6 did, and the
  ``display.strict`` setting does so in every cell.
- ``--solve``, or ``kj.setup(..., solver={"enabled": True})``, solves for the
  unknowns, symbolically where it can and numerically otherwise, and draws
  the lines again with their values. It solves systems, differential
  equations and integrals, and shows their steps. A note before the
  equations it checks says that the solution is put back into them, and
  what the ✓ means. ``kj.solve()`` does it outside the cell
  (docs/solver.md).
- The steps of a differential equation's solution show each condition as
  it's written, and say what it is: "initial condition: known
  temperature", "boundary condition at x = L: convection".
  ``#[condition="insulated face"]`` says it in your own words
  (docs/solver.md). Each step is centered by itself, and only rows that
  go on from one another are lined up at their equals signs. A natural
  logarithm is ``ln`` in every row, and in the library's formulas, with
  symbols in front of it rather than as powers inside it. A solution
  wider than a page is written as one fraction, or left out with a note
  when that's too wide as well.
- ``complex=True`` for an unknown, an unknown function or a
  ``kj.Variable``, whose solution is then a complex number, with a
  differential equation's in complex exponentials. ``W.real``,
  ``W.imag``, ``abs(W)``, ``np.angle(W)`` and ``W.conjugate()`` take a
  value, an array, an expression or a solved function apart, shown as Re,
  Im, \|W\|, arg and a bar (docs/solver.md). The imaginary unit is an
  upright i, or j with the ``display.imaginary_unit`` setting, and a
  variable of that name is italic.
- ``kj.maximize``, ``kj.minimize``, ``kj.target`` and ``kj.tradeoff`` choose
  the design variables declared with ``kj.Design(...)``
  (docs/optimizer.md).
- ``a == b`` is an equation, checked, and ``x <= 1`` a limit. Both showed
  ``True`` or ``False``.
- ``#= …`` lines, and ``kj.Equation("…")`` in any cell, show an equation
  without running it. Equations can have numbers, refer to each other,
  strike out terms with ``cancel(x)`` and carry LaTeX of your own.
- A calculation has one equation number, on its first line, in VS Code and in
  a PDF, where every line of it had one. ``display.equation_numbers`` can be
  ``"line"``, for a number on every line, or ``"labeled"``, for a number only
  on an equation with a label.
- An inverse trigonometric or hyperbolic function is written sin⁻¹ or
  sinh⁻¹, whatever the code calls it. ``display.inverse_functions`` can be
  ``"arc"``, for arcsin and arcsinh.
- ``if``, ``for`` and ``while`` statements, ``x += y``, sums, products,
  comparisons and conditional expressions are shown. They showed nothing,
  or their code.
- Each unit conversion is a factor equal to one in the substituted form,
  as on paper. ``#[factors=off]`` leaves them out of a line, and a
  lowercase n in the ``display.show`` setting (``"Snr"``) out of a
  notebook.
- Markers at the end of a line change how it's shown: ``#[hide]``,
  ``#[box]``, ``#[emph]``, ``#[show=sr]``.
- The show letters say how much of each stage is shown. A capital ``S``
  shows the symbolic steps of a differential equation's solution or of an
  integral, and a capital ``N`` unit conversions as factors. A ``u`` after
  ``n`` or ``r`` shows that stage's values with their uncertainty, and
  ``U`` how the result's uncertainty is calculated from the uncertainties
  of the values on its line: a formula with its partial derivatives,
  written out and with numbers. The letters are a line's
  ``#[show=SNruU]``, a cell's ``%%kilojoule --show``, or the
  ``display.show`` setting, ``SNru`` to start with. Keywords say the same
  in words, one stage at a time: ``symbolic=steps``, ``numeric=factors``,
  ``result=hide``, ``uncertainty=result,details`` (docs/calculations.md).
- ``t"The exit temperature {T[2]=} …"`` is text with live values, and
  ``kj.Text`` shows it from any cell.
- Matrices, vectors, index notation and vector calculus
  (docs/matrices.md). A vector's or a matrix's symbol is bold, and an
  element's plain; ``display.vectors`` can put an arrow over a vector, or
  leave them plain. A vector's value can be written with unit
  vectors, {3 i + 4 j} kN: the ``display.vector_form`` setting, or a
  cell's ``--unit-vectors``. The derivative of a vector of functions of
  a variable is taken element by element, and ``kj.norm`` of one is a
  function too.
- An array's numbers are written as a single number is, longer names in a
  subscript are upright (:math:`c_{p,\mathrm{air}}`), ``T_inf`` is
  :math:`T_\infty`, and a negative value after an operator is in
  parentheses.
- How unknowns, results and emphasized lines look is set in one place
  (docs/styles.md).
- An error shows the line of the cell that failed, with the part that
  failed underlined, any function of the notebook's own it came through,
  and the message, in place of a traceback of about a hundred lines.
  ``--traceback`` shows the full one, and the ``display.traceback``
  setting does so in every cell. A syntax error gives the cell's own line
  number, not one less.
- A warning is shown once, with the line of the cell it's about.
- Every flag of the cell magic has a setting that says the same for the
  whole notebook, and a cell's flag wins over it, either way:
  ``--no-strict``, ``--no-traceback`` and ``--no-verbose`` are new.

**Tables, properties and formulas**

- ``kj.processes``, a table of processes: ``q[2, 3]``, ``Wdot['compressor']``,
  sums around a cycle, changes of each property filled in from the states,
  and processes with several inlets and outlets (docs/tables.md).
- Mixtures (``kj.Mixture``), reactions as processes, and chemical
  equilibrium (``kj.equilibrium``). ``kj.reactions`` gives Kp, and the
  enthalpy, Gibbs function and entropy of reaction, for more than 1,200
  gases.
- A cell that ends with ``kj.states`` or ``kj.processes`` shows the table.
- State tables show each column to one number of decimal places,
  ``states[1:4]`` is a range of states, and ``T[1] = None`` removes a
  value.
- A property's full name works in every module
  (``water.specific_enthalpy(temperature=T1)``) beside its symbol, and a
  course can set its own symbols and aliases (docs/nomenclature.md,
  docs/property-names.md).
- ``humidair.Properties(pressure=...)`` sets humid air's pressure by its
  full name. ``p=`` still works.
- Any name, formula or CAS number opens a substance, from a registry of
  1,466 (docs/substances.md).
- ``kj.solid``: 158 metals, alloys, plastics, woods, and building and
  insulating materials, and the emissivity and solar absorptivity of 62
  surfaces.
- ``realfluid`` also has engine oils, ethylene glycol, glycerin, mercury,
  sodium and solar salt, surface tension, and the viscosity and
  conductivity of gases CoolProp has none for. ``kj.diffusion`` has the
  diffusion coefficients of 64 pairs of gases.
- ``tables.combustion`` has formation enthalpies, fuels, ideal-gas tables
  and Kp from public data, in place of the textbook's.
- Property lookups take arrays, and lists of quantities.
- ``kj.formulas``: 740 laws, definitions and correlations, each with its
  source, range and assumptions, to search, evaluate, rearrange, show and
  copy. They take arrays, warn outside their range, and can cite a
  textbook's equation numbers. A course can add its own, and the
  variables, expressions and units in a formula's plain-text notes are
  shown as math. In a ``%%kilojoule`` cell a formula is written as a
  report writes one: its name and source introduce the equation, a
  sentence after it that begins "where" says what each variable is, and
  a correlation's uncertainty is a footnote (docs/formulas.md).
- ``kj.radiation.Enclosure`` and ``kj.conduction.Grid`` solve radiation in
  an enclosure and conduction on a grid, and ``kj.radiation.view_factor``
  finds the view factor between any two polygons. Their results carry the
  uncertainty of what they're given.
- View factors for the geometries a radiation problem usually has: one
  surface inside another, coaxial rings, cones and frustums, sections and
  rings of a tube's wall, two spheres, rows of tubes in front of a wall,
  and a small surface beside a cylinder or a sphere (docs/radiation.md).
- ``kj.exchangers.HeatExchanger`` sizes and rates a heat exchanger:
  counterflow, parallel flow, cross flow, or a shell (one pass, split
  flow, double split flow or divided flow) with its tube passes, each
  solved exactly. A stream can be a fluid whose properties are looked up
  along the way, through a change of phase, which gives the pinch and
  the exchanger's zones. The formulas
  ``periodic_regenerator_effectiveness`` and
  ``conducting_wall_effectiveness`` solve a regenerator and a wall that
  conducts along the exchanger. ``kj.exchangers.CoolingTower`` is a
  counterflow cooling tower by Merkel's method, and
  ``kj.exchangers.CoolingCoil`` a coil that cools and dries humid air
  (docs/exchangers.md). In each, a stream is called to say what it is
  and holds what it leaves at: ``hx.hot(...)`` and ``hx.hot.T_out``,
  ``tower.water(...)`` and ``tower.water.T_out``. An input with units is
  given as a quantity. Every relation these use is a formula of the
  library too: a solved exchanger names the ones it used
  (``hx.formulas``), and ``kj.Sources()`` lists their sources. In a
  ``%%kilojoule`` cell a solved exchanger shows its steps, with the
  stages the cell shows (``hx.steps()`` anywhere).
- ``hx.solve(U=..., fouling=...)`` solves a heat exchanger in service,
  with deposits on its surfaces: the extra area they call for, its
  cleanliness factor, and what it does when clean (``hx.clean()``).
  ``kj.exchangers.Passage`` finds a stream's pressure drop through the
  tubes or channels of an exchanger, and the power to pump it. Both show
  their steps in a ``%%kilojoule`` cell.
- ``kj.exchangers.EvaporativeCooler`` is an evaporative condenser or a
  closed-circuit fluid cooler: a coil wetted by sprayed water in rising
  air, solved by Merkel's method for its heat rate, the water's
  temperature and the water evaporated. ``kj.exchangers.EnthalpyWheel``
  is an energy recovery wheel between a building's supply and exhaust
  air, from its rated sensible and latent effectivenesses. Both show
  their steps in a ``%%kilojoule`` cell.
- ``off_design`` solves a heat exchanger, cooling tower, cooling coil,
  evaporative cooler or enthalpy wheel again at the same size as one
  input changes (a flow rate, an inlet temperature, the air's wet-bulb
  temperature), for its results off the design point as arrays, a table
  and a plot. ``resistance_share=`` and ``flow_exponent=`` let a
  conductance change with the flow rate, and ``size=`` takes a function
  for anything else. All of these tools carry the uncertainty of what
  they're given, and of the properties they look up, into their results.
- ``kj.devices`` has a ``Compressor``, a ``Turbine``, a ``Pump``, a
  ``Fan``, a ``Nozzle``, a ``Diffuser`` and a ``Valve``: from the fluid's
  state at the inlet and an efficiency, each finds the outlet state, and
  the work and the power or the velocity, to go with the heat exchangers
  in a cycle and with the states table (docs/devices.md). In a
  ``%%kilojoule`` cell a solved device shows its steps. A pump looks its
  isentropic outlet up from the liquid's properties; ``incompressible=``,
  a cell's ``--incompressible`` and the ``devices.incompressible``
  setting take the liquid as incompressible instead.
- ``kj.flow.Field`` is the velocity field of a flow in a plane: from a
  velocity, a stream function or a velocity potential it finds the
  others, the vorticity, the acceleration, the rates of strain, the
  stagnation points, the streamlines, the pressure and the force on a
  body, and draws the flow (docs/flow.md). ``kj.flow.uniform``,
  ``source``, ``sink``, ``vortex``, ``doublet`` and ``corner`` are
  potential flows that add; ``HalfBody``, ``Oval`` and ``Cylinder`` are
  three such sums with their bodies' dimensions; and ``kj.flow.Panels``
  finds the flow around a body of any shape, an airfoil from
  ``kj.flow.naca4`` for one, by the panel method. Each input that has
  units is a quantity; a plain number there is an error.
- ``kj.compressible`` has a ``Flow`` (a state with its stagnation
  values), a ``NormalShock``, an ``ObliqueShock``, which says when a
  shock is detached, an ``Expansion`` fan, a ``Cone``, a ``Nozzle`` at
  any back pressure, a shock inside it included, and ``Fanno`` and
  ``Rayleigh`` ducts (docs/compressible.md). Each draws itself, shows its
  steps in a ``%%kilojoule`` cell, and follows the uncertainty of what it
  is given into every result. Each input that has units is a quantity; a
  plain number there is an error.
- ``kj.pipes`` has pipe systems (docs/pipes.md): a ``Pipe`` with its
  fittings, pipes in series and in ``Parallel``, a ``Pump`` by its curve
  (at another speed, in series and in parallel), and a ``System`` that
  finds the head a flow takes, the flow a head drives, or where a pump
  runs, with its power and its suction head against cavitation. The
  friction factor is from Churchill's equation, or with
  ``friction="Colebrook"``, from 64/Re and Colebrook's.
  ``Pipe.sized`` finds the diameter for a flow, and a ``Network`` the
  flow in every pipe of a network with reservoirs and demands. Each draws
  itself (the pump's curve on the system's, the grade lines, the
  network), shows its steps, and follows uncertainty, the friction
  factor's own included. Fifteen formulas go with them: the system head,
  the operating point, pumps and pipes in series and in parallel, the
  grade lines, the suction head from a tank, a junction's and a loop's
  balances, the Hardy Cross correction, and Swamee and Jain's explicit
  diameter and flow rate. Nine snippets start a pipe problem (a head
  loss, a flow rate, a pipe's size, a pump on a line with its plot and
  with its steps, pipes in parallel, the suction head, the grade lines, a
  network), and the extensions' Plots view draws a pump's curve over a
  pipe line's, and the line's grade lines.
- ``kj.channels`` has open channels (docs/channels.md): a ``Channel`` of
  a rectangular, trapezoidal, triangular or partly full circular section
  has its normal and critical depths, the flow at any depth, the
  alternate and sequent depths, a hydraulic ``jump``, and the water
  surface of a gradually varied flow (``profile``), named by its slope
  and zone (M1, S2 and the rest). Each draws itself, shows its steps (a
  profile's by the direct step method, as a table), and follows
  uncertainty. Eleven formulas go with them, six snippets, and two
  entries in the extensions' Plots view.
- ``kj.pipes.Bend`` has the force of a flow on a bend, a reducer or a
  nozzle, by the momentum balance, drawn on the bend. ``kj.rheology`` has
  liquids that aren't Newtonian (docs/rheology.md): a ``PowerLaw`` fluid
  and a ``Bingham`` plastic, and a ``PipeFlow`` of either at a flow rate
  or at a pressure drop, laminar by its exact solution and, for a
  power-law fluid, turbulent by Dodge and Metzner's equation, with the
  velocity across the pipe. Thirteen formulas go with them, five
  snippets, and two entries in the extensions' Plots view.
- ``kj.wall`` has the velocity next to a wall in turbulent flow
  (docs/wall.md): a ``Wall``, made from its shear stress, a flat plate's
  boundary layer or a pipe, gives the friction velocity, the velocity at
  a distance by the law of the wall, the layer a distance is in, and the
  distance that is at a value of y+, which is a mesh's first cell
  height. A ``PipeProfile`` is the velocity across a pipe by the law of
  the wall and by the power law. ``kj.dimensional.pi_groups`` finds the
  dimensionless groups of a problem's variables by the Buckingham Pi
  theorem (docs/dimensional.md), names the familiar ones, shows the
  dimensional matrix, and scales a model to its prototype. Eight
  formulas go with them, seven snippets, and two entries in the
  extensions' Plots view.
- Fourteen snippets for fluid flow, in a category of their own
  (``kj.snippets``, and the extensions' Snippets views): a flow field, a
  stream function with its steps, a streamline, potential flows added
  together, a cylinder with lift, an airfoil by the panel method, and one
  for each tool of ``kj.compressible``.
- The extensions' Properties view has compressible flow calculators
  (isentropic flow, a normal shock, an oblique shock, an expansion fan, a
  cone's shock, Fanno and Rayleigh flow): any one of a gas table's values
  finds the rest of its row, and the code for the notebook. The Plots view
  draws a flow field from its velocity components, a nozzle at a back
  pressure, the oblique shock chart, and a duct's Fanno or Rayleigh line.
- A set of 149 formulas for solid mechanics (``kj.formulas.solids``),
  each with a figure: stress and strain, bars, shafts and beams, the
  deflection of beams, properties of sections, stress at a point, failure
  criteria, pressure vessels, columns, energy methods, fatigue, stress
  concentration and fracture, contact, springs and plates.
  Each of its fourteen topics opens with an introduction and a worked
  example, and seventeen concepts they share (stress, strain, Hooke's
  law, the second moment of area, buckling, fatigue) have pages of their
  own.
- ``kj.stress.State`` is the stress at a point, in a plane or in three
  dimensions: its principal stresses and their directions, the largest
  shear stress, the stresses on a turned element, the von Mises and
  Tresca stresses and the factor of safety by a failure criterion, with
  Mohr's circle drawn. ``kj.stress.Strain`` does the same for strains,
  from three values or a strain rosette's readings (docs/stress.md).
- ``kj.sections`` finds the area, the centroid, the second moments of
  area, the section moduli, the plastic modulus and the first moment of
  area of a section made of rectangles, circles, triangles, polygons and
  the rolled shapes, added and taken away (docs/sections.md).
- ``kj.beams.Beam`` is a beam on any supports under any forces,
  distributed loads and couples: its reactions, its shear force and
  bending moment diagrams, its slope and deflection, and with a section
  its stresses, for beams that statics alone can't solve too
  (docs/beams.md).
- ``kj.columns.Column`` is a column with any ends, loaded on its axis or
  off it: how slender it is, whether Euler's or Johnson's formula holds,
  its critical load and the load it may carry, with its place on the
  curve drawn (docs/columns.md). Each of these shows its steps in a ``%%kilojoule``
  cell and follows the uncertainty of what it is given into every
  result.
- The fluids formulas have two more pages, flow fields and potential
  flow, and more of compressible flow: the shock's angle from the
  deflection in closed form, the largest deflection, cones, and Fanno and
  Rayleigh ratios among them.
- ``kj.Integral(u, y)`` of a field of several variables is its
  antiderivative in one of them with the others held, and
  ``np.arctan2(y, x)`` of two variables is the angle of the point.
  ``kj.idealgas`` has ``speed_of_sound``.
- ``erf``, ``erfc``, ``Gamma``, ``exp1`` and the Bessel functions, among
  others, take quantities and are written as mathematics.
- ``x.plus_minus(u)`` gives a quantity that carries its uncertainty
  through arithmetic, functions, property lookups, formulas, matrices and
  the solver. Property values have the uncertainty their sources report.
- ``.source`` and ``.references`` say where a property comes from, and
  ``kj.Sources()`` lists what a notebook used, with BibTeX
  (docs/sources.md). Its software is each library that gave the solution
  something, the ones the notebook's own code calls included, and not one
  that's only imported or that the solver tried and gave up on.

**Settings, figures and editors**

- ``kj.params`` holds every setting, checked as it's set. A
  ``kilojoule.toml`` sets them for a course or for you (docs/setup.md,
  docs/settings.md).
- ``kj.figures`` draws schematics and plots in one style, with the Latin
  Modern fonts kiloJoule now carries, and ``kj.gallery`` has parts to start
  from. Cycle diagrams from ``kilojoule.schemdraw`` have the same style
  (docs/figures.md). A velocity is drawn with one arrowhead and an
  acceleration with two (``velocity_arrow``, ``acceleration_arrow``), and
  an angular velocity or acceleration along an arc (``rotation_arrow``).
  The fonts are under the GUST Font License and the MathJax that
  walkthrough pages carry is under the Apache License, so the package's
  license reads ``MIT AND LPPL-1.3c AND Apache-2.0``.
- ``kj.snippets``, ``kj.formulas.browse()`` and ``kj.problems.browse()`` find
  code, formulas and problems from a notebook. The last two need
  ``kilojoule[widgets]``.
- Extensions for VS Code, one for everyone and one for instructors, and
  for JupyterLab, with views for formulas, snippets, properties, plots,
  figures, homework and settings. The Properties and Plots views insert
  properties' full names. What calculations show, the solver and
  uncertainty are picked from lists in the Settings view, which writes
  them into ``setup()``.
- ``export_pdf()`` and ``export_html()`` can add pages of hand work, and
  ``export_pdf()`` headers and footers. ``export_html(embed_images=True)``
  makes one file to send. A PDF is built beside the notebook and replaces
  the old one only when it's done (docs/exporting.md).
- One command, ``kilojoule``, or ``kj`` for short, for everything done
  from a terminal (docs/command-line.md).
- Importing kiloJoule takes about 1 s, down from 5 to 7 s, and leaves
  CoolProp, SymPy, pandas and Matplotlib until they're used.
- ``verbose=True``, ``%%kilojoule -v`` and ``kj.debug_logging()`` show
  messages through Python's ``logging``.
- kiloJoule no longer needs PYroMat, ``regex``, ``rich``, ``icecream``,
  ``seaborn`` or ``emoji``.

**Teaching**

- ``kilojoule assignments`` makes student versions, worksheets with QR
  codes, solutions, rubrics and keys from one solution notebook, and
  numbered or unique copies of an exam (docs/assignments.md).
- ``kilojoule problems`` keeps banks of problems, and draws versions of one
  with other given values (docs/problems.md).
- ``kilojoule rubric`` and ``kilojoule grading`` turn marks in a solution
  into a rubric, a score sheet and packets to grade, score correct answers,
  and return each student's work (docs/rubrics.md, docs/grading.md).
- ``kilojoule questions`` does the same for conceptual questions
  (docs/questions.md).
- ``kilojoule homework`` checks a student's notebook and makes the files to
  turn in (docs/homework.md).
- ``kilojoule course`` publishes a course's files, and updates a student's
  copy without losing their work (docs/course-files.md).
- ``pip install "kilojoule[teaching]"`` adds the packages the instructor's
  tools need. Students don't need it (docs/install.md).
- ``store_solutions`` skips a name with no value, with a warning, and stores
  the rest.

**Fixed**

- Calculations shown wrong, though their results were right: the
  parentheses after a minus sign, as in ``-(a + b)``; a value converted
  inside an expression; names that SymPy uses, such as ``beta``, ``E``, ``I``
  and ``Q``; ``sum()`` of anything but a list comprehension; a string cut to
  five characters; and ``x.plus_minus(u)``, shown as numbers.
- A statement after ``;`` or after non-ASCII text on the same line could be
  misread, and assign another name.
- Text could run into the equation or heading after it, a call that returns
  ``None`` showed ``None``, and an error in a calculation hid the output of
  the lines before it.
- A calculation that calls what another call gives (``f(1)(x)``), an
  element of a list (``functions[0](x)``) or a ``lambda``, or unpacks its
  arguments (``f(**options)``), stopped the cell with an error.
- A plain number for a real fluid's pressure, specific volume, enthalpy,
  internal energy or entropy stopped the lookup with ``KeyError: 'P'`` and
  the like. It's read in the unit system's units, as a temperature was.
- An ideal gas's temperature from entropy, enthalpy or internal energy
  failed with PYroMat 3.
- A psychrometric chart drawn before humid air's pressure was changed was
  shown again after it, at the old pressure.
- ``humidair`` read a relative humidity in percent as 60, not 0.6; its
  ``kinematic_viscosity`` had the wrong units, as did ``realfluid``'s
  ``thermal_diffusivity``; and its ``cv``, ``cp_ha`` and ``cv_ha`` failed.
- The psychrometric chart, and lines along a °C or °F axis, failed with
  Pint 0.26.
- On a diagram: an arrow or label off its line, on a log axis or on a line
  drawn from right to left; constant-property lines with a stray segment
  back to the saturation dome; and ``xcoor`` and ``ycoor`` ignored for a line
  between two points.
- Functions that read a notebook's variables showed ``??`` when called
  inside a function, on Python 3.13 and later.
- ``export_pdf()``: equations in several columns were scrambled, and a
  humid-air table, a subscripted name with an index, or a plot in a folder
  with spaces in its name could stop it. Greek letters in units were left
  out with xelatex and lualatex. An equation too wide for the page, with a
  sum on its left side, could lose its right side off the edge, and so
  could a fraction, a list or a sum in brackets too wide for the page:
  what's in it now goes on over several lines. A long array was measured
  with all its values, not the few that are printed, and one with negative
  values could be cut in two at a minus sign. A derivation longer than a
  page lost its last lines.
- ``export_html(show_code=True)`` hid the code.
- ``store_solution`` and ``check_solution`` failed for a value in °C or °F.
- A boxed ``Summary`` showed an error in VS Code and didn't compile in a
  PDF.

Version 0.6.1
=============
- Deprecated: ``kilojoule.tables.air`` and ``kilojoule.tables.water``.
  They held a heat-transfer textbook's tables of air at 1 atm and of
  saturated water, which are under copyright and no longer ship. Their
  functions keep their names and units and now answer from realfluid
  (CoolProp), and importing either warns with how to move. The values
  differ slightly; air stops at 2000 K, where its equations do (the old
  table went to 3000 K), with a ``ValueError`` above it.
- New: ``kilojoule.common.KilojouleDeprecationWarning``, shown every time
  a notebook uses a feature kilojoule will remove.

Version 0.6.0
=============
- ``export_pdf()`` (and ``tools/pdf_export/export_notebook_to_pdf.py``)
  now loads ``\usepackage[version=4]{mhchem}`` so ``\ce{...}`` chemical
  formulas/reactions -- common in combustion problems -- compile instead
  of failing with ``! Undefined control sequence.``
- Fix ``export_pdf()`` (and ``tools/pdf_export/export_notebook_to_pdf.py``)
  aborting with ``! Double subscript.`` when a calculation display
  references an undefined variable with two or more underscores (e.g.
  ``eta_II_DL``): the display falls back to the raw name, which MathJax
  only flags in red but LaTeX rejects outright. ``to_numeric()`` now
  renders such names as escaped literal code (``\mathtt{eta\_II\_DL}``),
  and the PDF export applies the same rewrite to math in already-saved
  notebooks via the new ``fix_double_subscripts()``. Single-subscript
  names like ``T_1`` are unchanged.
- Fix the default ``Quantity`` print format raising ``ValueError:
  Precision not allowed in integer format specifier`` for integer
  magnitudes (e.g. ``Quantity(3, "m")`` or a NumPy integer). The default
  format is now ``.5g~P`` instead of ``.5~P``; the only visible difference
  is that whole-number floats print without a trailing ``.0`` (``3 m``
  rather than ``3.0 m``). The format is now set via
  ``ureg.formatter.default_format`` on pint >= 0.24 (falling back to
  ``ureg.default_format`` on older pint), silencing pint's deprecation
  warning.
- Fix ``export_html()``/``export_pdf()`` invoking a bare ``jupyter`` looked
  up on ``PATH`` to run ``nbconvert``, which could silently resolve to an
  unrelated Python environment's ``jupyter`` launcher (e.g. a different
  venv earlier on ``PATH``) that doesn't have ``nbconvert`` installed at
  all -- even though the environment actually running kilojoule does. Both
  now invoke ``sys.executable -m nbconvert`` instead, guaranteeing
  ``nbconvert`` runs in the same environment kilojoule itself is running
  in. Also add ``nbconvert``, previously an undeclared dependency, to
  kilojoule's own dependency list so ``pip install kilojoule`` is
  sufficient on its own.
- ``export_html()``/``export_pdf()`` now repair a notebook whose saved cell
  outputs are invalid per the nbformat schema before handing it to
  ``nbconvert`` -- specifically a mimetype (e.g. ``image/png``) duplicated
  as a stray top-level key alongside the correctly-nested ``data`` entry,
  which some notebook front-ends/extensions have been observed to write on
  save. Previously this made ``nbconvert`` log ``Notebook JSON is invalid:
  Additional properties are not allowed`` for the whole notebook. The fix
  operates on a temporary copy -- written only when repair is actually
  needed -- via the new ``kilojoule.export.sanitize_notebook_outputs()``.
- Add ``kilojoule.export.export_pdf()``, an in-notebook counterpart to
  ``export_html()`` (same calling convention: auto-detects the notebook via
  ``get_notebook_path()``, takes ``show_code``/``capture_output``/``preview``/
  ``filename``, and supports the CoCalc-only iframe ``preview``). It exports
  via ``nbconvert --to latex`` + ``xelatex`` rather than ``--to pdf``
  directly, working around two problems that break kilojoule notebooks
  under plain ``nbconvert --to pdf``: ``\cancel{}`` terms failing to
  compile (nbconvert's LaTeX template doesn't load the ``cancel`` package)
  and ``Summary()`` state tables flattening into a list of numbers instead
  of a table (pandoc drops the raw HTML ``<table>`` markup ``Summary()``
  emits under the ``text/markdown`` mimetype). The fix logic is shared
  with (but duplicated from, for dependency-isolation reasons -- see
  ``kilojoule/_pdf_export.py``) the standalone
  ``tools/pdf_export/export_notebook_to_pdf.py`` script, which remains the
  right tool for headless/from-scratch batch conversion. Requires
  ``xelatex`` (MiKTeX or TeX Live) on ``PATH``.

Version 0.5.10
==============
- Rename ``kilojoule.schemdraw.thermo.Pisotn`` to ``Piston`` (fixing the
  typo); ``Pisotn`` is kept as a deprecated alias for backward compatibility
- Fix ``QuantityTable.fix()`` abandoning every remaining unknown property
  after successfully resolving the first one, instead of continuing through
  the rest (a loop-exit flag was set but never reset between properties)
- Fix real-fluid property lookups at a substance's critical point
  spuriously raising CoolProp's "numerical critical point" error -- a
  ``T_critical`` value that round-trips through ``degC`` and back to ``K``
  can drift by ~1e-14 K, just enough to push an exactly-at-the-critical-
  point query into CoolProp's strict rejection zone; retry once with the
  temperature nudged fractionally below the critical point before giving up
- Fix ``%%showcalc --repeat-for "var in expr"`` raising ``SyntaxError`` for
  any expression not already padded with extra whitespace (it isolated
  ``var``/``expr`` with blind character-index slicing instead of
  ``str.split(" in ", 1)`` + ``.strip()``)
- Fix ``kilojoule.schemdraw.thermo.Pipe`` raising ``AttributeError:
  _cparams not defined in Element`` -- ported to the current schemdraw
  ``self.params`` API, replacing the removed internal ``_cparams``/
  ``_buildparams()`` mechanism it was written against
- Restore ``kilojoule.templates.default`` and ``kilojoule.templates.kSI_K``,
  removed earlier in this cycle as apparently-unused; over a thousand
  course notebooks outside this repo import them directly
- Raise a clear ``MissingDataFileError`` (a ``FileNotFoundError`` subclass)
  from ``kilojoule.tables.Cengel``/``kilojoule.tables.Bergman`` when a
  requested property-table CSV isn't present locally, instead of a bare
  ``FileNotFoundError`` from inside pandas followed by a confusing cascade
  of ``NameError``\\ s downstream. These Cengel & Boles / Bergman & Incropera
  data tables are copyrighted textbook content and are intentionally not
  distributed with the package -- each user must obtain and place them
  locally themselves
- ``kilojoule.export.export_html()`` (and every notebook's boilerplate
  Canvas-export cell) previously raised a bare ``KeyError:
  'COCALC_JUPYTER_FILENAME'`` outside of CoCalc. Added
  ``get_notebook_path()``, which detects CoCalc via that environment
  variable, falls back to ``ipynbname`` (now a core dependency) to find the
  notebook path in a local Jupyter Notebook/JupyterLab session, and raises
  a clear ``RuntimeError`` -- with an explicit ``filename=`` override
  suggested -- if neither applies (e.g. running under a headless executor
  like ``nbconvert --execute`` or ``papermill``, which has no live Jupyter
  server to query). ``export_html()`` also now accepts ``filename=`` directly,
  and its ``preview=`` option (which links to a CoCalc-specific URL) raises
  a clear error rather than an unrelated ``KeyError`` if used outside CoCalc.
- Migrate packaging to ``pyproject.toml`` (PEP 621) with ``setuptools-scm``
  for git-tag-based versioning; remove ``setup.py`` and the vendored
  ``versioneer.py``
- Fix ``kilojoule.display`` and ``kilojoule.magics`` raising ``NameError``
  on import outside an active IPython/Jupyter kernel (bare ``get_ipython()``
  call with no import)
- Fix ``kilojoule.solve`` raising ``ImportError`` on import (referenced a
  nonexistent ``units`` name instead of ``ureg``)
- Remove ``kilojoule.chemical`` and ``kilojoule.transport``, unfinished
  modules that were not importable and not reachable from anywhere else in
  the package
- Remove ``kilojoule.solve``, an earlier draft of ``kilojoule.display``
  (same ``FormatCalculation``/``Quantities``/``Summary`` surface) that was
  never imported from anywhere in the package and, despite the prior
  ``ImportError`` fix above, still referenced several names
  (``__variable_latex_subs__``, ``pre_sympy_latex_substitutions``,
  ``multiplication_symbol``) that only exist in ``kilojoule.display``
- Add a real pytest suite (import smoke tests across every submodule, basic
  unit-registry checks) and a GitHub Actions workflow that runs it on every
  push/PR; gate the PyPI publish workflow on the tests passing first
- Fix the Sphinx docs build, which pointed ``sys.path``/``sphinx-apidoc`` at
  a nonexistent ``src/`` layout
- Add the missing ``ipython`` runtime dependency; drop the unused
  ``ipynbname`` dependency; move ``jupyter-resource-usage`` to an optional
  ``jupyter`` extra
- Rework the PyPI publish workflow to use Trusted Publishing (OIDC) instead
  of a stored API token, with separate ``pypi``/``testpypi`` GitHub
  environments and a manually-triggerable TestPyPI publish job; the
  previous workflow published (if triggered) to real PyPI regardless of
  its "staging"/"(test)" naming, since nothing in it actually pointed at
  TestPyPI. Also set ``setuptools_scm``'s ``local_scheme`` to
  ``no-local-version`` -- the default scheme's ``+g<hash>`` suffix on
  untagged commits is a PEP 440 local version identifier, which PyPI and
  TestPyPI both reject outright

Version 0.2.9
==============
- Shorten display for equation progressions without math operations
- Refactor template files

Version 0.2.8
==============
- Update template to import magics

Version 0.2.7
==============
- Add IPython Magics interface for Calculations()

  - cell magic: ``%%showcalc``
  - line magic: ``%showcalc``

Version 0.2.6
==============
- Bug fixes

Version 0.2.5
==============
- Bug fixes

Version 0.2.4
==============
- Refactor display library

  - uses Abstract Syntax Tree (AST) from the core library for parsing

Version 0.2.0
==============
- Updated syntax

  - display functions no longer require an explicit namespace to be
    specified, i.e. ``Calculations()`` instead of ``Calculations(locals())``

- Bug fixes

  - Corrections to ``states.fix()`` for edge cases
  - LaTeX formatting fixed for some variable names

- Transport properties

  - transport properties available for air and water to match the appendix
    of Bergman, Lavine, Incropera, and Dewitt

Version 0.1.0
==============
- Initial release on PyPI
