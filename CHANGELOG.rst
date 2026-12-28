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
  and solves differential equations and integrals (docs/solver.md), and an
  optimizer, which picks the best values for a design, with targets and
  trade-offs (docs/optimizer.md). Both work in plain Python too.
- Uncertainty carried through a calculation, from the digits a value is
  typed with and from what property sources report (docs/uncertainty.md).
- Matrices and vectors with units, index notation, and gradient,
  divergence, curl and Laplacian (docs/matrices.md).
- Loops, ``if`` statements, limits and unit conversions shown as they'd be
  written on paper, and terms struck through with ``cancel(x)``.
- Full names for every table column, with symbols and aliases a course can
  set (``kj.nomenclature``, docs/nomenclature.md).

**Formulas and properties**

- A library of 544 formulas in heat transfer, fluid mechanics,
  thermodynamics and mass transfer, each with its source and range, most
  with a figure (``kj.formulas``, docs/formulas.md).
- 158 solids and 62 real surfaces (``kilojoule.solid``), diffusion
  coefficients of gases (``kj.diffusion``), and surface tension in
  ``realfluid``.
- A table of processes beside the states, mixtures, reactions and chemical
  equilibrium.
- Conduction on a grid (``kj.conduction.Grid``) and radiation in an
  enclosure (``kj.radiation.Enclosure``).
- ``kj.Sources()`` lists the sources a solution used.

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
- Course files handed out with git, and updated by students with
  ``kilojoule course update`` (docs/course-files.md).

**Docs.** An install page, a first notebook, guides to the core of
kiloJoule, walkthroughs, and a reference written by hand.

The rest of this section lists every change.

- The docs have a tour of the VS Code extension: five of its views, each in
  use beside a notebook, to step through (docs/vscode-tour.md).
- Fixed: a copy of a cell that the solver or the optimizer had solved
  used the first cell's equations and limits along with its own. A copied
  search stopped with "more equations than unknowns" or "the objective
  has a value", and a copied system with an equation changed could give
  the first cell's value for one unknown and a wrong one for another. A
  cell that declares its unknowns or design variables again now uses its
  own equations and limits, and the first cell's output stays as it was
  (docs/solver.md, "Solving again in another cell"). A search warns about
  a value it uses that an earlier search worked out from the same design
  variable.
- Every public function has type hints, so an editor can say what each
  argument takes and what comes back. They were checked against the
  values the test suite passes, which corrected some of the earlier ones:
  ``Unknown()`` and ``Variable()`` can also give a plain symbol, and a
  view factor's polygons can be quantities.
- Fixed: ``plot_isobar``, ``plot_isotherm`` and the diagrams' other
  constant-property lines drew a straight segment from their end back to
  the saturation dome, and drew the parts of the line twice.
- Fixed: a humid-air lookup given a plain number stopped with ``'float'
  object has no attribute 'to'``. The number is now read in the unit
  system's units, as ``realfluid`` and ``idealgas`` read it:
  ``humid_air.h(T=25, rel_hum=0.5)`` is at 25 °C in a °C system.
- A new style, ``styles.uncertain_digits``, sets back the digits past a
  value's last certain one when ``display.significant_figures`` is a
  number: 442.46 W ± 100 W with all but its 4 in gray. It's none by
  default (docs/uncertainty.md, "More figures than are certain").
- Uncertainty is carried through matrices and calculus too. ``kj.matrix``
  and ``kj.vector`` keep each element's uncertainty and what the elements
  share; ``@``, ``kj.inv``, ``kj.det``, ``kj.dot``, ``kj.cross``, index
  notation and a matrix equation the solver solves carry it. A function
  of a ``kj.Variable`` has it at a point (``kj.at``), in its derivative
  (``kj.d``, ``kj.grad`` and the other operators) and in its integral
  (``kj.Integral``), the point's or a limit's own included; so does a
  function a formula gives. A function the solver finds from a
  differential equation has the uncertainty of its equations' values, by
  solving again with each raised and lowered
  (docs/uncertainty.md, "Functions, derivatives and integrals" on).
- Fixed: ``@`` and ``kj.dot`` on arrays with an uncertainty used the rule
  of an element-by-element product: a matrix times a vector stopped with
  a ``ValueError``, a matrix times a matrix had a wrong uncertainty, and
  a vector's dot product had one for each element.
- Nomenclature (``kj.nomenclature``, docs/nomenclature.md): every table
  column has a full name (``temperature``, ``specific_enthalpy``,
  ``mass_flow_rate``), and a nomenclature gives each full name its
  symbol. ``%%kilojoule`` shows ``density[1]`` as ρ₁; ``kj.rho`` is
  ``kj.density``; ``water.rho(T=...)`` is
  ``water.density(temperature=...)``. A course changes symbols under
  ``[nomenclature]`` in its ``kilojoule.toml``, in a profile, or with
  ``kj.setup(nomenclature=...)``; an entry can carry LaTeX of its own,
  and aliases (``pressure = ["p", "P", "pres"]``), each one more name
  for the column, the property and the keyword, shown as the symbol.
  ``kj.nomenclature.alias(pres="pressure")`` adds one from a notebook.
  A property lookup written with the full name is shown named over its
  substance, then as its symbol with the values.
  **Changed:** ``k``, ``gamma`` and ``epsilon`` are symbols of the
  nomenclature, no longer defaults of ``kj.aliases``; a property
  class's short names are found when used, so ``Properties.h`` on the
  class no longer exists; the humid-air table has one φ column
  (``phi`` is ``rel_hum`` there); the ``volume`` column is ``Vol``;
  ``kj.setup("fluids")`` shows ``Vel`` as V and ``Vol`` as a script V.
- Uncertainty is carried through calculations (docs/uncertainty.md). A
  value is the plain number it was, with its uncertainty beside it, so
  every result is the same number as before. A number typed with a
  decimal point in ``Quantity(...)`` is uncertain in its last digit
  (``2.5`` is ±0.1, ``2.50`` ±0.01, ``300.`` ±1), and one typed without
  (``300``, ``1e-3``) is exact; ``uncertainty=``, ``exact=True``,
  ``"2.5 ± 0.1 m"`` and ``x.plus_minus(u)`` say otherwise. Arithmetic and
  conversions carry it by the first-order rules, and numpy's functions,
  the special functions, property lookups, formulas and the solver by
  sequential perturbation; ``kj.propagate`` does the same for a function
  of your own. A property value has the uncertainty its source reports
  (about 1,000 figures from the papers behind CoolProp's fluids and the
  solids', liquids' and gases' sources), or kiloJoule's estimate where
  the source states none, which ``kj.Sources()`` lists under "Estimated
  uncertainties". ``x.uncertainty``, ``x.relative_uncertainty``,
  ``x.is_exact``, ``x.exact()`` and ``x.uncertainty_budget()`` read it.
  **What a notebook shows changes:** ``display.significant_figures`` is
  now ``"auto"``, which shows a value with an uncertainty to its last
  certain digit (an exact value still has 5 figures), so results
  calculated from numbers typed with few digits have fewer digits than
  before: ``Quantity(0.5, "m")*Quantity(2.50, "m")`` is 1.3 m², not
  1.25 m². ``display.significant_figures = 5`` shows every value as
  before, and ``uncertainty.typed = "exact"`` in a profile gives typed
  numbers no uncertainty. New settings: ``display.uncertainty``
  (``"none"``, ``"results"``, ``"all"``), ``display.uncertainty_form``
  (``"absolute"``, ``"relative"``), ``display.uncertainty_digits``,
  ``uncertainty.track``, ``uncertainty.typed``,
  ``uncertainty.properties``, and the style ``styles.uncertainty`` (gray
  and small; a style can now have a ``size``). New markers:
  ``#[uncertainty=results]``, ``#[uncertainty=relative]`` and
  ``#[sigfigs=4]``. ``x.plus_minus(u)`` now gives a quantity whose number
  is a plain ``float``, not Pint's ``Measurement``.
- The cell magic is renamed: ``%%showcalc`` is now ``%%kilojoule``, and
  ``%%kj`` is a short form that does the same thing. The cell does more
  than show a calculation (a name with no value is an unknown, ``==``
  states an equation, ``--solve`` solves), and the new name says which
  package reads it. ``%%showcalc`` and the line magic ``%showcalc`` still
  work until kiloJoule 1.0 and warn each time they run.
  ``kilojoule migrate --write notebook.ipynb`` renames them
  (rule ``kilojoule-magic``). The entries below are written with the new
  name.
- New guides for the core of kiloJoule, which had none: the
  ``%%kilojoule`` cell itself with its flags and markers in one place
  (docs/calculations.md), units and quantities (docs/units.md),
  ``kj.setup()`` and every setting (docs/setup.md), how a name becomes a
  symbol (docs/names.md), property diagrams, humid air, and exporting.
  The sections on shown equations, checked equations, equation labels,
  raw LaTeX and text with values moved out of the rubrics guide into
  docs/equations.md. The examples in these pages are run by
  ``tools/build_guides.py``, which writes what each gives into the page,
  so a guide shows what kiloJoule shows.
- The docs' dark theme: table headings, inline code and links in the white
  panel under an example are readable. The headings and code were dark
  text on a dark box, which looked like math that hadn't been drawn.
- A formula set's docs can be split into a page for each topic:
  ``[[pages]]`` and ``[[page_rules]]`` in its ``set.toml`` list the pages
  and say which page a formula goes on, by its ID or by what it applies
  to (docs/formulas.md, "Pages by topic"). ``heat_transfer``, whose one
  page of 327 formulas was 3.9 MB, has twelve: steady conduction, fins,
  conduction in two and three dimensions, transient conduction,
  convection basics, external, internal and free convection, boiling and
  condensation, heat exchangers, radiation, and heat pipes and
  thermoelectric modules. ``fluids`` (125 formulas) has eight: basic
  relations and dimensionless groups, statics, pipes and ducts, pumps,
  turbines and flow meters, external flow, open channels, compressible
  flow, and two-phase flow and porous media. A formula's ``docs_url``, search results and
  the editor's views link to the page it's on;
  ``FormulaSet.page_of(formula)`` says which. The docs build now
  resolves the links to a formula's section and its figures, which were
  about 3,200 warnings.
- A reference written by hand, in place of the page sphinx-apidoc made
  for every module: docs/reference has twelve pages, grouped by what a
  notebook does (setup and settings, calculations, quantities, the
  tables, properties, reactions, solving and optimizing, matrices,
  formulas and sources, conduction and radiation, figures, and
  exporting and teaching). Each lists its names in a table with a link
  to the guide, then shows each one's signature and docstring. Names
  that had no entry before are there (``kj.setup``, ``kj.params``,
  ``kj.solve``, ``kj.minimize``, ``kj.Sources``, ``kj.matrix``), and the
  internal and deprecated modules no longer are.
  tests/test_reference.py fails when a page names something that's
  gone, or when a name on ``kj`` isn't on any page.
- The docstrings of what the reference shows, 376 functions, classes
  and members, are written for whoever uses kiloJoule, in one style:
  what the call does, each argument in the signature's order, what it
  returns and what it raises. Their signatures have type hints, which
  ``help()``, ``?`` in a notebook and an editor's tooltip show, and the
  reference lists each argument's type with its description. A default
  is no longer repeated in the text, and notes for whoever works on the
  code (which helper does it, which decision of the roadmap it follows)
  moved to comments. No call behaves differently.
  tests/test_reference.py keeps it so.
- Two pages to start from: docs/install.md (installing with uv, pip or
  conda, the notebook programs, what each optional feature needs, and
  what to do when it goes wrong) and docs/first-notebook.md, which works
  one small problem from an empty notebook to a finished one.
- Renamed with it, none of them in a release before:
  ``Formula.code(style="kilojoule")`` (was ``"showcalc"``), a snippet's
  ``magic`` (was ``showcalc``), and the VS Code setting
  ``kilojoule.insert.magic`` (was ``kilojoule.insert.showcalc``).
- ``kj.`` holds kiloJoule's own names only. ``kj.np``, ``kj.plt``,
  ``kj.scipy`` and ``kj.Image`` are removed: they were numpy,
  matplotlib, scipy and IPython's ``Image`` under kiloJoule's name, and
  a notebook imports them itself (``import numpy as np``, ``import
  matplotlib.pyplot as plt``, ``from IPython.display import Image``).
  ``kilojoule migrate`` adds the ``Image`` import where an
  older notebook uses it, as it does the other two. ``dir(kj)``, and so
  ``kj.`` + Tab in Jupyter, no longer lists the modules behind the API
  (``kj.display``, ``kj.organization``, ``kj.common`` and the like),
  which import as before, and it lists ``kj.conduction``,
  ``kj.radiation``, ``kj.reactions``, ``kj.equilibrium``,
  ``kj.problems`` and ``kj.figures`` before their first use.
- One command, ``kilojoule``, for everything kiloJoule does from a
  terminal: ``kilojoule course update``, ``kilojoule homework export
  NOTEBOOK``, ``kilojoule assignments build FOLDER``. ``kilojoule``
  alone lists the commands, and ``--help`` after one says what it
  takes. ``python -m kilojoule ...`` is the same command, for a Python
  whose programs aren't on the path. Each command was a module's
  before (``python -m kilojoule.course update``): those forms still
  work, and the docs, help and messages now use the one command.
  ``kilojoule course update --help`` shows its help, where it took
  ``--help`` for a folder. See docs/command-line.md.
- Deprecated: two of the cell magic's flags, removed in kiloJoule 1.0.
  Both still work and warn each time the cell runs, and neither is in the
  magic's help any more. ``%%kilojoule --comments`` (``-c``) showed the
  cell's comments as text. Write the text as a string instead, ``"..."``
  on a line of its own or a triple-quoted string for several lines: it is
  shown the same way with no flag. ``--no-comments`` (``-C``), which
  changed nothing, goes with it. ``%%kilojoule --passes N`` set how many
  passes of every loop in the cell are shown. A loop written in the cell
  says so itself, with ``#[passes=N]`` at the end of its ``for`` or
  ``while`` line. ``kilojoule migrate --write notebook.ipynb``
  rewrites both (rules ``comments-flag`` and ``passes-flag``): each
  comment the flag showed becomes a string, a raw one if it has a
  backslash, and each loop that took its number from the flag gets the
  marker. See docs/migrating.md.
- The solver shows the steps of a solution with calculus in it, written
  with the notebook's names. A differential equation solved
  symbolically is reported with how it's solved (each integration, the
  separated variables, or the characteristic equation and its roots),
  its general solution, each condition with that put in, the constants,
  and the solution with them, before the closed form with the numbers.
  A line whose right side is ``kj.Integral(f, (t, a, b))`` shows the
  antiderivative between the limits, what that comes to, and that with
  the values. An equation with an integral that the solver solves has
  the integral's steps and, where sympy finds it, the unknown's
  expression. Steps that can't be written, or don't give the solver's
  result, are left out, and ``solver.steps`` turns them all off. See
  docs/solver.md.
- A second way to show what the solver found. With
  ``kj.setup(..., solver={"solved_lines": "in report"})`` a line with
  unknowns keeps its symbolic form where it is, and the solution is
  written out after the note on what was solved: each unknown alone, as
  an expression of the names its equations use, then with their values,
  then its value, as in ``T_2 = h/c_p + T_1 = ... = 399.5 K``. Unknowns
  solved numerically, and groups too large to write out, get their
  values and their equations drawn with them. Once a line's unknowns
  are solved it loses their ``?`` marks where it is, or gains check
  marks with ``styles.mark_resolved``. The optimizer's lines follow its
  report the same way. The default, ``"in place"``, is as before.
  See docs/solver.md.
- The default styles by role are now small marks in place of colored
  boxes. An unknown is gray with a raised orange dot ahead of it (was
  red and underlined), a design variable gray with a small blue diamond
  ahead of it (was a purple box), and an emphasized line has a black
  double underline (was blue). A mark ahead of a symbol leaves the
  line's height and its parentheses as they are. The two colors are
  written as ``\color{#E07A2F}``, which LaTeX can't read:
  ``kj.export_pdf()``, worksheets, keys and rubrics rewrite it, and
  plain ``jupyter nbconvert --to pdf`` stops on it. A value the
  solver found is no longer shaded lime: it looks like any other value,
  as does a design variable once the optimizer has picked its value.
  ``kj.setup(..., styles={"mark_resolved": True})`` marks them, with a
  check under a solved value and a filled diamond under an optimized
  one. To keep an old look, set it, for example
  ``styles={"unknown": {"color": "red", "decoration": "underline"}}``.
  See docs/styles.md.
- A name declared unknown is shown as a value still to find:
  ``T_s = kj.Unknown("degC")`` reads as the name, with the unknown's
  mark, equal to a ``?`` in its units (it read *unknown [°C]*), and an
  unknown function as ``?(t)``. Where a cell's values are listed, an
  unknown's name has the mark and its value is the ``?``, in place of
  the word *unknown*. The ``?`` is plain, in a placeholder (``x = ...``)
  too: the name carries the ``unknown`` style. A design variable's
  value is ``??`` (its line read *design variable [mm]*).
- A style's mark can have its own color and position:
  ``kj.Style("gray", mark="filled circle", mark_color="#E07A2F",
  mark_position="ahead")``. A mark is ``"below"`` the symbol unless the
  style says ``"ahead"``. A color can be any ``"#RRGGBB"`` as well as a
  name.
- A style can have a ``mark``, a small symbol under the name:
  ``kj.Style(mark="?")``, with ``check``, ``circle``, ``filled circle``,
  ``diamond``, ``filled diamond``, ``square``, ``filled square``,
  ``triangle`` and ``star``. Each was checked in KaTeX, MathJax 2 and 3,
  pdfLaTeX, XeLaTeX and LuaLaTeX.
- A new style role, ``optimized``: a design variable the optimizer has
  picked a value for. It had the ``design`` style before.
- Known limit, now documented: the ``shaded`` decoration isn't drawn in
  an HTML page exported by nbconvert, whose MathJax 2 has no
  ``\colorbox``. No default style uses it any more.
- Figures for the formulas that had none: 486 of the library's 544
  formulas now show one, where 116 did. The 101 new drawings are made
  with ``kj.figures``, in the course figure style, by
  ``tools/build_formula_figures.py``: fluid statics, Bernoulli and flow
  meters, pipe systems, drag, open channels, compressible flow and
  turbomachines; cycles, exergy, real gases, phase diagrams and moist
  air; cavities, heat exchangers, tube banks, boiling and condensation,
  radiation exchange, lumped bodies, fin arrays and the sun's angles;
  and the first figures of the mass transfer set. The formulas still
  without one are definitions of dimensionless groups and property
  relations with nothing to draw.
- The library's 34 older figures, written by hand, are redrawn in the
  same style, so one tool now draws every figure of the library. As
  before, a surface at the higher of two temperatures, or surface i of
  a view factor, is in red and the other in blue; each is also named
  beside it.
- A figure can have a small copy for search tables: a PNG of the same
  name in a ``thumbnails`` folder beside it is what a search result's
  table shows in its place, so a notebook that searches the library
  stays small. ``Figure.thumbnail_path`` is the file a thumbnail holds.
  The drawn figures each have one; a figure without one is its own
  thumbnail, as before.
- More view factors in the formula library, each checked against
  numerical integration:

  - ``view_factor_rectangles``: two rectangles of any sizes and at any
    positions in parallel or perpendicular planes (Ehlert and Smith 1993);
  - ``view_factor_cylinder`` and ``view_factor_concentric_cylinders``:
    every pair of surfaces inside a cylinder, and in the gap between
    two concentric cylinders of finite length (inner, outer and the
    annular ends);
  - ``view_factor_sphere``: a sphere to a coaxial disk or to a rectangle;
  - ``view_factor_element``: a small surface to a rectangle, a disk or
    a sphere, which is also the irradiation it receives from them;
  - ``view_factor_2d`` has two more geometries: plates of any widths
    with a common edge at any angle, and offset parallel plates;
  - ``crossed_strings``: Hottel's method for any two long surfaces;
  - ``cavity_view_factor`` and ``cavity_apparent_emissivity``: a
    cavity's view factor to itself and the emissivity its opening
    appears to have.
- ``kj.radiation.view_factor(i, j)`` finds the view factor between two
  flat polygons anywhere in space, each given by its corners, by
  contour integration; ``kj.radiation.rectangle`` and
  ``kj.radiation.area`` go with it. Nothing is taken to be in the way.
  See docs/radiation.md.
- Two more liquids open through ``kj.realfluid.Properties``: ``"sodium"``
  (371 K to 1500 K, from Fink and Leibowitz's Argonne report) and
  ``"solar salt"``, the 60/40 sodium and potassium nitrate salt of
  solar power towers (300 to 600 degrees C, from Zavoico's Sandia design
  basis), each with density, specific heat, thermal conductivity and
  viscosity.
- ``standard_atmosphere_temperature`` and
  ``standard_atmosphere_pressure``: the U.S. Standard Atmosphere, 1976,
  to 47 km.
- Thermodynamics, 47 formulas:

  - ideal-gas processes: ``isentropic_temperature``,
    ``isentropic_pressure``, ``ideal_gas_specific_heat``,
    ``steady_flow_compression_work``, ``nozzle_exit_velocity``;
  - cycles: ``otto_efficiency``, ``diesel_efficiency``,
    ``dual_cycle_efficiency``, ``brayton_efficiency`` (simple and
    regenerative), ``brayton_optimum_pressure_ratio``,
    ``mean_effective_pressure``, ``compression_ratio``,
    ``thermal_efficiency``, ``coefficient_of_performance``,
    ``back_work_ratio``, ``jet_thrust``, ``propulsive_efficiency``;
  - exergy: ``closed_system_exergy``, ``flow_exergy``,
    ``ideal_gas_flow_exergy``, ``heat_exergy``, ``exergy_destruction``,
    ``second_law_efficiency``, ``entropy_generation_heat_transfer``;
  - property relations and equations of state: ``clapeyron``,
    ``clausius_clapeyron``, ``joule_thomson_coefficient``,
    ``specific_heat_difference``, ``van_der_waals``, ``redlich_kwong``,
    ``soave_redlich_kwong``, ``peng_robinson``,
    ``compressibility_factor``, ``pitzer_virial``, ``gibbs_phase_rule``;
  - moist air: ``humidity_ratio``, ``relative_humidity``,
    ``moist_air_enthalpy``, ``moist_air_specific_volume``,
    ``adiabatic_saturation``, ``adiabatic_mixing``, and cooling towers
    by the effectiveness method (``cooling_tower_heat_rate``,
    ``cooling_tower_capacity_ratio``);
  - combustion and fuel cells: ``stoichiometric_air_fuel_ratio``,
    ``equivalence_ratio``, ``lower_heating_value``,
    ``reversible_cell_voltage``.
- Fluid mechanics, 81 formulas, which take the ``fluids`` set from
  friction factors to a whole first course:

  - statics: ``hydrostatic_pressure``, ``manometer_pressure_difference``,
    ``hydrostatic_force``, ``center_of_pressure``, ``buoyant_force``,
    ``metacentric_height``, liquids in accelerating and rotating tanks,
    ``capillary_rise`` and ``young_laplace``;
  - ``bernoulli``, ``pitot_tube``, ``torricelli``, orifice, nozzle and
    venturi meters (``obstruction_flow_meter``,
    ``discharge_coefficient``);
  - pipe systems: ``mechanical_energy_balance``, ``head_loss``,
    ``minor_loss``, sudden expansions and contractions,
    ``equivalent_length``, ``pump_power``, ``pump_affinity_laws``,
    ``pump_specific_speed``, ``npsh_available``, ``hazen_williams``,
    ``churchill_friction_factor`` (all regimes in one expression),
    ``water_hammer`` and ``pressure_wave_speed``;
  - exact laminar flows: ``hagen_poiseuille``, ``plane_poiseuille``,
    ``annulus_poiseuille``, ``couette_shear_stress``,
    ``falling_film_thickness``;
  - drag and lift: ``sphere_drag_coefficient``,
    ``cylinder_drag_coefficient``, ``bluff_body_drag_coefficient``,
    ``terminal_velocity``, ``stokes_settling_velocity``,
    ``lift_coefficient``, ``airfoil_lift_coefficient``,
    ``induced_drag_coefficient``, ``cylinder_vortex_shedding``,
    ``rough_plate_friction``, ``jet_force_on_vane``;
  - open channels: ``manning``, ``hydraulic_radius``,
    ``critical_depth``, ``specific_energy``, ``hydraulic_jump`` and its
    head loss, ``weir_flow_rate``, ``sluice_gate_flow_rate``;
  - compressible flow, in place of the gas tables: ``speed_of_sound``,
    ``isentropic_flow_ratio``, ``area_mach_ratio`` and its two
    inverses, ``choked_mass_flow``, ``critical_pressure_ratio``,
    ``normal_shock``, ``oblique_shock_deflection``,
    ``prandtl_meyer_angle``, ``fanno_length``,
    ``rayleigh_stagnation_temperature``;
  - porous media and turbomachines: ``darcy_law``, ``ergun``,
    ``kozeny_carman``, ``minimum_fluidization_velocity``,
    ``euler_turbomachine_head``, ``wind_turbine_power``;
  - the Froude, Weber, Mach, Strouhal, Knudsen, capillary, cavitation,
    Archimedes and Ohnesorge numbers and the pressure coefficient.
- Heat exchangers, two-phase flow, electronics cooling and solar
  radiation, 37 formulas:

  - compact surfaces: offset strip fins (Manglik and Bergles:
    ``offset_strip_fin_colburn``, ``offset_strip_fin_friction``,
    ``offset_strip_fin_hydraulic_diameter``), louvered fins
    (``louvered_fin_colburn``, Chang and Wang) and banks of high-fin
    tubes (``briggs_young``); ``schmidt_fin_efficiency`` for annular
    fins and plate fins around tubes; ``regenerator_effectiveness``;
  - flow boiling by Chen, Gungor and Winterton, Liu and Winterton and
    Shah (``chen_flow_boiling``, ``gungor_winterton``,
    ``liu_winterton``, ``shah_flow_boiling`` with
    ``shah_boiling_parameter``), and ``shah_condensation``;
  - ``void_fraction`` (homogeneous, Zivi, Lockhart-Martinelli, Thom,
    Baroczy), ``homogeneous_density`` and ``mcadams_viscosity``;
    two-phase pressure drop by Friedel and by Müller-Steinhagen and
    Heck (``friedel_multiplier``, ``muller_steinhagen_heck``) and
    Chisholm's constants (``lockhart_martinelli_parameter``);
  - ``critical_heat_flux_body``: the peak heat flux on plates,
    cylinders and spheres by their size (Lienhard and Dhir);
  - ``teertstra_heat_sink`` for the channels of a plate-fin heat sink,
    and a joint's ``contact_conductance``, ``gap_conductance`` and
    ``asperity_slope``;
  - sun angles and time (``solar_declination``, ``equation_of_time``,
    ``solar_time``, ``solar_hour_angle``, ``solar_zenith_angle``,
    ``solar_incidence_angle``, ``day_length``,
    ``extraterrestrial_irradiance``), ``sky_temperature``,
    ``tilted_surface_irradiance`` and flat-plate collectors
    (``collector_heat_removal_factor``, ``collector_useful_gain``,
    ``collector_efficiency``).
- Conduction topics new to the formula library, 33 formulas:

  - melting and freezing: ``stefan_number``, the exact Stefan and
    Neumann solutions (``stefan_growth_constant``,
    ``neumann_growth_constant``, ``phase_change_front``,
    ``phase_change_temperature``, ``phase_change_surface_heat_flux``),
    checked against an enthalpy-method simulation, and
    ``quasi_steady_phase_change_time`` for a plane layer, a cylinder, a
    sphere (Plank's equation) and ice on a tube, with convection;
  - the bioheat equation: ``bioheat_perfusion_parameter``,
    ``bioheat_equilibrium_temperature``, ``bioheat_temperature`` and
    ``bioheat_surface_heat_flux``;
  - thermoelectric generators and coolers: the figure of merit, a
    module's current, power and heat rates, the best efficiency and
    coefficient of performance, and the largest temperature difference
    (``thermoelectric_...``);
  - effective conductivity of mixtures and porous solids:
    ``effective_conductivity_bounds``,
    ``maxwell_effective_conductivity`` (also the Hashin-Shtrikman
    bounds), ``bruggeman_effective_conductivity``, ``hamilton_crosser``
    and ``geometric_mean_conductivity``; and of films not much thicker
    than the carriers' mean free path, ``thin_film_conductivity``;
  - heat pipes: the capillary, sonic, entrainment and boiling limits,
    the merit number and effective length, and the porosity,
    permeability, pore radius and effective conductivity of screen and
    sintered wicks (``heat_pipe_...``, ``wick_...``,
    ``screen_wick_porosity``).
- ``conduction_shape_factor`` has ten more systems: a sphere and a disk
  near an insulated surface, two spheres, a buried disk, a cylinder off
  center between two planes, a cylinder in a triangular and in a
  hexagonal solid, confocal ellipses, and prolate and oblate spheroids.
  Its instructions say how close each approximate form is to the exact
  solution it was checked against.
- ``kj.figures`` draws course schematics and plots in one style: cut
  solids, fluids, heat, flow and radiation arrows, dimensions, labels
  that take quantities, tubes, resistances and plot axes, with their
  colors, line weights and type as named tokens. ``kj.figures.drawing()``
  is a schemdraw drawing in the same style, for circuits and for the
  cycle components of ``kilojoule.schemdraw.thermo``. See docs/figures.md.
- Cycle diagrams have the figure style by default: importing
  ``kilojoule.schemdraw`` makes it schemdraw's default (1.2 pt lines,
  12 pt Latin Modern). Settings made before the import are kept, and
  ``schemdraw.config()`` after it gives schemdraw's own look.
- The circle of a ``thermo.Pipe`` state label goes around its number
  again; with current schemdraw it was drawn small, across the number.
- ``thermo.Pipe`` follows its drawing's line weight, color and type
  (``d.config(lw=1, color="gray", fontsize=10)``), as the other
  components do; it was always 2 pt black with 14 pt labels.
- A gallery of the parts of a figure (``kj.gallery``): the solids,
  fluids, arrows, labels and dimensions of ``kj.figures``, the cycle
  components, and a few whole figures, each with its picture and code.
  The Figures view, in the VS Code extension (0.6.0) and the JupyterLab
  extension, shows them and inserts a figure in a new cell, or a part
  alone at the cursor. See docs/editor.md.
- In the VS Code extension, a formula's Docs link can open its page in
  a tab beside the notebook, not in the browser
  (``kilojoule.docs.inEditor``, in VS Code's settings).
- The VS Code extension's Homework view can be left out
  (``kilojoule.homework.show``, in VS Code's settings), for where
  there's nothing to check or turn in, such as an exam taken on a
  server.
- The JupyterLab extension has kiloJoule's own version, which
  ``jupyter labextension list`` shows.
- A Plots view in the VS Code and JupyterLab extensions: a fluid's
  property diagrams, the psychrometric chart, and a property of any
  substance or material against temperature, drawn in the view from
  what's typed, with the code that draws it in the notebook. See
  docs/editor.md.
- A Properties view in the VS Code and JupyterLab extensions: every
  fluid, ideal gas, liquid, solid and surface kiloJoule has properties
  for in one list, found by name, formula or CAS number; a state looked
  up in the view; and the line that loads the properties, or the lookup
  itself, inserted in the notebook. See docs/editor.md.
- A JupyterLab extension, which comes with kiloJoule: the VS Code
  extension's Formulas and Snippets views beside the notebook, in
  JupyterLab 4, Jupyter Notebook 7 and JupyterLite. It asks the
  notebook's own kernel, over a comm that ``kilojoule.editor.listen()``
  answers, so it shows that kernel's kiloJoule and needs nothing on the
  server. What it inserts has Tab stops, as in VS Code: Tab goes from
  one part to fill in to the next, and a part with a list of choices
  shows it. The Homework and Settings views are there too: a step runs
  beside the notebook's kernel, with its Python, and what it writes is
  shown under the list. See docs/jupyterlab.md.
- kiloJoule runs in a browser's Python (Pyodide, JupyterLite). ``pip
  install kilojoule`` there no longer asks for ``nbconvert`` and
  ``ipynbname``, which can't be installed in one, and the solver and the
  optimizer work without threads, with no time limit
  (``solver.time_limit``). ``tools/build_lite.py`` builds a site to try
  kiloJoule in, with four notebooks and no install cell, and
  ``tools/test_lite.py`` runs them in a browser. A workflow publishes
  the site with GitHub Pages on each release. Exporting, homework
  checks and course tools still need an installed Python. See
  docs/lite.md.
- The solver and the optimizer work in plain Python: a script, a
  function or an ordinary cell. ``kj.solve("x + y = L", "x - y = dL")``
  takes equations as text or as ``kj.Equation`` objects and gives the
  values by name; ``Equation(..., solve=True)`` keeps an equation for
  ``kj.solve()`` or a later ``%%kilojoule`` cell. ``kj.maximize``,
  ``kj.minimize``, ``kj.target`` and ``kj.tradeoff`` take the objective
  as text, with its equations and limits after it, or as a function of
  the design variables. See docs/solver.md and docs/optimizer.md.
- Fixed: ``Unknown('m', bounds=(None, 0))`` refused negative solutions.
  A ``None`` bound left the default one in place (a length, mass, time or
  pressure is positive); it is now no bound on that side, as documented.
- Fixed: running a solving cell again could leave its unknown unsolved,
  with "its sides' units don't match". An unknown declared in an earlier
  ``%%kilojoule`` cell, or given its units by an equation there, keeps
  its units, guess and bounds when a later cell solves it again.
- ``cancel(x)`` works in a calculation and a ``==`` statement, as well as
  on a ``#=`` line: the term is struck through, and the line runs without
  it, as 0 in a sum and 1 in a product, or with the value given in
  ``cancel(x, v)``. It's also a function in plain Python, ``kj.cancel``.
  A canceled base or exponent is left out too (``a*cancel(m)**2`` is
  ``a``); a ``#=`` line's substituted form had 0 for it. See
  docs/rubrics.md.
- A problem whose ``problem.toml`` says only ``kind = ["exam"]`` is built
  without answer checks for students, from the command line, VS Code, a
  course file or an assignment file. ``--checks find`` or ``checks:
  find`` adds them. See docs/assignments.md.
- Matrices and vectors (roadmap feature 25). ``kj.vector`` and
  ``kj.matrix`` make them with units, the same for every element or, as
  in a beam's stiffness matrix, each its own. ``%%kilojoule`` shows
  ``K @ d``, ``K.T``, ``kj.inv``, ``kj.det``, ``kj.norm``, ``kj.dot``,
  ``kj.cross`` and NumPy's equivalents in matrix notation, with vectors
  as columns; arrays on a line that calculates with matrices are shown
  that way too. The solver takes a matrix equation, ``K @ d == F``: an
  undefined ``d`` gets its size and units from the equation, and
  ``Unknown(units, size=n)`` declares one. New settings
  ``display.vectors`` (``"bold"``, ``"arrow"``) and
  ``display.index_start``. ``np.linalg.inv`` works on a quantity. See
  docs/matrices.md.
- Index (Einstein) notation: with ``i, j = kj.Index("i j")``,
  ``t[i] = sigma[i, j]*n[j]`` in a ``%%kilojoule`` cell sums over the
  repeated index, makes ``t``, and is shown as it's written.
  ``kj.kronecker`` and ``kj.levi_civita`` are the Kronecker delta and the
  permutation symbol, and ``kj.tensor`` makes an array of any number of
  dimensions. An equation such as ``K[i, j]*d[j] == F[i]`` is checked or
  solved, and ``#[expand]`` writes out each element's sum. See
  docs/matrices.md.
- Vector calculus: ``kj.grad``, ``kj.div``, ``kj.curl`` and
  ``kj.laplacian`` of a field in ``kj.Cartesian(x, y, z)``,
  ``kj.Cylindrical(r, theta, z)`` or ``kj.Spherical(r, theta, phi)``,
  shown with ∇ and, with ``#[expand]``, written out in the coordinates.
  ``kj.d(V[i])/kj.d(X[j])`` is a derivative in index notation. An
  equation in one coordinate is solved. See docs/matrices.md.
- ``kj.at`` takes a value for each of a field's variables, and arrays of
  them, for a plot.
- An expression of ``kj.Variable`` quantities is shown with its sum in
  parentheses before the units, ``(5 x² + 300) K``, and in a vector;
  a vector of them was shown as ``.5``.
- The derivative of an expression in °C is in K per unit; it was in °C,
  which couldn't be converted.
- An ``Unknown(...)``, ``Design(...)`` or ``kj.Variable(...)`` made in an
  ordinary cell can be solved for in a ``%%kilojoule`` cell. It was shown
  as an unknown, and nothing solved it. ``store_solutions`` skips a name
  that's still an unknown, with a warning, and ``check_solutions`` shows
  it as ``??``.
- The optimizer (roadmap feature 14, step 1). In a ``%%kilojoule`` cell,
  ``kj.maximize(expr)`` and ``kj.minimize(expr)`` choose the design
  variables (``Design(units, bounds=...)`` or ``values=[...]``) that make
  ``expr`` largest or smallest, through the equations of the cell and of
  earlier cells, within the limits (``x[2] >= 0.88`` statements) on
  them. Lists are tried in every combination; ranges get a grid, then
  Brent's method, L-BFGS-B, or SLSQP with limits. The design and every
  value solved on the way are written back, tagged with the call, as
  the solver's values are, and the lines that used them are drawn again.
  The report warns of an optimum at the end of a range, a limit that
  holds with equality, skipped points and ties. Runs whatever
  ``solver.enabled`` says; ``--no-solve`` skips it. New settings
  ``optimize.grid_points`` and ``optimize.max_combinations``. Outside
  ``%%kilojoule`` a call warns and changes nothing. See
  docs/optimizer.md.
- The optimizer's ``#[plot]`` and ``#[table]`` (roadmap feature 14, step
  2). On a ``kj.maximize``/``kj.minimize`` line, after the report: the
  objective against a design variable, a curve per listed value, the
  grid's points and the optimum marked and infeasible stretches shaded;
  and a table of the points evaluated, with the limit each one misses.
  Both go into the PDF export, which now takes figures from a
  ``%%kilojoule`` cell's Markdown output.
- ``kj.target(expr, value)`` (roadmap feature 14, step 3): the design
  that brings ``expr`` to ``value``, or as close as the ranges and lists
  allow. Over a range, the grid's crossings of the target are refined
  with Brent's method; a target met by more than one design, or along a
  curve over two ranges, is an error naming them. The report gives the
  miss in the target's units and the nearest result on the other side.
  ``tol=`` takes a fraction of the target or an amount in its units.
- ``front = kj.tradeoff(maximize=..., minimize=..., target=...)``
  (roadmap feature 14, step 4): the Pareto front between two goals or
  more, over lists by dropping the designs another beats on every goal,
  over ranges by the ε-constraint method (``points=``, default 11). Gives
  a ``kj.Front``: a column per design variable and goal, ``front["x"]``,
  ``front[0]``, ``to_pandas()``. Nothing is written back; the closing
  list says the design variables were explored. ``#[plot]`` draws the
  goals against each other, a panel per pair; ``#[table]`` marks each
  point on the front or dominated.
- The optimizer works symbolically first (roadmap feature 14, step 5):
  when the objective is a formula in the design variables, with no
  property calls, it finds where the derivative is zero and compares
  with the ends of the ranges (the intercooler pressure in three
  evaluations), and a target is solved for. ``method="numeric"`` or
  ``"symbolic"`` changes that for one call, ``optimize.method`` for a
  notebook. Past ``optimize.max_combinations``, ``kj.maximize`` and
  ``kj.minimize`` search with seeded differential evolution, with a note
  that it's a heuristic. ``tol=`` for ``kj.maximize`` and ``kj.minimize``:
  how near the best value counts as the optimum, a fraction of it or an
  amount in the objective's units; the search stops within it, and ties
  are within it. A symbolic optimum's report shows the work: the
  objective as a formula in the design variables, its derivative set to
  zero (a target's formula set equal to it), where that holds, and the
  candidates it was compared with.
- Fixed: an unknown or design variable with no units written before a
  quantity (``epsilon*sigma``) no longer stops the solver and the
  optimizer from working with symbols: sympy raised on the quantity, so
  they fell back to a numeric search. A target in °C or °F is solved,
  and its formula shown, in K or °R, and large numbers in a derivation
  are written as 2.502 × 10⁹.
- Fixed: the optimizer writes back an unknown in the units a conversion
  ending its line asks for (``m = (...).to('g')``, not the kg its name
  suggests), and an absolute temperature shown in °C stays in °C
  (``T_b = 74.4 °C``, not 347.6 K, in the report and in a limit's row).
- Fixed: the numeric solver could find a solution and still say "no
  numeric solution found" when a condition's side is zero, such as
  ``dθ/dx = 0`` at a fin's insulated tip.
- Fixed: a name used as an unknown after an ``Unknown(...)`` or
  ``Design(...)`` of the same name, in another cell or after
  ``setup()``, no longer takes that declaration's guess and bounds
  (sympy keeps one symbol per name).
- Fixed: a worksheet whose answer is in percent (``Unknown('%')``)
  failed to compile: the answer line's units now escape the ``%``.
- Problem folders: one layout for a problem in a problem bank, a course
  folder and a student's copy (roadmap D145-D147). The source,
  ``<name>.ipynb``, is at the folder's top with its files and
  ``problem.toml``. ``kilojoule assignments build FOLDER``
  (``build_problem``) writes three folders from it, whatever the problem
  is for: an example, homework, or an old exam problem used again.
  ``Student/`` has the student version, the worksheet's PDF, the
  ``find`` answers' hashes and the files it shows or reads.
  ``Solution/`` has the solution handed out: the source without rubric
  markers, grader notes or the cells that build, with its PDF and HTML,
  the worksheet's PDF and the files it needs. ``Instructor/`` has the
  rubric and the worksheet's source (in ``Rubric/``) and
  ``<name>-Answers.toml``, every rubric item's answers in plain text.
  Each folder also gets its notebook as Markdown (``export_markdown``).
  ``kilojoule assignments layout NOTEBOOK`` moves an existing
  notebook into the layout, as it does a folder in the layout of
  development builds (``Solution/<name>-Solution.ipynb``).
  ``export_student`` and ``export_worksheet`` follow the layout for a
  notebook in it. See docs/assignments.md.
- ``kilojoule course publish COURSE.md`` publishes a course to
  its students' repository. The course file, in an assignment file's
  format, lists what goes in each folder; entries can have a
  ``release:`` date and a ``solutions:`` date. Publishing writes into a
  local clone and commits, and never pushes. It removes what's no
  longer listed and leaves files changed in the clone alone. A
  problem folder gives its ``Student/``, and its ``Solution/`` once
  its ``solutions:`` date has come. It warns
  about a file that names your home folder (a saved output) and about
  paths too long for a student's clone on Windows. Needs PyYAML
  (``kilojoule[course]``). See docs/course-files.md.
- ``build --execute`` gives the kernel the notebook's path
  (``KILOJOULE_NOTEBOOK``), so a ``kj.export_html()`` cell works there as
  it does in Jupyter, instead of saving an error.
- ``export_pdf`` prints the Greek letters in units. With xelatex and lualatex
  the text font has none, so they were left out: a difference of 5 Δ°C read
  5 °C, and 1.5 μm read 1.5 m. PDFs with either need exporting again.
- ``export_pdf`` works without the ``mhchem`` package, which Ubuntu's usual
  LaTeX packages leave out; only ``\ce{...}`` formulas need it.
- ``export_pdf`` loads ``wrapfig`` when it's installed, so a raw LaTeX
  cell's ``wrapfigure`` compiles, and leaves out the worksheet's
  statement laid out by hand (a raw LaTeX cell in the Given section),
  which repeated the notebook's own statement. ``export_html`` works when
  the notebook isn't in the working folder.
- ``export_pdf`` builds under a short name with no spaces, so a plot
  is included from a folder whose name has spaces, and a deep folder
  doesn't pass Windows' 260-character path limit. An array of more than
  9 values shows its first and last 4 around ``\cdots`` in the PDF (the
  notebook and its HTML keep every value), where a long one stopped
  LaTeX. A table with no caption compiles under pandoc 3.
- ``kj.Summary()`` never shows an empty table: the states table appears
  once there's a state, as the processes table does once there's a
  process, and a notebook's own empty ``QuantityTable`` is left out too.
  A notebook with no states (most heat transfer examples) no longer
  shows an empty "State Properties" table after ``kj.setup()``.
- Building a problem again after changing it no longer warns that the
  old student version doesn't carry the new page map: the build makes a
  new one.
- A value in K subtracted from a temperature in °C (°F) is an error,
  ``AmbiguousTemperatureError``, unless kiloJoule knows it is a
  temperature (from a table or a property object, written in °C, or
  converted from one with ``.to('K')``). It could be a
  temperature difference (``T_inf - q*R/A``, ``T_inf - q/(h*A)``) or an
  absolute temperature (``T_1 - p*v/R``), and its units can't say which:
  until now plain K was read as a temperature and units that reduce to K
  as a difference, which gave a wrong answer without a word whenever the
  guess was wrong. The error's note gives both results and the fix:
  ``.to('delta_degC')`` for a difference (or a resistance written in
  ``delta_degC``), ``.to('degC')`` for a temperature. It's a kind of
  pint's ``OffsetUnitCalculusError``. Adding is unchanged: a value in K
  added to °C is a difference.
- In ``%%kilojoule``, a name starting ``delta_`` is the Greek letter
  with a subscript, like any other: ``delta_t`` is $\delta_t$ (a thermal
  boundary layer's thickness), ``delta_lam`` $\delta_\mathrm{lam}$, as
  the formula library writes them. It was a prefix, $\delta t$. The
  increment is ``delta(x)``; ``Delta_T`` is still the difference
  $\Delta T$.
- Numbers look the same alone and in arrays: an array's elements are
  written ``2.2802\times 10^{5}``, as a single quantity's number is, not
  ``2.2802e+05``, and so are plain floats. A numpy array without units
  is a row or matrix, as one with units is, and a list shows its numbers
  as a tuple does, in square brackets; a string in a tuple, list or set
  is its text, as an index is (``['N2', 'O2']`` reads N2, O2, as
  ``M['N2']`` reads $M_{N2}$). A list written in a line (``[a, b]``) is
  drawn the same way as its value, so ``L + [2]`` reads
  $\left[1\right] + \left[2\right]$. An array of integers no longer
  stops ``%%kilojoule`` with a ``ValueError``.
- Fixed: a converted expression keeps its parentheses in a larger one:
  ``(a + b).to('cm')**2`` was shown as a + b², ``a - (a - b).to('m')`` as
  a − a − b, and ``c*(a + b).to('m')`` as c · a + b. The results were right.
- Fixed: the note of ``film_boiling_radiation`` said that radiation thins the
  vapor film; it thickens it.
- Fixed: a long equation with an arrow in a name, such as the blackbody
  band fraction's ``F_{0 \rightarrow \lambda}``, no longer stops the PDF
  export. It was split inside its parentheses.
- Fixed: a formula's note or description shows its asterisks
  (``F_D = Cbar_f_L*(rho*u_inf**2/2)*L*w``): Markdown took a pair of
  them for italics.
- Formulas take arrays. When any value given is an array, each element
  is worked out in its own case, and solved on its own where the formula
  must be solved numerically (Colebrook), so
  ``moody_friction_factor(Re_D=[1000, 5e4, 1e5], ...)`` mixes laminar
  and turbulent flow in one call. Arrays broadcast as numpy's do; shapes
  that don't broadcast are an error that names them, and an element
  with no value says which element it is. An out-of-range warning comes
  once for the whole array. ``formula.check()`` works for arrays too.
  Solving numerically is also faster: a Colebrook solve takes about
  5 ms, down from 0.23 s.
- More special functions, in ``kilojoule.symbols`` and both star
  imports: ``erf``, ``erfc``, ``erfinv``, ``ierfc`` (the integral of
  ``erfc``), Bessel ``Y_0`` and ``Y_1``, ``Gamma`` (``gamma`` stays the
  heat capacity ratio) and ``exp1``, the exponential integral $E_1$
  (``E_1`` would be the energy at state 1). Each takes a number, an
  array or a dimensionless quantity, as the Bessel functions now do too.
  ``%%kilojoule`` writes them as mathematics does: $I_0(x)$,
  $\operatorname{erf}(x)$, $\Gamma(x)$, $E_1(x)$, not
  $\mathrm{I\_0}(x)$.
- In ``%%kilojoule``, a check (``a == b``) or limit (``a <= b``) whose
  sides have the same dimensions but different units shows both sides,
  and the residual, in the simpler of the two units:
  ``1928.6 W/m² == 1928.6 W/m²``, not ``1.9286 W/(m·mm) == 1928.6 W/m²``.
- In ``%%kilojoule``, a ratio unit (``%``, ``‰``, ``ppm``) gets a
  conversion factor of its own, after the rest:
  ``t = (Q/(eta*Wdot)).to('min')`` with ``eta`` in percent shows
  ``(1 kW·min / 60 kJ) (100 % / 1)``, not one factor such as
  ``(1 kW·min·% / 0.6 kJ)``.
- Fixed: ``humidair`` took a relative humidity in percent
  (``Quantity(60, 'percent')``) as 60, not 0.6, and CoolProp raised
  "outside the range of validity". A dimensionless quantity is now
  converted to a fraction before its units are dropped.
- ``setup()``'s line shows where it found ``kilojoule.toml`` relative to
  the notebook (``../kilojoule.toml``), or from the home folder
  (``~/...``) when that is far up or on another drive, so an exported
  PDF no longer shows the user's folders.
- New ``kilojoule.course``: a course hands out its files as a git
  repository, and ``kilojoule course update`` (or
  ``kilojoule.course.update()``) brings a student's copy up to date
  without losing their work. A file both the student and the instructor
  changed is updated, with the student's version kept beside it as
  ``name (mine).ipynb``. See docs/course-files.md.
- New ``kilojoule.assignments``: student versions, worksheets and hand
  work from the solution notebook (see docs/assignments.md).

  - ``export_student()`` writes the student version
    (``student/<name>.ipynb``). Cells marked ``#[student]`` (or
    ``<!--[student]-->`` in Markdown) are kept, ``#[student locked]``
    keeps them uneditable, and the rest are removed. A line marked
    ``#[find]`` (or ``#[5 find]``, with the rubric item's points) gets
    a placeholder in its part, ``Wdot_T = ...   # [kJ/s]``, in the
    units the Find section asks for. ``.solution_hashes`` and the
    worksheet are copied beside it. ``--run`` checks that the student
    version runs from the top.
  - In ``%%kilojoule``, ``x = ...`` is a placeholder: shown as a
    highlighted ?, and treated as an unknown until it has a value.
  - ``export_worksheet()`` writes the problem's worksheet (``.pdf``,
    ``.tex``) and its page map (``.json``): the statement, then pages
    for each part's hand work. The course's style and preamble come
    from its profile.
  - ``build_assignment()`` (``kilojoule assignments build``)
    builds an exam or homework set from a short Markdown file listing
    its notebooks: each student version and rubric, one worksheet with a
    cover page and appendix, and the assignment's rubric.
  - Every worksheet page has a QR code naming the worksheet and the page
    (``KJ1/<key>/<page>``), for scans that come back out of order, and
    ``extra=N`` (``extra: N`` in an assignment file) adds extra-work
    sheets, which hand work places after the page before them. Needs
    TeX's ``qrcode`` package; ``codes=False`` leaves the codes out.
  - ``sort_scans()`` (``kilojoule assignments scan``) reads
    those codes from scanned worksheets and writes each student's pages
    in the worksheet's order, turned upright, blank backs left out, and
    labeled as the worksheet's pages are, so hand work placement takes
    the result as it is. Pages a student adds follow the page before
    them (``(b) +1``). A new extra, ``kilojoule[scan]``, installs
    zxing-cpp and pypdfium2 for it.
  - Numbered exam copies: ``copies: N`` in an assignment file
    (``--copies N``) writes ``<name>-Copies.pdf``, the same exam N
    times, each with a five-digit number (with a check digit) and its
    QR code on every page and the number on the cover. ``sort_scans()``
    sorts a stack of them in any order by copy, and puts the covers,
    where the names are, in ``covers.pdf`` with a list of the numbers.
    ``roster=`` prints names on the covers instead.
  - Grading numbered copies by number: ``read_covers()`` reads the covers
    list with the names typed in, ``combine_handwork(copies=...)``
    exports each notebook with the student's name replaced by the copy
    number, and ``link_scores()`` (``kilojoule rubric link``)
    joins the numbers to the names after grading, for the totals and the
    PDFs to return, each with its cover first. A numbered exam's student
    version asks for the copy number (``Copy = 0``, checked by
    ``check_copy()``), which grading checks against the cover's.
  - Parts can share a worksheet page: ``space=1/2`` in a part heading's
    marker gives the part half a page (or a third, a quarter...),
    beside the parts after it, with a dashed line between them. Hand
    work placement and ``sort_scans()`` cut such a page between its
    parts, so each part's piece goes before its heading; scans are cut
    where the page's QR code says, even when crooked or scaled.
  - Problem banks (``kj.problems``, ``kilojoule problems``):
    folders of problems, each registered by its ``problem.toml``
    with an ID that outlasts courses and terms (``HT-0142``), a title,
    what it suits, facets, and the library formulas its solution calls.
    ``new`` gives a problem folder the bank's next number; ``search``
    finds problems by words, facets, kind or formula; ``validate``
    checks the banks. Banks are found where formula sets are, and
    wherever a ``kilojoule.toml`` lists them (``[problems] banks``).
    A problem also records who wrote it, its copyright and license
    (``authors``, ``copyright``, ``license``, its bank's by default),
    where it came from (``[provenance]``: original, adapted or copied,
    and from what) and each time it was used (``[[used]]``: course,
    term, assignment, whether its solution or the problem went public).
    ``kilojoule problems used HT-0142 --course ME321 --term
    sp23 --as "Exam 1"`` records a use; search finds problems by course,
    term, author, license or origin, or not used since a term
    (``--unused-since fa25``); ``validate --strict`` lists problems
    missing their authors, license or provenance.
  - Versions of a problem (roadmap feature 22, step 2): ``#[vary=20..40
    step=5]``, ``#[vary=5,10,15]`` or ``#[vary=Air,Nitrogen]`` on a
    given's line, or ``[vary]`` in ``problem.toml`` (with labels,
    weights, log ranges and ``[[vary.sets]]`` of values that go
    together), says what values it can take; the line's own value is
    version A. ``build FOLDER --version B`` draws version B, seeded by
    the problem's ID, the letter and a salt (``.kilojoule-salt``, made by
    ``kilojoule problems salt``), writes the values into a copy
    in ``Versions/B/`` (the given lines, and the statement where
    ``<!--[given D]-->`` or ``%[given D]`` follows a value), runs it, and
    draws again when it raises an error, warns of a formula or property
    out of range, leaves an answer unsolved, non-finite or of the wrong
    sign, or fails a ``require`` line. ``kilojoule problems
    check ID --versions N`` reports the rejected draws by cause and
    given, and the givens that change no answer.
  - A course file publishes versions (roadmap feature 22, step 3):
    ``version: C`` on an entry hands out version C of its problems, and
    ``vary: offering`` the version whose letter comes from the
    repository's name, so each term's repository has its own numbers.
    A version that isn't built is skipped, never replaced by version A;
    ``kilojoule course versions COURSE_FILE --build`` builds
    those a course file names.
  - Assignments with versions and drawn problems (roadmap feature 22,
    step 4): an assignment file lists problems by bank ID or path,
    ``versions: 4`` deals versions A to D to the numbered copies in
    turn, and ``draw: 1`` with ``from:`` or ``where:`` picks each
    copy's problem. Versions not made yet are made by the build. The
    page map has what each copy was dealt, scans sort by the copy's own
    pages, ``<name>-Key.pdf`` has each version's values and answers,
    and ``fill_rubrics()`` fills in each copy's own rubric.
    ``build_grading_packets(dealt=...)`` and
    ``combine_handwork(dealt=...)`` name and order the copies by
    version.
  - A different exam for every student (roadmap feature 22, step 6):
    ``versions: unique`` gives each numbered copy values no other copy
    has, and stops if two exams would be the same.
    ``<name>-Handouts/`` has a folder for each copy (or each student,
    with a roster) with its PDF and its notebooks, the copy's number
    typed in; ``handouts:`` makes them for any numbered copies. The key
    has a row for each copy. Copies added later leave those already
    printed as they are, and with a roster each student keeps their
    copy. The build makes several versions at once.
  - A version's drawings show its values (roadmap feature 22, step 5):
    an SVG's labels that name a varied given (``m = 0.35 kg``), or have
    the ID ``given-NAME``, are filled in, matplotlib's labels drawn as
    shapes too, and Inkscape makes the PNG a notebook embeds and the PDF
    a worksheet includes from it. The build warns of a label that still
    shows version A's value. ``build`` also warns when a cell of the
    Given section was never run, so its figure is missing from the
    worksheet.
  - Fixed: numbered copies on engineering paper (``engrpaper``) came out
    blank but for their QR codes, and the copy number's box covered the
    end of a statement's first line.
  - Scoring answers automatically, a start (roadmap feature 23): a
    marked line in ``%%kilojoule`` records the values it assigns in its
    rubric item, and building a problem or an assignment writes two hash
    files from them. The students' ``.solution_hashes`` holds the
    ``find`` answers only, for ``check_solutions()``; the instructor's
    ``<name>-Answers.toml``, beside the rubric, holds every valued item,
    numbered as the score sheet numbers it, with its values in plain
    text, for grading. ``checks: none`` in an assignment file (the default with
    numbered copies) or ``build --checks none`` leaves the students'
    file out, for an exam. New marker words for rubric items:
    ``[3 manual]`` (never scored automatically) and ``[3 tol=5%]``.
  - ``check_submissions()`` (``kilojoule rubric check``) runs
    each student's notebook for a problem headless, in a kernel of its
    own and a temporary copy of its folder, going on past errors and
    stopping a cell at a time limit, and collects what it ends with: the
    names bound to quantities, numbers and arrays, and every entry of the
    quantity tables (``T[2]``, ``q[2, 3]``). They go to
    ``Checks/<student>-<problem>.json`` with the errors each cell raised,
    for scoring correct answers automatically (roadmap feature 23, step
    2). A ``find`` answer the solver finds later in its cell now records
    its value, so it gets a hash.
  - A problem folder's generated figures have shorter paths: the
    worksheet's in ``Instructor/Rubric/Worksheet-files/`` and each
    Markdown file's images in ``Markdown_files/``, not in folders named
    for the title, which a long title took past Windows' path limit.
  - ``score_checks()`` (``kilojoule rubric score``) scores the
    items each student answered correctly, from their checks and the
    problem's answers, in the score sheet's blank cells: full points,
    green, with a comment saying what matched (roadmap feature 23, step
    3). A value is correct under its own name at 3 significant figures
    (or the item's ``tol=``) in any units of the same dimensions. One
    found under another name, or close (within 2%, ``[grading] close``
    in ``kilojoule.toml``, or off by its sign, a factor of 1000, 273.15
    or its units), is never scored, nor a ``manual`` item; nothing takes
    points off. Checking again refreshes its own cells and never touches
    a grader's. ``fill_rubrics()`` now lists a mistake code whose items
    all have numbers entered, since it then takes nothing off.
  - The grader's note (roadmap feature 23, step 4): ``score_checks()``
    also writes a Checks page per student and problem
    (``Checks/<student>-<problem>-Checks.pdf``: by part, the items
    scored, values found under another name, close values and what's
    off, values not matched, and the cells that raised errors) and
    ``Checks/summary.csv`` (items by students), and comments every item
    checked in the score sheet. ``build_grading_packets(checks=...)``
    puts the Checks page first in each student's section;
    ``split_grading_packets()`` leaves it out of what goes back to them.
  - Automatic scoring for copies with different versions or drawn
    problems (roadmap feature 23, step 6): ``score_checks()`` compares
    each numbered copy with the answers of the problem and version it was
    dealt, and ``summary.csv`` counts each item by version.
    ``check_submissions(dealt=...)`` checks only what each copy was
    dealt, and ``check_submissions(copies=...)`` finds notebooks named
    for the students and leaves the names out of the Checks pages
    (``kilojoule rubric check --copies --dealt``). A notebook
    of another version is listed and noted for the grader.
  - Generated check cells (roadmap D86, feature 23 step 5): a build
    whose checks are ``find`` puts a locked ``kj.check_solutions([...])``
    cell after each part's scaffold in the student version, naming the
    part's ``find`` answers, in place of hand-written check cells.
    ``export_student(checks="find")`` (``student --checks find``) adds
    them outside a build. ``StudentVersion`` has a sixth field,
    ``checks``.
  - ``export_pdf(handwork=...)`` and ``export_html(handwork=...)`` put a
    student's hand work beside their code, each part's pages just before
    its heading, matched by the page map the student version carries.
    ``combine_handwork()`` does it for a whole class when grading. Needs
    ``pypdf``, and ``pypdfium2`` or ``pdftoppm`` for HTML.
  - ``kilojoule migrate`` has an ``nbgrader`` rule, which turns
    CoCalc's nbgrader metadata into ``#[student]`` markers.
- 15 correlations for impinging jets in ``heat_transfer``, from the
  review by Zuckerman and Lior (2006), each citing its own source too:
  single round jets (Goldstein and Behbahani; Goldstein, Behbahani and
  Heppelmann; Tawfek; Wen and Jang; Lytle and Webb and Mohanty and
  Tawfek at the stagnation point), slots on a convex surface or a
  cylinder (Chan et al.; Gori and Bossi), and rows and arrays
  (Goldstein and Seol; Huber and Viskanta; San and Lai; Florschuetz et
  al., with the cross flow of the spent air). ``applies_to`` gains
  ``jet`` ("single round", "array of round", ...). Martin's four say
  how to use them for a sharp-edged orifice. Goldstein and Seol's has
  the distance from the row where the review misprints the nozzle's
  height.
- 30 newer correlations and exact solutions than the textbooks', each
  tested against numbers its paper prints:

  - Huang and El-Genk's round jet, with an exponent the paper misprints
    (-0.0904) corrected to the one that gives its own figures (-0.904);
  - Lienhard's flat plate from laminar through transition to turbulent
    (2020), local and average;
  - Meyer et al.'s smooth tubes (2019): laminar with free convection,
    transitional, turbulent, and all three in one;
  - Muzychka and Yovanovich's laminar friction, entry length and Nusselt
    number in a duct of any shape;
  - Khan et al.'s tube banks, and elliptical cylinders with their drag;
  - thermal spreading resistance, exactly, of a rectangular source
    anywhere on a plate and a circular one on a disk, with one or two
    layers, and the plate's temperature at any point, so that several
    sources add up;
  - the shape factor between two arcs of a cylinder, inside or outside,
    which is a regular polygon's too (McKee and Lienhard, 2024);
  - Cooper's nucleate pool boiling;
  - Kim and Mudawar's two-phase flow in small channels: friction with and
    without boiling, condensation, flow boiling and its dryout;
  - Martin's friction and heat transfer in chevron plate heat exchangers.

- ``kilojoule.solid``: silicon has a conductivity, from 615 K to 1100 K,
  read from a figure of Klein, Shanks and Danielson (Ames Laboratory
  IS-835, 1963).
- A formula file's equation can call ``rectangle_spreading``,
  ``rectangle_spreading_at``, ``disk_spreading``, ``ellipk`` and
  ``ellipe``.
- The correlations of Bergman et al., Fundamentals of Heat and Mass
  Transfer, chapters 6 to 11 and 14, in the formula library: 127 new
  formulas, each citing the papers and books the textbook cites.

  - ``heat_transfer`` gains flat plates (liquid metals, Churchill–Ozoe,
    unheated starting length, uniform heat flux), cylinders and spheres
    (stagnation point, noncircular cylinders, Ranz–Marshall), tube banks
    (row correction, outlet temperature, heat rate), impinging jets
    (arrays of round nozzles, slots and arrays of slots), packed beds,
    internal flow (energy balances,
    Baehr–Stephan, entry regions, liquid metals, rectangular and other
    noncircular ducts, annuli, helical coils, slip flow in
    microchannels), free convection (Ostrach, vertical channels,
    enclosures and inclined cavities, concentric cylinders and spheres,
    mixed convection), boiling (Rohsenow with its surface–fluid
    coefficients, critical and minimum heat flux, film boiling with
    radiation, Lienhard–Eichhorn, Kandlikar flow boiling) and
    condensation (Nusselt, wavy and turbulent films, spheres and
    horizontal tubes, finned tubes, tube tiers, Dobson–Chato,
    dropwise), with the Jakob, Bond and Confinement numbers. Its
    ``applies_to`` gains ``phase`` and more geometries.
  - ``fluids`` gains the hydraulic diameter, Darcy–Weisbach, pumping
    power, the drag and skin friction coefficients, Stokes drag, the
    friction factors of rectangular and noncircular ducts and helical
    coils, the critical Reynolds number of a coil, the maximum velocity
    and pressure drop of a tube bank, and the pressure drop of a compact
    heat exchanger core.
  - Formulas with no heat transfer in them move from ``heat_transfer``
    to ``fluids``: ``reynolds_number``, the flat-plate friction
    coefficients and velocity boundary layer thicknesses, and
    ``laminar_hydrodynamic_entry_length``. ``kj.formulas.NAME`` still
    finds each of them; their full names (``fluids.reynolds_number``)
    and docs anchors change. ``fluids``' ``applies_to`` gains flat
    plate, tube bank and ``equipment``.
  - A new set, ``mass_transfer``, holds the mass transfer correlations:
    the Schmidt, Lewis, Sherwood and mass transfer Stanton numbers, the
    heat and mass transfer analogy and the Chilton–Colburn analogy,
    evaporative cooling, flat plates, spheres, packed beds, tube flow,
    free convection, and chapter 14's diffusion relations (Stefan tube,
    plane wall, Raoult's and Henry's laws, solubility, catalytic and
    homogeneous reactions).
  - ``textbooks.bergman7`` numbers every formula the 7th edition has,
    and a new subset, ``textbooks.bergman8``, numbers them for the 8th
    edition (``kj.setup(..., textbook="bergman8")``).
- Fins in ``heat_transfer``: 17 formulas from Bergman's section 3.6 and
  the papers it cites (Harper and Brown 1922, Gardner 1945, Schneider
  1955). They cover:

  - the temperature along a fin of uniform cross section
    (``fin_temperature``) and its heat rate (``fin_heat_rate``), for a
    convecting, adiabatic, prescribed-temperature or infinitely long
    tip, or with a corrected length;
  - the fin parameter, effectiveness and resistance, and the corrected
    length;
  - the efficiency (``fin_efficiency``) of straight, annular and pin
    fins of rectangular, triangular and parabolic profile, as equations,
    including those the textbook shows only as charts, with each
    profile's surface area and volume;
  - the annular fin's temperature and heat rate;
  - fin arrays: the total surface area, the overall surface efficiency
    with contact resistance, and the array's resistance.

  ``textbooks.bergman7`` and ``bergman8`` number them.
- New in formula files, and used by the fins:

  - ``intermediates``: groups such as the fin parameter
    ``m = sqrt(h*P/(k*A_c))``, worked out before the equation unless a
    call gives them. They're shown under the formula ("where m = …"),
    written out in a ``%%kilojoule`` calculation, and assigned in
    ``code()``. A case can have its own.
  - ``function_of``: a call that leaves out the position (``x``) gives
    the output as a function of it, ``T_fin(qty(20, "mm"))``, shown in
    closed form in ``%%kilojoule`` and taken by ``kj.d`` and
    ``kj.Integral``. With array arguments it's a function for each
    element, and its values have their shape followed by the points'.
    Giving any symbol as a ``kj.Variable`` does the same for any
    formula.
  - Special functions in equations: the Bessel functions ``I_0``,
    ``I_1``, ``I_2``, ``K_0``, ``K_1``, ``J_0``, ``J_1``, ``Y_0``,
    ``Y_1``, ``erf``, ``erfc``, ``erfinv``, ``ierfc``, ``Gamma`` and
    ``exp1``, as ``kilojoule.symbols`` has them. Rearranging, closed
    forms and copied code (from scipy) handle them.
  - ``[[charts]]``: charts worked out from the equation, such as the
    fin efficiency against L_c^{3/2}(h/kA_p)^{1/2} for each profile.
    ``f.charts`` draws them, the docs pages show them, and
    ``f.plot(...)`` draws one for a notebook's own values.

- Two-dimensional and transient conduction in ``heat_transfer``: 11
  formulas from Bergman's sections 4.3, 4.4 and 5.7 and the sources
  they cite (Schneider 1955, Hahne and Grigull 1975, Carslaw and Jaeger
  1959, Yovanovich 1998). They cover:

  - the semi-infinite solid: its temperature as a function of depth for
    a constant surface temperature, heat flux or convection, its
    surface heat flux, the penetration depth, thermal effusivity and the
    contact temperature of two solids touching;
  - conduction shape factors (Table 4.1's twelve systems, and a row of
    buried cylinders), with the heat rate and resistance they give, and
    the dimensionless heat rate of an object in an infinite medium;
  - the finite-difference equations of Table 4.2 for an interior node
    and nodes on a surface with convection or a heat flux.

  ``textbooks.bergman7`` and ``bergman8`` number them.
- One-dimensional conduction in ``heat_transfer``: 21 formulas from
  Bergman's chapters 1, 3 and 5 and the sources they cite (Carslaw and
  Jaeger 1959, Schneider 1955). They cover:

  - Fourier's law; the conduction resistance and temperature of plane,
    cylindrical and spherical walls; convection and contact resistances
    and the heat rate through resistances in series; the critical
    radius of insulation;
  - uniform heat generation in a plane wall, a cylinder and a sphere,
    their temperatures and surface temperature;
  - the Biot and Fourier numbers, and lumped capacitance: the time
    constant, the temperature and the heat transferred;
  - the one-term solutions for a plane wall, a long cylinder and a
    sphere: the first eigenvalue from Bi, the center temperature, the
    temperature anywhere and the heat transferred.

  Leave out x, r or t and the temperatures are functions of it.
  ``textbooks.bergman7`` and ``bergman8`` number them.
- Radiation in ``heat_transfer``: 25 formulas from Bergman's chapters
  1, 12 and 13 and the sources they cite (Siegel and Howell's NASA
  SP-164, Hamilton and Morgan's NACA TN 2836, Howell's catalog, Hottel).
  They cover:

  - the blackbody: Stefan-Boltzmann, Planck's distribution (a function
    of wavelength when it's left out), Wien's displacement law, and the
    fraction of the emission in a band;
  - surfaces: emissive power, radiosity, net radiative flux, the
    reflectivity, absorptivity and transmissivity balance, the total
    emissivity (or absorptivity) of a two-band surface, solar
    irradiation, exchange with large surroundings and the radiation
    coefficient h_r;
  - view factors: reciprocity, the seven two-dimensional geometries of
    Table 13.1 and the three three-dimensional ones of Table 13.2;
  - enclosures: blackbody exchange, the surface and space resistances, a
    surface's net rate from its radiosity, the two-surface enclosures of
    Table 13.3, radiation shields (one, or N of equal emissivity) and an
    enclosure with a reradiating surface;
  - gases: Beer's law, the mean beam lengths of Table 13.4 and exchange
    between a gas and its enclosure.

  ``textbooks.bergman7`` and ``bergman8`` number them.
- ``blackbody_fraction(lambda*T)`` (``from kilojoule.symbols import *``):
  the fraction of a blackbody's emission below a wavelength, as Table
  12.2 lists it, for a quantity or a number in μm·K. Formula equations
  and the solver use it, and it's shown as $F_{0\rightarrow\lambda}$.
- ``kj.radiation.Enclosure``: radiation exchange among any number of
  diffuse, gray surfaces, each given its temperature or its net rate
  (``q=0``: reradiating). It finds the view factors not given from
  reciprocity and summation, solves the radiation network, and gives
  each surface's net rate, radiosity and temperature. See
  docs/radiation.md.
- ``kj.formulas.browse()``: widgets to search the formula library with:
  a search box, a drop-down for each ``applies_to`` key with the number
  of formulas each value leaves, and values for symbols with ranges.
  Pick a formula to see it, a call to paste, and a button for each
  symbol it states a range for, to give its value; the search is
  written out as a ``kj.formulas.search(...)`` line to keep, and each
  code box has a Copy button. Needs ipywidgets, in the new
  ``kilojoule[widgets]`` extra; without it, ``browse()`` warns and
  shows the search's table. Where widgets can't show (a PDF), the
  output is the search line.
- Conceptual questions (``kilojoule questions``, ``kilojoule.questions``):
  multiple choice, select all that apply, blanks, tables, matching,
  short responses, essays and drawings, written in one Markdown file
  with their answers. It gives the students' copy, the key, and scores
  a CSV of responses; an answer it can't settle is listed once for a
  person to mark. See docs/questions.md.
- ``kj.problems.browse()``: the same for the problem banks, for
  choosing an assignment's problems: a drop-down for bank, kind, topic,
  each facet and the courses a problem was used in, a "not used since"
  term, each problem's statement and details, and an assignment's
  ``problems:`` lines for the problems added to it, with their minutes
  added up.
- Surface tension in ``realfluid``: ``fluid.surface_tension(T=T, x=0)``,
  or ``fluid.sigma(...)``, on the saturation line (T or p alone means
  the saturated liquid; T and p together raise an error saying why),
  from CoolProp's correlations (Mulero et al. 2012, now in
  ``kj.Sources()``). In N/m, lbf/ft in English units. CoolProp's
  incompressible liquids say they have none. The deprecated
  ``tables.water.sigma_f`` calls it.
- ``kj.diffusion``: the diffusion coefficients of 64 pairs of gases, for
  mass-transfer problems. ``kj.diffusion.Properties("H2O", "air")`` takes
  the gases by any name and in either order, and ``.D_AB(T=T, p=p)`` (or
  ``.mass_diffusivity(...)``) gives the correlations of Marrero and
  Mason's review (1972). A temperature outside a pair's data raises
  ``ValueError``. ``kj.diffusion.pairs()`` lists the pairs, and
  ``pairs("air")`` those with air. See docs/heat-transfer-properties.md.
- More transient conduction in ``heat_transfer``: 10 formulas from
  Bergman's chapter 5 and the sources it cites (Carslaw and Jaeger 1959,
  Schneider 1955, Lavine and Bergman 2008):

  - general lumped capacitance: the time to cool or heat by radiation
    alone (to surroundings or deep space), convection with an applied
    heat flux and heat generation, and a convection coefficient that
    varies as a power of the temperature difference;
  - the exact series solutions of the plane wall, long cylinder and
    sphere, their temperature and the heat transferred, good at any
    Fourier number (the one-term forms need Fo > 0.2);
  - Table 5.2: the surface heat flux of a semi-infinite solid, a wall,
    cylinder or sphere, or an object in an infinite medium, its surface
    held at a temperature or given a constant flux (find T_s);
  - product solutions for a short cylinder, a rectangular bar or brick,
    and semi-infinite plates, bars and cylinders;
  - periodic heating of a semi-infinite solid, its temperature and
    surface heat flux;
  - the transient finite-difference equations of Table 5.3, explicit
    and implicit, for the steady formula's five nodes.

  ``textbooks.bergman7`` and ``bergman8`` number them. The series are
  new functions of the formula grammar, ``plane_wall_theta(Bi, Fo,
  x/L)`` and the like, with ``erfcx``; not star-exported. A case's
  condition can now test one of the formula's intermediates
  (``"Fo < 0.2"``).
- A VS Code extension (``vscode/``, roadmap feature 24, step 1): a
  Formulas view to search, narrow, read and insert formulas, in the side
  bar, a tab or a window of its own. It asks the notebook's kiloJoule
  (``python -m kilojoule.editor``), so it shows a course's own formulas
  and its textbook's equation numbers. See docs/editor.md.
- ``kj.snippets`` (feature 24, step 2): 24 pieces of code to start from,
  such as plots, property diagrams, states tables, solver and optimizer
  cells, each run by the tests. ``kj.snippets.search("plot")`` lists
  them, the extension's Snippets view shows what each gives and inserts
  it, and a course adds its own in a ``snippets`` folder beside its
  ``kilojoule.toml``.
- Math functions of a ``kj.Variable`` (``exp``, ``ln``, ``sqrt``,
  ``sin`` ...) work in plain cells and in ``kj.Integral`` of known
  values: ``kj.Integral(Qdot_0*exp(-t/tau), (t, t_0, t_1))``.
- ``Formula.template()`` takes options (``template(geometry="sphere")``):
  they're written in, and the arguments only other choices use are left
  out.
- ``kilojoule homework check`` and ``export`` (roadmap feature
  24, step 3): run a copy of a notebook from the top, say which cells
  stop and which answers are right, and fill a ``Submission`` folder
  with the notebook as it ran and its HTML or PDF, hand work included.
  Given an assignment's folder, they do every notebook that was started.
  A course says whether it takes a PDF or HTML in its ``kilojoule.toml``
  (``[homework] format = "pdf"``).
  The notebook itself is never changed. See docs/homework.md.
- ``kilojoule homework turn-in``, and **Turn them in** in the
  Homework view, open the ``Submission`` folder and the web page to
  upload it to, which a course gives in its ``kilojoule.toml``
  (``[homework] turn_in``, or an assignment's own in
  ``[homework.pages]``). Files older than the work stop it.
- The VS Code extension's Homework view (0.3.0): a student's steps, from
  ``uv sync`` and ``kilojoule.course update`` to the files to turn in,
  each run in the terminal, with its state and **Run all**.
  ``kilojoule.course.status()`` says how a course folder stands.
- ``kilojoule settings`` (roadmap feature 24, step 4): the
  ``kilojoule.toml`` files that apply to a folder's notebooks and what
  each sets. ``check`` finds the mistakes in one, or in a problem bank's
  ``bank.toml`` or ``problem.toml``, without running a notebook, and says
  when a section does nothing where it is, such as ``[display]`` in a
  course's file. ``schema`` writes a JSON Schema for other editors. See
  docs/settings.md.
- The VS Code extension's Settings view (0.4.0): the settings a notebook
  uses, and the file and line each is from. Settings files are checked,
  completed and explained as they're edited.
- ``kilojoule course build`` builds the problems, versions and
  assignments a course file lists that aren't built or whose files
  changed since (``--dry-run`` lists them). Each build leaves a record of
  what it was made from, which ``problem_status()`` and
  ``assignment_status()`` in ``kilojoule.assignments`` compare.
- ``kilojoule settings check`` takes a course file or an
  assignment file too, and lists every mistake with its line.
- An assignment file can list a problem's folder, not only its notebook,
  and a listed file that isn't there is said by name.
- A second VS Code extension, kiloJoule for Instructors
  (``vscode-instructor/``, 0.1.0): a Build view for a problem, its
  versions and its assignments, and a Course view from what's out of
  date to publishing and pushing, which ask first. See docs/editor.md.
- Fixed: hand work written on a worksheet with an app that saves ink as
  PDF annotations was missing from ``export_pdf(handwork=...)``, with no
  warning. It's drawn into the pages now.
- ``export_pdf()`` and ``export_html()`` take ``crop=True``, to show only
  the parts of the hand work's pages with writing on them, and
  ``remove_background=True``, to leave out the worksheet's grid and print
  where it was written on as a PDF. A course sets them in ``[homework]``,
  and ``kilojoule homework export`` has ``--crop`` and
  ``--remove-background``. See docs/assignments.md.
- ``combine_handwork()``, and ``kilojoule grading combine``,
  export several students' notebooks at once, in processes of their own:
  about four times as fast with six. ``jobs=`` (``--jobs``) says how
  many. See docs/grading.md.
- ``kilojoule grading`` (``kilojoule.grading``) grades an
  assignment from one folder, whose ``grading.toml`` says what's graded:
  sort the scans, check the notebooks, make the score sheet, score the
  correct answers, build the packets, fill in the rubrics, and make each
  student's PDF. It says how each step stands, does only what's new when
  work comes in late, and never builds packets again once they're marked.
  The instructor's VS Code extension has a Grade view for it (0.2.0). See
  docs/grading.md.
- ``kilojoule.rubric.add_students()`` adds columns to a score sheet that
  has scores in it, and ``sheet_progress()`` counts who's finished.
  ``combine_handwork(handwork=None)`` exports notebooks without hand work.
- Sorting numbered copies' scans again keeps the names typed into
  ``covers.csv``, which it used to blank, and a name with a comma may be
  typed there without quotes.
- Fixed: an answer in percent was written to a problem's answers file as
  a fraction of one (``0.918 %`` for 91.8 %), so it was never scored
  automatically. Build the problems that have one again.
- Hand work on an assignment's worksheet goes to the right parts in each
  problem's notebook in a published course: publishing puts the
  assignment's page map beside its worksheet. It went at the start of
  each, whole. A notebook saved under another name keeps its place.
- ``export_pdf()`` finds the pandoc that the ``pypandoc_binary`` package
  carries, so a course's students needn't install it, and says so when
  there's none.
- ``export_html(show_code=True)`` shows the code. It was hidden either
  way. ``export_html(embed_images=True)`` puts linked pictures in the
  HTML, so it's one file to send.
- Two formulas' math showed an error in VS Code: the exact-series heat
  transfer's cases, and an option with an underscore in its name
  (``lumped_radiation_time``).
- An option the values given decide needn't be named: giving ``T_s``
  to ``plane_wall_generation_temperature`` means both surfaces are at
  it, giving ``T_s1`` and ``T_s2`` that they differ.
- A formula's equation can be solved for a value where both its sides
  are zero (``cos(zeta_1) = 0`` at Bi = 1 for a sphere); such a root was
  taken for a pole and missed.
- ``kj.conduction.Grid``: two-dimensional conduction by finite
  differences, steady or transient (explicit or implicit), with units.
  Remove material by region, give a second material, generation, and
  fixed temperatures, convection or heat flux on any side or region;
  get the temperatures, each boundary's heat rate, the explicit
  method's longest stable step and a contour plot. Its node equations
  are Table 4.2's. See docs/conduction.md.
- A formula called with an unknown (``Unknown(...)``) gives an
  expression of it in the formula's units, in a ``%%kilojoule --solve``
  cell too, through the formula's math functions (``sinh``, ``log``,
  ``arccosh``, ``erf``, the Bessel functions), so the solver can solve
  through a formula call. ``arcsinh``, ``arccosh`` and
  ``arctanh`` give plain numbers, not radians, and formula equations can
  use them.
- A list of quantities, ``T=[qty(300, "K"), qty(80, "degC")]``, is an
  array of them in every property lookup and formula. ``realfluid``
  lookups now broadcast arrays of different shapes (a 2 × 1 array of
  temperatures and 3 pressures give 2 × 3 values), and ``humidair``
  lookups take arrays, which they refused before.
- Heat exchanger formulas in ``heat_transfer``. These cover:

  - the overall heat transfer coefficient, with fins and fouling
    (``overall_heat_transfer_coefficient``) and for a plain tube based on
    either surface (``tube_overall_heat_transfer_coefficient``);
  - the overall surface efficiency of a finned surface;
  - the energy balances, the heat capacity rate and the heat capacity
    rate ratio;
  - the LMTD method: ``log_mean_temperature_difference`` for parallel
    flow or counterflow, ``lmtd_rate_equation``, and the
    one-shell-pass correction factor F (Bowman, Mueller and Nagle 1940);
  - the effectiveness–NTU method: ``maximum_heat_transfer_rate``,
    ``heat_exchanger_effectiveness`` and ``number_of_transfer_units``.

  Effectiveness relations from Kays and London (1984) are included for
  parallel flow, counterflow, shell and tube with one shell pass or n
  shell passes, the three cross-flow cases, and C_r = 0. Their C_r = 1
  and C_r = 0 limits are cases of their own. ``evaluate("NTU", ...)``
  gives NTU from an effectiveness. ``textbooks.bergman7`` adds their
  chapter 11 equation numbers. The set's ``applies_to`` gains
  ``equipment`` and ``arrangement``. The formula checker's unit check no
  longer warns when its made-up values put a logarithm out of its
  domain.
- A negative operand after another operator, or as the base of a power,
  is shown in parentheses, in the symbolic line, the numeric line and
  ``#=`` lines: ``a \cdot \left( -b \right)``, ``{\left( -a \right)}^{2}``,
  ``a + \left( -b \right)``, where ``a \cdot -b`` and ``a + -b`` were
  shown before. This covers a value that is negative, such as a
  ``\Delta h`` of −73.6 kJ/kg, as well as a minus sign written in the
  code. ``-a**2`` is still shown as ``-a^{2}``, and a ``$…$`` atom as
  written.
- kiloJoule bundles the Latin Modern Roman text fonts (regular, italic,
  bold, bold italic; about 460 KB), so figures look the same on every
  machine and match LaTeX documents and notebook math.
  ``kilojoule.fonts.register()`` adds them to matplotlib and returns the
  family name; nothing changes until it is called. The fonts are
  unmodified and under the GUST Font License (LPPL 1.3c), so the
  package's license is now ``MIT AND LPPL-1.3c``: MIT for kiloJoule's
  code, LPPL for the fonts. See ``kilojoule/font_data/NOTICE.md``.
- An unknown temperature (``Unknown("degC")``, or an undefined ``T_s``)
  is labeled in the unit temperatures are shown in, as a known one is:
  ``kj.Summary()`` of a Find section showed "unknown K" in a notebook
  set up with T in degC. An expression of unknowns keeps K.
- The solver (roadmap feature 4). With ``solver.enabled`` on
  (``kj.setup(..., solver={"enabled": True})``) or ``%%kilojoule
  --solve``, a cell's equations with unknowns are solved after each
  statement: ``==`` statements, assignments whose right side uses an
  unknown, and an assignment of a value to a name that's an unknown from
  an earlier line, which keeps both lines (D31). Equations from earlier
  cells count. Each solvable group is solved symbolically (SymPy, up to
  5 s), then numerically with the notebook's own expressions, so a
  property call such as ``water.h(T=T[2], x=0)`` works
  (``solver.method``: ``"auto"``, ``"symbolic"``, ``"numeric"``). The
  output says which lines it combined (by ``eq:`` label number, else by
  line) and gives the values. A root is never picked quietly: more than
  one, within the bounds, needs a guess or bounds
  (``Unknown(..., guess=..., bounds=...)``); temperatures, pressures,
  masses and the like are positive, and a quality is between 0 and 1,
  by default. Solved values are ordinary values in the namespace or the
  table, highlighted in the new ``solved`` style (shaded lime) where
  later lines use them, and running a cell whose equations gave one
  clears it first, so a re-run shows what the first run showed. See
  docs/solver.md. Turning the solver on no longer warns. With it off,
  nothing changes.
- With the solver on, a line shown with unknowns is drawn again once the
  solver gives them values: as a full calculation, the values
  substituted and the result, or for ``==`` checked. Only lines in the
  cell that solves; the rubric gets the full form too.
- A ``#[solve=numeric]`` marker (or ``symbolic``, ``auto``) on an
  equation's line chooses how the solver solves the group of equations
  with it, whatever the cell's method; equations of one group asking for
  different methods leave it unsolved, with a note. ``solver.time_limit``
  (default 5 s) is a setting: how long SymPy may try for a symbolic
  solution.
- With the solver on, a later cell's solve draws an earlier cell's
  lines again too, updating that cell's output where it is, with a note
  naming the cell whose solve did it; the lines show their unknowns
  again if the values are cleared. A line is drawn with the values its
  names had when it ran. In a kernel, "cell [n]" in the solver's
  output was one too high (IPython 9); it's the cell's number now.
- A checked equation with a solved function at a point on one side and
  zero on the other, such as an insulated tip's
  ``kj.at(kj.d(theta)/kj.d(x), x=L) == Quantity(0, "K/m")``, is checked
  against the size of the solution there: its largest term in closed
  form, or its largest value from where a numeric solution starts. It
  was shown as not holding (≠) for the float noise left after the terms
  cancel.
- Differential equations from heat conduction (ME325 Module 2). A
  second-order equation with floats in it, such as a plane wall's
  ``k*kj.d(T, 2)/kj.d(x)**2 + qdot == 0`` or a fin's, is solved in closed
  form: ``dsolve`` gets each float as a symbol and the numbers go back
  into its solution (with the floats themselves it recursed past the
  time limit, and exact fractions made first-order equations take
  minutes); an oscillating solution is solved again with the floats, for
  its real form. A bare 0 on one side of an equation has the other
  side's units (it was "units don't match"), and doesn't set an unknown
  function's units: a function keeps its name's units when the equation
  fits them. ``kj.at`` of an expression with an unknown function keeps
  its point until the solution is in, so ``kj.at(r*kj.d(T)/kj.d(r), r=0)``
  is a cylinder's center condition rather than 0, and a point where the
  solution has 0 times infinity is worked out after simplifying, or as a
  limit. The order of ``kj.d(r*kj.d(T)/kj.d(r))/kj.d(r)`` is 2, so both
  conditions are used. In a check row, a side that agrees with an exact
  0 is shown as 0 (``0 K/m = 0``, not ``3.6e-15 K/m = 0``), and a zero
  is shown without its sign.
- Unknown functions and variables from calls (roadmap feature 4, step
  5, D110-D114): in a ``%%kilojoule`` cell, ``T(t)``, ``q(r=R_o)`` and
  ``kj.d(T)/kj.d(t)`` with T or t not defined make t an independent
  variable and T an unknown function of it, with no declaration.
  ``T(t, x)`` is a function of two variables, its derivatives partial
  (shown with a partial sign); the solver reports that partial
  differential equations aren't solved yet. A variable takes the units
  of the first value the cell gives it, else the new ``solver.variables``
  setting (t in s; x, y, z, r in m). A function takes its name's units
  if they fit its first equation, else the equation's. A table column of
  the same name (T, x, q from ``kilojoule.symbols``) is replaced, as
  ``T = Unknown(..., of=t)`` replaces it; the cell's list says so, and
  ``T[2]`` then says why it isn't the table's. A function's value at a
  point can be given by its variable's name, ``T(t=t_0)``, and ``T(t)``
  is T itself.
- Equations with no derivative in the solver (roadmap feature 4, step
  5, D108-D109): a name given an expression of unknown functions, ``q =
  UA*(T - T_inf)`` with T unknown, is an unknown function of the same
  variable, so ``m*c_p*kj.d(T)/kj.d(t) == -q`` solves; before, T was
  then reported as not solvable. An equation of unknown functions with
  no derivative (``T_2 == T_1 - dT``) is rearranged by SymPy for the
  function with no derivative and put into the differential equations;
  one it can't rearrange is reported.
- Systems of differential equations in the solver (roadmap feature 4,
  step 5): unknown functions whose equations hold each other are solved
  together, with ``dsolve`` or by shooting their states together, one
  equation for each function, of any order. A function short of an
  equation waits; more equations than functions, or one with no
  derivative of a function, is reported as not solved.
- Integrals (roadmap feature 4, step 5, D107): ``kj.Integral(f, (t, a,
  b))`` is the integral of ``f`` from ``t = a`` to ``b``, shown with its
  limits as on a ``#=`` line: a value when everything in it is known
  (``scipy.integrate.quad``), an equation for the solver when it has an
  unknown (a limit, a value in ``f``, or an unknown function, solved
  after the function). ``kj.Integral(f, t)`` is the antiderivative, a
  function of t that is 0 at t = 0.
- A solved function works in arithmetic (D106): ``UA*(T - T_inf)`` with
  T solved is a function of t, shown in closed form, so a line reads the
  same before and after T is solved. Before, it was an error.
- Differential equations in the solver (roadmap feature 4, step 5,
  D100–D103). ``t = kj.Variable("min")`` declares an independent
  variable and ``T = Unknown("degC", of=t)`` an unknown function of it;
  ``kj.d(T)/kj.d(t)`` is its derivative (``kj.d(T, 2)/kj.d(t)**2`` the
  second), ``T(t_0)`` its value at a point, and ``kj.at(f, x=L)`` an
  expression at a point. A differential equation and its conditions,
  written as equations (``T(t_0) == T_0``), are solved with
  ``sympy.dsolve`` and the conditions, or numerically by shooting;
  initial- and boundary-value problems both work, and an unknown in the
  equation (``UA``) is solved with it from one more condition. The
  report shows the closed form, or that it was solved numerically. A
  solved function is a function in the namespace: ``T(t_2)``,
  ``T(times)`` for a plot, and equations that use it
  (``T(t_drink) == T_drink``) are solved after it. A numeric solution
  is integrated as far as it's used. ``sympy.solve`` keeps the floats of
  an equation with an exponential or the like as they are, which it
  otherwise turned into fractions that could keep it busy past the time
  limit.
- ``setup(profile=...)`` with a profile no settings file defines warns
  (``ProfileNotFoundWarning``, with where it looked and any near-miss
  name) and goes on with the preset's defaults, instead of stopping, so
  a notebook copied away from its course's ``kilojoule.toml`` still
  runs; its one-line summary says the profile wasn't found. A profile
  that is found but has a bad setting is still an error.
- ``kj.Sources()``, for a notebook's last cell, lists the sources its
  solution used since ``kj.setup()``: the equations and correlations of
  ``kj.formulas``, the property data (by property: water's equation of
  state, and its viscosity paper only if a viscosity was evaluated) and
  the software (kiloJoule, and CoolProp and PYroMat when they supplied
  values, with versions), each with what it was used for.
  ``software="all"`` adds Pint, NumPy, SymPy, SciPy, pandas and
  Matplotlib; ``.bibtex()`` gives BibTeX. See docs/sources.md.
- ``kj.Sources()`` tells properties the solution used from those
  ``states.fix()`` only put in the states table: each entry gets a
  "States table only" line. A stored value counts as used when the
  notebook's code reads it (``h[2]``, ``states[2, 'h']``, iterating a
  column or range), reads a ``Delta_`` entry made from it, or draws the
  state on a property diagram; ``Summary()`` and table displays don't.
- ``kj.Sources()`` cites humid air's viscosity and thermal conductivity:
  the mixing rule CoolProp's HAPropsSI uses (Tsilingiris 2008, Wilke
  1950) and the dry air and water papers behind it. HAPropsSI evaluates
  the water vapor as saturated vapor at the total pressure, not at the
  air's temperature: under 1% below 40 degC, up to about 3% for
  saturated air at 60-90 degC. kiloJoule keeps CoolProp's values.
- ``CITATION.cff`` says how to cite kiloJoule (GitHub's "Cite this
  repository", Zenodo); ``kj.Sources()`` reads kiloJoule's entry from it.
  Update its ``version`` and ``date-released`` with each release.
- ``realfluid.Properties(...).references`` and ``.source`` now include
  the papers CoolProp cites for the fluid (equation of state, viscosity,
  thermal conductivity), read from CoolProp's own bibliography.
- **Breaking:** a notebook starts with ``import kilojoule as kj`` and
  ``from kilojoule.symbols import *``, then ``kj.setup(...)``.
  ``kilojoule.symbols`` binds the math functions, ``Quantity``, ``qty``,
  ``Unknown`` and every column (``T``, ``p``, ``q``, ``Wdot``,
  ``Delta_s`` …); everything else is ``kj.<name>``: ``kj.setup``,
  ``kj.states``, ``kj.processes``, ``kj.realfluid``, ``kj.Summary``,
  ``kj.Equation``, ``kj.formulas`` and the rest. ``from kilojoule import
  *`` now gives the math, ``Quantity``, ``qty`` and ``Unknown`` only, and
  no longer gives ``np`` or ``plt``. ``moody_friction_factor`` is
  ``kj.formulas.moody_friction_factor``; ``properties_dict`` is gone.
  ``kilojoule migrate`` rewrites a notebook (rule
  ``kj-namespace``); the template shims still give the old names until
  1.0. ``%%kilojoule`` drops ``kj.`` from what it shows. See
  docs/migrating.md.
- ``qty`` is ``Quantity``: ``qty(300, "K")`` or ``qty("300 K")``.
- Mixture rules for substance units (D19). Amounts of different
  substances add to a plain amount (kg_water + kg_a is kg; N_CO2 + N_H2O
  + N_N2 is kmol, whatever the order), which takes on a substance in a
  product, a conversion or a table row, never in a later sum. Breaking:
  these sums raised ``DimensionalityError`` before. With a mixture per
  amount in the units, the sum is the mixture's: y_N2·M_N2 + y_O2·M_O2 in
  kg_a/kmol_a. A component's fraction cancels next to a quantity with no
  mass or mole units (y_O2·p in kPa). Values per amount of different
  substances still don't add, and the error suggests weighting by
  fractions. Air and humid air are mixtures; ``units.define_mixture()``
  declares another. Comparisons don't mix substances.
- ``kj.Mixture({"CO2": 3, "H2O": 4, "N2": 18.8}, abbreviation="P")``
  declares a mixture as a substance of its own (feature 18, D62), with
  units kg_P and kmol_P; ``kj.idealgas.Properties(products)`` and
  ``kj.realfluid.Properties(products)`` evaluate it, or ``model=`` in one
  line. The abbreviation is required. Its h includes the components'
  enthalpies of formation and s is absolute, in both modules. Real-fluid
  mixtures go through CoolProp, with an error for a pair it has no
  interaction parameters for and for a failed flash.
- A species table (D63): a states column's second index is a species,
  ``N[2, 'CO2']``, ``y[2, 'CO2']``, ``p_i[2, 'CO2']``, ``h_molar[2,
  'CO2']``, written species first in ``%%kilojoule`` (N_CO2,2). ``fix()``
  fills a mixture state's species rows (fractions, molar masses, partial
  pressures, amounts, and h̄, s̄ and ḡ for an ideal gas), and a state
  shows them under its row once the notebook uses one. A plain fraction
  there takes on the state's mixture (kmol_N2/kmol_P). New columns
  ``p_i``, ``h_molar``, ``s_molar`` and ``g_molar``, shown once used;
  ``from kilojoule.symbols import *`` binds them, and their ``Delta_``
  columns but ``p_i``'s. Breaking: a states column's other two-part
  indices (``T[2, 3]``) raise ``KeyError`` instead of naming a state
  "(2, 3)".
- ``kj.Mixture(species='P')`` (D64) reads its composition from state P's
  species rows (``N``, else ``y``, ``m`` or ``mf``) each time it's used,
  and becomes state P's substance. ``idealgas`` and ``realfluid`` objects
  of it rebuild when the rows change. In ``%%kilojoule``, an unknown
  amount leaves its properties unknown and the cell carries on; outside,
  ``kilojoule.mixtures.UnknownComposition`` names the unknown amounts.
- A states column ``g``, the Gibbs function per unit mass, with
  ``Delta_g``. Shown once used. ``from kilojoule.symbols import *`` binds
  ``Delta_g`` but not ``g``, which would replace a notebook's gravity:
  the column is ``kj.g``, and ``g[2] = …`` in a ``%%kilojoule`` cell binds
  it.
- Processes with several inlets and outlets (D65):
  ``kj.processes.add('mix', [1, 2], 3)``, ``kj.processes.add('hx', [1,
  3], [2, 4])``. Their ``Delta_`` columns of amounts, volumes and
  exergies are Σ out − Σ in; the per-amount ones stay empty. New process
  columns weight each state's value by its own amount, for every
  process: ``Delta_U``, ``Delta_H``, ``Delta_S``, ``Delta_G`` (from m,
  or N·M) and their rates ``Delta_Udot`` … (from mdot), and the sums
  ``H_in``, ``H_out``, ``Hdot_in``, ``Hdot_out``. ``Delta_Vol``,
  ``Delta_Vdot``, ``Delta_X`` and ``Delta_Xdot`` use m·v, mdot·v, m·phi
  and mdot·psi for a state with no value of its own. A cycle whose states
  have mdot now shows ``Delta_Udot``, ``Delta_Hdot``, ``Delta_Sdot`` and
  ``Delta_Gdot`` in its processes table; a state with no ``g`` uses
  h − T s. ``setup("humid air")`` now fills the ``Delta_`` columns too,
  as ``setup("thermo")`` does.
- Reactions as processes (D66): ``kj.processes.add('burner', ['F',
  'A'], 'P', reaction="C3H8 + 5 (O2 + 3.76 N2) -> 3 CO2 + 4 H2O + 18.8
  N2")`` fills the states' species amounts (each coefficient in kmol, or
  scaled by ``basis=``) and substances, for any balanced gas reaction.
  ``H_in``, ``H_out`` and the weighted ``Delta_`` columns of a reacting
  process sum each species' molar value on the formation basis, and
  ``%%kilojoule`` writes ``H_in`` and ``H_out`` term by term. Reactions
  take groups in parentheses (``Reaction.reactants``, ``.products``),
  and ``kj.reactions.complete(fuel, air=…)`` writes out complete
  combustion with the air–fuel ratio. A pure substance's state takes its
  own species row (``N['F', 'C3H8']``). A value that doesn't fit a state
  no longer leaves the state's substance changed.
- Chemical equilibrium (D67): ``kj.equilibrium('P', reactants=['F',
  'A'], p=p['P'], T=T['P'])`` minimizes the Gibbs function under the
  element balances, as NASA's CEA does (Gordon and McBride, NASA
  RP-1311), over every neutral NASA gas of the reactants' elements (or
  ``species=[…]``), for any reaction. It fills the state's species rows
  down to a mole fraction of 5e-6 (``trace=``), its ``N``, ``T`` and
  ``p``. ``h=H_in['burner']`` (kJ, or kJ/kg) in place of ``T`` finds the
  adiabatic flame temperature. With no ``reactants`` the state's own
  atoms shift to equilibrium. In ``%%kilojoule`` it shows the problem and
  the composition. ``kj.reactions`` and ``kj.equilibrium`` load on first
  use. A reaction on a process run again now replaces all of its states'
  species rows, not only the ones it filled.
- The property modules give the Gibbs function: ``specific_gibbs_energy``
  (``g``) and ``molar_gibbs_energy`` (``g_molar``).
- Display forms on ``#=`` lines and in ``Equation("…")``: ``cancel(x)``
  strikes a term out (``cancel(x, 0, "steady")`` with the value it
  cancels to above it and a reason under it), ``d(E_cv)/d(t)`` is a
  derivative (``delta(Q)``, ``partial(p)``, ``d(T, 2)``; the d upright by
  default, ``params["display.differential"] = "italic"`` otherwise; the
  derivative of an operation, ``d(m*h)/d(t)``, is the operator d/dt
  applied to (m h)),
  ``(partial(s)/partial(p))[T]`` holds ``T`` constant, and ``Sum``,
  ``Product``, ``Integral`` and ``Limit`` take sympy's arguments;
  ``at(f, x=a)``, ``underbrace(x, "label")`` and ``tex.vec(V)`` too.
  With values substituted, a canceled term is left out (or is its value)
  and a sum's index or an integral's variable stays a symbol. ``$…$`` in
  an equation is raw LaTeX, a whole ``#= $…$`` line included, and
  ``a ~= b`` is shown as a ≈ b. See docs/rubrics.md.
- ``kilojoule.formulas``: ready-made laws, definitions and correlations,
  each with its source, assumptions, range, notes and cases.
  ``formulas.hilpert(Re_D=..., Pr=...)`` gives its output,
  ``.evaluate("Re_D", ...)`` any other symbol (numerically when needed),
  ``.solved_for("Re_D")`` the formula rearranged, ``.check(...)`` which
  conditions hold, and ``.code()`` plain Python to paste.
  ``Equation(formulas.hilpert, Re_D="Re_D_water", ...)`` shows one with
  the notebook's names. A value outside a formula's range warns;
  ``params["formulas.out_of_range"]`` can make that an error or turn it
  off. Formulas are TOML files in sets: 46 built in (thermodynamics,
  heat transfer, friction factors), plus your own in kiloJoule's config
  folder or a course folder next to its ``kilojoule.toml``; ``kilojoule
  formulas validate`` checks a set. See docs/formulas.md.
- Formulas in ``%%kilojoule``: ``#= formulas.NAME(...)`` shows one (with
  the cell's names, or ``.solved_for("x")``) and runs nothing; a
  calculation ``Nu_D = formulas.dittus_boelter(...)`` shows it written
  out, ``0.023 Re_D^{4/5} Pr^{0.3}``, with its name, source and case on
  a line underneath; ``x == formulas.NAME(...)`` checks it, and a bare
  call giving every symbol is an equation, checked. A value outside the
  formula's range is a note under the line rather than a warning.
- ``formulas.search("Nusselt")`` finds formulas by words in their name,
  output, description, what they apply to and assumptions, as a table
  with the ``applies_to`` keys and ranges left to narrow by;
  ``.where(flow="external")`` keeps the formulas that apply to a value
  and ``.where(Re_D=2e4)`` the formulas whose range admits a value,
  showing the case that applies. Each formula's name links to its
  section in the docs. ``kilojoule formulas docs OUT`` writes
  a page per set; the docs have a page for each built-in set, generated
  from the formula files at each build. A set of one's own links to its
  pages when its ``set.toml`` gives ``docs``.
- A formula can have figures (``[[figures]]`` with ``file``, ``caption``,
  ``alt``, ``credit`` and ``symbols``), schematics that show what its
  symbols measure. ``formula.figures`` shows them in a notebook, the
  formula itself shows them under its general form, and its symbol
  table refers each symbol to the figure that shows it (a link on the
  docs pages). In a notebook a search result's table has a column of
  thumbnails (``params["formulas.thumbnails"]``), and its ``.figures``
  shows those of the formulas it lists full size. The docs pages have
  them; ``%%kilojoule`` never shows them. A file with ``extends`` can add
  figures. The built-in friction factors and convection correlations
  come with schematics: tube flow, a rough tube, a cylinder and a sphere
  in cross flow, a flat plate, and free convection from a vertical
  plate, a horizontal cylinder and a horizontal plate (with a second
  figure for its length, A_s/P).
- The built-in formula sets cover the rest of an introductory course:
  Sieder–Tate, flat plates (laminar, turbulent, mixed), Zukauskas,
  Whitaker's sphere, Churchill–Chu, horizontal plates, Morgan, and the
  Prandtl, Nusselt, Grashof and Rayleigh numbers and film temperature;
  the second law (closed system, steady flow), pump and nozzle
  efficiencies, Carnot COPs, the ideal gas law, ideal-gas entropy
  changes and boundary work; Swamee–Jain. A case's condition can join
  comparisons with ``and`` (``"40 <= Re_D < 1000 and Pr <= 10"``), and
  a case can need an option and a condition both (``when = {
  orientation = "hot facing up", condition = "Ra_L < 1e7" }``). Ranges
  show large and small numbers as powers of ten.
- A formula's case can have an equation of its own: the formula
  ``moody_friction_factor`` is ``f = 64/Re_D`` up to Re_D = 2300 and
  Colebrook above. Its general form is shown as the cases' equations in
  a brace, a calculation shows the equation of the case its values
  decide, ``solved_for`` rearranges each, and ``code()`` computes the
  target in each branch. ``code(target=...)`` refuses a target the case
  depends on (Hilpert's ``Re_D``), which it wrote unrunnable code for.
  The laminar friction factor and Colebrook are its cases, not formulas
  of their own: ``formulas.laminar_friction_factor``,
  ``formulas.colebrook``, ``"Hagen–Poiseuille friction factor"`` and
  ``"Colebrook–White"`` reach it as aliases.
  A condition can join comparisons with ``or``: its range is ``Re_D <=
  2300 or Re_D >= 4000``, so a transitional Re_D warns.
- A formula's symbol can have a default (``default = 2300``, a number in
  its units or a string with units), used when a call leaves it out:
  ``moody_friction_factor`` changes from laminar to Colebrook at
  ``Re_cr``, 2300 unless given (``Re_cr=2000``), as the old function's
  ``Re_cr`` argument did, and its range follows it. A calculation's line
  underneath says which defaults it used; the symbol table, the docs
  pages and ``code()`` show them. A condition can compare two symbols
  (``"Re_D <= Re_cr"``), declared in the same units.
- Formula files: ``valid`` is now ``range``, and ``variants`` is folded
  into ``see_also`` (``formula.range``, ``formula.see_also``). A field
  kiloJoule doesn't know is still an error; the message gives a renamed
  field's new name, or says the file may need a newer kiloJoule.
  ``validate`` checks that each ``see_also`` entry is found, and a
  formula's display and its docs page link to them.
- ``formula.template()`` gives a call to paste, one argument a line,
  each a ``...`` placeholder with what it is and its units: options list
  their choices, and optional arguments (defaults, symbols only the
  range checks) are commented out. Each formula's docs section has it,
  in place of the one-line call, and a ``...`` left in is an error that
  says to replace it.
- Fixed: an unknown (or any colored role) failed to draw in an HTML
  export made with ``nbconvert`` ("Math Processing Error"), whose MathJax
  2 doesn't take ``\color`` as a switch. A colored symbol is now written
  ``{\color{red}{\underline{x}}}``, which MathJax 2 and 3, KaTeX and
  LaTeX all draw.
- New built-in formulas: the laminar flat plate's boundary layer
  thicknesses (velocity and thermal) and friction coefficients (local
  and average), from Blasius and Pohlhausen; Zukauskas for tube banks
  (``zukauskas_tube_bank``, aligned or staggered, with C_1 and m chosen
  from his table by the case and C_2 for fewer than 20 rows given); and
  Martin's correlation for a single round impinging jet
  (``martin_round_nozzle``). Blasius (1908, with NACA's public
  translation) and Martin (1977) join the bibliography. A template no
  longer marks a symbol "only when" a case uses it if a case's condition
  tests it, since every call needs it to choose the case.
- New built-in formula: the turbulent flat plate's boundary layer
  thickness (``flat_plate_turbulent_boundary_layer``, 0.37 x Re_x^-1/5),
  from von Kármán (1921), who joins the bibliography; Bergman's Eq.
  (7.35) with ``textbook="bergman7"``.
- New built-in formulas: Hausen's average Nusselt number for laminar
  flow in a tube's thermal entry region (``hausen``, Bergman's Eq.
  (8.57) with ``textbook="bergman7"``) and the Graetz number it uses
  (``graetz_number``). Hausen (1943) joins the bibliography, and the
  heat-transfer set's ``development`` facet gains "thermal entry".
  ``textbooks.bergman7`` also numbers Dittus–Boelter (8.60) and
  Gnielinski (8.62).
- New built-in formulas: the laminar hydrodynamic and thermal entry
  lengths of a circular tube (``laminar_hydrodynamic_entry_length``,
  0.05 Re_D D, from Langhaar (1942), who joins the bibliography; and
  ``laminar_thermal_entry_length``, 0.05 Re_D Pr D), Bergman's Eqs.
  (8.3) and (8.23) with ``textbook="bergman7"``.
- A notebook can cite its course's textbook:
  ``kj.setup("heat transfer", textbook="bergman7")`` makes a Hilpert
  calculation cite "Bergman et al. (2011), Eq. (7.52)" too. Without
  ``textbook=`` formulas cite no textbook, so a course with another book
  never sees these numbers (``params["formulas.textbooks"]``, a list for
  several). A course profile names it once for every notebook,
  ``textbook = "bergman7"`` under ``[profiles.me325]``; ``textbook=``
  replaces the profile's. The books ship with kiloJoule, in the built-in set
  ``textbooks``, a subset for each book and edition:
  ``textbooks.bergman7`` (Bergman, Lavine, Incropera and DeWitt, 7th
  ed.) numbers Hilpert, Zukauskas, Churchill–Bernstein, the flat-plate
  correlations (local and average, laminar and mixed) and Colebrook so
  far. The docs pages list
  every book's number under each formula, "In textbooks". A set's folder can
  hold subsets (``textbooks.bergman7``), which read their parent's
  ``applies_to`` and references; a folder of subsets alone joins the set
  of its name, so a course's ``formulas/textbooks/cengel6/`` adds a book
  to the built-in set, named the same way. The docs pages list a set's
  subsets, and a book's page the formulas it numbers.
- A table of processes, ``processes``, next to ``states``: ``q[2, 3]`` is
  the heat transfer of process 2→3 (``q['2-3']`` too) and ``Wdot['comp']``
  a process named for its equipment. ``setup("thermo")`` and ``setup("humid
  air")`` give it the columns ``q``, ``w``, ``Q``, ``W``, ``Qdot`` and
  ``Wdot``, which ``from kilojoule import *`` binds; ``%%kilojoule`` writes
  them :math:`q_{2\to3}`, and ``Summary()`` shows the table after the
  states. ``q.net(1, 2, 3, 4)`` adds a column's signed entries around a
  cycle, written out term by term in ``%%kilojoule``. A process can have a
  path (``processes[2, 3, 'path'] = 'isentropic'``, shown in ``%%kilojoule``
  as :math:`\mathrm{path}_{2\to3}` = isentropic), and
  ``Ts.plot_process(processes[2, 3])`` draws it from its states.
- With ``setup("thermo")``, the processes table has the change in each
  state property with units other than ``M``, ``R``, ``c_v`` and ``c_p``:
  ``Delta_h[2, 3]`` is ``h[3] - h[2]``, filled in from the states for
  each process whose states both have it, and worked out again whenever
  it's read or shown. ``from kilojoule import *``
  binds ``Delta_T``, ``Delta_p``, ``Delta_h``, ``Delta_s`` and the others.
- ``plot_process`` draws two states with the same entropy, and no other
  property in common, as an isentropic process, where it drew a dashed
  straight line.
- ``setup()``'s line says it empties the states and processes tables.
- In ``%%kilojoule``, an undefined name that starts like a column the
  processes table shows takes its units: ``q_in`` kJ/kg, ``Qdot_out``
  Btu/s in USCS (it was hp, from the exergy rate column).
- ``Summary`` and ``check_solutions`` show a name that is still a whole
  table column (``Wdot`` from ``from kilojoule import *`` before the
  notebook gives it a value) as they show an undefined name, where they
  showed the column's ``repr``.
- A table's column iterates its values, in the table's order of states:
  ``for v in h``, ``list(h)``, ``max(T)``. ``h.items()`` gives ``(state,
  value)`` pairs and ``h.states`` the states' IDs. ``1 in h`` still asks
  whether state 1 has a value, as for a pandas Series.
- **Breaking:** the column class ``kilojoule.organization.PropertyDict`` is
  now ``Column``, and its alias ``QuantityDict`` is gone. ``QuantityTable``
  keeps its name.
- In ``%%kilojoule``, each unit conversion is shown in the substituted
  form as a factor equal to one, as on paper:
  ``0.001 m³/kg · (5 MPa · (1000 kPa / 1 MPa) − 100 kPa) · (1 kJ / 1 kPa·m³)``.
  It covers a ``.to()`` ending the right side, a table column's units,
  terms of a sum in different units (the sum adds in the units the result
  needs), conversions inside an expression, square roots and the
  arguments of ``log``/``exp``. Temperatures get none. On by default;
  ``params["display.conversion_factors"] = False`` turns it off, and
  ``#[factors=off]`` or ``#[factors=on]`` decides for one line. Lines with
  unknowns (with ``#[show=snr]``), ``==`` checks, ``#=`` equations and
  ``Equation(...)`` show them too.
- The optimizer's syntax is reserved, ahead of the optimizer itself:
  ``Design(units, bounds=(low, high))`` or ``Design(units, values=[...])``
  declares a design variable, checked and listed with the cell's
  unknowns; ``maximize(...)``, ``minimize(...)``, ``target(objective,
  value)`` and ``tradeoff(maximize=..., minimize=..., target=...)`` check
  their arguments, and until the optimizer is added warn and change
  nothing. kiloJoule's ``minimize`` takes a quantity: scipy's is
  ``scipy.optimize.minimize``. ``#[plot]`` and ``#[table]`` are marker
  options for these calls' lines. A design variable has a style role of
  its own, ``params["styles.design"]`` (purple and boxed), so in
  ``%%kilojoule`` output it reads differently from an unknown, and its
  line reads *design variable*.
- A style can be ``shaded``: the symbol on a light background, like a
  highlighter (``Style("yellow", "shaded")``; light gray by default),
  drawn in black and at each size, which reads in grayscale too.
- In ``%%kilojoule``, a ``<``, ``<=``, ``>`` or ``>=`` statement
  (``x[4] >= 0.88``, ``0 <= x <= 1``) is a limit: shown and checked, as
  ``==`` statements are (✓, or the failed relation and by how much),
  where it used to show ``True`` or ``False``.
- The solver's syntax is reserved, ahead of the solver itself:
  ``Unknown(units, guess=, bounds=)`` takes a starting value and a range,
  checked and listed with the cell's unknowns; the ``solver.enabled``
  setting (off by default; ``setup(solver={"enabled": True})`` or a
  profile's ``[solver]``) and ``%%kilojoule --solve``/``--no-solve`` turn
  it on and off. ``solver.method`` chooses how it solves: ``"auto"``
  (symbolic first, then numeric; the default), ``"symbolic"`` or
  ``"numeric"``, also for one cell with ``%%kilojoule --solve numeric``.
  Until the solver is added, turning it on warns and changes nothing.
- Mass and mole quantities carry their substance (``kJ/kg_water``, shown
  as kJ/kg with a subscript w), so a calculation that mixes substances
  raises an error instead of giving a number. Property objects, the
  combustion tables and the substance registry's constants give values
  in their substance's units, and any registry substance can be written
  in a unit (``kg_CO2``, ``kmol_H2O``, ``lbm_R134a``). Plain kg and kmol
  take on a substance (2 kg + 3 kg_water is 5 kg_water; kg/s ×
  kJ/kg_water is kJ/s), and ``.to()`` with plain units drops it. **Breaking:**
  adding values of different substances raises ``DimensionalityError``;
  in particular, a plain number times a property value is not an amount,
  so ``1*h_CO2 + 2*h_H2O`` raises and ``Quantity(1, 'kmol')*h_CO2 +
  Quantity(2, 'kmol')*h_H2O`` gives kJ. Property results compared with
  ``.units == Quantity(1, 'kJ/kg').units`` no longer match. See
  docs/substances.md.
- A ``states`` table records each state's substance, in a ``substance``
  column shown first: set it (``states[1, 'substance'] = 'water'``), or
  let a property lookup or ``fix()`` set it. A column has one unit, shown
  in its header without a substance (``h [kJ/kg]``; a ratio such as
  ``kg_w/kg_a`` keeps both), and each state's value keeps its
  substance in it, so a combined-cycle table holds air and water states
  and ``h[2] - h[1]`` across them raises. A state's plain values take on
  its substance (``mdot[1] = 2 kg/s`` holds 2 kg_water/s), and a value of
  another substance raises ``DimensionalityError``. A ratio of two
  substances' values keeps its units (``w_net_P/w_in_R`` is in
  kg_R134a/kg_water, where it was a plain number), and a molar mass read
  from a table is no longer shown twice. **Breaking:** adding plain
  amounts of a table's components (``N['Ar'] + N['He']``) raises until
  mixtures are settled; ``.to('lbmol')`` drops the substances.
- Fixed: ``states.fix(state)`` without a property source raised
  ``UnboundLocalError`` instead of using the table's.
- ``states.fix()`` takes its arguments in one order: the state, the
  property object, then the known properties, as columns (``p, h``),
  values (``p[2]``) or by name (``h=h[2]``). Its report says which
  properties it used ("from p₂ and h₂") and lists the ones it couldn't
  find, with the reason, where it used to say "using previously defined
  values". A property not defined at a state (the quality of a
  superheated vapor) is left empty. **Breaking:** another order
  (``states.fix(12, p, x, water)``) raises ``TypeError`` with the call
  written the right way.
- A table iterates its states (``for state in states``, ``len(states)``,
  ``'2s' in states``), and ``states.columns`` maps the columns shown by
  name. Ranges take states by ID, with both ends included:
  ``states[1:4]`` gives state dicts, and ``h[1:4]`` is the h column for
  states 1 to 4, which ``Summary`` and ``check_solutions`` take
  (``Summary(h[1:4])``). ``T[1] = None`` and ``del T[1]`` remove an
  entry, and ``1 in T`` says whether state 1 has one. **Breaking:**
  ``states.columns`` is a mapping, not a list, and iterating ``states``
  gives state IDs. See docs/tables.md.
- Deprecated: humid air's ``h_w``, ``s_w`` and ``v_w`` (liquid or vapor
  water's properties), to be removed in 1.0. A ``realfluid`` water object
  gives the same values, in water's units; the warning names one with the
  humid air's convention. The humid-air preset's ``h``, ``s``, ``v``,
  ``psi``, ``c_p`` and ``c_v`` columns are generic (kJ/kg), so a water
  stream is a state of its own in them (``states.fix('w', water, T,
  x=0)``). **Breaking:** the preset has no ``h_w`` and ``s_w`` columns,
  and ``from kilojoule import *`` no longer gives those names; a plain
  value typed into ``h`` at a humid-air state stays plain, where it was
  taken as per kg of dry air.
- kilojoule now requires Python 3.14 or later (CoCalc runs 3.14). The
  coming syntax work uses newer Python features: ``match`` statements,
  exception notes and template strings (``t"..."``).
- Fixed: printing an unknown outside ``%%kilojoule`` (``print(Unknown('K'))``,
  ``str()``, an f-string or Jupyter's display) raised ``TypeError``. Its
  magnitude is a sympy expression, which the default number format
  can't take; it's now written as sympy writes it (``_unknown K``).
- Fixed: ``%%kilojoule`` could show a wrong substituted value inside an
  expression that converts units. It rebuilt the expression's code as
  text and dropped the ``.to(...)``: for ``Quantity(omega.to('').magnitude,
  'kg_water/kg_dry_air')`` it showed the magnitude before the conversion
  (2.0354 instead of 0.020088), and ``(L + dx).to('mm').magnitude``
  became ``L + dx.magnitude`` and showed ``??``. Values now come from the
  expression as written. Results were never affected.
- Fixed: the ``%kilojoule x = 1`` line magic raised ``IndexError``, and a
  ``%%kilojoule`` cell with two statements on one line (``a = 1; b = 2``)
  raised ``UnboundLocalError``.
- Fixed: ``%%kilojoule`` misread a statement that came after non-ASCII
  text (``"Δp"``, ``°``) on the same line, because Python's parser counts
  those positions in bytes: ``label = "Δp"; dp = p_1 - p_2`` assigned
  ``p``. A statement after a semicolon that continued onto the next line
  raised ``SyntaxError``, and an expression spanning lines was shown with
  text missing.
- Fixed: in ``%%kilojoule``, each output (a string, an equation, an
  expression's value, a comment) is a Markdown block of its own, with a
  blank line after it. Outputs were joined by a single newline, so
  without ``--comments`` two strings ran together into one paragraph,
  text ran into the equation after it, and a heading after a state table
  (``states.fix(...)``, which is HTML) showed as ``#### State 2`` text.
  Strings no longer need a ``\n`` at either end, and ``""`` is no longer
  needed as a spacer; both still work and change nothing.
- In ``%%kilojoule``, a multi-line string is indented like a docstring
  (``inspect.cleandoc``): the indentation its lines share is removed, so
  indenting the text inside ``"""..."""`` doesn't turn it into a code
  block. Blank lines at its start and end are dropped.
- Fixed: in ``%%kilojoule``, a call that returns ``None``
  (``mdot.ito('kg/s')``, ``store_solutions(...)``) showed a line saying
  ``None``. It now shows nothing, as in an ordinary cell.
- Fixed: ``%%kilojoule --comments`` showed the first line after the cell's
  last statement twice, the first time with its beginning cut off, and
  dropped a comment at the end of the cell's last line. Comments are now
  found with Python's tokenizer. A comment at the end of a statement's
  line is shown right after it, as a paragraph of its own; a decorator
  line (``@...``) is no longer shown as a comment; and a cell of only
  comments shows them. ``kilojoule.display`` no longer has
  ``source_before_node``, ``source_between_nodes``, ``source_after_node``
  and ``strip_leading_hash``, and ``get_node_source`` returns only the
  source.
- Fixed: in ``%%kilojoule``, a value converted inside an expression is
  shown in the new units. ``T[0].to('K') * S_gen`` showed 20 °C in place
  of 293.15 K: only a plain name was converted, with the units read from
  the code of the ``.to()`` argument, so units in a variable
  (``.to(units)``, ``.to(ureg.kPa)``) showed ``??``. A conversion that
  ends the right side shows the value before it and then the result, for
  a plain name as already for ``T[2]``: ``T_5 = T_2 = 20 °C = 293.15 K``.
  ``.to_base_units()`` and pint's other conversion methods are shown like
  ``.to()``, not as a function.
- Fixed: ``%%kilojoule`` showed nothing for ``sum(x)`` unless ``x`` was a
  list comprehension: a generator (``sum(y[i] for i in comps)``), a
  name, a list written out, ``np.sum(x)`` and ``x.sum()`` all came out
  empty. Sums and products are now shown with their terms:
  ``\sum_{i \in comps} y_i = 0.55 + 0.3 + 0.15``, ``\sum_{i=1}^{n}`` for a
  ``range``, ``a + b + c`` for ``sum([a, b, c])``, and ``\prod`` for
  ``math.prod``, ``np.prod`` and ``x.prod()``, which were shown as a
  function. More than three terms show the first and last, without the
  brackets they had, and a sum multiplied by something is in
  parentheses. A list comprehension's string values are shown as text;
  they were evaluated as code.
- Fixed: a variable name that sympy also uses was shown as sympy's
  object: ``beta`` as B, ``E`` and ``I`` as e and i, ``max`` as Max, and
  ``Q``, ``N``, ``S`` and ``Lambda`` as code text. A difference written
  ``Delta_X`` could come out in the wrong order (A Δ for ``Delta_A``,
  T δ for ``delta_T``) or as text (``Delta*S``). Capital Greek letters
  that look like Latin ones (``Eta``, ``Rho``) became H and P, and a name
  ending in ``hat``, ``abs`` or ``mag`` got an accent or absolute-value
  bars (``what`` as ŵ, ``Pabs`` as \|P\|). kilojoule now writes names as
  symbols itself and no longer imports sympy. Every name in the course
  notebooks renders as before. kilojoule's own ``set_latex`` entries for
  ``gamma``, ``Gamma``, ``N`` and ``Q``, which worked around this, are
  removed. sympy is still installed with kilojoule, for notebooks that
  use it.
- Fixed: ``T_prime_1`` gave broken LaTeX (``T'_\{1}``), and a ``molar``
  name with a subscript before ``molar`` kept a stray comma
  (``h_f_molar`` as ``\overline{h}_{f,}``).
- A quoted index in ``Summary`` and ``check_solutions`` (``s['2s']``,
  ``T['exit']``) is shown as its text, as in ``%%kilojoule``, instead of
  in typewriter type. Anything else that isn't a name, such as an
  expression index (``A[n, n - 1]``) or a ``check_solution`` key with a
  prefix (``'Exam 1 S_gen'``), is shown as code; it came out as broken
  LaTeX.
- kilojoule's own rules for variable names (``Delta_`` differences,
  primes, ``_bar`` and ``_dot``, ``inf``, ``to``, ``equals``,
  ``dimensionless`` and ``rel_hum``) match whole parts of the name
  between underscores, instead of text anywhere in it. Every name in the
  course notebooks renders as before. Fixed: ``x_barrier`` became
  ``xbarrier``, ``T_primed`` showed a placeholder word, ``T_prime_prime``
  showed one prime, ``T_Delta_x`` had a stray comma, ``Delta_1`` showed
  as code, ``inf_x`` wasn't ∞, and ``theta_dimensionless`` left an empty
  subscript.
- The ``set_latex`` rule tables are now ``pre_latex_substitutions`` and
  ``post_latex_substitutions``, and hold only rules added with
  ``set_latex``. The old names, ``pre_sympy_latex_substitutions`` and
  ``post_sympy_latex_substitutions``, refer to the same tables.
- Fixed: ``%%kilojoule`` dropped the parentheses after a minus sign, so
  ``w_in = -(w_12 + w_34)`` was shown as ``-w_12 + w_34``. A negative
  number written in the code is substituted as ``-2``, not ``-(2)``.
- ``%%kilojoule`` shows every kind of expression as math. ``//``, ``%``,
  ``@``, ``not``, and unary ``+`` and ``~`` showed as a blank space; they
  are now ⌊a/b⌋, ``a mod b``, ``A x`` (the factors side by side),
  ``not a``, ``+a`` and ``~a``, and ``&``, ``|``, ``^``, ``<<`` and ``>>``
  have symbols too. Comparisons, ``and`` and ``or``, conditional
  expressions, tuples, sets and dicts were shown as their code (a dict
  lost its braces):

  - A comparison is in parentheses, with ``==`` as =? so it isn't read as
    one more step of the equation: ``laminar = (Re < 2300) = (1500 <
    2300) = True``.
  - A conditional expression (``a if test else b``, and a chain of
    ``else ... if``) is shown as cases, one per row, and each form of the
    equation on its own line.
  - A tuple is ``(a, b)``, also as an assignment target (``p, q = ...``),
    and ``A[i, j]`` has the subscript ``i,j``. A dict's string keys are
    in quotes.
  - ``True``, ``False`` and ``None`` are upright, and a tuple, dict or set
    value is shown with its items formatted like other values.
  - What is still shown as written (a lambda, an f-string, a set or dict
    comprehension) is shown as code that can't break the LaTeX.

- Fixed: ``x.plus_minus(u)`` showed numbers in place of the symbols, and
  raised an error unless ``u`` was a number written in the code. It now
  shows ``x ± u`` and then the values, ``(300 ± 0.5) K``. ``u`` can be any
  expression, a quantity in other units, or ``error=u``. A relative
  uncertainty (``relative=True``) is ``x ± 2.5%`` for a number, else
  ``x (1 ± u)``. A value with an uncertainty, and a result calculated from
  one, was shown as text, ``(30.100 +/- 0.753) foot``; it is now LaTeX,
  rounded to two significant figures of the uncertainty: (30.10 ± 0.75) ft.
- Fixed: in ``%%kilojoule``, a string result was cut to its first five
  characters: ``ignition = 'compression'`` showed ``compression =
  compr``, and ``Summary`` showed ``compr``.
- Fixed: ``str()``, ``print()`` and an f-string of a value with an
  uncertainty (``x.plus_minus(u)``) raised ``ValueError``: pint passed
  the ``~`` of kilojoule's default format to the uncertainties package,
  which rejects it. They now give ``(20.000 ± 2.500) mph``.
- Markers in ``%%kilojoule`` cells take display options, which change the
  notebook as well as the rubric (see ``docs/rubrics.md``): ``#[hide]``
  runs a line without showing it, ``#[box]`` boxes its result, and
  ``#[show=sr]`` picks the stages it shows (``s`` symbolic, ``n`` numbers
  substituted, ``r`` result), with or without ``--no-progression``. A
  marker at the end of a line applies to it, and one on its own line to
  the line below. Display options combine with a rubric item's:
  ``#[3 show=r box] Compressor power``. A line's ``show=`` letters are
  also its rubric display, unless the marker has its own letters, the
  cell has ``--rubric``, or ``set_rubric_display()`` is set.
- Fixed: a comment that starts like a marker but has a word kilojoule
  doesn't know (``#[3 bxo]``) was silently an ordinary comment, so its
  item was missing from the rubric. kilojoule now warns about it when the
  cell runs and when the rubric is exported. It also warns about display
  options that can't apply: with no line to attach to, ``box`` on a line
  that isn't a calculation, or in Markdown or a cell without
  ``%%kilojoule``.
- Fixed: ``%%kilojoule --no-progression`` showed a value written in the
  code twice, ``x = 5 = 5``. Like the default display, it now skips a
  step that repeats the one before.
- ``%%kilojoule`` shows an augmented assignment, ``x += y``, as
  ``x = x + y``, with the value ``x`` had before it, then the result,
  at the top level and in the body of an ``if``, ``for`` or ``while``
  statement. It showed nothing. ``-=``, ``*=``, ``/=``, ``//=``, ``**=``, ``%=`` and
  the others likewise. The statement still runs as written, so
  ``L += [2]`` extends a list in place.
- ``%%kilojoule`` shows an ``if`` statement: the branch that ran, introduced
  by its condition with the values it had, "Since Re = 27483 ≥ 2300:".
  It showed nothing. The statement runs once, as Python runs it, and the
  branches that didn't run aren't shown. An ``else`` reverses the last
  condition (``<`` to ≥, ``==`` to ≠, ``in`` to ∉); a condition that
  doesn't reverse simply is shown as "Since (…) is false". A marker on
  the ``if`` line makes one rubric item of what it showed, and
  ``#[hide]`` runs it without showing it.
- ``%%kilojoule`` shows a ``for`` loop: each assignment in its body once,
  with the values the loop variable takes (``i ∈ comps``,
  ``state = 1, …, 11``), then a line per pass with those values in the
  subscripts (``ψ_1``, ``A_2,1``), the numbers substituted and the
  result. It showed nothing. A loop of more than 5 passes shows the
  first 4, ⋮ and the last; ``#[passes=8]`` or ``#[passes=all]`` on the
  ``for`` line, or ``%%kilojoule --passes 8`` for the cell, changes that.
  Strings and ``if`` statements in the body are shown in their place in
  each pass shown. The loop runs once, as Python runs it, so ``break``,
  ``continue`` and the loop's ``else`` work as usual. An error names the pass it happened in
  (``in the pass where i = 'propane'``), after the lines so far. A
  marker on the ``for`` line makes one rubric item of the loop's lines.
- ``%%kilojoule`` shows a ``while`` loop: each assignment in its body
  once, then ⋮ and the last pass's lines, with the number of passes
  ("after 5 passes"), as for an iteration that converges. It showed
  nothing. ``#[passes=3]`` on the ``while`` line, or ``--passes`` for the
  cell, shows the first passes as well. An error names the pass
  (``in pass 4``).
- ``%%kilojoule`` shows a loop inside a loop as one display: each
  equation in either body once, each loop's values after its first line
  (``i = 1, …, 3,  j = 1, …, 3``), then a line per pass with both index
  values (``A_2,3``), with a little space after each pass of the outer
  loop. The inner loop ran without being shown. Each loop is shortened
  on its own; ``#[passes=2]`` or ``#[hide]`` on the inner loop's line
  applies to that loop, and on the outer loop's line to every loop in
  it. A rubric marker anywhere in the statement makes one item of the
  whole display. A loop in an ``if`` in a loop is shown in its place in
  the pass, and ``#=`` lines in a nested loop are shown. An error names
  each loop's pass (``in the pass where i = 1, j = 1``).
- Breaking: ``%%kilojoule --repeat-for "i in comps"`` and ``--repeat-n N``
  (``-r``, ``-n``) are removed. Write the loop in the cell instead
  (``for i in comps:``), which ``%%kilojoule`` now shows as each equation
  once and a line per pass, with the values of ``i``. The old flags
  raise an error that says so, and so do ``Calculations``' ``repeat_for``
  and ``repeat_n`` arguments.
- New: ``kilojoule migrate NOTEBOOK.ipynb`` rewrites notebooks
  written for an older kilojoule, starting with the rule for the repeat
  flags. It shows the changes as a diff, and makes them with
  ``--write``, keeping the notebook's JSON formatting. Each later
  breaking change adds a rule. See ``docs/migrating.md``. The ME321
  example Ex13.1 is migrated.
- Fixed: when a ``%%kilojoule`` calculation raised an error, only its own
  equation was shown, not the output of the statements before it. The
  output so far is now shown, ending with the failing equation, for
  every kind of statement, and an error in an expression (``"text"``,
  ``x``) also names its cell lines.
- Fixed: after a ``%%kilojoule`` cell raised an error, ``Summary()`` in
  later ordinary cells displayed nothing.
- Fixed: ``to_numeric``, ``to_latex``, ``Summary``, ``Calculations`` and
  the other display functions ignored an explicitly empty namespace
  (``namespace={}``) and used the caller's instead.
- An error in a ``%%kilojoule`` statement now carries the statement's cell
  lines as a note in the traceback, instead of printing them above it.
- Debugging output goes through Python's ``logging`` instead of
  ``print``, each module to its own logger (``kilojoule.idealgas``,
  ``kilojoule._showcalc.render``, ...), and nothing is shown unless asked
  for:

  - ``%%kilojoule -v`` shows kilojoule's debug messages for that cell.
  - ``verbose=True`` shows the function's own module's messages for that
    call. This works on property lookups (ideal gas, real fluid, humid
    air, property tables), the plotting methods, ``hashq``,
    ``check_solution``, ``store_solution`` and ``QuantityTable.fix``. An
    ideal-gas or table ``Properties(..., verbose=True)`` shows them for
    all of that object's lookups.
  - ``with kilojoule.debug_logging(): ...`` shows them for a block of code.

  A stray debugging line, ``in source_before_node() -> single-line``, no
  longer appears under some cells.
- Fixed: ``verbose=True`` on ``plot_isobar``, ``plot_isotherm`` and the
  other ``plot_iso...`` methods showed nothing.
- Fixed: ``label_line`` (and the ``label=`` of the plotting methods)
  placed the label of a line drawn right to left slightly off the line:
  it took the x of one point and the y of the next. The label now sits
  on the line, turned to the line's direction on screen.
- Fixed: on a plot with a log axis (a p-h or p-v diagram), the arrow or
  label of a process drawn from two points could land well off the line,
  or outside the plot. The check for a log y-axis read the x-axis, and the
  log case spread points over both axes as if both were logarithmic.
  Positions along a line are now measured as the line appears on screen,
  so ``pos=0.5`` is halfway across the decades a line spans on a log
  axis. ``xcoor`` and ``ycoor`` now work for a two-point line too (they
  were ignored). On linear axes the only change is that a two-point
  line's arrow or label sits at its midpoint, not 0.5% of the line's
  length past it.
- An arrow or label on a line with no points (none of its points could be
  calculated) raises a ``ValueError`` that says so, instead of an
  ``IndexError``.
- Fixed: ideal-gas lookups work with PYroMat 3, now the minimum version
  (``pyromat>=3``). PYroMat 3 removed the ``T_s`` and ``T_h`` functions
  kilojoule called, so for every ideal gas a temperature from pressure
  and entropy, from enthalpy or from internal energy failed with
  ``AttributeError``, as did any property looked up through one, such as
  ``air.h(p=p2, s=s2)`` after an isentropic process. Isobars and isobaric
  processes on T-s diagrams came out empty, and the diagram failed.
- Ideal-gas lookups use PYroMat's own inverse functions (``T(s=...,
  p=...)``, ``p(T=..., s=...)``, ...) in place of kilojoule's solver for
  a temperature from entropy and density, its ``fsolve`` for a
  temperature from internal energy and its ideal-gas-law fallbacks.
  Those were less precise, so some values change in the fifth
  significant figure (a ``u`` of 260.10 kJ/kg is now 260.11); the new
  ones reproduce the given properties to within 1e-12. Solution checks
  round to three significant figures, so they aren't affected.
- An ideal-gas lookup whose properties don't fix the state, such as
  ``air.h(s=s1)`` or ``air.cp(p=p1)``, raises ``ValueError`` saying what
  it needs. It used to return ``nan``. Values that aren't properties of
  the gas (a mass flow rate that ``fix`` passes along) are still ignored.
- A positional argument whose units match no property now raises
  ``ValueError``, saying to pass it by keyword. Ideal-gas lookups used to
  print "Unable to determine property type" and go on, and humid-air
  lookups ignored the argument (also a dimensionless value outside 0 to
  1, which is read as relative humidity).
- ``plot_iso_line`` with an ``x_range``, ``y_range`` or ``alt_range``
  that doesn't have two values raises ``ValueError``. It used to print a
  message and then fail with ``UnboundLocalError``.
- The one-line message ``solution_hash`` shows for a failed check outside
  IPython goes to stderr, like other errors, instead of stdout.
- ``store_solutions`` skips a name that isn't defined (a variable that
  doesn't exist, or a state a property table doesn't have, such as the
  quality ``x[2]`` of a compressed liquid), stores the rest, and then
  warns with the names it skipped. It used to stop at the first one, so
  nothing after it was stored, and checking those answers showed no mark.
- Fixed: ``store_solution`` and ``check_solution`` given a temperature in
  degC or degF as ``value=`` raised "Boolean value of PlainQuantity with
  offset unit is ambiguous".
- ``set_latex(..., pre=True/post=True)`` patterns are now Python ``re``
  patterns (kilojoule no longer uses the third-party ``regex``). A
  pattern ``re`` can't compile is skipped with a logged warning instead
  of silently. ``re`` doesn't accept a look-behind with alternatives of
  different lengths, or a flag such as ``(?i)`` in the middle of a
  pattern: write ``(?<!a)(?<!bc)`` and ``(?i:...)`` instead. The
  built-in patterns, including the fluids ones, are converted and give
  the same LaTeX.
- Removed dependencies: ``regex``, ``rich``, ``icecream``, ``seaborn``
  (the plot style is matplotlib's own) and ``emoji``.
- Internal: ``%%kilojoule`` is split into parse, evaluate and render stages
  (``kilojoule._showcalc``), checked against the displays of 250 course
  notebooks (``tools/golden_outputs.py``).
- Fixed: on Python 3.13 and later, kilojoule functions that look up
  variables in the calling code (``to_numeric``, ``Summary``,
  ``Quantities``, ``check_solutions``, ...) showed ``??`` or failed when
  called from inside a function instead of at a notebook cell's top
  level. Python 3.13 changed a function's ``frame.f_locals`` to a proxy
  that ``eval`` won't accept (PEP 667).
- Removed ``inplace=True`` from pandas calls, which pandas 3.1
  deprecates.
- Fixed: with pint 0.26 or later, ``humidair.psychrometric_chart()`` and
  any ``plot_iso_line`` sweep along a °C or °F axis failed with
  ``OffsetUnitCalculusError``. pint 0.26 no longer allows multiplying an
  array by a temperature unit with an offset, so the swept values are now
  built with ``Quantity(array, units)``.
- Fixed: ``export_pdf`` scrambled multi-column equation blocks, such as
  ``Summary``/``Quantities`` with ``n_col=3`` or a hand-written
  ``a &= 1 & b &= 2`` row. It treated each column's ``=`` as another step
  of one equation and moved the values onto new lines under the wrong
  symbols. A block like this that is too wide for the page now wraps
  between columns instead: it uses the most ``symbol = value`` pairs per
  row that fit (leaving room for equation numbers), the same for every
  row so the columns stay aligned, and keeps the block's own row breaks.
  ``Summary`` blocks (LaTeX output) are now wrapped too; before, only
  Markdown cells and ``%%kilojoule`` output were. The standalone
  ``tools/pdf_export`` script has the same changes.
- Fixed: ``export_pdf`` failed with ``! Missing $ inserted.`` on any
  notebook with a humid-air state table. The units in its column headers
  (``kJ/kg_water``, ``kg_water/kg_a``) contain ``_``, which was passed to
  LaTeX unescaped. Header text outside the ``$...$`` symbol is now escaped.
  The standalone ``tools/pdf_export`` script has the same fix.
- ``export_pdf(output=...)`` writes the PDF to a file path, or into an
  existing folder as ``<notebook name>.pdf``; missing folders are created.
  ``filename`` and ``output`` are now the first two parameters, ahead of
  ``show_code``.
- ``export_pdf(filename=...)`` now works for a notebook outside the
  working folder: the PDF is built in the notebook's own folder, so its
  relative image paths resolve, and written next to it unless ``output``
  says otherwise. An existing PDF with the notebook's name is no longer
  overwritten mid-build, a failed export leaves the previous output in
  place, and nbconvert's ``_files`` image folder is removed afterwards.
- Grading a class with ``kilojoule.rubric`` (see ``docs/rubrics.md``):

  - ``build_grading_packets`` makes one PDF per problem with every
    student's paper pages and notebook PDF for it, each page stamped with
    the student's name, for grading a problem at a time. Each packet
    starts with a linked contents page (a section per student, with Paper
    and Code under it), and its bookmarks have the same sections.
    ``split_grading_packets`` splits the marked packets back into one PDF
    per student, with their scored rubric and title pages added. These need
    ``pypdf`` (``pip install kilojoule[grading]``).
  - ``write_score_sheet`` makes a formatted Excel workbook with a row per
    rubric item and a column per student (names turned 90°). Problems and
    parts are shaded bold bands, and only the cells to fill in are white.
    Item text is the rubric's in plain text (``T₁ = T₀+V²/(2·c_p) = 308.13
    K``), each further line of an item on its own row below it. ``key=``
    renders a PDF of the rubric with each row's id. Needs ``openpyxl``
    (``pip install kilojoule[grading]``).
  - ``fill_rubrics`` writes each student's scored rubric (and PDF) from the
    sheet, plus a totals CSV. A score can be entered for an item, a part or
    a whole problem; one with nothing entered under it stands for
    everything under it, which gets ``-`` in the rubric. In a problem with
    anything entered, every item must have a score from one of these, or
    from a mistake code that takes points off it; blanks and scores that
    don't add up are errors, all listed at once, and nothing is written. A
    problem with nothing entered is left ungraded. Codes are defined in a
    codes CSV, and their comments appear under the item in the rubric.
- Rubrics: ``-`` as a score (``[- / 4]``, ``( - / 20 )``) marks an item or
  part whose score is given above it; it renders as a dash and counts for
  nothing itself. A file with no problem headings can have a problem score
  line (``( 83 / 90 )``) at the top, before its parts.
  - Command line: ``kilojoule rubric sheet`` and ``fill``.
- ``export_pdf`` can put text in the page header and footer:
  ``header_left``, ``header_center``, ``header_right``, ``footer_left``,
  ``footer_center``, and ``footer_right`` (LaTeX ``fancyhdr``). The text
  is printed as written; ``{page}`` becomes the page number and
  ``{pages}`` the page count, e.g. ``footer_right="Page {page} of
  {pages}"``. All are empty by default except ``footer_center="{page}"``,
  which keeps the page number where it was; pass ``""`` to remove it.
- Relative humidity ``rel_hum`` displays as :math:`\phi`: ``rel_hum[9]``
  as :math:`\phi_9`, ``rel_hum_in`` as :math:`\phi_\mathrm{in}`, in
  calculations, summaries, state-table headers and rubrics.
- Substance-specific units show the substance as a subscript instead of a
  literal underscore: ``kJ/kg_water`` displays as kJ/kg with subscript w,
  ``kg_a`` and ``kg_dry_air`` as kg with subscript a, in ``%%kilojoule``,
  ``Summary``, rubrics, PDF exports, state-table headers and plot axis
  labels. Plain text (``str()``, ``print``) still reads ``kJ/kg_water``.
  The humid-air mass unit's short name is now ``kg_ha`` (was ``kgha``,
  which still works as input).
- A rubric marker on a ``Summary(...)`` or ``Quantities(...)`` line in a
  ``%%kilojoule`` cell (``Summary(['T_1', 'p_1'])  #[-]``) puts its
  ``symbol = value`` block in the rubric, in the same columns. Before, the
  rubric got only the marker's text, with a warning.
- ``combine_rubrics(..., author="Last, First")`` (``combine --author`` on
  the command line) writes the student's name in place of the manifest's
  ``author: student_name``, for making each student's grading copy.
- ``kilojoule.rubric.set_rubric_display("sr")`` sets how marked
  calculations appear in the rubric for the whole notebook. A cell's
  ``--rubric`` flag and a marker's own letters still take precedence.
- Importing kilojoule is about 6x faster: ``from
  kilojoule.templates.default import *`` takes ~0.9 s instead of 5-7 s.
  CoolProp, pyromat, sympy, pandas, matplotlib and scipy now load the
  first time they're used (e.g. CoolProp at the first
  ``realfluid.Properties(...)``), and pint caches its parsed unit
  definitions on disk. ``plt`` and ``scipy`` in the templates are
  stand-ins that import the real module on first use. kilojoule's plot
  defaults and pint's matplotlib support are applied whenever matplotlib
  is first imported, including by a notebook's own ``import
  matplotlib.pyplot``. ``realfluid.PropsSI``/``PhaseSI``/``FluidsList``
  and ``humidair.HAPropsSI`` still work. Templates that create property
  objects at import (``humidair_default``, ``humidair_USCS_F``) still
  load CoolProp right away.
- Displayed state tables (``states.display()``, ``fix()``, ``str(states)``,
  and the PDF export) now show each column with one number of decimal
  places, enough for 4 significant figures on its smallest value
  (``125.7``, ``3399.5``; ``0.4368``, ``6.7266``) instead of pandas' fixed
  6 (``125.733973``). Very small values switch to scientific notation.
  Override with ``display(decimals=...)`` (an int, or a dict such as
  ``{"T": 1}``) or per column with ``T.decimals = 1``; defaults are
  ``organization.table_sig_figs`` and ``table_max_decimals``.
  ``to_pandas()`` still returns numbers.
- ``QuantityTable.display(row=...)`` accepts an int state ID as well as a
  string.
- New ``kilojoule.rubric``: write a problem's grading rubric into its
  solution notebook with markers in comments (``#[3] label`` at the end of
  a ``%%kilojoule`` line, ``#[2] note`` on its own line, ``<!--[2] note-->``
  in Markdown), then ``export_rubric(pdf=True)`` writes
  ``<notebook>-Rubric.md`` (and a PDF) next to the notebook. Problem
  rubrics render on their own and combine into one assignment rubric
  (``combine_rubrics()``/``render_rubric()``, or ``kilojoule
  rubric``). The pandoc filter and LaTeX template ship with
  kilojoule. See ``docs/rubrics.md``.
- ``%%kilojoule --rubric LETTERS`` sets how the cell's marked calculations
  appear in the rubric: any of ``s`` (symbolic), ``n`` (numbers
  substituted), ``r`` (result). Markers never appear in the notebook, even
  with ``--comments``.
- Multi-character parts of variable names are now set upright
  (``c_p_air`` -> ``c_{p,\mathrm{air}}``), except named dimensionless
  groups (``Re``, ``Nu``, ...) outside subscripts and letter pairs like
  ``fg`` or ``xy``; see ``display.italic_multichar_exceptions`` and
  ``display.dimensionless_group_names``. ``T_inf`` now renders as
  ``T_{\infty}``.
- Fix ``export_pdf()`` stopping with ``! Double subscript.`` on an indexed
  variable whose name has its own subscript under a math accent (e.g.
  ``mdot_a[10]`` -> ``{\dot{m}_{a}}_{10}``, which MathJax accepts but
  LaTeX doesn't).
- kiloJoule has a logo: an element tile (``kJ``, with ``10³`` for kilo)
  beside a wordmark. It heads the README and the docs sidebar, and the
  docs have a favicon. The files are in ``docs/_static/logo``;
  ``uv run tools/build_logo.py`` rebuilds them from the Space Grotesk
  typeface.
- The Sphinx docs build again, ready for Read the Docs
  (``.readthedocs.yaml``). The module reference is generated from the
  docstrings again (the apidoc step failed on a missing ``pkg_resources``),
  the front page describes kiloJoule in place of the template text, and
  the Markdown guides (``docs/rubrics.md``, ``docs/roadmap.md``) are pages,
  with their callouts and Mermaid diagrams. The ``docs`` extra now installs
  ``myst-parser`` and ``sphinxcontrib-mermaid`` in place of the unused
  ``sphinx-rtd-theme``.
- New ``kilojoule.tables.combustion``, with tables shipped with
  kiloJoule and built from public data. ``Table("formation")`` has
  enthalpies and Gibbs functions of formation, absolute entropies and
  molar masses at 25 °C and 1 bar (94 substances). ``Table("fuels")`` has
  molar mass, density, enthalpy of vaporization, specific heat and heating
  values of 81 fuels: alkanes to n-dodecane and their common isomers,
  cycloalkanes, alkenes, alkynes, aromatics, alcohols, ethers, biodiesel
  esters, gasoline, diesel No. 1 and No. 2, natural gas, jet and rocket
  fuels, ammonia and hydrazines. ``Table("N2")``, ``Table("CO2")`` and so
  on give ideal-gas enthalpy (zero at 0 K), internal energy, absolute
  entropy and specific heat up to 6000 K for 37 gases: combustion
  products and their dissociation products, and the gaseous fuels.
  ``Table("air")`` gives the same per kg of air, with the relative
  pressure and volume. ``Table("Kp")`` gives ln Kf of each of those gases,
  and from it ln Kp of any balanced reaction among them
  (``A28.ln_Kp("CO + H2O <-> CO2 + H2", T=T)``). The data come from the
  NASA Glenn thermodynamic database (via NASA CEA), the NIST WebBook,
  CoolProp, and for gasoline, diesel and natural gas, US EPA defaults
  (40 CFR 1065 and 98) and GREET. Columns are named as in the textbook's
  Tables A-17 to A-28, so the tables replace them without a copy of the
  textbook's data. A formula matches however it is written (``CH4O``
  finds methanol). A formula isomers share (``C8H18``) gives the first
  listed (the isomer the textbook table lists, else the straight-chain
  one), and a substance listed in two phases (``H2O``) gives the gas;
  both warn with the new ``kilojoule.common.AmbiguousSubstanceWarning``,
  which repeats on every lookup. ``uv run
  tools/build_combustion_tables.py`` rebuilds the tables; see
  ``docs/combustion-tables.md``.
- New ``kilojoule.reactions``: ``Kp``, ``ln_Kp``, and the standard
  enthalpy, Gibbs function and entropy changes of any balanced reaction
  among the ideal gases above, from NASA's fits rather than a table, at
  any temperature they cover (arrays too).
  ``reactions.T("CO2 <-> CO + 1/2 O2", Kp=0.1)`` (or the ``T`` method of a
  ``reactions.Reaction``) finds the temperature for a given Kp, and
  ``p0=Quantity(1, "atm")`` gives Kp for pressures in atm. This is the
  recommended way to get Kp.
- Deprecated: ``kilojoule.tables.Cengel``. kiloJoule no longer includes
  Çengel and Boles's tables (they were never distributed, and the
  ``Cengel Data`` folder is no longer read). Importing the module warns
  with ``kilojoule.common.KilojouleDeprecationWarning``, which is
  always shown, and explains how to move to the combustion tables, and
  why realfluid is the recommended method. ``Cengel.Table("A17")`` to
  ``("A28")`` open their public replacements with a warning that names
  them, and ``Cengel.Table("A1")`` answers ``M``, ``R`` and critical-point
  lookups from realfluid. Other tables raise ``MissingDataFileError``.
  ``Cengel.Table(file=...)`` still reads a copy of a table. The values
  differ slightly from the textbook's: entropies are for 1 bar, not
  1 atm, and they come from NASA's data rather than the JANAF tables.
- Fixed: exact-match table lookups (``Cengel.Table`` tables with
  ``interpolate: False``, and the combustion tables) ignored an argument
  that matched no row. ``A26.ho_f_molar('C12H26', 'l')`` returned the
  gas row, and a fuel missing from the table returned ``None``. Such an
  argument now raises ``ValueError``, and a lookup with no arguments
  raises ``TypeError``. Keyword lookups (``ho_f_molar(formula='CO2')``),
  which raised ``KeyError: False``, work. A positional value matches a
  row if it equals any of the row's text columns.
- New ``kilojoule.solid``: thermal conductivity, specific heat, density
  and thermal diffusivity of 33 pure metals, ceramics and glasses
  (``solid.Properties("copper").k(T)``), from public data: conductivity
  from NSRDS-NBS 8 and 16, specific heat from NASA's fits for the solid
  phases, density from the X-ray densities of NBS Circular 539. A
  property with no public source yet (the specific heat of gold, say)
  raises the new ``kilojoule.common.MissingPropertyError``. ``uv run
  tools/build_solid_tables.py`` rebuilds the data; see
  ``docs/heat-transfer-properties.md``.
- ``kilojoule.solid`` has nine engineering alloys (``solid.materials("alloy")``):
  stainless steels 304, 316 and 347, aluminum 2219-T852, 6061-T6 and
  7075-T6, a dilute beryllium alloy, Inconel X-750 and Ti-5Al-2.5Sn. All but 316 come from the
  recommended tables of NASA CR-71699 (Touloukian, 1966), from 0.1 K or
  1 K to the melting range; 316 from the fits of Argonne report ANL-75-55
  (Kim, 1975), 300 K to 1700 K. Names ignore spaces and punctuation as
  well as case (``"SS 304"``, ``"AISI 316L"``, ``"6061-T6"``), and a bare
  ``"stainless steel"`` raises ``ValueError`` naming the three grades.
  ``.source`` says which rows the report extrapolated, estimated, or
  calculated from the Kopp-Neumann law.
- ``kilojoule.solid`` has 22 materials for low temperatures, from the
  curve fits of NIST's cryogenic material properties database (about 4 K
  to 300 K): aluminum 1100, 3003-F, 5083 and 6063-T5, stainless steel
  310, four nickel steels, Inconel 718, Invar, Ti-6Al-4V, Ti 15-3-3-3,
  cartridge brass, beryllium copper, nylon, Kapton, Teflon, PET, and
  G-10CR (normal and warp directions). There are two new categories,
  ``"polymer"`` and ``"composite"``. ``"stainless steel 316,
  cryogenic"`` uses NIST's fits for 316 below 300 K; ``"stainless steel
  316"`` keeps the Argonne fits from 300 K. The two differ by 9% in k at
  300 K, so a problem should use one of them throughout. Most of the new
  materials have no density yet, and some have no specific heat; asking
  for one raises ``MissingPropertyError``. ``tools/fetch_nist_cryogenic.py``
  copies the fits.
- ``kilojoule.solid`` gives the total hemispherical emissivity of ideal
  (clean, optically smooth) surfaces, ``solid.Properties("copper").emissivity(T)``
  (in full ``total_hemispherical_emissivity``; ``epsilon`` also works),
  from the recommended values of NASA CR-71699, Chapter III (DeWitt, Chua
  and Parrott, 1966): aluminum, beryllium, chromium, copper, iron, Armco
  iron, nickel, niobium, tin, titanium, aluminum 6061-T6 and 7075-T6,
  stainless steel 347, Inconel X-750, and the oxides of aluminum,
  beryllium, magnesium and silicon. ``.source`` gives the report's
  uncertainty and the temperatures where its curve is less certain. Real
  surfaces, oxidized or rough, emit far more. ``"silica,
  polycrystalline"`` is new, with only an emissivity so far; a bare
  ``"silica"`` raises ``ValueError`` naming the four silica entries.
  ``emissivity`` and ``epsilon`` are new adjustable shortcuts in
  ``kilojoule.aliases``.
- ``kilojoule.solid`` has pure beryllium (``"beryllium"``, ``"Be"``):
  conductivity, specific heat and density from NASA CR-71699's
  recommended tables (Tables I-2, V-2 and VI-2), from 0.1 K or 5 K to
  the melting point, 1556 K, with the conductivity the report's errata
  sheet corrects at 1 K.
- ``kilojoule.solid`` has 37 insulation, building and plastic materials
  near room temperature, with conductivity and density from the
  guarded-hot-plate measurements of NIST Standard Reference Database 81
  (NBS and NIST, 1932-1983): glass fiber and mineral wool, EPS, XPS,
  polyurethane foam, cellular glass, corkboard, loose-fill perlite,
  vermiculite and cellulose, silica aerogel and more
  (``solid.materials("insulation")``); plywood, gypsum board and plaster,
  four concretes, concrete block, clay tile brick, sand, asphalt, white
  pine and mahogany (``solid.materials("building")``); and acrylic,
  polyethylene, epoxy, silicone rubber and natural rubber (category
  ``"polymer"``). k is a straight line through each material's
  measurements, or their mean, and holds only over the temperatures
  measured (mostly 0 degC to 55 degC). ``.source`` names the records and
  their scatter. The database has no specific heats. A bare ``"concrete"``, ``"wood"``,
  ``"rubber"`` or ``"fiberglass"`` raises ``ValueError`` naming the
  choices. ``tools/fetch_nist_srd81.py`` copies only the records used,
  since NIST holds copyright in the database.
- ``kilojoule.solid`` has 158 materials, up from 103, and fewer missing
  properties, all from public sources:

  - Carbon steels (1010, 1020 or ``"mild steel"``, A36), alloy steels 4130
    and 4340, stainless steels 301 and 17-4PH, wrought and cast iron,
    aluminum 2024 and 5052, magnesium AZ31B, Inconel 600 and 625,
    Hastelloy X, manganese bronze, graphite, ice, silicon (no
    conductivity yet), window glass, 19 woods by species, clay brick,
    calcium silicate and other boards, PVC and solid polystyrene.
  - ``"Inconel 718"``, ``"Ti-6Al-4V"`` and ``"beryllium copper"`` are now
    MIL-HDBK-5J's data, above room temperature too, with specific heat
    and density. NIST's low-temperature conductivities, which had these
    names, are ``"Inconel 718, cryogenic"`` and so on.
  - Specific heats of gold, platinum, thorium dioxide, diamond, fused
    quartz, and 22 of the insulation, building and plastic materials, so
    ``alpha`` works for them.
- ``solid.Surface("white paint, Z-93")``: the total normal emissivity and
  solar absorptivity (``alpha_s``) of 62 real surfaces: paints, coatings,
  anodized aluminum, finished and oxidized metals, and building
  materials. ``solid.surfaces()`` lists them. New property names
  ``total_normal_emissivity`` and ``solar_absorptivity``.
- ``realfluid.Properties`` opens liquids CoolProp doesn't have, computed
  by kiloJoule from cited correlations and government tables: ethylene
  glycol, glycerin, mercury, and SAE 30 and SAE 40 engine oil, with
  ``rho``, ``c_p``, ``k``, ``mu``, ``nu``, ``alpha``, ``Pr`` and
  ``beta`` at a temperature. They are taken as incompressible, and a
  temperature outside a property's source raises ``ValueError``. A bare
  ``"engine oil"`` raises ``ValueError`` naming both grades.
  ``realfluid.liquids()`` lists them.
- ``realfluid`` gives viscosity and thermal conductivity for gases
  CoolProp has no transport model for: carbon monoxide, carbonyl sulfide,
  chlorine, deuterium, fluorine, hydrogen chloride, neon, nitrous oxide,
  sulfur dioxide, R21 and R40, and the conductivity of hydrogen sulfide and
  krypton. The values come from NASA's fits for dilute gases (Svehla,
  NASA TM-4647, via NASA CEA's ``trans.inp``). They are used up to 5% of
  the critical density; denser, liquid and two-phase states raise
  ``MissingPropertyError``, as do gases with no fit (previously CoolProp's
  ``ValueError``). ``realfluid.Properties(...).source`` and
  ``.references`` name the sources. ``Bergman.Properties("co")`` now
  answers ``mu``, ``k``, ``nu``, ``alpha`` and ``Pr``.
  ``tools/build_gas_transport.py`` rebuilds the data.
- New ``kilojoule.references``: one way to cite the source of every
  correlation and table in kiloJoule. Each source is a ``Reference`` in
  ``kilojoule/_bibliography.py``, keyed like ``"Assael2012"``;
  ``hg.source`` names each property's source, equation, range and
  uncertainty, ``hg.references`` gives the sources, and
  ``references.cite(key, style="bibtex")`` formats one.
- Deprecated: ``kilojoule.tables.Bergman``. kiloJoule no longer includes
  the tables of Bergman, Lavine, Incropera and DeWitt (the ``Bergman
  Data`` folder is no longer read). Importing the module warns with the
  instructions to move, and ``Bergman.Properties`` opens the public
  replacement of each table, with the same lookups and a warning that
  names it: the gases at 1 atm in realfluid, R-134a and R-22 as saturated
  liquids, and the four liquids as realfluid's (``"engine_oil_unused"``
  is SAE 40 oil). Carbon monoxide's viscosity and conductivity raise
  ``MissingPropertyError``, since CoolProp has no model of them. Other
  tables raise ``MissingDataFileError``, and
  ``Bergman.Properties(file=...)`` still reads a copy of a table. The
  values differ from the textbook's, the engine oil's viscosity most.
- The ``ht`` template imports ``solid`` and no longer imports
  ``Bergman``, which would warn in every notebook. A notebook that used
  ``Bergman`` from the template needs ``from kilojoule.tables import
  Bergman``, or better, the replacement it names.
- Property names: every property in ``realfluid``, ``idealgas``,
  ``humidair``, ``solid`` and realfluid's liquids is a method named in
  full, the same in every module (``specific_enthalpy``,
  ``thermal_conductivity``, ``heat_capacity_ratio``,
  ``isobaric_specific_heat``, ``dynamic_viscosity``, ...). The short
  names still work and always mean the same property (``h``, ``T``,
  ``p``, ``rho``, ``c_p``, ``mu``, ``Pr``, ``heat_ratio``, ...), and
  keyword arguments take either (``temperature=T``). The new
  ``kilojoule.aliases`` lists them all (``aliases.NAMES``). See
  ``docs/property-names.md``.
- Shortcuts: ``k`` and ``conductivity`` are the thermal conductivity and
  ``gamma`` the ratio of specific heats in every module, by default. A
  notebook can change, add or remove shortcuts for the session
  (``aliases.set(conductivity="electrical_conductivity")``,
  ``aliases.reset()``) or for one object
  (``realfluid.Properties("Air", aliases={"k": "heat_capacity_ratio"})``).
  ``electrical_conductivity`` is named but has no data yet.
- Breaking: in ``idealgas``, ``k`` was the ratio of specific heats. Use
  ``gamma`` (or ``heat_capacity_ratio``); ``air.k(T)`` raises an error
  that says so, since the ideal-gas model has no thermal conductivity.
  The ME321 notebooks were moved. ``states.fix`` with an ideal gas no
  longer fills the thermo templates' ``k`` column. Also removed: the
  ``e`` alias of idealgas's internal energy. The combustion ``air``
  table's ``k`` column is now ``gamma``, and a liquid's ``T_min`` and
  ``T_max`` are values, as in realfluid, not methods.
- New: ``heat_capacity_ratio`` (``gamma``) in ``realfluid`` and
  ``humidair``; ``k`` in ``realfluid`` and ``humidair``.
- Fixed: ``humidair``'s ``kinematic_viscosity`` divided the viscosity by
  the specific volume, giving wrong units; it is now mu times the
  specific volume of the humid air (1.56e-5 m^2/s at 25 degC).
  ``humidair``'s ``cv``, ``cp_ha`` and ``cv_ha`` raised errors.
  ``realfluid``'s ``thermal_diffusivity`` came out in m^2 W/kJ and is now
  in m^2/s. The docstrings of idealgas's ``X`` and ``Y`` had mole and mass
  fractions swapped.
- ``realfluid`` warns with the new ``OutOfRangeWarning`` when a state is
  above the fluid's ``T_max`` or ``p_max``, where CoolProp extrapolates
  its equations and the values may be far off (air at 3000 K is off by
  up to 67%, for one). It warned nothing before. A state given by other
  properties (``p`` and ``h``, say) is checked by its temperature, which
  costs one more CoolProp call. Lower limits aren't checked, since
  CoolProp's ``T_min`` is often the triple point.
- New: ``kilojoule.params``, one checked store for kiloJoule's
  settings, with dotted keys (``params["display.significant_figures"] =
  4``). It covers the significant figures of ``%%kilojoule`` values (new:
  5 was fixed) and of tables, a loop's passes shown, the rubric display,
  the italic-name lists, the property shortcuts (``properties.aliases``),
  variable names' LaTeX (``params["names.mdot"]``, the same table as
  ``set_latex``) and matplotlib's ``rcParams``. A misspelled key or a
  value it can't take is an error that names the choices.
  ``params.context(...)`` changes settings for one block and
  ``params.reset()`` restores the defaults. The display sections of the
  user's own ``kilojoule.toml`` (``%APPDATA%\kilojoule`` on Windows,
  ``~/.config/kilojoule`` elsewhere) apply to every notebook; settings
  that change values only apply through a profile the notebook names,
  which ``setup()`` will take.
- New: ``from kilojoule import *`` followed by ``setup("thermo",
  units="kSI", T="degC")`` replaces the template imports. The import
  gives every notebook the same names (property modules, math
  functions, ``states`` and a column for every name a preset uses);
  ``setup()`` resets the settings, empties ``states`` and shows the
  preset's columns in the chosen units, and prints one line saying what
  it set up, so re-running the cell starts clean. Presets: ``"thermo"``,
  ``"humid air"``, ``"fluids"`` and ``"heat transfer"``; units ``"SI"``,
  ``"kSI"`` or ``"USCS"``, with ``T`` in K or degC (degR or degF for
  USCS). ``setup(profile="me321")`` applies a profile from a
  ``kilojoule.toml``. A misspelled preset, unit or setting is an error
  that changes nothing. The old template imports keep working.
- Property objects created after ``setup()`` answer in its units unless
  given ``unit_system=``; before it, each module keeps its own default.
- The thermo preset names the ratio-of-specific-heats column ``gamma``
  (the templates' ``k``), and its USCS table has US units for every
  column: mdot in lb/s, Vdot in ft^3/s, M in lb/lbmol, N in lbmol and R,
  c_p and c_v in Btu/(lb degR), which the USCS templates left in SI.
- A column of ``states`` that the table doesn't show appears once it
  gets a value. Setting ``table[state, prop]`` for a column the table
  held but didn't show replaced the column object, so a name bound to
  it no longer reached the table.
- ``sec``, ``csc``, ``cot`` and ``ln`` are exported by ``from kilojoule
  import *``, and ``moody_friction_factor`` moved to
  ``kilojoule.friction`` (the ``ht`` template still has it).
- ``kilojoule migrate`` has three new rules
  (``docs/migrating.md``): ``template-imports`` turns a template import
  into ``from kilojoule import *`` and ``setup(...)``, with lines for the
  names the template gave that the notebook uses; ``gamma-column``
  renames the thermo table's ``k[...]`` to ``gamma[...]``; and
  ``humidair-object`` creates the humid-air object in the notebook
  (``air = humidair.Properties()``) and uses it. ``gamma-column`` also
  renames ``k[...]`` in strings, such as the names given to
  ``store_solutions`` and ``check_solutions``, so regenerate the
  solution hashes of a migrated notebook. Notebooks that import two
  templates or assign ``k`` themselves are left alone, with a note.
- ``kilojoule migrate --write`` rewrites only the sources of
  the cells it changed, so the rest of a notebook stays byte for byte
  as it was, whatever JSON style it was saved in (one line, ASCII
  escapes, hand-edited indentation). A file that isn't a notebook is
  reported instead of stopping the run.
- New: a ``%%kilojoule`` cell no longer stops at a name that isn't
  defined yet. The name is an *unknown*, shown in red and underlined, and
  a line that uses it makes its target an unknown too: with ``T_2``
  undefined, ``h = c_p*(T_2 - T_1)`` shows its equation and makes ``h``
  an unknown that depends on ``T_2``. Such a line shows only its symbolic
  form; ``#[show=snr]`` adds the substituted form and the result worked
  out with the unknowns as symbols, and the ``display.unknown_show``
  setting changes the default. The cell ends with a list of its unknowns,
  what they depend on and their units, with a suggestion for a likely
  typo (``h_l``: did you mean ``h_1``?). A statement that uses an unknown
  isn't run, and unknowns never become values in the notebook, so a plain
  cell that uses one gets ``NameError``; a name that held a value and is
  now unknown is removed, with a note. ``Unknown("degC")`` declares an
  unknown. ``%%kilojoule --strict`` stops at the first undefined name, as
  before. ``setup()`` forgets the notebook's unknowns.
- A table entry works the same way: ``T[2] = T[1] + dT`` with ``dT``
  undefined makes ``T[2]`` an unknown in the column's units, and nothing
  is added to the table (a value it held from an earlier run is removed,
  with a note). Reading an entry the table doesn't have (``T[5]``) in a
  ``%%kilojoule`` cell gives an unknown too. Every unknown remembers the
  right side of the line that made it, for the solver.
- A name that isn't defined and is only used with an index is an unknown
  for each index: ``q = cp[3]*dT`` makes ``q`` depend on ``cp[3]``, and
  ``h[4] = cp[3]*dT`` with ``h`` undefined makes ``h[4]`` an unknown.
- New: in a ``%%kilojoule`` cell, a known value for an element of a name
  that isn't defined adds a column to ``states``: ``cp[3] =
  Quantity(4.18, 'kJ/kg/K')`` with no ``cp`` makes ``cp`` a column of the
  table, in the units its name gives or else the value's, and stores the
  value. The cell ends with a note that says so and gives the line plain
  Python needs instead (``cp = states.add_property('cp', units=...)``).
  ``setup()`` takes such columns away again. Without a ``states`` table,
  or for a value that isn't a number, the line still isn't run.
- New: a ``#=`` line in a ``%%kilojoule`` cell is an equation that's
  shown and never run, for governing equations, rearrangements and
  intermediate forms: ``#= Qdot - Wdot = mdot*(h[2] - h[1])``. Each side
  is any Python expression, and ``a = b = c`` is a chain. It shows its
  symbolic form; ``#[show=sn]`` at the end of the line adds a line with
  the known values substituted and everything else as a symbol,
  highlighted as an unknown, and the ``display.equation_show`` setting
  changes the default. ``#[box]`` and ``#[hide]`` work as on a
  calculation, and a rubric marker (``#[3] energy balance``) puts the
  equation in the rubric. Showing one runs nothing that could change
  anything: a function call that might do more than calculate isn't
  evaluated, and the cell's unknowns are left as they were. An equation
  with a bracket left open goes on to the next ``#=`` line. In the body
  of an ``if``, ``for`` or ``while`` statement, its indentation places
  it, as it would a statement. It's shown with the branch that ran; in
  a loop, its symbolic form goes on the loop's first lines once, as an
  assignment's equation does, and ``#[show=sn]`` adds a line to each
  pass shown. A ``#=`` comment at the end of a line of code, in any other
  statement (a ``def``, a ``with``) or where no statement
  could be written isn't shown, with a warning.
- New: ``Equation("…")`` shows the same equations from any cell, not
  just ``%%kilojoule``: ``Equation("eta_th = Wdot_net/Qdot_in", show="sn")``.
  ``show=``, ``box=True`` and ``hide=True`` are the marker options as
  arguments. It reads its values when it's created, from where it's
  created (a function's locals too). In a plain cell it's shown where
  it's written, once even when it ends the cell; ``display(eq)`` or
  ``eq.display()`` shows it again. In a ``%%kilojoule`` cell it's part of
  the cell's output, and markers apply to it as to a ``#=`` line. Text
  that isn't an equation raises ``SyntaxError``, and ``show="r"``
  raises ``ValueError``.
- New: in a ``%%kilojoule`` cell, a statement ``lhs == rhs`` is an
  equation that's evaluated and checked: ``h[2] - h[1] == q_in - w_out``
  shows its symbolic form, the values substituted, and each side's
  value with ✓, or ≠ and the residual with its percentage. The sides
  agree to ``display.check_tolerance`` (``1e-6``) of the largest term,
  so ``Qdot - Wdot - mdot*(h[2] - h[1]) == 0`` is checked too. With an
  unknown it's shown symbolically, unknowns highlighted, and not
  checked. ``#[show=…]``, ``#[box]`` and rubric markers work as on a
  calculation. It's valid Python, which compares the sides and assigns
  nothing; a ``==`` statement used to show ``True`` or ``False``.
- New: equation labels. A marker option ``eq:first-law``
  (``#[eq:first-law]``, ``#[3 eq:first-law box]``) on a calculation, a
  ``#=`` line, a ``==`` statement or an ``Equation(...)`` statement
  numbers it, and ``Equation("…", label="eq:first-law")`` does the same
  from any cell. kilojoule numbers labels itself in the notebook, in the
  order it first sees them (``setup()`` starts again from 1), and shows
  the number at the end of the equation. ``\eqref{eq:first-law}`` in a
  string or comment that ``%%kilojoule`` shows becomes the number. The
  PDF export turns the numbers back into ``\label`` and ``\eqref``, so
  LaTeX numbers the equations and resolves references, including ones in
  Markdown cells.
- New: raw LaTeX in markers, for when the generated LaTeX isn't what
  you want. ``#[tex.before="…"]`` and ``#[tex.after="…"]`` add LaTeX at
  the start of an equation's first line or the end of its last (after a
  box, before its number), and ``#[tex.symbolic="…"]`` replaces the
  symbolic form of the right side, everything after the first ``=``. They
  work on a calculation, a ``#=`` line, a ``==`` statement and an
  ``Equation(...)`` statement, and the rubric item gets the same LaTeX.
  ``Equation("…", tex_before=…, tex_after=…, tex_symbolic=…)`` takes
  them as arguments. The value is in quotes and taken literally (spaces,
  commas, brackets and backslashes included). A malformed one makes the
  comment an ordinary comment, with a warning, and ``# [tex]`` (a pint
  unit) stays an ordinary comment. See ``docs/rubrics.md``.
- New: styles by role. How ``%%kilojoule`` highlights a symbol or a line
  is set in one place, by its role: ``unknown`` (red and underlined, as
  before), ``known`` (a name or table entry with a value, in a
  calculation's symbolic form; no style), ``result`` (the ``r`` stage;
  no style) and ``emphasis`` (blue and double underlined). Each is a
  ``Style``, a color and a decoration (``underline``, ``double
  underline``, ``boxed`` or ``bold``), set with
  ``params["styles.unknown"] = Style("blue", "boxed")``,
  ``setup(..., styles={...})``, a profile's ``styles``, or the
  ``[styles]`` section of your own ``kilojoule.toml``, which applies to
  every notebook. Colors are the names LaTeX, MathJax and KaTeX all know,
  and anything else is an error. Breaking: the ``display.unknown_color``
  setting is gone; use ``styles.unknown``. ``Style`` is exported by
  ``from kilojoule import *``. See ``docs/styles.md``.
- New: ``#[emph]`` puts what ``#[box]`` would box in the ``emphasis``
  style: a calculation's last stage shown, or an equation's last line
  (``#=`` lines, ``==`` statements, ``Equation(..., emph=True)``), inside
  the box when both are given. It isn't in the rubric, as a box isn't.
- New: template strings (``t"…"``, Python 3.14) for text with live
  values. In ``%%kilojoule``, ``t"The exit temperature {T[2]=} is below
  {T_max}."`` shows each value as a result is shown, and ``{x=}`` the
  symbol with it. ``{p:.3 kPa}`` gives significant figures and converts
  units. An undefined name is a highlighted unknown. ``Text(t"…")``
  shows one from any cell.
- Fixed: ``#[box]`` on a ``#=`` line or ``Equation(..., box=True)``
  showed an error in VS Code, whose math renderer (KaTeX) has no
  ``\Aboxed``. The whole line is boxed with ``\boxed`` now; a ``==``
  statement's check mark or residual stays outside the box.
- Fixed: ``Quantities`` and ``Summary`` with a boxed style (``style="box"``,
  ``"boxed"``, ``"sol"`` or ``"solution"``) showed an error in VS Code,
  for the same reason. Their ``\Aboxed`` markup was malformed as well
  (``{ \Aboxed{ T_{1} }&={ 300\ \mathrm{K} } }``), so LaTeX couldn't
  compile it even with mathtools loaded. Each ``symbol = value`` pair
  is now boxed whole with ``\boxed``, in the same ``n_col`` columns,
  each box starting at its column's alignment point. A rubric still
  shows the values unboxed.
- Fixed: in a ``#=`` line, a name that's a ``states`` column used
  alone (``#= m = rho*Vol[1]``) showed as
  ``<kilojoule.PropertyDict for m>`` in the substituted form. It's now a
  symbol, like a name nothing defines.
- New ``kilojoule.substances``, the substance registry (feature 11): one
  entry per substance for 1,466 substances, every CoolProp fluid and
  every species of NASA's thermodynamic database, with names, formula,
  CAS number, InChI and InChIKey, the key each source uses, and
  constants (``M``, ``ho_f_molar``, ``go_f_molar``, ``so_molar``,
  ``HHV``, ``LHV``, ``T_critical``, ``p_critical``).
  ``substances.get(...)`` takes a name (``"carbon dioxide"``,
  ``"Carbon_Dioxide"``), a case-sensitive formula, a CAS number, InChI,
  InChIKey, or a NASA or CoolProp name. A formula several substances
  share gives a documented default with an ``AmbiguousSubstanceWarning``
  every time (``params["properties.warn_ambiguous"] = False`` turns it
  off), and an unknown name suggests the closest. ``docs/substances.md``
  lists the defaults.
- New native ideal-gas backend, ``kilojoule._nasa``: NASA's
  9-coefficient fits evaluated directly for every NASA gas and mixtures
  of them (air), with inverse functions (T from h, u, or s and p).
- Breaking: ``kilojoule.reactions`` takes any gas NASA has fits for
  (more than 1,200, was 37) and resolves species through the registry.
  ``Reaction.nu`` is keyed by registry names (``"carbon dioxide"``, not
  ``"Carbon dioxide"``); the ambiguity warning reads "C3H6 is taken as
  propylene; ..."; a misspelled species raises
  ``substances.UnknownSubstanceError`` (a ``ValueError``) with
  suggestions; and NASA's name of a liquid (``H2O(L)``) raises instead
  of giving the gas. Values are unchanged.
  ``kilojoule/tables/combustion_data/nasa9.csv`` is gone: the fits are in
  ``kilojoule/substance_data/nasa9.csv``.
- Breaking: ``idealgas.Properties`` names gases through the registry
  (any name, formula, CAS number, InChI or InChIKey) and evaluates
  NASA's fits natively (``kilojoule._nasa``). The 148 gases whose NASA
  fits start at 298.15 K, where PYroMat's start at 200 K (ethane,
  propane, n-butane, ...), still use PYroMat, so no range is lost; each
  object's ``.source`` names its source. Values change slightly with
  NASA's 2002 data, which replace PYroMat's 1993 data: air's h by about
  0.1 kJ/kg, the course notebooks' results in the fourth or fifth
  significant figure. h still includes the enthalpy of formation.
  A formula several isomers share is now the default an engineering
  text means, with an ``AmbiguousSubstanceWarning``: ``"C2H2"`` is
  acetylene, not vinylidene, ``"C3H6"`` propylene, not cyclopropane,
  and ``"C5H12"`` n-pentane, not neopentane. ``X`` and ``Y`` are keyed
  by registry names (``"nitrogen"``, not ``"ig.N2"``). NASA's name of a
  liquid (``"H2O(L)"``) and a substance without ideal-gas data (R134a)
  raise errors that say what to write. New: the molar methods
  (``h_molar``, ``u_molar``, ``s_molar``, ``cp_molar``, ``cv_molar``,
  ``d_molar``, ``v_molar``, which also fix a state as inputs), the
  substance's constants (``ho_f_molar``, ``go_f_molar``, ``so_molar``,
  ``HHV``, ``LHV``, ``T_critical``, ``p_critical``, ``T_min``,
  ``T_max``), array inputs, ``.source``, ``.references``, and a repr
  that names the gas and source. The registry records each gas's source
  as ``ideal_gas``.
- Breaking: ``"C5H12"`` is n-pentane in ``tables.combustion`` and the
  registry (was isopentane, the isomer the textbook lists first), by
  the straight-chain rule the other alkanes follow.
- Breaking: property conventions (``kilojoule.conventions``,
  ``docs/conventions.md``). Each substance's h and s are zero in one
  place, the same in ``idealgas``, ``realfluid`` and ``humidair``.
  Under ``"standard"``, the default, air's zero is ASHRAE's (h = s = 0
  at 0 degC and 101.325 kPa, as in ``humidair`` before), water and the
  other CoolProp fluids keep CoolProp's reference state, and every other
  gas the formation basis. So ``idealgas`` air moves by +29.72 kJ/kg
  and -6.77 kJ/(kg K), ``realfluid`` air by -399.29 kJ/kg and -3.79
  kJ/(kg K), and ``idealgas`` water, N2, O2, CO2, CH4, propane and the
  other gases CoolProp has move to CoolProp's zeros; differences such
  as h2 - h1 don't change. ``"formation"`` puts h on the formation
  basis and s absolute in every module (an absolute-enthalpy energy
  balance of a reacting mixture needs it); ``"legacy"`` keeps each
  module's old zero. Chosen by ``setup(..., convention=...)``, a
  profile's ``convention``, ``params["properties.convention"]``, or
  ``convention=`` on one object; others are defined in a
  ``kilojoule.toml`` under ``[conventions.<name>]`` (``"IIR"``,
  ``"ASHRAE"``, ``"NBP"``, ``"formation"`` or a state per substance).
  Each object has ``.convention``, and ``.source`` says where its zero
  is.
- Breaking: ``realfluid.Properties`` names fluids through the substance
  registry: any name, formula, CAS number, InChI or InChIKey
  (``"water"``, ``"H2O"``, ``"carbon dioxide"``), with CoolProp's
  mixture and backend strings passed through as they are. A substance
  CoolProp lacks is an error that points to ``idealgas`` or
  ``humidair``. ``.fluid`` is the name as written; the unused ``HEOS``
  and ``BICU`` attributes are gone.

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
