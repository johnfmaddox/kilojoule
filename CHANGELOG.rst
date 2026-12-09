=========
Changelog
=========

Unreleased
==========
- New ``kilojoule.rubric``: write a problem's grading rubric into its
  solution notebook with markers in comments (``#[3] label`` at the end of
  a ``%%showcalc`` line, ``#[2] note`` on its own line, ``<!--[2] note-->``
  in Markdown), then ``export_rubric(pdf=True)`` writes
  ``<notebook>-Rubric.md`` (and a PDF) next to the notebook. Problem
  rubrics render on their own and combine into one assignment rubric
  (``combine_rubrics()``/``render_rubric()``, or ``python -m
  kilojoule.rubric``). The pandoc filter and LaTeX template ship with
  kilojoule. See ``docs/rubrics.md``.
- ``%%showcalc --rubric LETTERS`` sets how the cell's marked calculations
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
