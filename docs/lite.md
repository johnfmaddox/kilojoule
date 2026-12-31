# kiloJoule in a browser

`tools/build_lite.py` builds a site where kiloJoule runs in the visitor's browser, with a few notebooks to try. It's a [JupyterLite](https://jupyterlite.readthedocs.io) site: plain files for GitHub Pages or any web server, with Python itself ([Pyodide](https://pyodide.org)) running in the page. Nothing is installed and there's no server to keep.

It's for trying kiloJoule, and for a class's first look. For coursework, install it: export, homework checks and CoolProp at its real speed need a computer's Python.

## Building the site

```bash
python tools/build_lite.py            # writes dist/lite
python -m http.server -d dist/lite    # then open http://localhost:8000
```

It needs [uv](https://docs.astral.sh/uv/) and the network. uv installs JupyterLite for the build alone, in the versions pinned at the top of the script; nothing is added to kiloJoule's own environment.

What it does:

1. Builds this checkout's kiloJoule as a wheel.
2. Writes the notebooks, from the list `NOTEBOOKS` in the script. Most cells are `kj.snippets` with their example data, so the tests that run the snippets cover them.
3. Runs `jupyter lite build` with a package list (`pyodide-lock.json`) that has kiloJoule and what it needs. A notebook's `import kilojoule as kj` then loads it, with no `%pip install` cell.

The site is about 27 MB. Pyodide and its own packages (NumPy, SciPy, SymPy, Matplotlib, CoolProp) aren't in it: the page takes them from Pyodide's CDN when a notebook starts.

## Checking it

```bash
python tools/test_lite.py             # every notebook, in headless Chromium
python tools/test_lite.py --only Solving --keep FOLDER
```

It opens each notebook in the site, runs all its cells, and lists the cells that failed, warned or didn't run. Then it tries the Formulas, Snippets and Figures views, in JupyterLab's interface and in Jupyter Notebook's (`--only views` for these alone). `--keep` saves each notebook as it ran and a picture of the page. It needs [Playwright](https://playwright.dev/python/) with a browser, which isn't among kiloJoule's test requirements.

## What works, and what can't

Calculations with units, `%%kilojoule`, the solver and the optimizer, the formula library with `kj.formulas.browse()`, snippets, ideal gases, solids, plots and diagrams all work. So do the Formulas, Snippets and Figures views of [the JupyterLab extension](jupyterlab.md), under the **kJ** icon in the right side bar.

| | In a browser |
|---|---|
| The first cell | About 50 s the first time, while Python and the packages are fetched; less from the browser's cache. |
| Real fluids and humid air (CoolProp) | Work, slowly: the first property takes a minute or more, and a cycle diagram about as long. Pyodide has CoolProp 7.2, not 8. |
| `solver.time_limit`, `solver.steps_time_limit` | Not kept. A browser's Python can't start threads, so the symbolic attempt, and the steps of a solution, run until they're done. |
| `export_html()`, `export_pdf()` | No: they need nbconvert, pandoc and LaTeX. |
| Homework checks, worksheets, building and publishing a course | No: they need a second kernel, pandoc or git. |
| A visitor's changes | Kept in that browser only. **File → Download** saves a notebook. |

`pip install kilojoule` in a browser leaves out `nbconvert` and `ipynbname`, which have no builds there (`sys_platform != 'emscripten'` in `pyproject.toml`).

## Publishing it with GitHub Pages

`.github/workflows/lite.yml` builds the site and publishes it at `https://johnfmaddox.github.io/kilojoule/` each time a release is published, from the release's tag. It can also be run by hand from the **Actions** tab, for a chosen branch or tag.

Two settings in the repository, made once:

- **Settings → Pages → Build and deployment → Source:** GitHub Actions.
- **Settings → Environments → github-pages → Deployment branches and tags:** add the tag rule `v*`. Only the default branch may deploy otherwise, and a release runs from its tag, so the deployment would be refused.

The site shows the released kiloJoule, so a feature on `devel` isn't there until its release. Read the Docs keeps the documentation; the two don't meet.

The workflow doesn't run `tools/test_lite.py`. Run it yourself before a release when the solver, the display or the requirements have changed.
