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

It opens each notebook in the site, runs all its cells, and lists the cells that failed, warned or didn't run. `--keep` saves each notebook as it ran and a picture of the page. It needs [Playwright](https://playwright.dev/python/) with a browser, which isn't among kiloJoule's test requirements.

## What works, and what can't

Calculations with units, `%%showcalc`, the solver and the optimizer, the formula library with `kj.formulas.browse()`, snippets, ideal gases, solids, plots and diagrams all work.

| | In a browser |
|---|---|
| The first cell | About 50 s the first time, while Python and the packages are fetched; less from the browser's cache. |
| Real fluids and humid air (CoolProp) | Work, slowly: the first property takes a minute or more, and a cycle diagram about as long. Pyodide has CoolProp 7.2, not 8. |
| `solver.time_limit` | Not kept. A browser's Python can't start threads, so the symbolic attempt runs until it's done. |
| `export_html()`, `export_pdf()` | No: they need nbconvert, pandoc and LaTeX. |
| Homework checks, worksheets, building and publishing a course | No: they need a second kernel, pandoc or git. |
| A visitor's changes | Kept in that browser only. **File → Download** saves a notebook. |

`pip install kilojoule` in a browser leaves out `nbconvert` and `ipynbname`, which have no builds there (`sys_platform != 'emscripten'` in `pyproject.toml`).

## Publishing it with GitHub Pages

Not set up yet. A workflow needs:

- **A full checkout** (`fetch-depth: 0`): the wheel's version comes from the tags.
- **uv and Python 3.14**, then `uv sync` and `uv run python tools/build_lite.py -o _site`. The script imports kiloJoule for the snippets, so it runs in the project's environment.
- **`actions/upload-pages-artifact`** with `_site`, and a second job with `actions/deploy-pages`, with `pages: write` and `id-token: write` permissions and the `github-pages` environment.
- **Pages turned on** in the repository's settings, with **GitHub Actions** as the source. This is done once, by hand.
- **A choice of what publishes:** each push to `devel`, or each release. A site built from a release can't show features newer than it.

The site's address would be `https://johnfmaddox.github.io/kilojoule/`. Read the Docs keeps the documentation; the two don't meet. The script writes `.nojekyll`, so Pages serves every file as it is.

Running `tools/test_lite.py` in the workflow before the upload would catch a kiloJoule change that breaks in a browser. It adds a Playwright install and a few minutes.
