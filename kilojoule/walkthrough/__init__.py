"""Walkthroughs: a solution developed a step at a time, as a page to play

    kilojoule walkthrough "Cylinder in Crossflow.ipynb"

A walkthrough is made from a notebook, whose lines and cells are marked
with the step they belong to::

    %%kilojoule
    "Find the Reynolds number first."      #[walkthrough=2]
    nu = air.kinematic_viscosity(T=T_f)    #[walkthrough=2.1]
    Re_D = V*D/nu                          #[walkthrough=2.2]

or from a Markdown file, which can be about code in any language or have no
code at all. :func:`build` makes one page from either: whole in one file,
with a PDF of its steps and a GIF beside it when they're asked for.

``docs/walkthroughs.md`` is the guide to both forms.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional

__all__ = ["WalkthroughError", "build", "themes"]

#: what comes from the module that makes the page, when it's asked for: the notebook tools that only read the markers
#: (:mod:`kilojoule.walkthrough._marks`) don't load it
_PAGE = ("WalkthroughError", "find_theme", "DEFAULT_THEMES")


def __getattr__(name):
    if name in _PAGE:
        from . import _page

        return getattr(_page, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def themes() -> Dict[str, str]:
    """The colors a walkthrough can have, of those that come with kiloJoule::

        from kilojoule import walkthrough
        for name, looks in walkthrough.themes().items():
            print(name, "|", looks)    # cobalt | Bright blue, with black titles, and so on
        walkthrough.themes()["forest"]    # 'Dark green, with ochre marks'

    :returns: what each looks like, by its name:
        ``{"forest": "Dark green, with ochre marks", ...}``
    """
    from . import _page

    return _page.themes()


def output_path(source: str | Path, output: str | Path | None = None) -> Path:
    """Where a walkthrough's page goes: ``output``, a folder or a page's own path, or else beside its file

    A notebook's is ``<name>-Walkthrough.html``, in ``Solution/`` when the
    notebook is in a problem folder with one; a Markdown file's is
    ``<name>.html``.
    """
    source = Path(source)
    name = source.stem if source.suffix.lower() == ".md" else f"{source.stem}-Walkthrough"
    if output is not None:
        output = Path(output)
        return output if output.suffix.lower() == ".html" else output / f"{name}.html"
    folder = source.parent
    if source.suffix.lower() == ".ipynb":
        from ..assignments._layout import SOLUTION_FOLDER, in_layout

        if in_layout(source):
            folder = folder / SOLUTION_FOLDER
    return folder / f"{name}.html"


def build(source: str | Path, output: str | Path | None = None, *, pdf: bool = True, gif: bool = False,
          paper: str = "letter", theme: Optional[str] = None, browser: Optional[str] = None,
          log: Callable[[str], None] = print) -> List[Path]:
    """Build a walkthrough's page::

        from kilojoule import walkthrough
        made = walkthrough.build("Cooling a plate.md", "out", theme="forest")    # says each step as it runs it
        [file.name for file in made]    # ['Cooling a plate.html', 'Cooling a plate.pdf'], in the folder out

    :param source: a notebook (``.ipynb``) whose cells and lines are marked
        with ``walkthrough=``, or a walkthrough's Markdown file
    :param output: a folder, or the page's own path; without it, the page
        goes beside its file, or in ``Solution/`` in a problem's folder
    :param pdf: whether to make a PDF too, with a step on each page
    :param gif: whether to make a GIF too
    :param paper: the PDF's paper, ``"letter"`` or ``"a4"``
    :param theme: the page's colors, in place of the ones the file or its
        course names. :func:`themes` lists those that come with kiloJoule
    :param browser: the path of Edge, Chrome or Chromium, which makes the
        PDF and the GIF; found by itself when it can be
    :param log: what's given each note about the build
    :returns: the files made
    :raises WalkthroughError: if the file can't be read, or a cell doesn't run
    """
    from . import _notebook, _page

    source, target = Path(source), output_path(source, output)
    if not source.is_file():
        raise _page.WalkthroughError(f"There's no file {source}")
    program = _page.browser(browser) if pdf or gif else None
    if (pdf or gif) and not program:
        log(f"{source.stem}: no Edge or Chrome found, so the {'PDF and the GIF aren' if pdf and gif else 'PDF isn' if pdf else 'GIF isn'}'t made")
    form = _page if source.suffix.lower() == ".md" else _notebook
    return form.build(source, target.parent, program, gif, pdf, paper, log, theme, target.stem)
