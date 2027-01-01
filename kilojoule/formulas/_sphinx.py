"""Sphinx extension: kiloJoule's built-in formula sets as doc pages

In ``conf.py``::

    extensions = [..., "kilojoule.formulas._sphinx"]

Each build writes a page per built-in set and topic, a page per concept,
and a first page, into ``formulas/`` beside ``conf.py``
(``kilojoule_formulas_dir`` changes the folder), from the formula files and
the theory pages beside them (:mod:`kilojoule.formulas._docs`), so the docs
can't disagree with them. Only the built-in sets are read:
a user's own sets and their ``extends`` never reach the docs, while the
built-in sets' ``extends`` do (a formula's sources include the textbooks
that number it). The folder is generated; keep it out of version control.

A formula's section, and each of its figures, starts with an anchor
written as HTML, ``<a id="formula-fluids-moody-friction-factor"></a>``,
which Obsidian and GitHub take too. MyST doesn't know an HTML anchor, so
it would warn about every link to one, on the page or from another
(``heat_transfer-fins.md#formula-...``). The transform of
:func:`anchors_transform` tells it about them as each generated page is read.

A generated page also says what some of its blocks are, in a comment before
each: ``<!-- kj:as chips -->`` before a line of links to concepts. The same
transform gives the block after such a comment the class ``kj-chips``, which
the docs' style sheet draws it by; read as Markdown, the comment shows
nothing.

Four settings in ``conf.py``: ``kilojoule_formulas_title`` is the first
page's title; ``kilojoule_formulas_order`` lists the sets' names in the
order to show them in (one it doesn't name comes after, in the order of
their names); ``kilojoule_formulas_walkthroughs`` says where the built
walkthroughs are, from the folder of the pages, for the theory pages that
have one; and ``kilojoule_formulas_toctree = False`` leaves the sets out of
the first page's own list of pages, for docs whose contents list them.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from sphinx.application import Sphinx
    from ._sets import FormulaSet

logger = logging.getLogger(__name__)

#: an anchor's opening tag: MyST reads ``<a id="..."></a>`` as two pieces of HTML in a paragraph
_ANCHOR = re.compile(r'<a id="([^"]+)">')
#: the comment that says what the block after it is
_AS = re.compile(r"<!--\s*kj:as\s+([a-z][a-z-]*)\s*-->")


def anchors_transform() -> type:
    """The docutils transform ``Anchors``, which makes the HTML anchors of a
    generated formula page ones a Markdown link can name, as a heading's is

    docutils is loaded here, not with the module: it comes with Sphinx (the
    ``docs`` extra), and :func:`builtin_sets` is used without it.
    """
    from docutils import nodes
    from docutils.transforms import Transform

    class Anchors(Transform):
        # after MyST has the headings' own (its AddSlugIds, 700), before it
        # resolves the page's links to them (its ResolveAnchorIds, 879)
        default_priority = 800

        def apply(self, **kwargs: Any) -> None:
            env = self.document.settings.env
            folder = env.config.kilojoule_formulas_dir.strip("/") + "/"
            slugs = getattr(self.document, "myst_slugs", None)
            if slugs is None or not env.docname.startswith(folder):
                return
            for node in list(self.document.findall(nodes.raw)):
                if node.get("format") != "html":
                    continue
                for name in _ANCHOR.findall(node.astext()):
                    slugs.setdefault(name, (node.line or 0, name, ""))
                marked = _AS.fullmatch(node.astext().strip())
                if marked and node.parent is not None:
                    following = node.parent[node.parent.index(node) + 1:]
                    block = next((n for n in following if isinstance(n, nodes.Element)), None)
                    if block is not None:
                        block["classes"].append(f"kj-{marked.group(1)}")
                    node.parent.remove(node)
            env.metadata[env.docname]["myst_slugs"] = slugs  # for links from other pages

    return Anchors


def builtin_sets() -> list[FormulaSet]:
    """The built-in sets, read from kiloJoule's own folder only"""
    from ._sets import collect, library, link

    sets, problems, extends = collect([("built-in", Path(__file__).parent, None)])
    problems += link(sets, extends, library._find)
    for path, message in problems:
        logger.warning("formula file %s: %s", path, message)
    return list(sets.values())


def _generate(app):
    from ._docs import write

    out = Path(app.srcdir) / app.config.kilojoule_formulas_dir
    order = list(getattr(app.config, "kilojoule_formulas_order", ()))

    def place(formula_set):  # where the docs want the set, with its subsets; one not named comes after
        own = formula_set.name.split(".")[0]
        return order.index(own) if own in order else len(order)

    written = write(out, sorted(builtin_sets(), key=place), title=app.config.kilojoule_formulas_title, guide="../formulas.md",
                    walkthroughs=app.config.kilojoule_formulas_walkthroughs or None,
                    toctree=app.config.kilojoule_formulas_toctree)
    logger.info("kilojoule formulas: %d page(s) written to %s", len(written), out)


def _slides(app, exception):
    """Put the theory pages' slides in the built site, where their pages link them"""
    import shutil

    from ._docs import SLIDES

    made = Path(app.srcdir) / app.config.kilojoule_formulas_dir / SLIDES
    if exception is None and app.builder.format == "html" and made.is_dir():
        shutil.copytree(made, Path(app.outdir) / app.config.kilojoule_formulas_dir / SLIDES, dirs_exist_ok=True)


def setup(app: Sphinx) -> dict[str, bool]:
    app.add_config_value("kilojoule_formulas_dir", "formulas", "env")
    app.add_config_value("kilojoule_formulas_title", "Formulas and theory", "env")
    app.add_config_value("kilojoule_formulas_walkthroughs", "", "env")
    app.add_config_value("kilojoule_formulas_toctree", True, "env")
    app.add_config_value("kilojoule_formulas_order", [], "env")
    app.connect("builder-inited", _generate)
    app.connect("build-finished", _slides)
    app.add_transform(anchors_transform())
    return {"parallel_read_safe": True, "parallel_write_safe": True}
