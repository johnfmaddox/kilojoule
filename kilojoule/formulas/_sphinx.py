"""Sphinx extension: kiloJoule's built-in formula sets as doc pages

In ``conf.py``::

    extensions = [..., "kilojoule.formulas._sphinx"]

Each build writes a page per built-in set, and an index, into
``formulas/`` beside ``conf.py`` (``kilojoule_formulas_dir`` changes the
folder), from the formula files themselves (:mod:`kilojoule.formulas._docs`),
so the docs can't disagree with them. Only the built-in sets are read:
a user's own sets and their ``extends`` never reach the docs, while the
built-in sets' ``extends`` do (a formula's sources include the textbooks
that number it). The folder is generated; keep it out of version control.
"""

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def builtin_sets():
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
    written = write(out, builtin_sets(), guide="../formulas.md")
    logger.info("kilojoule formulas: %d page(s) written to %s", len(written), out)


def setup(app):
    app.add_config_value("kilojoule_formulas_dir", "formulas", "env")
    app.connect("builder-inited", _generate)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
