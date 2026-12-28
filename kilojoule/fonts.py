"""
    fonts
    ~~~~~
    The Latin Modern text fonts, bundled so a figure looks the same on any
    machine: the same design (Computer Modern) as LaTeX documents and the
    math in notebooks, with the characters engineering labels need (°, ·,
    ², −) that matplotlib's own ``cmr10`` lacks.

    Nothing changes until you ask: importing kilojoule doesn't load
    matplotlib or touch its fonts. :func:`register` adds the fonts to
    matplotlib and returns the family name::

        import matplotlib.pyplot as plt
        from kilojoule import fonts

        plt.rcParams["font.family"] = fonts.register()  # "Latin Modern Roman"
        plt.rcParams["mathtext.fontset"] = "cm"         # matching math

    The bundled files are Latin Modern Roman 10 regular, italic, bold and
    bold italic (version 2.004), unmodified, by B. Jackowski and J. M.
    Nowacki under the GUST Font License; ``font_data/NOTICE.md`` says
    where the complete family is.
"""

from __future__ import annotations

import logging
from pathlib import Path

__all__ = ["FAMILY", "FONT_DIR", "paths", "register"]

FAMILY = "Latin Modern Roman"
FONT_DIR = Path(__file__).with_name("font_data")

_registered = False


class _LowTimestampFilter(logging.Filter):
    """The Latin Modern files carry Unix-style creation and modification
    times, which fontTools reports ("timestamp seems very low") each time
    matplotlib reads a font to embed it. The fonts are fine; the message
    is noise in every notebook that saves a figure. This drops only that
    message."""

    def filter(self, record):
        return "timestamp seems very low" not in record.getMessage()


def paths() -> list[Path]:
    """The bundled font files, sorted.

    :returns: a list of :class:`pathlib.Path`
    """
    return sorted(FONT_DIR.glob("*.otf"))


def register() -> str:
    """Add the bundled fonts to matplotlib's font list, once per session,
    and return the family name to use in ``rcParams["font.family"]``.

    :returns: ``"Latin Modern Roman"``
    """
    global _registered
    if not _registered:
        from matplotlib import font_manager

        fonts = font_manager.fontManager.ttflist
        installed = len(fonts)
        for path in paths():
            font_manager.fontManager.addfont(str(path))
        # First in the list, since the first of equal matches is used: LaTeX on
        # Linux installs the family's other sizes under the same name, and
        # matplotlib took the wide 5 pt one
        fonts[:0] = [fonts.pop() for _ in range(len(fonts) - installed)][::-1]
        head_log = logging.getLogger("fontTools.ttLib.tables._h_e_a_d")
        if not any(isinstance(f, _LowTimestampFilter) for f in head_log.filters):
            head_log.addFilter(_LowTimestampFilter())
        _registered = True
    return FAMILY
