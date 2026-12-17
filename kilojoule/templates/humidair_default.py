"""
    humidair_default
    ~~~~~~~~~~~~~~~~
    Deprecated, and removed in kiloJoule 1.0: ``from kilojoule.templates.humidair_default import *``
    warns and does what these two lines do::

        from kilojoule import *
        setup("humid air", units="kSI", T="degC")

    ``python -m kilojoule.migrate`` rewrites a notebook to use them.
"""
from kilojoule.templates._shim import load

__all__ = load(globals())
