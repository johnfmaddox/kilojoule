"""
    humidair_USCS_F
    ~~~~~~~~~~~~~~~
    Deprecated, and removed in kiloJoule 1.0: ``from kilojoule.templates.humidair_USCS_F import *``
    warns and does what these two lines do::

        from kilojoule import *
        setup("humid air", units="USCS", T="degF")

    ``python -m kilojoule.migrate`` rewrites a notebook to use them.
"""
from kilojoule.templates._shim import load

__all__ = load(globals())
