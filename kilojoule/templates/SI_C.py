"""
    SI_C
    ~~~~
    Deprecated, and removed in kiloJoule 1.0: ``from kilojoule.templates.SI_C import *``
    warns and does what these lines do::

        import kilojoule as kj
        from kilojoule.symbols import *
        kj.setup("thermo", units="SI", T="degC")

    ``python -m kilojoule.migrate`` rewrites a notebook to use them.
"""
from kilojoule.templates._shim import load

__all__ = load(globals())
