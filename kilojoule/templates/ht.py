"""
    ht
    ~~
    Deprecated, and removed in kiloJoule 1.0: ``from kilojoule.templates.ht import *``
    warns and does what these two lines do::

        from kilojoule import *
        setup("heat transfer")

    ``python -m kilojoule.migrate`` rewrites a notebook to use them.
"""
from kilojoule.templates._shim import load

__all__ = load(globals())
