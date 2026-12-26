"""
    ht
    ~~
    Deprecated, and removed in kiloJoule 1.0: ``from kilojoule.templates.ht import *``
    warns and does what these lines do::

        import kilojoule as kj
        from kilojoule.symbols import *
        kj.setup("heat transfer")

    ``python -m kilojoule.migrate`` rewrites a notebook to use them.
"""
from kilojoule.templates._shim import load

__all__ = load(globals())
