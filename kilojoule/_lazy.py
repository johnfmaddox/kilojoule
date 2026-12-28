"""
    _lazy
    ~~~~~
    Deferred imports, so ``import kilojoule`` stays fast: heavy packages
    (CoolProp, pyromat, pandas, matplotlib, scipy) load the first
    time something uses them rather than at import.

    - :class:`LazyModule` stands in for a module and imports it on first
      attribute access.
    - :func:`call_after_import` runs set-up code (e.g. kilojoule's
      matplotlib defaults) whenever a package is first imported, by
      kilojoule or by the user's own ``import``.

    Python 3.15's ``lazy import`` (PEP 810) can replace most of this once
    it is the minimum version.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
import warnings
from collections.abc import Callable


class LazyModule:
    """Stand-in for a module that is imported the first time one of its
    attributes is used, e.g. ``plt = LazyModule("matplotlib.pyplot")`` then
    ``plt.plot(...)``. Behaves like the module for attribute access, setting
    attributes, and ``dir()``."""

    def __init__(self, name: str) -> None:
        """
        :param name: full module name, e.g. ``"matplotlib.pyplot"``
        """
        object.__setattr__(self, "_kj_name", name)
        object.__setattr__(self, "_kj_module", None)

    def _kj_load(self):
        """Import the module (once) and return it"""
        module = object.__getattribute__(self, "_kj_module")
        if module is None:
            module = importlib.import_module(object.__getattribute__(self, "_kj_name"))
            object.__setattr__(self, "_kj_module", module)
        return module

    def __getattr__(self, attr):
        return getattr(self._kj_load(), attr)

    def __setattr__(self, attr, value):
        setattr(self._kj_load(), attr, value)

    def __dir__(self):
        return dir(self._kj_load())

    def __repr__(self):
        module = object.__getattribute__(self, "_kj_module")
        if module is not None:
            return repr(module)
        return f"<module {object.__getattribute__(self, '_kj_name')!r} (loads on first use)>"


_after_import = {}  # module name -> callbacks waiting for its first import


def call_after_import(name: str, callback: Callable) -> None:
    """Run ``callback(module)`` once the top-level package `name` has been
    imported: right away if it already has been, otherwise as soon as
    anything imports it. A callback that raises only produces a warning, so
    it can never break the import itself.

    :param name: top-level package name, e.g. ``"matplotlib"``
    :param callback: function taking the imported module
    """
    if name in sys.modules:
        _run(name, callback, sys.modules[name])
        return
    if name not in _after_import:
        _after_import[name] = []
        sys.meta_path.insert(0, _AfterImportFinder(name))
    _after_import[name].append(callback)


def _run(name, callback, module):
    try:
        callback(module)
    except Exception as e:  # never let set-up code break the user's import
        warnings.warn(f"kilojoule: setting up {name} after import failed: {e}")


class _AfterImportFinder(importlib.abc.MetaPathFinder):
    """One-shot import hook: finds `name` the normal way, then wraps its
    loader so the callbacks registered for it run right after the module
    finishes executing"""

    def __init__(self, name):
        self.name = name

    def find_spec(self, fullname, path, target=None):
        if fullname != self.name:
            return None
        sys.meta_path.remove(self)  # one-shot, and no recursion below
        spec = importlib.util.find_spec(fullname)
        loader = getattr(spec, "loader", None)
        if loader is None or not hasattr(loader, "exec_module"):
            return spec
        original_exec_module = loader.exec_module
        callbacks = _after_import.pop(fullname, [])

        def exec_module(module):
            original_exec_module(module)
            for callback in callbacks:
                _run(fullname, callback, module)

        loader.exec_module = exec_module
        return spec


pyplot = LazyModule("matplotlib.pyplot")
"""`matplotlib.pyplot`, imported on first use (exported as ``plt``)"""

scipy = LazyModule("scipy")
"""`scipy`, imported on first use; ``scipy.special`` etc. load as accessed"""
