"""
    _libraries
    ~~~~~~~~~~
    The libraries the notebook's own code uses, for ``kj.Sources()``

    kiloJoule records a library it uses itself where it keeps what the
    library worked out (:func:`kilojoule.references._sources.record_software`).
    What the notebook uses, ``np.linspace(...)``, ``plt.plot(...)`` or a
    quantity, is found here, from the names its code reads. An ``import``
    only writes a name, so a library that's imported and not used isn't
    listed. A function the notebook defines counts where its own name is
    read, with the names it reads in its turn.

    The code is looked at when it has run:

    - a ``%%kilojoule`` cell's, statement by statement (:func:`note_node`);
    - an ordinary cell's, once the cell ends without an error, from
      IPython's ``post_run_cell`` event (:func:`watch`);
    - a script's, and that of the cell that's running, when
      ``kj.Sources()`` is called, as far as that line (:func:`note_caller`).
"""

from __future__ import annotations

import ast
import builtins
import dis
import functools
import inspect
import logging
import sys
import types
from typing import Any, TYPE_CHECKING
from collections.abc import Iterable, Iterator

if TYPE_CHECKING:
    from IPython.core.interactiveshell import InteractiveShell

import numpy as np
import pint

from . import _sources
from .._lazy import LazyModule

logger = logging.getLogger(__name__)

__all__ = ["note", "note_node", "note_caller", "note_functions", "watch"]

#: what a library the notebook names itself is used for, in the list
OWN = "the notebook's own code"

#: what a part of NumPy or SciPy is for
_PARTS = {"linalg": "linear algebra", "special": "special functions"}

#: what kiloJoule's math functions, and those its formulas' equations use, need a library for
_IN_MATH = {"numpy": "math functions", "scipy": "special functions"}

#: the modules that have those functions
_MATH = {"kilojoule._math", "kilojoule.formulas._transient", "kilojoule.formulas._spreading",
         "kilojoule.formulas._view_factors", "kilojoule.formulas._exchangers", "kilojoule.formulas._tube_banks"}

#: modules that are neither a library to list nor the user's: kiloJoule, which is always listed, and
#: what runs the notebook. Python's own modules are left out too
_NOT_LISTED = {"kilojoule", "IPython", "ipykernel"}

#: where what a notebook or a script defines says it's from
_OWN_MODULES = {"__main__", "builtins", ""}

#: the instructions of an ``import`` statement after the one that imports
_OF_IMPORT = {"IMPORT_FROM", "SWAP", "COPY", "POP_TOP", "STORE_NAME", "STORE_GLOBAL", "STORE_FAST", "STORE_DEREF"}

#: what a module is: kiloJoule loads some only when they're used
_MODULES = types.ModuleType, LazyModule

_MISSING = object()


def note(code: types.CodeType, namespace: dict[str, Any], until: int | None = None) -> None:
    """Record the libraries that `code` uses

    :param code: the notebook's code, which has run
    :param namespace: the names it ran with
    :param until: the last of its instructions that has run, as a frame's
        ``f_lasti`` gives it (default: all of them have)
    """
    try:
        for module, subject in dict.fromkeys(_used(code, namespace, {id(code)}, until)):
            _sources.record_software(_sources.LIBRARIES.get(module, module), subject)
    except Exception:  # recording never stops a calculation
        logger.debug("couldn't tell the libraries %r uses", code, exc_info=True)


def note_node(node: ast.stmt, namespace: dict[str, Any]) -> None:
    """:func:`note` for a statement that has run, parsed"""
    _note_statements([node], namespace)


def _note_statements(statements, namespace):
    try:
        code = compile(ast.Module(statements, []), "<notebook>", "exec", ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    except (SyntaxError, ValueError, TypeError):
        logger.debug("couldn't compile the notebook's code to see its names", exc_info=True)
        return
    note(code, namespace)


def note_caller(depth: int = 2) -> None:
    """Record the libraries used by the notebook's code that's running now,
    as far as it has run

    :param depth: how many frames up the notebook's code is: by default,
        it called the function that calls this one
    """
    try:
        frame = sys._getframe(depth)
        namespace = frame.f_globals
        line = frame.f_lineno if frame.f_code.co_name == "<module>" else None
        while frame is not None and frame.f_globals is namespace:  # a script's function, and what called it
            note(frame.f_code, namespace, frame.f_lasti)
            frame = frame.f_back
        shell = _shell()
        if shell is None or namespace is not shell.user_ns or not (cells := namespace.get("In")):
            return
        # the cell that's running: IPython runs its statements one at a time, so the frame has only the last
        statements = ast.parse(cells[-1]).body
        if line is not None:
            statements = [s for s in statements if s.lineno < line]
        _note_statements(statements, namespace)
    except Exception:  # recording never stops a calculation
        logger.debug("couldn't tell the libraries the running code uses", exc_info=True)


def note_functions(functions: Iterable[Any]) -> None:
    """Record the libraries that `functions` use, those a formula's
    equation called"""
    for function in functions:
        try:
            for module, subject in _of_math(function):
                _sources.record_software(_sources.LIBRARIES.get(module, module), subject)
        except Exception:  # recording never stops a calculation
            logger.debug("couldn't tell the libraries %r uses", function, exc_info=True)


@functools.cache
def _of_math(function):
    return tuple(dict.fromkeys(_of(function, set())))


def _shell():
    """The notebook's shell, or ``None`` in a script"""
    from IPython import get_ipython

    return get_ipython()


def watch(shell: InteractiveShell) -> None:
    """Look at each cell of `shell`'s notebook once it has run"""
    shell.events.register("post_run_cell", _cell_ran)


def _cell_ran(result):
    """Record what a cell used, at IPython's ``post_run_cell`` event"""
    shell = _shell()
    info = getattr(result, "info", None)
    if shell is None or info is None or not result.success:
        return
    try:
        source = getattr(info, "transformed_cell", None) or shell.transform_cell(info.raw_cell)
        _note_statements(ast.parse(source).body, shell.user_ns)
    except Exception:  # recording never stops a notebook
        logger.debug("couldn't tell the libraries a cell uses", exc_info=True)


# ----------------------------------------------------------- the names code reads


def _used(code, namespace, seen, until=None, whole=False, local=None) -> Iterator[tuple[str, str]]:
    """``(module, subject)`` for each library `code` uses, the module's
    outermost name

    :param seen: the ids of what's been looked at, to look at each once
    :param whole: whether the functions `code` defines count too, as a
        function's own do when it's called
    :param local: a function's own names for the modules it imports
        itself, where `code` is inside it
    """
    imported = None  # the module an import statement is importing
    local = dict(local or {})
    reading = None  # a name being read, and the attributes of it
    for step in dis.get_instructions(code):
        if until is not None and step.offset > until:
            break
        name, value = step.opname, step.argval
        if name == "LOAD_ATTR" and reading is not None:
            reading[1].append(value)
            continue
        if reading is not None:
            yield from _read(*reading, namespace, seen)
            reading = None
        if name == "IMPORT_NAME":
            imported = value
            continue
        if imported is not None and name not in _OF_IMPORT:
            imported = None
        if name in ("LOAD_NAME", "LOAD_GLOBAL", "LOAD_FROM_DICT_OR_GLOBALS"):
            reading = value, []
        elif name.startswith("LOAD_FAST") or name == "LOAD_DEREF":
            for one in value if isinstance(value, tuple) else (value,):
                if one in local:
                    yield from _named(local[one])
        elif name in ("STORE_FAST", "STORE_DEREF") and imported is not None:
            local[value] = imported
        elif name in ("STORE_NAME", "STORE_GLOBAL") and imported is None:
            yield from _of_value(namespace.get(value))
        elif name == "LOAD_CONST" and isinstance(value, types.CodeType):
            # a lambda, a generator and a class's body run here; a function when it's called
            if whole or value.co_name.startswith("<") or not value.co_flags & inspect.CO_OPTIMIZED:
                yield from _used(value, namespace, seen, whole=whole, local=local)
    if reading is not None:
        yield from _read(*reading, namespace, seen)


def _read(name, attributes, namespace, seen):
    """What reading `name`, then its `attributes`, uses"""
    value = namespace.get(name, _MISSING)
    if value is _MISSING or value is getattr(builtins, name, _MISSING):
        return
    for place, attribute in enumerate(attributes):
        if not isinstance(value, _MODULES):
            break
        if not _is_followed(value):
            yield from _named(".".join([_module_name(value), *attributes[place:]]))
            return
        value = getattr(value, attribute, None)
    yield from _of(value, seen)


def _module_name(module):
    return object.__getattribute__(module, "_kj_name") if isinstance(module, LazyModule) else module.__name__


def _is_followed(module):
    """Whether what's read from `module` is looked at, not the module: it's
    kiloJoule, or a file of the user's own"""
    root = _root(_module_name(module))
    return root == "kilojoule" or _is_own(root)


# ----------------------------------------------------------- what a value belongs to


def _of(value, seen, subject=OWN):
    """What using `value`, which a name stands for, uses"""
    if id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, _MODULES):
        yield from _named(_module_name(value), subject)
    elif isinstance(value, np.ufunc):
        # SciPy's special functions are NumPy's kind of function too
        ours = getattr(np, value.__name__, None) is value
        yield ("numpy", "math functions") if ours else ("scipy", "special functions")
    elif isinstance(value, functools.partial):
        yield from _of(value.func, seen, subject)
    elif isinstance(value, type):
        if issubclass(value, pint.Quantity):
            yield "pint", "units"
        elif _is_library(root := _root(value.__module__)):
            yield root, subject
        elif _is_own(root) and not hasattr(builtins, value.__name__):  # a class the notebook defines
            for part in vars(value).values():
                if isinstance(part, types.FunctionType):
                    yield from _of(part, seen, subject)
    elif isinstance(value, types.FunctionType):
        yield from _of_function(value, seen, subject)
    elif _root(type(value).__module__) != "kilojoule" and callable(value) and hasattr(value, "__qualname__"):
        # a function written in C, a method, or one a decorator such as functools.cache wraps
        inner = inspect.unwrap(value)
        yield from _of(inner, seen, subject) if inner is not value else _named(
            getattr(value, "__module__", None) or "", subject)
    else:
        yield from _of_value(value)


def _of_function(function, seen, subject):
    module = getattr(function, "__module__", None) or ""
    if module in _MATH:
        function = inspect.unwrap(function)
        for root, part in _used(function.__code__, function.__globals__, seen, whole=True):
            yield root, _IN_MATH.get(root, part) if part == OWN else part
        return
    if _is_own(_root(module)):
        yield from _used(function.__code__, function.__globals__, seen, whole=True)
    else:
        yield from _named(module, subject)


def _of_value(value):
    """What `value`, not a function or a module, was worked out with"""
    if isinstance(value, pint.Quantity):
        if _root(type(value.magnitude).__module__) == "sympy":
            return  # an unknown: it's worked out once it's solved
        yield "pint", "units"
        value = value.magnitude
    if isinstance(value, np.ndarray):
        yield "numpy", "arrays"
    elif isinstance(value, (pint.Unit, pint.UnitRegistry)):
        yield "pint", "units"


def _named(module, subject=OWN):
    """`module`'s library, if it's one to list. `module` can be what's
    read from it too: ``numpy.linalg.solve``"""
    root, *parts = module.split(".")
    if _is_library(root):
        yield root, _PARTS.get(parts[0], subject) if parts and subject == OWN else subject


def _root(module) -> str:
    return module.partition(".")[0]


def _is_library(root) -> bool:
    """Whether the module `root` is a library's, to be listed"""
    return root not in _NOT_LISTED and root not in sys.stdlib_module_names and not _is_own(root)


def _is_own(root) -> bool:
    """Whether the module `root` is the notebook, or a file of the user's
    own that it imports, whose code is looked at as the notebook's is"""
    if root in _OWN_MODULES:
        return True
    if root in _NOT_LISTED or root in sys.stdlib_module_names:
        return False
    file = getattr(sys.modules.get(root), "__file__", None)
    return file is not None and "site-packages" not in file and "dist-packages" not in file
