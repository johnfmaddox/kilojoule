"""kiloJoule solution_hash module

This module provides classes for storing or checking hashes of values
stored in variables.  The instructor can use these tools to create a
solution hash file that can be distributed to students.  The student
can then check their solutions against the stored hashes to verify
accuracy.
"""

from __future__ import annotations

from . import _complex
from ._logging import verbose_logging
from .common import get_caller_namespace
from .units import Quantity
from .display import numeric_to_string, to_latex, Latex
from IPython.display import display, Markdown

import hashlib
import logging
import json
import math
from os.path import exists
from pathlib import Path
import sys

import shutil
import os

from ._showcalc import labels as _labels
from ._showcalc.unknowns import contains_unknown
from sigfig import round
import warnings
import re
from numpy import unique
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from .organization import ColumnRange
    import pint
    import types

logger = logging.getLogger(__name__)

default_hash_filename = ".solution_hashes"
default_student_dir = "student/"
default_ext_hash_location = Path.home() / ".src/solution_hashes/"
default_sigfigs = 3
default_machine_zero = 1e-12

# Native LaTeX macros (amsmath/amssymb -- both already loaded by nbconvert's
# default LaTeX template, so no preamble patching is needed). Rendered by
# MathJax in the live notebook and in HTML export, and compiled directly by
# pdflatex in PDF export -- the same symbols work in both, unlike the emoji
# this replaced (✅/🚧/❌), which pdflatex's default fonts have no glyphs for.
sol_symbols = {"correct": r"\checkmark", "partial": r"\approx", "incorrect": r"\times"}

# Fixed display order for the legend, regardless of the order kinds are
# first encountered in a batch of checks.
_sol_kind_order = ("correct", "partial", "incorrect")
_sol_kind_descriptions = {
    "correct": r"\mathrm{All\, significant\, figures\, are\, correct}",
    "partial": r"\mathrm{The\, first\, significant\, figure\, is\, correct}",
    "incorrect": r"\mathrm{No\, significant\, figures\, are\, correct}",
}


def build_legend(kinds: set[str] | None = None) -> str:
    """Build the LaTeX ``align*`` legend mapping each check symbol to its
    meaning, restricted to `kinds`.

    :param kinds: iterable of kinds to include, from
        ``{"correct", "partial", "incorrect"}`` (Default value = None, all three)
    :returns: LaTeX source for the legend (an ``align*`` environment), or
        `""` if `kinds` is empty
    """
    ordered = [k for k in _sol_kind_order if kinds is None or k in kinds]
    if not ordered:
        return ""
    rows = [f"{sol_symbols[k]}&: {_sol_kind_descriptions[k]}" for k in ordered]
    return r"\begin{align*}" + "\n" + (r"\\" + "\n").join(rows) + "\n" + r"\end{align*}"


# Full legend (all three kinds), kept for backwards compatibility with any
# code importing `sol_legend` directly. :func:`check_solutions` builds its
# own filtered legend instead, showing only the kinds actually encountered.
sol_legend = build_legend()


def name_and_date(Name: str) -> None:
    """Show a name with the date and the time, as the heading of a
    notebook that's turned in

    In the notebook's first cell, with your own name in place of the
    placeholder::

        Name = "Jane Student"
        kj.name_and_date(Name)    # shows Jane Student, and under it the date and the time the cell ran

    :param Name: the name to show
    :raises ValueError: if the name is still the placeholder, "Jane Doe"
    """
    if Name == "Jane Doe":
        raise ValueError("Update the Name variable above")
    # from IPython.display import display, Markdown
    from datetime import datetime
    import pytz

    today = datetime.now(pytz.timezone("US/Central"))
    display(Markdown(Name))
    # %Z is the zone's abbreviation on that date: CST in winter, CDT in summer
    display(Markdown(today.strftime("%B %d, %Y (%I:%M %p %Z)")))


class QuietError(Exception):
    """Base class for other exceptions"""

    pass


class IncorrectValueError(QuietError):
    """Raised when solution hash doesn't match stored hash"""

    pass


def quiet_hook(kind: type[BaseException], message: BaseException, traceback: types.TracebackType | None) -> None:
    """`sys.excepthook` replacement (installed below) that prints
    `QuietError` subclasses as a plain one-line message instead of a full
    traceback, so a failed solution check doesn't bury a notebook in noise

    :param kind: exception class
    :param message: exception instance/message
    :param traceback: the traceback object
    """
    if QuietError in kind.__bases__:
        print(f"{kind.__name__}: {message}", file=sys.stderr)  # type and message only
    else:
        sys.__excepthook__(
            kind, message, traceback
        )  # Print Error Type, Message and Traceback


sys.excepthook = quiet_hook


def _complex_text(value, sigfigs):
    """A complex number as text to hash: each part rounded where the
    larger one has its last significant figure, so a part that is small
    beside the other is as good as the value is"""
    larger = max(abs(value.real), abs(value.imag))
    if sigfigs is None or not math.isfinite(larger):
        return str(value)
    place = math.floor(math.log10(larger)) + 1 - sigfigs
    across, up = (math.floor(part/10.0**place + 0.5) for part in (value.real, value.imag))
    return f"({across}{up:+d}j)e{place}"


@verbose_logging
def hashq(obj: Any, units: str | pint.Unit | None = None, sigfigs: int | None = None, round_machine_zero: bool = True,
          verbose: bool = True, **kwargs: Any) -> tuple[str, str, dict[str, Any]]:
    """Hash a value's magnitude (in base units, rounded to `sigfigs`) so it
    can be compared for equality without exposing the actual value

    Used by both :func:`store_solution` (to record the expected hash) and
    :func:`check_solution` (to compare a student's value against it).
    Rounds to `sigfigs` significant figures, snaps near-zero magnitudes to
    exactly `0` (so `-0.0`/`0.0`/tiny floating-point residue all hash the
    same), then strips insignificant leading/trailing zeros before hashing
    the string representation with MD5. A complex number has both its
    parts rounded to the place of the larger one's last figure.

    :param obj: value to hash -- a Quantity, or a plain number paired with `units`
    :param units: units to report alongside the hash if `obj` is not itself a Quantity (Default value = None)
    :param sigfigs: number of significant figures to round to before hashing (Default value = None, no rounding)
    :param round_machine_zero: snap magnitudes below `default_machine_zero` to exactly `0` (Default value = True)
    :param verbose: show debug messages with the value, magnitude, rounding
        and hash at each step (Default value = True)
    :param **kwargs: currently unused
    :returns: `(hash_hex, rounded_str_rep, hash_dict)` where `hash_dict` is
        `{"hash": ..., "units": ..., "sigfigs": ...}`
    """
    if isinstance(obj, Quantity):
        base = obj.to_base_units()
        base_mag = base.magnitude
        base_units = base.units
    else:
        base = base_mag = obj
        base_units = units
    logger.debug("base_mag=%r; base_units=%r", base_mag, base_units)
    if _complex.is_complex(base_mag) and not getattr(base_mag, "ndim", 0):
        base_mag = _complex.number(base_mag, default_machine_zero)
    if round_machine_zero:
        try:
            if abs(base_mag) < default_machine_zero:
                base_mag = 0.0
        except TypeError:
            pass
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if isinstance(base_mag, complex):
                str_rep = _complex_text(base_mag, sigfigs)
            else:
                if isinstance(base_mag, int) and sigfigs is not None:
                    base_mag = float(base_mag)
                rounded_base_mag = round(base_mag, sigfigs=sigfigs)
                if rounded_base_mag == 0:
                    rounded_base_mag = (
                        0  # fix for case of `-0.0` being interpreted differently than `0.0`
                    )
                str_rep = str(rounded_base_mag)
    except:
        if base_mag == 0:
            ssbase_mag = (
                0  # fix for case of `-0.0` being interpreted differently than `0.0`
            )
        str_rep = str(base_mag)
    # strip leading zeros and trailing zeros after a decimal
    str_rep = str_rep.lstrip('0')
    if '.' in str_rep:
        str_rep = str_rep.rstrip('0')
        str_rep = str_rep.rstrip('.')
    encoded_str = str_rep.encode()
    hash_obj = hashlib.md5(encoded_str)
    hexa_value = hash_obj.hexdigest()
    if logger.isEnabledFor(logging.DEBUG):
        spec = "~" if isinstance(obj, Quantity) else ""
        logger.debug(
            f"value: {obj:{spec}} -> base units: {base:{spec}} -> magnitude: {base_mag}"
            f" -> rounded: {str_rep} -> hash: {hexa_value}"
        )
    if units is not None:
        str_rep += f" {base_units}"
    hash_dict = dict(
        hash=hexa_value,
        units=units,
        sigfigs=sigfigs,
    )
    return hexa_value, str_rep, hash_dict


def _is_column(value):
    """Whether `value` is a whole table column, such as ``Wdot`` from
    ``from kilojoule.symbols import *`` before the notebook gives it a value"""
    from .organization import Column

    return isinstance(value, Column)


def str_to_sol_list(sol_list: str | list[str | dict[str, Quantity | str] | ColumnRange],
                    namespace: dict[str, Any] | None = None) -> list[str | dict[str, Quantity | str]]:
    """Split a delimited string of variable names into a list, if given one

    Tries comma, then semicolon, then space as the delimiter (first one
    found in the string wins). A column's range (``h[1:4]``), alone or in
    a list, gives its entries' names. Passes other input through
    unchanged.

    :param sol_list: a delimited string of names, a column's range, or an
        already-built list/dict
    :param namespace: where to find a range's column name (Default value = None)
    :returns: a list of name strings (or `sol_list` unchanged if not a string)
    """
    from .organization import ColumnRange, entry_names

    if isinstance(sol_list, (ColumnRange, list, tuple)):
        return entry_names(sol_list, namespace)
    # if the first argument is a string rather than a list, convert it to a list of variable names by splitting
    # on delimeters in the order: comma (","), semicolon (";"), or space (" ")
    if isinstance(sol_list, str):
        split_char = " "
        if "," in sol_list:
            split_char = ","
        elif ";" in sol_list:
            split_char = ";"
        sol_list = [i.strip() for i in sol_list.split(split_char) if len(i.strip()) > 0]
    return sol_list


def check_solutions(sol_list: str | Sequence | ColumnRange, n_col: int = 3, namespace: dict | None = None,
                    legend: bool = False, **kwargs: Any) -> None:
    """Check answers against the solution's, and show which are right::

        kj.check_solutions(["mdot", "Vdot", "T[2]"])

    Each answer is shown with a mark: a check when it matches the
    solution's to the figures the solution was stored with, ≈ when only
    its first figure does, and × when it doesn't. An answer with no value
    yet is shown as ``??``.

    :param sol_list: the answers to check: a list of their names, the
        names in one piece of text separated by commas, or a range of a
        column, such as ``h[1:4]``
    :param n_col: how many answers go on a row
    :param namespace: where to find the answers (default: the notebook)
    :param legend: ``True`` shows what the marks mean under the answers,
        when one of them isn't right
    :param **kwargs: options for every check: ``units=`` to check in
        other units, ``sigfigs=`` for other significant figures
    """
    namespace = namespace or get_caller_namespace()
    kwargs["namespace"] = namespace
    n = 1
    result_str = r"\begin{align} "
    sol_list = str_to_sol_list(sol_list, namespace)
    used_kinds = set()
    for sol in sol_list:
        if isinstance(sol, str):
            body, kind = check_solution(sol, single_check=False, **kwargs)
        elif isinstance(sol, dict):
            body, kind = check_solution(**sol, single_check=False, **kwargs)
        result_str += body
        if kind is not None:
            used_kinds.add(kind)
        if n < n_col:
            result_str += r" \quad & "
            n += 1
        else:
            result_str += r" \\ "
            n = 1
    # use regex to remove empty line from end of align environment if it exists
    result_str += r" \end{align}"
    result_str = re.sub(r"\\\\\s*{\s*}\s*\\end{align}", r"\n\\end{align}", result_str)
    display(Latex(_labels.numbered(result_str)))
    if legend and used_kinds and used_kinds != {"correct"}:
        # No legend at all when everything's correct -- nothing to
        # decode. Once anything is partial/incorrect, though, always
        # include the checkmark's meaning alongside them (even if nothing
        # in this particular batch happened to be fully correct), so the
        # student knows what they're aiming for.
        display(Latex(build_legend(used_kinds | {"correct"})))


@verbose_logging
def check_solution(
    name: str,
    value: Any = None,
    units: str | pint.Unit | None = None,
    sigfigs: int | None = None,
    namespace: dict[str, Any] | None = None,
    prefix: str = "",
    filename: str = default_hash_filename,
    verbose: bool = False,
    raise_error: bool = False,
    single_check: bool = True,
    legend: bool = False,
    **kwargs: Any,
) -> tuple[str, str | None]:
    """Check one value's hash against the stored solution hash and display
    (or return) a correct/partial/incorrect indicator

    Looks up `name` (or uses `value` directly, if given) in the hash
    database saved by :func:`store_solution`, comparing at the stored
    significant-figure precision first (`sol_symbols["correct"]`), falling
    back to a 1-significant-figure comparison (`sol_symbols["partial"]`),
    or otherwise reporting `sol_symbols["incorrect"]`.

    :param name: variable name to look up (also used, with `prefix`, as the hash database key)
    :param value: value to check (Default value = None, evaluates `name` in `namespace`)
    :param units: units to check `value` at, overriding the stored units (Default value = None)
    :param sigfigs: significant figures to check at, overriding the stored value (Default value = None)
    :param namespace: namespace to evaluate `name` in (Default value = None, uses the caller's namespace)
    :param prefix: prefix added to `name` to form the hash database key (Default value = "")
    :param filename: hash database file to read (Default value = ".solution_hashes")
    :param verbose: show debug messages for this call, including a missing
        or mismatched hash (Default value = False)
    :param raise_error: raise `IncorrectValueError` on mismatch, or re-raise
        `KeyError` if `name` isn't in the database, instead of just
        displaying the indicator (Default value = False)
    :param single_check: display the result immediately as its own equation;
        if `False`, return `(result_str_body, kind)` instead (for :func:`check_solutions` to batch) (Default value = True)
    :param legend: currently unused here (see :func:`check_solutions`) (Default value = False)
    :param **kwargs: passed through to :func:`hashq`
    :returns: `(result_str_body, kind)` if `single_check` is `False` (`kind` is
        one of `"correct"`/`"partial"`/`"incorrect"`, or `None` if `name` had
        no stored hash to check against), else `None`
    """
    namespace = namespace or get_caller_namespace()
    key = prefix + name
    kind = None

    # If no value was provided, evaluate the variable name in the namespace
    try:
        if value is None:  # not `value or ...`: a temperature in degC has no truth value
            value = eval(name, namespace)
            if _is_column(value) or contains_unknown(value):
                raise NameError(name)  # Wdot from the import, or Unknown("kW"): not yet a value
    except (NameError, KeyError):
        # NameError if undefined variable
        # KeyError if undefined index in a dict
        value = "??"
    try:
        result_str_body = f"{to_latex(name)} &= {numeric_to_string(value)} && "
    except:
        result_str_body = f"{to_latex(name)} &= {value} && "
    # Read the corresponding entry form the hash db
    try:
        hash_db = read_solution_hash(key, filename=filename)
        # Set units and sigfigs to correspond to the hash db unless specified in the arguments
        units = units or hash_db["units"]
        if units == "None":
            units = None
        sigfigs = sigfigs or hash_db["sigfigs"]
        target_hashes = hash_db["hashes"]
        firt_sigfig_hashes = hash_db["first_sigfig_hashes"]
        # target_hashes = [str(i['hash']) for i in read_solution_hash(key)]
        if "round_machine_zero" in hash_db.keys():
            round_machine_zero = hash_db["round_machine_zero"]
        else:
            round_machine_zero = True
        try:
            hash_value, str_rep, hash_dict = hashq(
                value,
                units=units,
                sigfigs=sigfigs,
                round_machine_zero=round_machine_zero,
                verbose=verbose,
                **kwargs,
            )
            logger.debug("hash: %s <-> target: %s", hash_value, target_hashes)
            assert hash_value in target_hashes
            result_str_body += sol_symbols["correct"]
            kind = "correct"
        except AssertionError as err:
            # Try first sigfig only
            try:
                first_sigfig_hash_value, str_rep, hash_dict = hashq(
                    value, units=units, sigfigs=1, verbose=verbose, **kwargs
                )
                logger.debug(
                    "first sigfig hash: %s <-> target: %s",
                    first_sigfig_hash_value,
                    firt_sigfig_hashes,
                )
                assert first_sigfig_hash_value in firt_sigfig_hashes
                result_str_body += sol_symbols["partial"]
                kind = "partial"
            except AssertionError as err2:
                result_str_body += sol_symbols["incorrect"]
                kind = "incorrect"
                msg = f"Hash Mismatch for {key}: {hash_value} not in {target_hashes}"
                if raise_error:
                    raise IncorrectValueError(msg)
    except KeyError as err:
        logger.debug("%s not in hash database", name)
        if raise_error:
            raise err
    if single_check:
        result_str = f"\\begin{{align}}{result_str_body}\\end{{align}}"
        display(Latex(result_str))
    else:
        return result_str_body, kind


def read_solution_hashes(filename: str = default_hash_filename) -> dict[str, Any]:
    """Load the stored hash database from disk

    :param filename: path to the hash database file (Default value = ".solution_hashes")
    :returns: the parsed JSON dict, keyed by `prefix + name` (or `{}` if the file doesn't exist)
    """
    if exists(filename):
        # Load existing hashes if the file exits
        with open(filename, "r") as f:
            hashes = json.load(f)
    else:
        # Create an empty dict if no previous file exists
        hashes = {}
    return hashes


def store_solutions(
    sol_list: str | Sequence | ColumnRange | None = None,
    namespace: dict | None = None,
    filename: str = default_hash_filename,
    copy_to_student: bool = True,
    student_dir: str | Path = default_student_dir,
    ext_hash_location: str | Path = default_ext_hash_location,
    **kwargs: Any,
) -> None:
    """Store answers from a solution notebook, for a student's notebook to
    be checked against

    What's stored is a hash of each answer, not the answer: a student can
    check a value against it and can't read the value from it. A name
    with no value, such as the quality of a compressed liquid, is left
    out with a warning, and the others are still stored.

    In the solution notebook, after the cells that find the answers::

        h_bar = Quantity(7.83, "W/m^2/K")
        Qdot_conv = Quantity(234.8, "W")
        kj.store_solutions(["h_bar", "Qdot_conv"])    # writes .solution_hashes, and a copy of it in student/
        kj.check_solutions(["h_bar", "Qdot_conv"])    # what a student's notebook runs: both have a check mark here

    :param sol_list: the answers to store: a list of their names, the
        names in one piece of text separated by commas, or a range of a
        column, such as ``h[1:4]``
    :param namespace: where to find the answers (default: the notebook)
    :param filename: the file to store them in
    :param copy_to_student: ``False`` doesn't copy the file into
        `student_dir`
    :param student_dir: the folder the students' copy goes in
    :param ext_hash_location: a second folder to copy the file to, if the
        folder exists
    :param **kwargs: options for every answer: ``units=`` for the units
        to store it in, ``sigfigs=`` for its significant figures
    """
    namespace = namespace or get_caller_namespace()
    kwargs["namespace"] = namespace
    kwargs["filename"] = filename
    sol_list = str_to_sol_list(sol_list, namespace)
    missing = []
    for sol in sol_list:
        item = {"name": sol} if isinstance(sol, str) else dict(sol)
        if item.get("value") is None:
            try:
                item["value"] = eval(item["name"], namespace)
                if _is_column(item["value"]) or contains_unknown(item["value"]):
                    raise NameError(item["name"])
            except (NameError, KeyError):
                missing.append(item["name"])
                continue
        store_solution(**item, **kwargs)
    if missing:
        warnings.warn(
            f"store_solutions stored the other solutions, but not these, which "
            f"aren't defined: {', '.join(missing)}",
            stacklevel=2,
        )
    if not exists(filename):  # nothing was stored, so there's nothing to copy
        return
    if copy_to_student:
        os.makedirs(student_dir, exist_ok=True)
        shutil.copy2(filename, student_dir)
    ext_hash_location = Path(ext_hash_location)
    if ext_hash_location.exists():
        dest = ext_hash_location / Path(filename).absolute().parent.relative_to(Path.home())
        os.makedirs(dest, exist_ok=True)
        shutil.copy2(filename, dest)


@verbose_logging
def store_solution(
    name: str,
    value: Any = None,
    units: str | pint.Unit | None = None,
    sigfigs: int | None = default_sigfigs,
    append: bool = False,
    namespace: dict[str, Any] | None = None,
    prefix: str = "",
    filename: str = default_hash_filename,
    round_machine_zero: bool = True,
    verbose: bool = False,
    **kwargs: Any,
) -> None:
    """Store the hash of a value

    Generate a hash of the value stored in `name` and store that hash in a file
    to check student solutions against.  Use the value of `name` in the calling
    namespace unless `value` is provided.  Convert the value to the specified
    units and round to the specified number of significant figures before hashing.
    `prefix` will be added to the variable name before storing to avoid conflicts
    if multiple documents are using the same storage file.
    """
    namespace = namespace or get_caller_namespace()
    # If no value was provided, evaluate the variable name in the namespace
    if value is None:  # not `value or ...`: a temperature in degC has no truth value
        value = eval(name, namespace)
    if units is not None:
        value = value.to(units)
    if isinstance(value, Quantity):
        units = value.units
    key = prefix + name
    logger.debug("key=%s; value=%s", key, value)
    # Read in existing hash database
    hash_db = read_solution_hashes(filename)
    if isinstance(value, list):
        hashes = [
            str(hashq(i, units, sigfigs, verbose=verbose, **kwargs)[0]) for i in value
        ]
        first_sigfig_hashes = [
            str(hashq(value, units, sigfigs=1, verbose=verbose, **kwargs)[0])
            for i in value
        ]
        for val in value.magnitude:
            if round_machine_zero and val < default_machine_zero:
                round_machine_zero = False
    else:
        hashes = [str(hashq(value, units, sigfigs, verbose=verbose, **kwargs)[0])]
        first_sigfig_hashes = [
            str(hashq(value, units, sigfigs=1, verbose=verbose, **kwargs)[0])
        ]
        try:
            if round_machine_zero and value.magnitude < default_machine_zero:
                round_machine_zero = False
        except (TypeError, AttributeError):  # a plain number has no magnitude
            pass
    if append:
        hashes.extend(hash_db[key]["hashes"])
        first_sigfig_hashes.extend(hash_db[key]["first_sigfig_hashes"])

    hash_db[key] = dict(
        hashes=list(unique(hashes)),
        first_sigfig_hashes=list(unique(first_sigfig_hashes)),
        units=str(units.__repr__()),
        sigfigs=sigfigs,
    )

    # Save hashes to disk
    with open(filename, "w") as f:
        json.dump(hash_db, f, indent=4)


def read_solution_hash(key: str, filename: str = default_hash_filename) -> dict[str, Any]:
    """Look up one entry from the stored hash database

    :param key: database key to look up, i.e. `prefix + name`
    :param filename: path to the hash database file (Default value = ".solution_hashes")
    :returns: that entry's dict, e.g. `{"hashes": [...], "first_sigfig_hashes": [...], "units": ..., "sigfigs": ...}`
    """
    hashes = read_solution_hashes(filename)
    return hashes[key]


def get_notebook_filename() -> str | None:
    """Get the current notebook's filename from the environment (CoCalc or
    JupyterHub), split into `(directory, filename)`

    :returns: `os.path.split()` of the detected filename, or `None` if
        neither environment variable is set
    """
    import os

    environ = os.environ
    if "COCALC_JUPYTER_FILENAME" in environ:
        filename = os.path.split(environ["COCALC_JUPYTER_FILENAME"])
    elif "JPY_SESSION_NAME" in environ:
        filename = os.path.split(environ["JPY_SESSION_NAME"])
    else:
        filename = None
    return filename


def export_html(show_code: bool = False, capture_output: bool = True, **kwargs: Any) -> None:
    """Deprecated: warns that this has moved to :func:`kilojoule.export.export_html`

    :param show_code: unused, kept for signature compatibility (Default value = False)
    :param capture_output: unused, kept for signature compatibility (Default value = True)
    :param **kwargs: unused, kept for signature compatibility
    """
    import warnings
    warnings.warn('`export_html` has been moved to the `export` module; it can be imported with \n\n\t`from kilojoule.export import export_html`\n\n')

