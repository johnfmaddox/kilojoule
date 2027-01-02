"""
    _sources
    ~~~~~~~~
    The sources a notebook has used, and
    ``kj.Sources()``, which lists them at the end of a notebook::

        kj.Sources()                  # equations, properties and software used
        kj.Sources(software="data")   # of the software, only what gave property values
        print(kj.Sources().bibtex())  # the same as BibTeX entries

    kiloJoule keeps a record as the notebook runs, cleared by
    :func:`kilojoule.setup`:

    - **Properties**: each property a property object evaluates,
      with the source of that property. Every class built on
      :class:`kilojoule.aliases.PropertyNames` has its property methods
      wrapped by :func:`recorded`, and answers ``_sources_for(name)``
      with ``(Reference, what)`` pairs. Only the outermost call counts,
      so a Prandtl number is recorded once, not as its viscosity,
      specific heat and conductivity again.
    - **Equations and correlations:** each formula of
      :mod:`kilojoule.formulas` that's called, or shown by a ``#=`` line,
      with every source it cites, a course set's included.
    - **Software**: kiloJoule, and each library that worked out or drew
      something the notebook keeps, with its version. A library that's
      only been imported isn't listed. Neither is one that was tried and
      given up, as SymPy is where an equation is solved numerically in
      the end: kiloJoule records a library where it keeps the result
      (:func:`record_software`), and what's recorded during an attempt
      counts if it succeeds (:func:`attempt`). Its own bookkeeping, such
      as checking and writing values, isn't a use. The libraries the
      notebook's code uses itself are found from that code
      (:mod:`kilojoule.references._libraries`).
    - **States table only**: a value ``states.fix()`` stores
      carries its sources, pending (:func:`capturing`, :func:`pending`).
      They're recorded as used once the notebook reads the entry (``h[2]``
      in its own code, :func:`from_notebook`), draws the state on a
      property diagram, or reads a ``Delta_`` entry made from it
      (:func:`used`). Those still pending are listed as "States table
      only".

    Recording never stops a calculation: a source that can't be worked
    out is logged and left out.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import logging
import os
import re
import sys
from collections import namedtuple
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, TYPE_CHECKING
from collections.abc import Callable, Iterable, Iterator

if TYPE_CHECKING:
    from . import Reference
    from ..formulas._formula import Formula
    from ..mixtures import Mixture
    from ..organization._columns import Column
    from ..substances import Substance
    from ..units import Quantity

from .._uncertainty import _core as _uncertainty

logger = logging.getLogger(__name__)

__all__ = ["Sources", "clear", "record", "record_formula", "record_software", "recorded"]

#: how deep inside property methods the current call is (0: not inside one)
_DEPTH = contextvars.ContextVar("kilojoule_sources_depth", default=0)
#: a list collecting records instead of the ledger, inside :func:`capturing`
_CAPTURE = contextvars.ContextVar("kilojoule_sources_capture", default=None)
#: the package's folder, to tell a notebook's code from kiloJoule's own
_PACKAGE = os.path.normcase(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PROPERTY = "property"
FORMULA = "formula"

#: section headings, in the order they're shown
_SECTIONS = {FORMULA: "Equations and correlations", PROPERTY: "Properties"}


@dataclass
class _Use:
    """One reference and what the notebook used it for"""

    reference: object
    kind: str
    #: subject (``"water"``, ``"Dittus–Boelter equation"``) -> its details, in order
    uses: dict = field(default_factory=dict)
    #: the same, for values only in the states table
    table: dict = field(default_factory=dict)

    def add(self, subject, detail, table=False):
        details = (self.table if table else self.uses).setdefault(subject, [])
        if detail and detail not in details:
            details.append(detail)


#: reference key -> _Use, in the order first used
_USED = {}
#: software name -> {subject: None}, in the order first used
_SOFTWARE = {}
#: (id(column), state) -> (column, state, value): values fix() stored with
#: their sources pending
_TABLE = {}


def clear() -> None:
    """Forget every source recorded so far (:func:`kilojoule.setup` does
    this, so a notebook run from the top lists what that run used)"""
    _USED.clear()
    _SOFTWARE.clear()
    _TABLE.clear()
    from .._uncertainty import _properties
    from ..formulas import _accuracy

    _properties.clear_notes()
    _accuracy.clear_notes()


def record(reference: Reference, subject: str, detail: str = "", kind: str = PROPERTY) -> None:
    """Note that the notebook used `reference`

    :param reference: a :class:`~kilojoule.references.Reference`
    :param subject: what it was used for: a substance (``"water"``) or a
        formula's name
    :param detail: which part: a property (``"h"``) or an equation
        number (Default value = "")
    :param kind: ``"property"`` or ``"formula"``, its section
        (Default value = "property")
    """
    captured = _CAPTURE.get()
    if captured is not None:
        _keep(captured, (reference, str(subject), detail, kind))
        return
    use = _USED.get(reference.key)
    if use is None:
        use = _USED[reference.key] = _Use(reference, kind)
    use.add(str(subject), detail)


def _keep(captured, item):
    """Add `item` to the records `captured`, once: a search looks the same
    property up many times"""
    if item not in captured:
        captured.append(item)


def record_software(name: str, subject: str = "") -> None:
    """Note that the notebook used the library `name`: that something it
    worked out or drew is kept

    :param name: one of :data:`SOFTWARE`, or the name another library is
        imported by
    :param subject: what it was used for: a substance (``"water"``) or a
        task (``"integrals"``)
    """
    captured = _CAPTURE.get()
    if captured is not None:
        _keep(captured, (name, str(subject)))
        return
    subjects = _SOFTWARE.setdefault(name, {})
    if subject:
        subjects[str(subject)] = None


def record_formula(formula: Formula) -> None:
    """Note that the notebook used `formula`, with each source it cites"""
    try:
        for citation in formula.citations:
            if citation.reference is not None:
                record(citation.reference, formula.name, citation.where, kind=FORMULA)
    except Exception:  # recording never stops a calculation
        logger.debug("couldn't record the sources of %r", formula, exc_info=True)


def record_property(obj: Any, name: str) -> None:
    """Note the sources of property `name` (a full name, as in
    :data:`kilojoule.aliases.NAMES`) of the property object `obj`"""
    finder = getattr(type(obj), "_sources_for", None)
    if finder is None:
        return
    try:
        subject = obj._sources_subject()
        for reference, detail in finder(obj, name):
            record(reference, subject, detail or symbol(name))
        for library in obj._sources_software(name):
            record_software(library, NUMERICAL.get(library, subject))
    except Exception:  # recording never stops a calculation
        logger.debug("couldn't record the source of %s for %r", name, obj, exc_info=True)


def recorded(func: Callable, name: str) -> Callable:
    """`func`, a property method for the property `name`, recording its
    sources each time a notebook calls it (not when kiloJoule calls it
    from inside another property method)"""

    def again(self, *args, **kwargs):
        # the same lookup with other inputs, for its uncertainty: inside the first, so nothing is recorded twice
        token = _DEPTH.set(_DEPTH.get() + 1)
        try:
            return func(self, *args, **kwargs)
        finally:
            _DEPTH.reset(token)

    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        outermost = not _DEPTH.get()
        # the value's uncertainty is worked out once, for the outermost call
        follow = outermost and _uncertainty.tracking()
        token = _DEPTH.set(_DEPTH.get() + 1)
        untracked = _uncertainty._untracked.set(True) if follow else None
        try:
            result = func(self, *args, **kwargs)
        finally:
            if untracked is not None:
                _uncertainty._untracked.reset(untracked)
            _DEPTH.reset(token)
        if outermost:
            record_property(self, name)
            if follow:
                from .._uncertainty import _properties

                result = _properties.of_lookup(self, name, functools.partial(again, self), args, kwargs, result)
        return result

    wrapper._kj_recorded = True
    return wrapper


# ------------------------------------------------------------ the states table


@contextlib.contextmanager
def capturing() -> Iterator[list]:
    """Records made inside go into the list this yields, not the ledger:
    ``states.fix()`` keeps a looked-up value's sources with the value"""
    records = []
    token = _CAPTURE.set(records)
    try:
        yield records
    finally:
        _CAPTURE.reset(token)


@contextlib.contextmanager
def attempt() -> Iterator[list]:
    """Records made inside count once the ``with`` ends, and not at all if
    it ends with an error: for a way of solving something that may be
    given up. ``clear()`` on the list this yields drops those made so far."""
    with capturing() as records:
        yield records
    add(records)


def is_software(item: tuple) -> bool:
    """Whether `item`, a record from :func:`capturing`, is a library's
    (``(name, subject)``), not a source's"""
    return len(item) == 2


def add(records: Iterable[tuple]) -> None:
    """Make `records`, from :func:`capturing`, now"""
    for item in records:
        (record_software if is_software(item) else record)(*item)


def pending(column: Column, state: str, value: Quantity, records: list[tuple]) -> None:
    """`value`, stored in `column` for `state` by ``fix()``, has the sources
    in `records` (from :func:`capturing`), not yet used"""
    if not records:
        return
    try:
        value._kj_sources = list(records)
    except (AttributeError, TypeError):  # a value that takes no attributes
        _replay(records)
        return
    _TABLE[(id(column), state)] = (column, state, value)


def has_pending(value: Quantity | str | Mixture | Substance | None) -> bool:
    """Whether `value` has sources ``fix()`` kept with it, not yet used
    (read from its ``__dict__``: pint's lookup of a missing attribute is
    slow, and every table read asks)"""
    try:
        return bool(value.__dict__.get("_kj_sources"))
    except AttributeError:
        return False


def used(value: Quantity | None) -> None:
    """The notebook used `value`: record the sources ``fix()`` kept with
    it, if it has any still pending"""
    if has_pending(value):
        records = value._kj_sources
        value._kj_sources = []
        _replay(records)


def used_all(values: Iterable[Any]) -> None:
    """:func:`used` for each of `values`"""
    for value in values:
        used(value)


def _replay(records):
    token = _CAPTURE.set(None)
    try:
        add(records)
    finally:
        _CAPTURE.reset(token)


def from_notebook(depth: int = 2) -> bool:
    """Whether the code `depth` frames up (by default, whatever called the
    function that asks) is the notebook's, not kiloJoule's: a cell, a
    ``%%kilojoule`` line or a script, not a table display or a fix() report"""
    from ..common import past_indexing

    try:
        frame = past_indexing(sys._getframe(depth))
    except ValueError:
        return False
    name = frame.f_code.co_filename
    if name.startswith("<kilojoule"):  # a %%kilojoule cell's own statements
        return True
    if os.path.normcase(name).startswith(_PACKAGE):
        return False
    if name.startswith("<") and frame.f_back is not None:
        # code kiloJoule compiled and ran itself (a table's LaTeX, a text's
        # values) is kiloJoule's; a notebook cell is run by IPython
        return not os.path.normcase(frame.f_back.f_code.co_filename).startswith(_PACKAGE)
    return True


def _table_only():
    """``(records)`` still pending on values the tables still hold"""
    for column, state, value in list(_TABLE.values()):
        if has_pending(value) and column.dict.get(state) is value:
            yield from value._kj_sources


@lru_cache(maxsize=None)
def symbol(name: str) -> str:
    """How a property is named in the list: ``"h"`` for
    ``"specific_enthalpy"``, ``"k"`` for ``"thermal_conductivity"``"""
    from .. import nomenclature
    from ..aliases import NAMES

    short = nomenclature.DEFAULTS.get(name)  # kiloJoule's own symbol: the list reads the same in any course
    if short is not None:
        return short if isinstance(short, str) else short["symbol"]
    shorts = NAMES.get(name, ("", ()))[1]
    return shorts[0] if shorts else name.replace("_", " ")


# ------------------------------------------------------------------ software

#: the libraries kiloJoule uses: name -> (distribution, module, reference key, group), in the
#: order they're listed; kiloJoule's reference (key None) comes from CITATION.cff
#: (kilojoule.references._citation). Group "data" libraries supply property values, "stack" ones the rest
SOFTWARE = {
    "kiloJoule": ("kilojoule", "kilojoule", None, "always"),
    "CoolProp": ("CoolProp", "CoolProp", "Bell2014", "data"),
    "Pint": ("Pint", "pint", "Pint", "stack"),
    "NumPy": ("numpy", "numpy", "Harris2020", "stack"),
    "SymPy": ("sympy", "sympy", "Meurer2017", "stack"),
    "SciPy": ("scipy", "scipy", "Virtanen2020", "stack"),
    "pandas": ("pandas", "pandas", "McKinney2010", "stack"),
    "Matplotlib": ("matplotlib", "matplotlib", "Hunter2007", "stack"),
    "Schemdraw": ("schemdraw", "schemdraw", "Schemdraw", "stack"),
}

#: the name in :data:`SOFTWARE` of the library a module belongs to
LIBRARIES = {module: name for name, (_, module, _, _) in SOFTWARE.items()}

#: what a library that evaluates a fit of property values, but has none of its own, was used for
NUMERICAL = {"NumPy": "property fits", "SciPy": "property fits"}

#: what ``software=`` can be
CHOICES = ("used", "data", "all")


def _version(distribution, module):
    """The version the notebook is running: the module's own
    ``__version__`` (an editable install's metadata can be stale), else
    the installed distribution's"""
    from importlib import metadata

    version = getattr(sys.modules.get(module), "__version__", "")
    if version and version != "unknown":
        return str(version)
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return ""


#: a library in the list: its uses, and the substances it gave values for
#: that are only in the states table
Software = namedtuple("Software", "name version reference used table_only")


def _software(which, table_software=None):
    """:class:`Software` entries for ``Sources(software=which)``;
    `table_software` maps a library to the subjects it served only in the
    states table"""
    from . import _citation
    from . import get

    if which in (None, False, "none"):
        return []
    if which is True:
        which = "used"
    if which not in CHOICES:
        raise ValueError(f"software is 'used', 'data', 'all' or None, not {which!r}")
    table_software = table_software or {}
    recorded = dict.fromkeys([*_SOFTWARE, *table_software])

    def entry(name, version, reference):
        subjects = list(_SOFTWARE.get(name, ()))
        table = [s for s in table_software.get(name, ()) if s not in subjects]
        return Software(reference.key if name not in SOFTWARE else name, version, reference, subjects, table)

    found = []
    for name, (dist, module, key, group) in SOFTWARE.items():
        if group != "always":
            loaded = which == "all" and group == "stack" and module in sys.modules
            if not (name in recorded or loaded) or which == "data" and group != "data":
                continue
        found.append(entry(name, _version(dist, module), _citation.reference() if key is None else get(key)))
    if which != "data":
        others = [(module, _installed(module)) for module in recorded if module not in SOFTWARE]
        found += sorted((entry(module, _version(ref.key, module), ref) for module, ref in others if ref is not None),
                        key=lambda s: s.name.lower())
    return found


@lru_cache(maxsize=None)
def _installed(module):
    """The :class:`~kilojoule.references.Reference` for a library that's
    imported as `module` and isn't in :data:`SOFTWARE`, from what its
    installed package says of itself; ``None`` for a module that isn't an
    installed package's, such as a file next to the notebook"""
    from importlib import metadata

    from . import Reference

    try:
        about = metadata.metadata(module)  # most have the name they're imported by
    except metadata.PackageNotFoundError:
        distributions = metadata.packages_distributions().get(module)  # reads every package's files: slow
        if not distributions:
            return None
        about = metadata.metadata(distributions[0])
    name = about["Name"] or module
    links = {}
    for line in about.get_all("Project-URL") or ():  # "Homepage, https://..."
        label, _, link = line.partition(",")
        links[label.strip().lower()] = link.strip()
    url = about.get("Home-page") or next((links[k] for k in ("homepage", "home", "repository", "source", "source code",
                                                             "documentation") if k in links), "")
    summary = (about.get("Summary") or "").strip()
    return Reference(key=name, authors=(), year="n.d.", title=summary or name, publication="Python package", url=url,
                     label=name)


# ------------------------------------------------------------------ CoolProp

#: CoolProp's bibliography groups each property needs, by full name;
#: anything else comes from the equation of state
COOLPROP_GROUPS = {
    "dynamic_viscosity": ("VISCOSITY",),
    "kinematic_viscosity": ("VISCOSITY", "EOS"),
    "thermal_conductivity": ("CONDUCTIVITY",),
    "thermal_diffusivity": ("CONDUCTIVITY", "EOS"),
    "prandtl_number": ("VISCOSITY", "CONDUCTIVITY", "EOS"),
    "surface_tension": ("SURFACE_TENSION",),
}


def coolprop_reference(fluid: str, group: str) -> Reference | None:
    """The :class:`~kilojoule.references.Reference` CoolProp cites for
    `fluid`'s `group` (``"EOS"``, ``"VISCOSITY"``, ``"CONDUCTIVITY"``,
    ``"SURFACE_TENSION"``), or ``None`` if it cites none (or `fluid` isn't one of its pure fluids)"""
    try:
        from CoolProp.CoolProp import get_BibTeXKey

        key = get_BibTeXKey(fluid, group)
    except Exception:  # a mixture, an incompressible fluid, ...
        return None
    return _coolprop_library().get(key) if key else None


@lru_cache(maxsize=None)
def _coolprop_library():
    """CoolProp's own bibliography (``CoolPropBibTeXLibrary.bib``, shipped
    with it), as :class:`~kilojoule.references.Reference` objects by key"""
    import importlib.resources

    try:
        text = (importlib.resources.files("CoolProp") / "CoolPropBibTeXLibrary.bib").read_text(
            encoding="utf-8", errors="replace")
    except (FileNotFoundError, ModuleNotFoundError, OSError):
        logger.debug("CoolProp's bibliography wasn't found", exc_info=True)
        return {}
    return {key: _bibtex_reference(key, kind, fields)
            for key, kind, fields in parse_bibtex(text)}


_ENTRY = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,")
_FIELD = re.compile(r"\s*,?\s*(\w+)\s*=\s*")


def parse_bibtex(text: str) -> Iterator[tuple[str, str, dict[str, str]]]:
    """``(key, type, fields)`` for each entry of a BibTeX file, the field
    names in lower case and their values as written (braces included)

    Enough for a well-formed file such as CoolProp's: braced or quoted
    values, or bare numbers; ``@comment``, ``@string`` and ``@preamble``
    are skipped.
    """
    for match in _ENTRY.finditer(text):
        kind = match.group(1).lower()
        if kind in ("comment", "string", "preamble"):
            continue
        fields, i = {}, match.end()
        while True:
            m = _FIELD.match(text, i)
            if not m:
                break
            name, i = m.group(1).lower(), m.end()
            if i >= len(text):
                break
            if text[i] in "{\"":
                close = "}" if text[i] == "{" else "\""
                depth, j = 0, i
                while j < len(text):
                    c = text[j]
                    if c == "{":
                        depth += 1
                    elif c == "}":
                        depth -= 1
                    if (close == "}" and depth == 0 and c == "}") or \
                            (close == "\"" and depth == 0 and c == "\"" and j > i):
                        break
                    j += 1
                fields[name], i = text[i + 1:j], j + 1
            else:
                m = re.match(r"[^,}\s]+", text[i:])
                if not m:
                    break
                fields[name], i = m.group(0), i + m.end()
        yield match.group(2), kind, fields


#: LaTeX accents and symbols BibTeX files use, as Unicode
_ACCENTS = {"\"": "\u0308", "'": "\u0301", "`": "\u0300", "^": "\u0302", "~": "\u0303",
            "v": "\u030c", "c": "\u0327", "=": "\u0304", ".": "\u0307", "u": "\u0306",
            "H": "\u030b", "k": "\u0328"}
_SYMBOLS = {"ss": "ß", "o": "ø", "O": "Ø", "aa": "å", "AA": "Å", "ae": "æ", "AE": "Æ",
            "l": "ł", "L": "Ł", "i": "ı", "&": "&", "%": "%", "_": "_"}


def latex_to_text(value: str) -> str:
    """A BibTeX value as plain text: accents to Unicode, braces and
    LaTeX commands dropped, ``--`` to an en dash, spaces collapsed"""
    import unicodedata

    def accent(m):
        letter = m.group(2) or m.group(3)
        return unicodedata.normalize("NFC", letter + _ACCENTS[m.group(1)])

    text = re.sub(r"\\([\"'`^~=.])\s*(?:\{(\w)\}|(\w))", accent, value)
    text = re.sub(r"\\([vcuHk])(?:\s+|\s*\{)(\w)\}?",
                  lambda m: unicodedata.normalize("NFC", m.group(2) + _ACCENTS[m.group(1)]), text)
    text = re.sub(r"\\(ss|aa|AA|ae|AE|o|O|l|L|i)(?![A-Za-z])\s?",
                  lambda m: _SYMBOLS[m.group(1)], text)
    text = re.sub(r"\\([&%_])", lambda m: _SYMBOLS[m.group(1)], text)
    text = re.sub(r"\\[A-Za-z]+\s*", "", text)  # other commands (\textit, \emph)
    text = text.replace("{", "").replace("}", "").replace("--", "–").replace("~", " ")
    return re.sub(r"\s+", " ", text).strip()


def _bibtex_reference(key, kind, fields):
    from . import Reference

    def get(name):
        return latex_to_text(fields.get(name, ""))

    authors = tuple(_first_last(a) for a in re.split(r"\s+and\s+", get("author")) if a)
    publication = get("journal") or get("booktitle") or get("publisher") or \
        get("institution") or get("school") or get("howpublished")
    volume = get("volume") or (get("number") if kind == "techreport" else "")
    if kind != "article" and volume and not get("journal"):
        volume = ""  # a book's "volume" isn't a journal volume
    return Reference(
        key=key, authors=authors, year=get("year"), title=get("title"),
        publication=publication, volume=volume, pages=get("pages").replace("–", "-"),
        doi=get("doi").removeprefix("https://doi.org/"), url=get("url"),
    )


def _first_last(author):
    """``"Wagner, W."`` -> ``"W. Wagner"``; ``"W. Wagner"`` stays"""
    author = author.strip()
    if author.lower() == "others":
        return "et al."
    if "," in author:
        last, _, first = author.partition(",")
        author = f"{first.strip()} {last.strip()}".strip()
    words = author.split()
    # initials as kiloJoule writes them: "M.L." and "M.J" -> "M. L.", "M. J."
    for i, word in enumerate(words[:-1]):
        if "." in word and re.fullmatch(r"(?:[A-Z]\.?-?){1,3}", word):
            words[i] = re.sub(r"([A-Z])\.?", r"\1. ", word).replace(" -", "-").strip()
    return " ".join(words)


# ------------------------------------------------------------------ the list

class Sources:
    """The sources a notebook has used since ``kj.setup()``: the formulas
    it called, the property data it looked up, and the software, each with
    what it was used for

    Put it in a notebook's last cell::

        kj.Sources()

    It lists what was used up to the moment it's made. ``str()`` gives the
    list as text.

    :param software: which software to list: ``"used"`` for kiloJoule and
        every library that worked out or drew something in the notebook;
        ``"data"`` for kiloJoule and only the libraries property values
        came from (CoolProp); ``"all"`` for those used and the
        rest of the libraries kiloJoule has loaded; ``None`` for none
    """

    def __init__(self, software: str | None = "used") -> None:
        if from_notebook():
            from . import _libraries

            _libraries.note_caller()
        entries = {key: _Use(u.reference, u.kind, {s: list(d) for s, d in u.uses.items()})
                   for key, u in _USED.items()}
        table_software = {}
        for item in _table_only():
            if is_software(item):
                table_software.setdefault(item[0], {})[item[1]] = None
                continue
            reference, subject, detail, kind = item
            entry = entries.get(reference.key)
            if entry is None:
                entry = entries[reference.key] = _Use(reference, kind)
            if detail not in entry.uses.get(subject, ()):  # used elsewhere: not "only"
                entry.add(subject, detail, table=True)
        self.software = _software(software, table_software)
        from .._uncertainty import _properties
        from ..formulas import _accuracy

        #: the uncertainties kiloJoule estimated, where a source states none: (substance, kind of
        #: property) -> the note
        self.estimates = _properties.notes()
        #: the correlations used that no uncertainty was found for: name -> why
        self.unstated = _accuracy.notes()
        self._unstated_markdown = _accuracy.notes_markdown()
        self.sections = {}
        for kind, heading in _SECTIONS.items():
            uses = [u for u in entries.values() if u.kind == kind and (u.uses or u.table)]
            if uses:
                self.sections[heading] = sorted(uses, key=_sort_key)

    @property
    def references(self) -> list[Reference]:
        """Every source in the list, in the order it's shown, the software's
        last
        """
        refs = [u.reference for uses in self.sections.values() for u in uses]
        return refs + [s.reference for s in self.software if s.reference not in refs]

    def __len__(self):
        return len(self.references)

    def __iter__(self):
        return iter(self.references)

    def bibtex(self) -> str:
        """Every source as a BibTeX entry, for a ``.bib`` file::

            Nu_D = kj.formulas.dittus_boelter(Re_D=50000, Pr=7, process="heating")    # the notebook's work
            sources = kj.Sources()
            print(sources.bibtex())
            # @article{Dittus1930,
            #   author = {F. W. Dittus and L. M. K. Boelter},
            #   title = {{Heat Transfer in Automobile Radiators of the Tubular Type}},
            #   ...
            # and an entry like it for each of the other sources

        :returns: the entries, as text, a blank line between them
        """
        return "\n\n".join(ref.bibtex() for ref in self.references) + "\n"

    def markdown(self, heading: str | None = "Sources") -> str:
        """The list as Markdown::

            Nu_D = kj.formulas.dittus_boelter(Re_D=50000, Pr=7, process="heating")    # the notebook's work
            sources = kj.Sources()
            print(sources.markdown(heading="References"))
            # ### References
            #
            # **Equations and correlations**
            #
            # - F. W. Dittus and L. M. K. Boelter (1930). Heat Transfer in Automobile Radiators of the ...

        :param heading: the heading to put over it; ``None`` for no heading
        :returns: the Markdown
        """
        lines = [f"### {heading}", ""] if heading else []
        if not self.sections and not self.software and not self.estimates and not self.unstated:
            return "\n".join(lines + ["No sources used since `kj.setup()`."])
        for title, uses in self.sections.items():
            lines += [f"**{title}**", ""]
            lines += [_markdown_item(_markdown_reference(u.reference), u.uses, u.table)
                      for u in uses]
            lines.append("")
        if self.software:
            lines += ["**Software**", ""]
            for s in self.software:
                head = f"{s.name} {s.version}".rstrip() + f": {_markdown_reference(s.reference)}"
                lines.append(_markdown_item(head, dict.fromkeys(s.used, []),
                                            dict.fromkeys(s.table_only, [])))
            lines.append("")
        if self.estimates:
            lines += [f"**{ESTIMATES}**", "", ESTIMATES_NOTE, ""]
            lines += [f"- {_escape(subject)}, {_escape(kind)}: {_escape(note)}"
                      for (subject, kind), note in self.estimates.items()]
            lines.append("")
        if self.unstated:
            lines += [f"**{UNSTATED}**", "", UNSTATED_NOTE, ""]
            lines += [f"- {name}: {note}" for name, note in self._unstated_markdown.items()]
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    def _repr_markdown_(self):
        return self.markdown()

    def __str__(self):
        lines = ["Sources", ""]
        for title, uses in self.sections.items():
            lines.append(title)
            for u in uses:
                lines += [f"  {u.reference}"] + _plain_uses(u.uses, u.table)
            lines.append("")
        if self.software:
            lines.append("Software")
            for s in self.software:
                lines.append(f"  {s.name} {s.version}".rstrip() + f": {s.reference}")
                lines += _plain_uses(dict.fromkeys(s.used, []), dict.fromkeys(s.table_only, []))
            lines.append("")
        if self.estimates:
            lines += [ESTIMATES, f"  {ESTIMATES_NOTE}"]
            lines += [f"  {subject}, {kind}: {note}" for (subject, kind), note in self.estimates.items()]
            lines.append("")
        if self.unstated:
            lines += [UNSTATED, f"  {UNSTATED_NOTE}"]
            lines += [f"  {name}: {note}" for name, note in self.unstated.items()]
        return "\n".join(lines).rstrip()

    def __repr__(self):
        return f"<kilojoule.Sources: {len(self)} sources>"


def _sort_key(use):
    ref = use.reference
    first = ref.authors[0] if ref.authors else (ref.label or ref.publication or ref.key)
    from . import _surname

    return (_surname(first).lower(), str(ref.cited_year), ref.title.lower())


def _used_for(uses, markdown=True, label="Used for"):
    """``"Used for: water (h, s); air (c_p)."``"""
    parts = [f"{subject} ({', '.join(details)})" if details else subject
             for subject, details in uses.items()]
    text = f"{label}: " + "; ".join(parts) + "."
    return f"*{_escape(text)}*" if markdown else text


#: the heading over the uncertainties kiloJoule estimated
ESTIMATES = "Estimated uncertainties"
ESTIMATES_NOTE = ("These sources state no uncertainty for the property, so the values looked up carry "
                  "kiloJoule's own estimate:")

#: the heading over the correlations no uncertainty was found for
UNSTATED = "Correlations with no uncertainty stated"
UNSTATED_NOTE = ("No published figure was found for how far these are from measurements, so what they give is "
                 "uncertain only as the values put in them are, which is less than it should be:")

#: the label for values only in the states table
TABLE_ONLY = "States table only"


def _markdown_item(head, uses, table):
    """A list item: `head`, then a line for each kind of use, joined by
    hard line breaks"""
    lines = [head]
    if uses:
        lines.append(_used_for(uses))
    if table:
        lines.append(_used_for(table, label=TABLE_ONLY))
    return "- " + "\\\n  ".join(lines)


def _plain_uses(uses, table):
    lines = []
    if uses:
        lines.append("    " + _used_for(uses, markdown=False))
    if table:
        lines.append("    " + _used_for(table, markdown=False, label=TABLE_ONLY))
    return lines


def _escape(text):
    """Text safe inside Markdown emphasis or a list item"""
    return re.sub(r"([\\`*_\[\]<>|])", r"\\\1", text)


def _sentence(text):
    """`text` ending in a full stop, unless it ends in other punctuation"""
    return text if text.endswith((".", "?", "!")) else text + "."


def _markdown_reference(ref):
    """A reference as Markdown, its publication in italics and its link live"""
    from . import _join

    who = _join(ref.authors) or ref.label or ref.publication
    text = f"{_escape(who)} ({_escape(ref.cited_year)}). {_escape(_sentence(ref.title))}"
    if ref._is_article:
        where = f"*{_escape(ref.publication)}* {_escape(ref.volume)}"
        if ref.pages:
            where += f", {_escape(ref.pages)}"
    else:
        where = ", ".join(_escape(p) for p in (ref.volume, ref.publication, ref.pages) if p)
    if where and not (who == ref.publication and where == _escape(ref.publication)):
        text += f" {where}."
    for link in dict.fromkeys(l for l in (ref.link, ref.url) if l):
        text += f" <{link}>"
    return text
