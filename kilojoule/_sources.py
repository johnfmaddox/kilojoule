"""
    _sources
    ~~~~~~~~
    The sources a notebook has used (roadmap feature 19, D73-D76), and
    ``kj.Sources()``, which lists them at the end of a notebook::

        kj.Sources()                  # equations, properties and software used
        kj.Sources(software="all")    # also pint, NumPy, SymPy, SciPy, ...
        print(kj.Sources().bibtex())  # the same as BibTeX entries

    kiloJoule keeps a record as the notebook runs, cleared by
    :func:`kilojoule.setup`:

    - **Properties** (D74): each property a property object evaluates,
      with the source of that property. Every class built on
      :class:`kilojoule.aliases.PropertyNames` has its property methods
      wrapped by :func:`recorded`, and answers ``_sources_for(name)``
      with ``(Reference, what)`` pairs. Only the outermost call counts,
      so a Prandtl number is recorded once, not as its viscosity,
      specific heat and conductivity again.
    - **Equations and correlations:** each formula of
      :mod:`kilojoule.formulas` that's called, or shown by a ``#=`` line,
      with every source it cites, a course set's included.
    - **Software** (D75): kiloJoule, and the libraries that supplied
      values (CoolProp, PYroMat), each with its version.

    Recording never stops a calculation: a source that can't be worked
    out is logged and left out.
"""

import contextvars
import functools
import logging
import re
import sys
from dataclasses import dataclass, field
from functools import lru_cache

logger = logging.getLogger(__name__)

__all__ = ["Sources", "clear", "record", "record_formula", "record_software", "recorded"]

#: how deep inside property methods the current call is (0: not inside one)
_DEPTH = contextvars.ContextVar("kilojoule_sources_depth", default=0)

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

    def add(self, subject, detail):
        details = self.uses.setdefault(subject, [])
        if detail and detail not in details:
            details.append(detail)


#: reference key -> _Use, in the order first used
_USED = {}
#: software name -> {subject: None}, in the order first used
_SOFTWARE = {}


def clear():
    """Forget every source recorded so far (:func:`kilojoule.setup` does
    this, so a notebook run from the top lists what that run used)"""
    _USED.clear()
    _SOFTWARE.clear()


def record(reference, subject, detail="", kind=PROPERTY):
    """Note that the notebook used `reference`

    :param reference: a :class:`~kilojoule.references.Reference`
    :param subject: what it was used for: a substance (``"water"``) or a
        formula's name
    :param detail: which part: a property (``"h"``) or an equation
        number (Default value = "")
    :param kind: ``"property"`` or ``"formula"``, its section
        (Default value = "property")
    """
    use = _USED.get(reference.key)
    if use is None:
        use = _USED[reference.key] = _Use(reference, kind)
    use.add(str(subject), detail)


def record_software(name, subject=""):
    """Note that the notebook used the library `name` (one of
    :data:`SOFTWARE`), for `subject` (a substance) if given"""
    subjects = _SOFTWARE.setdefault(name, {})
    if subject:
        subjects[str(subject)] = None


def record_formula(formula):
    """Note that the notebook used `formula`, with each source it cites"""
    try:
        for citation in formula.citations:
            if citation.reference is not None:
                record(citation.reference, formula.name, citation.where, kind=FORMULA)
    except Exception:  # recording never stops a calculation
        logger.debug("couldn't record the sources of %r", formula, exc_info=True)


def record_property(obj, name):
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
            record_software(library, subject)
    except Exception:  # recording never stops a calculation
        logger.debug("couldn't record the source of %s for %r", name, obj, exc_info=True)


def recorded(func, name):
    """`func`, a property method for the property `name`, recording its
    sources each time a notebook calls it (not when kiloJoule calls it
    from inside another property method)"""

    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        token = _DEPTH.set(_DEPTH.get() + 1)
        try:
            result = func(self, *args, **kwargs)
        finally:
            _DEPTH.reset(token)
        if not _DEPTH.get():
            record_property(self, name)
        return result

    wrapper._kj_recorded = True
    return wrapper


@lru_cache(maxsize=None)
def symbol(name):
    """How a property is named in the list: ``"h"`` for
    ``"specific_enthalpy"``, ``"k"`` for ``"thermal_conductivity"``"""
    from .aliases import DEFAULTS, NAMES

    for short, full in DEFAULTS.items():
        if full == name and short.isidentifier() and len(short) <= 5:
            return short
    shorts = NAMES.get(name, ("", ()))[1]
    return shorts[0] if shorts else name.replace("_", " ")


# ------------------------------------------------------------------ software

#: what ``software=`` can list: name -> (distribution, module, reference key, group);
#: kiloJoule's reference (key None) comes from CITATION.cff (kilojoule._citation)
#: group "data" libraries are listed when they supplied values; "stack" ones
#: only with ``software="all"``, when they're loaded
SOFTWARE = {
    "kiloJoule": ("kilojoule", "kilojoule", None, "always"),
    "CoolProp": ("CoolProp", "CoolProp", "Bell2014", "data"),
    "PYroMat": ("PYroMat", "pyromat", "Martin2015", "data"),
    "Pint": ("Pint", "pint", "Pint", "stack"),
    "NumPy": ("numpy", "numpy", "Harris2020", "stack"),
    "SymPy": ("sympy", "sympy", "Meurer2017", "stack"),
    "SciPy": ("scipy", "scipy", "Virtanen2020", "stack"),
    "pandas": ("pandas", "pandas", "McKinney2010", "stack"),
    "Matplotlib": ("matplotlib", "matplotlib", "Hunter2007", "stack"),
}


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


def _software(which):
    """``[(name, version, reference, subjects)]`` for ``Sources(software=which)``"""
    from . import _citation
    from .references import get

    if which in (None, False, "none"):
        return []
    if which not in ("data", "all", True):
        raise ValueError(f"software is 'data', 'all' or None, not {which!r}")
    found = []
    for name, (dist, module, key, group) in SOFTWARE.items():
        if group == "data" and name not in _SOFTWARE:
            continue
        if group == "stack" and (which != "all" or module not in sys.modules):
            continue
        ref = _citation.reference() if key is None else get(key)
        found.append((name, _version(dist, module), ref, list(_SOFTWARE.get(name, ()))))
    return found


# ------------------------------------------------------------------ CoolProp

#: CoolProp's bibliography groups each property needs, by full name;
#: anything else comes from the equation of state
COOLPROP_GROUPS = {
    "dynamic_viscosity": ("VISCOSITY",),
    "kinematic_viscosity": ("VISCOSITY", "EOS"),
    "thermal_conductivity": ("CONDUCTIVITY",),
    "thermal_diffusivity": ("CONDUCTIVITY", "EOS"),
    "prandtl_number": ("VISCOSITY", "CONDUCTIVITY", "EOS"),
}


def coolprop_reference(fluid, group):
    """The :class:`~kilojoule.references.Reference` CoolProp cites for
    `fluid`'s `group` (``"EOS"``, ``"VISCOSITY"``, ``"CONDUCTIVITY"``),
    or ``None`` if it cites none (or `fluid` isn't one of its pure fluids)"""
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


def parse_bibtex(text):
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


def latex_to_text(value):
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
    from .references import Reference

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
    """The sources a notebook has used since :func:`kilojoule.setup`: the
    equations and correlations of :mod:`kilojoule.formulas` it called,
    the property data it evaluated, and the software, each with what it
    was used for. Put it in a notebook's last cell::

        kj.Sources()

    :param software: ``"data"`` for kiloJoule and the libraries that
        supplied values (CoolProp, PYroMat); ``"all"`` for those and the
        rest of kiloJoule's stack that's loaded (Pint, NumPy, SymPy,
        SciPy, pandas, Matplotlib); ``None`` for no software
        (Default value = "data")

    It's a snapshot: sources used after it's made aren't in it.
    ``.references`` lists the :class:`~kilojoule.references.Reference`
    objects, ``.bibtex()`` gives them as BibTeX, ``.markdown()`` and
    ``str()`` as text.
    """

    def __init__(self, software="data"):
        self.software = _software(software)
        self.sections = {}
        for kind, heading in _SECTIONS.items():
            uses = [u for u in _USED.values() if u.kind == kind]
            if uses:
                self.sections[heading] = sorted(uses, key=_sort_key)

    @property
    def references(self):
        """Every :class:`~kilojoule.references.Reference` in the list, in
        the order shown, software last"""
        refs = [u.reference for uses in self.sections.values() for u in uses]
        return refs + [ref for _, _, ref, _ in self.software if ref not in refs]

    def __len__(self):
        return len(self.references)

    def __iter__(self):
        return iter(self.references)

    def bibtex(self):
        """Every source as a BibTeX entry, for a ``.bib`` file"""
        return "\n\n".join(ref.bibtex() for ref in self.references) + "\n"

    def markdown(self, heading="Sources"):
        """The list as Markdown, under a heading (``None`` for none)"""
        lines = [f"### {heading}", ""] if heading else []
        if not self.sections and not self.software:
            return "\n".join(lines + ["No sources used since `kj.setup()`."])
        for title, uses in self.sections.items():
            lines += [f"**{title}**", ""]
            lines += [f"- {_markdown_reference(u.reference)} {_used_for(u.uses)}" for u in uses]
            lines.append("")
        if self.software:
            lines += ["**Software**", ""]
            for name, version, ref, subjects in self.software:
                text = f"- {name} {version}".rstrip() + f": {_markdown_reference(ref)}"
                if subjects:
                    text += f" {_used_for(dict.fromkeys(subjects, []))}"
                lines.append(text)
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    def _repr_markdown_(self):
        return self.markdown()

    def __str__(self):
        lines = ["Sources", ""]
        for title, uses in self.sections.items():
            lines += [title] + [f"  {u.reference} {_used_for(u.uses, markdown=False)}"
                                for u in uses] + [""]
        if self.software:
            lines.append("Software")
            for name, version, ref, subjects in self.software:
                text = f"  {name} {version}".rstrip() + f": {ref}"
                if subjects:
                    text += f" {_used_for(dict.fromkeys(subjects, []), markdown=False)}"
                lines.append(text)
        return "\n".join(lines).rstrip()

    def __repr__(self):
        return f"<kilojoule.Sources: {len(self)} sources>"


def _sort_key(use):
    ref = use.reference
    first = ref.authors[0] if ref.authors else (ref.label or ref.publication or ref.key)
    from .references import _surname

    return (_surname(first).lower(), str(ref.cited_year), ref.title.lower())


def _used_for(uses, markdown=True):
    """``"Used for: water (h, s); air (c_p)."``"""
    parts = [f"{subject} ({', '.join(details)})" if details else subject
             for subject, details in uses.items()]
    text = "Used for: " + "; ".join(parts) + "."
    return f"*{_escape(text)}*" if markdown else text


def _escape(text):
    """Text safe inside Markdown emphasis or a list item"""
    return re.sub(r"([\\`*_\[\]<>|])", r"\\\1", text)


def _sentence(text):
    """`text` ending in a full stop, unless it ends in other punctuation"""
    return text if text.endswith((".", "?", "!")) else text + "."


def _markdown_reference(ref):
    """A reference as Markdown, its publication in italics and its link live"""
    from .references import _join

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
