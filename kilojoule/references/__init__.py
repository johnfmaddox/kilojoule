"""
    references
    ~~~~~~~~~~
    Where kiloJoule's data and correlations come from, cited the same way
    throughout the library.

    A :class:`Reference` is one source: a paper, report, table or
    database. A :class:`Correlation` says how one property is computed
    from a source: the equation or table used, the range of temperature
    it holds over, and its uncertainty. An object that computes properties
    from cited sources has ``.source``, a readable summary, and
    ``.references``, the :class:`Reference` objects themselves::

        from kilojoule import realfluid, references

        hg = realfluid.Properties("mercury")
        print(hg.source)
        hg.references[0].doi
        print(references.cite("Assael2012"))
        print(references.cite("Assael2012", style="bibtex"))
        references.all_references()   # every source kiloJoule cites

    Adding a correlation to kiloJoule
    ---------------------------------
    Cite the source an equation comes from, and the equation, table or
    page it is in, so that a reader can check each coefficient. Prefer
    sources anyone can read (open access, public domain, or an author's
    copy hosted by a government lab) and say which in
    :attr:`Reference.access`. Then:

    1. Add one :class:`Reference` per source to ``kilojoule/references/_bibliography.py``,
       with a key of the first author's surname and the year
       (``"Assael2012"``; add a letter for a second source of the same
       author and year). Key a standard by its designation
       (``"ASTMD341"``) and a database by its name (``"PubChem"``). Code
       and data files cite it by that key, through :func:`get`.
    2. Make one :class:`Correlation` per property, naming the equation
       (``where="Eq. (2)"``), its range in kelvin and its uncertainty as
       the source states it.
    3. Give the object that computes the property ``.source`` and
       ``.references`` built from those correlations.
    4. Test the code against values the source prints (check values,
       tables), not only against itself.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

__all__ = ["Reference", "Correlation", "get", "cite", "all_references"]


@dataclass(frozen=True)
class Reference:
    """A source of data or of a correlation: a paper, a book, a report or
    a database::

        ref = kj.references.Reference(key="Cengel2020", authors=("Y. A. Çengel", "A. J. Ghajar"), year=2020,
                                      title="Heat and Mass Transfer, 6th ed.", publication="McGraw-Hill")
        ref.short       # 'Çengel and Ghajar (2020)'
        print(ref)      # Y. A. Çengel and A. J. Ghajar (2020). Heat and Mass Transfer, 6th ed. McGraw-Hill.

    :param key: a short name no other source has: the first author's
        surname and the year (``"Assael2012"``), a standard's designation
        (``"ASTMD341"``) or a database's name (``"PubChem"``)
    :param authors: the authors as printed, such as ``("M. J. Assael",
        "I. J. Armyra")``; empty for a report with no named author
    :param year: the year it was published; text such as ``"1953-1955"``
        for a series
    :param title: its title
    :param publication: the journal, the report series or the publisher
    :param volume: the volume, or the report's number
    :param pages: the pages, or the article's number
    :param doi: its DOI, without ``https://doi.org/``
    :param url: where anyone can read it, if that isn't at the DOI
    :param label: a short name for a report or a database, used in place
        of the authors in a short citation, such as ``"NSRDS-NBS 8"``
    :param access: who can read it, such as ``"open access (CC BY 4.0)"``
        or ``"public domain (US Government work)"``
    :param note: anything else a reader needs, such as which copy was used
    """

    key: str
    authors: tuple
    year: object
    title: str
    publication: str
    volume: str = ""
    pages: str = ""
    doi: str = ""
    url: str = ""
    label: str = ""
    access: str = ""
    note: str = ""

    @property
    def cited_year(self) -> str:
        """The year as cited: ``"2021a"`` for the key ``"Mebelli2021a"``,
        to tell apart two sources of one author and year"""
        letter = re.search(r"\d{4}([a-z])$", self.key)
        return f"{self.year}{letter.group(1)}" if letter else str(self.year)

    @property
    def short(self) -> str:
        """A short citation: ``"Assael et al. (2012)"``, ``"NSRDS-NBS 8 (1966)"``"""
        if self.label:
            return f"{self.label} ({self.cited_year})"
        surnames = [_surname(a) for a in self.authors]
        if not surnames:
            return f"{self.publication} ({self.cited_year})"
        if len(surnames) == 1:
            who = surnames[0]
        elif len(surnames) == 2:
            who = f"{surnames[0]} and {surnames[1]}"
        else:
            who = f"{surnames[0]} et al."
        return f"{who} ({self.cited_year})"

    @property
    def link(self) -> str:
        """The web address to read it at: its DOI's, or its ``url`` if it has
        no DOI
        """
        return f"https://doi.org/{self.doi}" if self.doi else self.url

    @property
    def _is_article(self):
        return bool(self.volume) and not self.label

    def __str__(self):
        authors = _join(self.authors)
        text = f"{authors or self.label or self.publication} ({self.cited_year}). "
        text += self.title + ("" if self.title.endswith((".", "?", "!")) else ".") + " "
        if self._is_article:
            text += f"{self.publication} {self.volume}" + (f", {self.pages}" if self.pages else "")
        else:
            text += ", ".join(p for p in (self.volume, self.publication, self.pages) if p)
        text += "."
        for extra in (self.link, self.url if self.doi else ""):
            if extra:
                text += f" {extra}"
        for extra in (self.access, self.note):
            if extra:
                text += f" [{extra}]"
        return text

    def bibtex(self) -> str:
        """The reference as a BibTeX entry, for a ``.bib`` file::

            ref = kj.references.Reference(key="Cengel2020", authors=("Y. A. Çengel", "A. J. Ghajar"), year=2020,
                                          title="Heat and Mass Transfer, 6th ed.", publication="McGraw-Hill")
            print(ref.bibtex())
            # @misc{Cengel2020,
            #   author = {Y. A. Çengel and A. J. Ghajar},
            #   title = {{Heat and Mass Transfer, 6th ed.}},
            #   year = {2020},
            #   howpublished = {McGraw-Hill}
            # }

        :returns: the entry, as text
        """
        if self._is_article:
            kind = "article"
            where = {"journal": self.publication, "volume": self.volume, "pages": self.pages}
        elif self.volume:
            kind = "techreport"
            where = {"institution": self.publication, "number": self.volume, "pages": self.pages}
        else:
            kind = "misc"
            where = {"howpublished": self.publication}
        fields = {
            "author": " and ".join("others" if a == "et al." else a for a in self.authors),
            "title": "{" + self.title + "}",
            "year": str(self.year),
            **where,
            "doi": self.doi,
            "url": self.url,
            "note": "; ".join(n for n in (self.access, self.note) if n),
        }
        body = ",\n".join(f"  {k} = {{{v}}}" for k, v in fields.items() if v)
        return f"@{kind}{{{self.key},\n{body}\n}}"


@dataclass(frozen=True)
class Correlation:
    """How one property is computed from a source::

        viscosity = kj.references.Correlation("viscosity", kj.references.get("Assael2012"), where="Eq. (2)",
                                              T_min=234, T_max=600, uncertainty="2.1 %")
        print(viscosity)      # viscosity: Assael et al. (2012), Eq. (2), 234 K to 600 K, uncertainty 2.1 %
        viscosity.reference.link      # 'https://doi.org/10.1063/1.4729873', where to read the paper

    This one is liquid mercury's, as ``kj.realfluid.Properties("mercury").source``
    lists it.

    :param quantity: the property, such as ``"viscosity"``
    :param reference: the source it comes from
    :param where: the equation, the table or the page that's used, such as
        ``"Eq. (2)"``
    :param T_min: the lowest temperature it holds at, in K
    :param T_max: the highest temperature it holds at, in K
    :param uncertainty: its uncertainty as the source states it, such as
        ``"2.1 %"``
    :param note: anything else to know, such as how kiloJoule applies it
    """

    quantity: str
    reference: Reference
    where: str = ""
    T_min: float | None = None
    T_max: float | None = None
    uncertainty: str = ""
    note: str = ""

    @property
    def citation(self) -> str:
        """Where the property comes from, without the property's name:
        ``"Assael et al. (2012), Eq. (2), 234 K to 600 K, uncertainty 2.1 %"``
        """
        text = self.reference.short
        if self.where:
            text += f", {self.where}"
        if self.T_min is not None and self.T_max is not None:
            text += f", {self.T_min:g} K to {self.T_max:g} K"
        if self.uncertainty:
            text += f", uncertainty {self.uncertainty}"
        if self.note:
            text += f"; {self.note}"
        return text

    def __str__(self):
        return f"{self.quantity}: {self.citation}"


@lru_cache(maxsize=None)
def _registry():
    from ._bibliography import REFERENCES

    registry = {}
    for ref in REFERENCES:
        if registry.setdefault(ref.key, ref) is not ref:
            raise ValueError(f"two references in kilojoule.references._bibliography have the key {ref.key!r}")
    return registry


def get(key: str) -> Reference:
    """A source kiloJoule cites, by its key::

        ref = kj.references.get("Churchill1977")
        ref.short       # 'Churchill and Bernstein (1977)'
        ref.link        # 'https://doi.org/10.1115/1.3450685'

    :param key: the key, such as ``"Assael2012"``
    :returns: the reference
    """
    try:
        return _registry()[key]
    except KeyError:
        raise KeyError(f"kiloJoule cites no reference with key {key!r}; "
                       "references.all_references() lists them") from None


def cite(key: str, style: str = "text") -> str:
    """A citation for a source kiloJoule cites::

        kj.references.cite("Churchill1977", style="short")      # 'Churchill and Bernstein (1977)'
        print(kj.references.cite("Churchill1977"))
        # S. W. Churchill and M. Bernstein (1977). A Correlating Equation for Forced Convection From
        # Gases and Liquids to a Circular Cylinder in Crossflow. J. Heat Transfer 99, 300-306.
        # https://doi.org/10.1115/1.3450685 [paywalled]

    :param key: the source's key, such as ``"Assael2012"``
    :param style: ``"text"`` for a full citation, ``"short"`` for
        ``"Assael et al. (2012)"``, or ``"bibtex"``
    :returns: the citation, as text
    """
    ref = get(key)
    if style == "text":
        return str(ref)
    if style == "short":
        return ref.short
    if style == "bibtex":
        return ref.bibtex()
    raise ValueError(f"style is 'text', 'short' or 'bibtex', not {style!r}")


def all_references() -> list[Reference]:
    """Every source kiloJoule cites::

        [ref.short for ref in kj.references.all_references() if ref.year == 1930]
        # ['Dittus and Boelter (1930)']

    :returns: the references, in the order of their keys
    """
    registry = _registry()
    return [registry[k] for k in sorted(registry, key=str.lower)]


def _surname(author):
    """'M. J. Assael' -> 'Assael'; 'F. E. Berger Bioucas' -> 'Berger Bioucas'"""
    words = author.split()
    rest = [w for w in words if not re.fullmatch(r"(?:[A-Z]\.-?)+|[A-Z]\.-[A-Z]\.", w)]
    return " ".join(rest) or author


def _join(names):
    names = list(names)
    if names and names[-1] == "et al." and len(names) > 1:
        return ", ".join(names[:-1]) + " et al."
    if len(names) <= 2:
        return " and ".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]
