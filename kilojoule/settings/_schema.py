"""What each settings file can have in it, as a JSON Schema

:func:`kilojoule.settings.schema` gives these. They're made from the lists
kiloJoule itself reads the files with: the settings in
:mod:`kilojoule._params`, what a profile can set (:mod:`kilojoule._setup`)
and the banks' and problems' fields (:mod:`kilojoule.problems`). The tests
hold the two together.

A few keys are only for :mod:`kilojoule.settings`' own completion, and
other editors pass them by: ``x-keys``, names to offer where any key will
do; ``x-insert``, a snippet for a value; ``x-where``, ``"own"`` for a
section that applies by itself, so only in the user's own file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .._params import (AUTO_SECTIONS, _SECTIONS, _parameters)

DRAFT = "http://json-schema.org/draft-07/schema#"


def _plain(value):
    """A setting's value as a TOML file would have it, or ``None`` if it
    can't be written there"""
    from ..styles import Style

    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, Style):
        found = {k: v for k, v in (("mark", value.mark), ("mark_color", value.mark_color),
                                   ("color", value.color), ("decoration", value.decoration)) if v}
        if value.mark_position != "below":
            found["mark_position"] = value.mark_position
        if value.size:
            found["size"] = value.size
        return found
    return dict(value) if hasattr(value, "items") else value


def _parameter(key, parameter):
    """The schema of one of :data:`kilojoule.params`"""
    found = {k: v() if callable(v) else v for k, v in getattr(parameter.check, "schema", {}).items()}
    found["description"] = parameter.doc
    default = _plain(parameter.default() if callable(parameter.default) else parameter.default)
    if default is not None:
        found["default"] = default
    if key == "properties.aliases":
        from .. import aliases

        found["additionalProperties"] = {"type": "string", "enum": sorted(aliases.NAMES)}
        found["x-keys"] = sorted(aliases.DEFAULTS)
    return found


def _section(name, parameters):
    """The schema of a section of settings: ``[display]``, …"""
    if name in _SECTIONS:
        found = {"type": "object", "description": _SECTIONS[name].doc, "additionalProperties": {"type": "string"}}
        if name == "matplotlib":
            import matplotlib

            found["additionalProperties"] = False
            found["properties"] = {k: _matplotlib(v) for k, v in matplotlib.rcParamsDefault.items() if not k.startswith("_")}
        elif name == "abbreviations":
            found["x-keys"] = _substances()
        elif name == "nomenclature":
            from .. import nomenclature

            found["additionalProperties"] = {"anyOf": [
                {"type": "string", "description": "the short name: a Python name, shown by the rules for names"},
                {"type": "array", "items": {"type": "string"}, "minItems": 1,
                 "description": "the short names: the symbol first, then its aliases"},
                {"type": "object", "additionalProperties": False, "properties": {
                    "symbol": {"type": "string", "description": "the short name, a Python name"},
                    "aliases": {"type": "array", "items": {"type": "string"},
                                "description": "more short names, each shown as the symbol"},
                    "latex": {"type": "string", "description": "LaTeX shown in place of the short name"}}}]}
            found["x-keys"] = list(nomenclature.DEFAULTS)
        return found
    prefix = f"{name}."
    return {"type": "object", "additionalProperties": False, "description": _ABOUT[name],
            "properties": {k.removeprefix(prefix): _parameter(k, p) for k, p in parameters.items() if k.startswith(prefix)}}


def _matplotlib(value):
    """The schema of one of matplotlib's settings, from its default"""
    for kind, name in ((bool, "boolean"), ((int, float), "number"), (str, "string")):
        if isinstance(value, kind):
            return {"type": [name, *sorted({"boolean", "number", "string"} - {name})], "default": value}
    return {"default": value} if isinstance(value, list) and all(isinstance(v, (int, float, str)) for v in value) else {}


_ABOUT = {
    "display": "how values, tables and equations are shown",
    "styles": "how names and results are highlighted, by what they are",
    "formulas": "how the formula library behaves",
    "properties": "which property names and zeros of h and s are used",
    "solver": "how equations are solved for their unknowns",
    "optimize": "how kj.maximize, kj.minimize and the others search",
    "uncertainty": "which values carry an uncertainty through calculations",
    "devices": "how the devices of kj.devices work",
}


def _substances():
    """The substances most used: those CoolProp has"""
    from .. import substances

    return sorted((s.name for s in substances.all_substances() if s.sources.get("coolprop")),
                  key=lambda name: (not name[0].isalpha(), name.lower()))


def _textbooks(folder):
    """The textbooks there are: the library's, and a course's own beside
    a ``kilojoule.toml`` above `folder`"""
    from ..formulas._sets import library

    found = set(library.sets()["textbooks"].subsets if "textbooks" in library.sets() else ())
    for place in (folder, *folder.parents) if folder else ():
        books = place / "formulas" / "textbooks"
        if books.is_dir():
            found.update(b.name for b in books.iterdir() if b.is_dir() and b.name.isidentifier())
    return sorted(found)


def _profile(parameters, folder):
    from .._setup import _PROFILE_KEYS, PRESETS, SYSTEMS

    units = _parameter("units.T", parameters["units.T"])
    fields = {
        "preset": {"enum": list(PRESETS), "description": "the preset, for a notebook whose setup() doesn't name one"},
        "units": {
            "type": ["object", "string"], "additionalProperties": False,
            "description": "the unit system, and the temperature unit of the states table",
            "properties": {
                "system": {"enum": list(SYSTEMS), "description": "kSI is SI with kJ and kPa"},
                "T": {**units, "description": "the temperature unit: K or degC with SI and kSI, degR or degF with USCS"},
            },
            "x-insert": '{ system = "${1|kSI,SI,USCS|}", T = "${2|degC,K,degF,degR|}" }',
        },
        "convention": _parameter("properties.convention", parameters["properties.convention"]),
        "textbook": {"type": ["string", "array"], "items": {"type": "string", "examples": _textbooks(folder)},
                     "examples": _textbooks(folder),
                     "description": "the course's textbook, whose equation numbers formulas cite"},
        "aliases": _parameter("properties.aliases", parameters["properties.aliases"]),
        "worksheet": {
            "type": "object", "additionalProperties": False,
            "description": "how the course's worksheets look (kilojoule.assignments)",
            "properties": {
                "style": {"type": "string", "description": "a LaTeX package loaded before kiloJoule's layout",
                          "examples": ["engrpaper"]},
                "preamble": {"type": "string", "description": "LaTeX added to the preamble",
                             "x-insert": "'''\n$1\n'''"},
            },
        },
    }
    fields.update({name: _section(name, parameters) for name in _PROFILE_KEYS if name not in fields})
    return {"type": "object", "additionalProperties": False, "properties": {k: fields[k] for k in _PROFILE_KEYS},
            "description": "what a notebook that names this profile starts from: kj.setup(..., profile=\"…\")"}


def _convention():
    from ..conventions import BUILT_IN, NAMED

    value = {"type": "string", "description": "a substance's zero"}
    state = {key: {**value, "description": text, "examples": [example]} for key, text, example in (
        ("T", "the reference temperature, with its units", "0 degC"),
        ("p", "the reference pressure, with its units", "1 atm"),
        ("x", "the reference quality, in place of a pressure", "0"),
        ("h", "h there, per kg or per kmol (0 if left out)", "0 kJ/kg"),
        ("s", "s there, per kg or per kmol (0 if left out)", "0 kJ/kg/K"))}
    return {
        "type": "object",
        "description": "where h and s are zero, for kj.setup(convention=…) or a profile's convention",
        "properties": {"base": {"enum": list(BUILT_IN), "default": "standard",
                                "description": "the convention this one starts from"}},
        "additionalProperties": {
            "type": ["string", "object"], "properties": state, "additionalProperties": False,
            "examples": [*NAMED, "CoolProp", *BUILT_IN],
            "description": "where this substance's h and s are zero: a named state, or one of your own, "
                           '{ T = "0 degC", p = "1 atm", h = "0 kJ/kg", s = "0 kJ/kg/K" }'},
        "x-keys": _substances(),
    }


def settings_schema(folder: Path | None = None) -> dict[str, Any]:
    """The schema of a ``kilojoule.toml``

    :param folder: where it is, for the course's own textbooks
    """
    from ..homework import FORMATS
    from ..walkthrough import themes

    parameters = _parameters()
    sections = {
        "profiles": {"type": "object", "additionalProperties": _profile(parameters, folder),
                     "description": "settings for the notebooks that name them, by the profile's name"},
        "conventions": {"type": "object", "additionalProperties": _convention(),
                        "description": "conventions for the zeros of h and s, by name"},
        "homework": {
            "type": "object", "additionalProperties": False, "description": "what the course takes as homework",
            "properties": {
                "format": {"enum": list(FORMATS), "default": "html",
                           "description": "what's turned in beside the notebook; a PDF needs LaTeX"},
                "crop": {"type": "boolean", "default": False,
                         "description": "show only the parts of the hand work's pages with writing on them"},
                "remove_background": {"type": "boolean", "default": False,
                                      "description": "leave the worksheet's grid and print out of hand work written on its PDF"},
                "turn_in": {"type": "string", "pattern": "^https?://",
                            "description": "the web page where homework is turned in, such as the course's assignments on Canvas"},
                "pages": {"type": "object", "additionalProperties": {"type": "string", "pattern": "^https?://"},
                          "description": "an assignment's own page to turn it in on, by the name of its folder or notebook"}}},
        "problems": {
            "type": "object", "additionalProperties": False, "description": "where problem banks are",
            "properties": {"banks": {
                "type": ["array", "string"], "items": {"type": "string"},
                "description": "problem banks, or folders of them; each path is relative to this file"}}},
        "grading": {
            "type": "object", "additionalProperties": False, "description": "how answers are scored",
            "properties": {"close": {
                "type": ["string", "number"], "default": "2%", "examples": ["2%", "5%"],
                "description": "how far off a value can be and be listed as close, for a person to look at"}}},
        "walkthrough": {
            "type": "object", "additionalProperties": False, "description": "how the course's walkthroughs look",
            "properties": {
                "theme": {"type": "string", "examples": list(themes()),
                          "description": "the pages' colors: a theme that comes with kiloJoule, or themes/NAME.css beside this file"},
                "typing": {"type": "boolean", "default": True,
                           "description": "type out what a step adds while the page plays"}}},
    }
    for name in AUTO_SECTIONS:
        sections[name] = {**_section(name, parameters), "x-where": "own"}
    return {"$schema": DRAFT, "title": "kiloJoule's settings (kilojoule.toml)", "type": "object",
            "additionalProperties": False, "properties": sections}


# ------------------------------------------------------------ problem banks

_TEXTS = {"type": ["array", "string"], "items": {"type": "string"}}
_RIGHTS = {
    "authors": {**_TEXTS, "description": "who wrote it: a name, or a list of names"},
    "copyright": {"type": "string", "description": "the year and the holder, as in 2026 Jane Doe"},
    "license": {"type": "string", "description": "the terms it's shared on, as an SPDX name",
                "examples": ["CC-BY-4.0", "CC-BY-SA-4.0", "CC-BY-NC-SA-4.0", "MIT"]},
}


def bank_schema(folder: str | Path | None = None) -> dict[str, Any]:
    """The schema of a ``bank.toml``"""
    from ..problems._bank import BANK_FIELDS, SCHEMA

    fields = {
        "schema": {"type": "integer", "enum": [SCHEMA], "description": "the version of this file's layout"},
        "prefix": {"type": "string", "pattern": "^[A-Z]{2,4}$",
                   "description": "two to four capital letters its problems' IDs start with; no other bank's"},
        "title": {"type": "string", "description": "the bank's name, for lists"},
        "description": {"type": "string", "description": "what's in it"},
        "last": {"type": "integer", "minimum": 0,
                 "description": "the highest number given so far, kept by kilojoule problems new"},
        "exclude": {"type": ["array", "string"], "items": {"type": "string"},
                    "description": "folders in the bank that aren't part of it"},
        **_RIGHTS,
        "applies_to": {"type": "object", "additionalProperties": {"type": "array", "items": {"type": "string"}},
                       "description": "the facets its problems may use, each with its values"},
    }
    return {"$schema": DRAFT, "title": "A problem bank (bank.toml)", "type": "object", "additionalProperties": False,
            "required": ["prefix"], "properties": {k: fields[k] for k in BANK_FIELDS}}


def problem_schema(folder: str | Path | None = None) -> dict[str, Any]:
    """The schema of a ``problem.toml``, with the facets of the bank it's in"""
    from ..problems._bank import (BANK_FILE, KINDS, ORIGINS, PROBLEM_FIELDS, PROVENANCE_FIELDS, SCHEMA, USE_FIELDS,
                                 USE_KINDS, enclosing_bank, read_bank)

    text = {"type": "string"}
    provenance = {
        "origin": {"enum": list(ORIGINS), "description": "where the problem came from"},
        "source": {**text, "description": "what it was taken from, as a citation"},
        "reference": {**text, "description": "the key of a source in kiloJoule's references"},
        "url": {**text, "description": "where the source is"},
        "note": {**text, "description": "anything else about where it came from"},
    }
    used = {
        "course": {**text, "description": "the course it was used in"},
        "term": {**text, "description": "when, as Spring 2027 or sp27", "examples": ["Spring 2027"]},
        "assignment": {**text, "description": "the assignment it was in, as Exam 1"},
        "kind": {"enum": list(USE_KINDS), "description": "what it was used as"},
        "version": {**text, "description": "which version of it"},
        "date": {"type": "string", "format": "date", "x-insert": "${1:2027-02-15}",
                 "description": "the day, as 2027-02-15 (no quotes)"},
        "solutions": {"type": "boolean", "default": False, "description": "its solution was handed out"},
        "public": {"type": "boolean", "default": False, "description": "it was posted where anyone can read it"},
        "instructor": {**text, "description": "who taught the course"},
        "note": {**text, "description": "anything else about this use"},
    }
    labels = {"type": "object", "additionalProperties": text, "description": "how the statement writes a value"}
    weights = {"type": "array", "items": {"type": "number", "minimum": 0}, "description": "how often each is drawn"}
    given = {
        "type": ["string", "array", "object"], "additionalProperties": False,
        "description": "how a given varies: \"20..40 step=5\", a list of values, or a table",
        "properties": {
            "range": {"type": ["string", "array"], "description": "the smallest and largest value", "examples": ["20..40"]},
            "step": {"type": ["number", "string"], "description": "the step between a range's values"},
            "distribution": {"enum": ["uniform", "log"], "default": "uniform", "description": "how a range is drawn from"},
            "values": {"type": "array", "description": "the values to draw from"},
            "weights": weights, "labels": labels}}
    sets = {
        "type": "array", "description": "givens whose values go together, as a material and its emissivity",
        "items": {"type": "object", "additionalProperties": False, "properties": {
            "names": {"type": "array", "items": text, "description": "the givens, two or more"},
            "values": {"type": "array", "items": {"type": "array"}, "description": "rows of values, one for each name"},
            "weights": weights, "labels": labels}}}
    fields = {
        "schema": {"type": "integer", "enum": [SCHEMA], "description": "the version of this file's layout"},
        "id": {**text, "pattern": r"^[A-Z]{2,4}-\d{4,}$", "description": "its bank's prefix and its number, as HT-0142"},
        "title": {**text, "description": "the problem's own title, not a course's number for it"},
        "description": {**text, "description": "what it's about, for lists and search"},
        "kind": {"type": ["array", "string"], "items": {"enum": list(KINDS)}, "description": "what it suits, for search; only \"exam\": students get no answer checks"},
        "topics": {**_TEXTS, "description": "words to search by"},
        "minutes": {"type": "number", "exclusiveMinimum": 0, "description": "about how long it takes a student"},
        "derived_from": {**text, "pattern": r"^[A-Z]{2,4}-\d{4,}$",
                         "description": "the ID of the problem it's a variant of"},
        "formulas": {**_TEXTS, "description": "the library formulas its solution calls, written by the build"},
        "require": {**_TEXTS, "description": "what a version's values must meet, as Python comparisons"},
        **_RIGHTS,
        "provenance": {"type": "object", "additionalProperties": False, "description": "where the problem came from",
                       "properties": {k: provenance[k] for k in PROVENANCE_FIELDS}},
        "used": {"type": "array", "description": "one [[used]] for each time it was used or handed out",
                 "items": {"type": "object", "additionalProperties": False, "required": ["course", "term"],
                           "properties": {k: used[k] for k in USE_FIELDS}}},
        "applies_to": {"type": "object", "additionalProperties": _TEXTS, "description": "its facets, from its bank's"},
        "vary": {"type": "object", "additionalProperties": given, "properties": {"sets": sets},
                 "description": "how its givens vary from version to version"},
    }
    bank = None
    if folder:
        root = enclosing_bank(Path(folder))
        bank = read_bank(root, "listed")[0] if root else None
    if bank and bank.applies_to:
        fields["applies_to"] = {
            "type": "object", "additionalProperties": False, "description": f"its facets, from its bank's {BANK_FILE}",
            "properties": {name: {"type": ["string", "array"], "enum": values, "items": {"enum": values},
                                  "description": f"one of the bank's values for {name}, or a list of them"}
                           for name, values in bank.applies_to.items()}}
        # a list of values is as good as one, which an enum alone would refuse
        for facet in fields["applies_to"]["properties"].values():
            facet["examples"] = facet.pop("enum")
    return {"$schema": DRAFT, "title": "A problem (problem.toml)", "type": "object", "additionalProperties": False,
            "required": ["id", "title"], "properties": {k: fields[k] for k in PROBLEM_FIELDS}}


# ------------------------------------------------------------ grading


def grading_schema(folder: Path | None = None) -> dict[str, Any]:
    """The schema of a ``grading.toml``"""
    from ..grading._folder import KEYS, NOTEBOOKS

    text = {"type": "string"}
    fields = {
        "assignment": {**text, "description": "what's graded: an assignment file, or a problem's folder"},
        "students": {**text, "examples": ["Roster.csv", "names.txt"],
                     "description": "the class list: names one a line, or a CSV file with a name column; or numbered "
                                    "copies' list, with a copy column too"},
        "notebooks": {"type": ["string", "boolean"], "default": NOTEBOOKS, "examples": [NOTEBOOKS],
                      "description": "where each student's notebooks are, with {student} and {problem} for the names, or "
                                     "false if there aren't any"},
        "scans": {**text, "default": "Scans", "description": "the folder the scanned worksheets are in"},
        "stack": {"type": "boolean", "default": False,
                  "description": "whether a scan holds several students' worksheets"},
        "timeout": {"type": "integer", "minimum": 1, "default": 60,
                    "description": "the seconds a cell may take when a notebook is checked"},
    }
    return {"$schema": DRAFT, "title": "A grading folder (grading.toml)", "type": "object", "additionalProperties": False,
            "required": ["assignment"], "properties": {k: fields[k] for k in KEYS}}
