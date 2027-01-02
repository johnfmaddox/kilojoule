"""
    build_uncertainty_docs
    ~~~~~~~~~~~~~~~~~~~~~~
    Write ``docs/uncertainty-data.md``, the uncertainties kiloJoule's
    property values carry, from the data itself::

        python tools/build_uncertainty_docs.py            # write the page
        python tools/build_uncertainty_docs.py --check    # fail if it isn't current

    The page lists what each source reports
    (``kilojoule/_uncertainty/data/reported.json``) with where the figure
    was read, the fluids or materials it's used for, and the estimates
    kiloJoule uses where a source states none
    (``kilojoule._uncertainty._properties.ESTIMATES``), and what's stated
    of each correlation in the formula library (the ``uncertainty`` of its
    formula file). It's for checking
    the figures against their sources: run this after changing either.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
PAGE = ROOT / "docs" / "uncertainty-data.md"

_READ = {"paper": "the source itself", "abstract": "its abstract", "secondary": "another publication quoting it",
         "none": "nothing found"}
_WORDS = {"heat_capacity": "heat capacity", "speed_of_sound": "speed of sound", "vapor_pressure": "vapor pressure",
          "conductivity": "thermal conductivity", "surface_tension": "surface tension",
          "saturated_liquid_density": "saturated liquid density", "saturated_vapor_density": "saturated vapor density",
          "solar_absorptivity": "solar absorptivity", "molar_mass": "molar mass",
          "enthalpy_of_vaporization": "enthalpy of vaporization", "heat_capacity_cv": "isochoric heat capacity",
          "enthalpy_difference_isobaric": "enthalpy difference at constant pressure"}

#: figures the data holds that no property value uses yet, and why
_UNUSED = {"enthalpy": "in kJ/kg: an enthalpy's uncertainty is taken from the heat capacity's",
           "enthalpy_of_vaporization": "likewise", "enthalpy_difference_isobaric": "likewise",
           "molar_mass": "molar masses are exact in kiloJoule", "heat_capacity_cv": "the heat capacity's figure is used"}


def _users():
    """reference key -> what uses it: CoolProp fluids by group, or nothing for kiloJoule's own sources"""
    import warnings

    import CoolProp.CoolProp as CP

    found = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fluid in CP.get_global_param_string("fluids_list").split(","):
            for group in ("EOS", "VISCOSITY", "CONDUCTIVITY", "SURFACE_TENSION"):
                try:
                    key = CP.get_BibTeXKey(fluid, group)
                except Exception:
                    continue
                if key:
                    found.setdefault(key, []).append(fluid)
                    _CITED.setdefault(key, (fluid, group))
    return {key: sorted(set(fluids), key=str.lower) for key, fluids in found.items()}


#: a CoolProp reference key -> a fluid and group that cite it, to read the reference from
_CITED = {}


def _citation(key):
    from kilojoule import references

    try:
        reference = references.get(key)
    except Exception:
        reference = None
        if key in _CITED:
            from kilojoule.references._sources import coolprop_reference

            reference = coolprop_reference(*_CITED[key])
    if reference is None:
        return f"`{key}`"
    return f"{reference.short} (`{key}`)"


def _range(row):
    parts = []
    for low, high, symbol, unit in (("T_min", "T_max", "T", "K"), ("p_min", "p_max", "p", "MPa")):
        if low in row and high in row:
            parts.append(f"{row[low]:g} to {row[high]:g} {unit}" if row[low] != row[high] else f"{symbol} = {row[low]:g} {unit}")
        elif low in row:
            parts.append(f"{symbol} ≥ {row[low]:g} {unit}")
        elif high in row:
            parts.append(f"{symbol} ≤ {row[high]:g} {unit}")
    for name in ("phase", "material", "range_note"):
        if row.get(name):
            parts.append(str(row[name]))
    if row.get("fluids"):
        parts.append(", ".join(row["fluids"]))
    return "; ".join(parts)


def _figure(row):
    unit = " %" if row["unit"] == "%" else f" {row['unit']}"
    if "from" in row:
        return f"{row['from']:g} to {row['value']:g}{unit} (the larger is used)"
    return f"{row['value']:g}{unit}"


def _correlations():
    """The lines on the formula library's correlations: those with a figure, those none was found for, and those
    that add none"""
    from kilojoule import formulas

    found = sorted((f for part in formulas.sets().values() for f in part if f.kind == "correlation"),
                   key=lambda f: f.name.lower())
    stated, silent, exact = [], {}, {}
    for f in found:
        rows = [row for row in f.uncertainty if row.percent is not None]
        link = f"{f.name} (`{f.qualified_id}`)"
        for row in rows:
            where = [f"{name} = {value}" for name, value in row.options]
            if row.condition is not None:
                where.append(f"`{row.condition.text}`")
            reference = f._reference(row.source)
            source = ", ".join(filter(None, [reference.short if reference else row.source, row.where]))
            stated.append(f"| {link} | {', '.join(where) or 'all of it'} | {row.size} | {row.describe()} | "
                          f"{source} | {row.note} |")
        if not rows:
            unstated = [row.why for row in f.uncertainty if row.measure == "unstated"]
            for why in dict.fromkeys(unstated or [row.why for row in f.uncertainty]):
                (silent if unstated else exact).setdefault(why, []).append(link)
    figures = len({line.split(" | ")[0] for line in stated})
    lines = [
        "## Correlations", "",
        "What a [correlation](uncertainty.md#correlations) of the formula library adds to the uncertainty of what it "
        f"gives. Of {len(found)}, {figures} have a published figure, for {len(set().union(*silent.values()))} none was "
        f"found, and {len(set().union(*exact.values()))} add none.", "",
        "**Used** is the interval that holds about 95 % of the data, worked out from what's **stated** "
        "([how](uncertainty-theory.md#correlations)). **Source** is where the figure was read, which is often a "
        "textbook or a review and not the paper the correlation comes from.", "",
        "| Correlation | For | Used | Stated | Source | Note |", "| --- | --- | --- | --- | --- | --- |",
        *stated, ""]
    for title, about, groups in (
            ("### No figure found", "These add nothing, and say so where they're used.", silent),
            ("### None to add", "These aren't fits to measurements, or are counted in another correlation.", exact)):
        lines += [title, "", about, ""]
        for why, names in sorted(groups.items(), key=lambda item: -len(item[1])):
            lines += [f"**{why[0].upper()}{why[1:].rstrip('.')}:** " + "; ".join(names) + ".", ""]
    return lines


def build() -> str:
    from kilojoule._uncertainty import _properties

    data = _properties.reported()
    users = _users()
    counts = {kind: sum(1 for entry in data.values() if entry["found"] == kind) for kind in _READ}
    lines = [
        "---", "title: Uncertainty data", "updated: 2026-12-29", "---", "",
        "# Uncertainty data", "",
        "The uncertainties [property values carry](uncertainty.md#properties) and [correlations add](#correlations): what each source reports, where the "
        "figure was read, and kiloJoule's own estimates for the sources that state none. This page is written from the "
        "data in the package (`tools/build_uncertainty_docs.py`), so it shows what kiloJoule uses.", "",
        f"{len(data)} sources and {sum(len(e['rows']) for e in data.values())} figures: {counts['paper']} sources read "
        f"in full, {counts['abstract']} from the abstract, {counts['secondary']} as quoted by another publication "
        f"(mostly NIST's WebBook), and {counts['none']} that state no uncertainty.", "",
        "> [!warning] Check before relying on one",
        ">",
        "> The figures have been spot-checked against their sources, not checked one by one. A figure read from an "
        "abstract or from another publication is the weakest. To correct one, edit "
        "`kilojoule/_uncertainty/data/reported.json` and run this tool.", "",
        "## kiloJoule's estimates", "",
        "Used where a source states no uncertainty for a kind of property. A value that uses one says so in its "
        "`uncertainty_budget()`, and `kj.Sources()` lists it.", "",
        "| For | Kind of property | Estimate |", "| --- | --- | --- |",
    ]
    models = {"equation of state": "a fluid with an equation of state (CoolProp)", "ideal gas": "an ideal gas (NASA's fits)",
              "humid air": "humid air", "liquid": "a liquid with its own correlations", "solid": "a solid or a surface",
              "diffusion": "a pair of gases"}
    for model, kinds in _properties.ESTIMATES.items():
        for kind, figure in kinds.items():
            if not figure:
                continue
            shown = f"±{figure[1]:g}" + (" K" if figure[0] == "K" else "") if isinstance(figure, tuple) else f"{figure:g} %"
            lines.append(f"| {models[model]} | {_properties._KIND_WORDS.get(kind, kind)} | {shown} |")
    lines += ["", "NASA's dilute-gas fits for viscosity and thermal conductivity, which CoolProp's fluids without a "
              "transport model and the ideal gases use, state none: kiloJoule uses how far they are from CoolProp's "
              "reference models, 1 % and 3 % for simple gases (N2, O2, Ar, He, H2, CH4, Xe, CO2, air) and 7 % and 23 % "
              "for polar and many-atom gases.", "",
              "## What the sources report", "",
              "For each source: where its figures were read, what it's used for, and each figure with the range it's "
              "stated for. Outside every range a source states, the middle one of its figures is used.", ""]
    for key in sorted(data, key=lambda k: _citation(k).lower()):
        entry = data[key]
        used = users.get(key)
        lines.append(f"### {_citation(key)}")
        lines.append("")
        about = [f"Read from: {_READ[entry['found']]}" + (f" ({entry['level']})" if entry["level"] else "") + "."]
        if used:
            about.append("Used for: " + ", ".join(used) + ".")
        lines.append(" ".join(about))
        if entry["note"]:
            lines += ["", entry["note"]]
        if entry["rows"]:
            lines += ["", "| Property | Uncertainty | Stated for |", "| --- | --- | --- |"]
            for row in entry["rows"]:
                kind = _WORDS.get(row["property"], row["property"])
                unused = f" (not used: {_UNUSED[row['property']]})" if row["property"] in _UNUSED else ""
                lines.append(f"| {kind}{unused} | {_figure(row)} | {_range(row).replace('|', '/')} |")
        if entry["url"]:
            lines += ["", "Seen at: " + ", ".join(f"<{url.strip()}>" for url in entry["url"].split(";") if url.strip())]
        lines.append("")
    lines += _correlations()
    return "\n".join(lines).rstrip() + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="write nothing; fail if the page isn't current")
    args = parser.parse_args(argv)
    text = build()
    if args.check:
        if not PAGE.exists() or PAGE.read_text(encoding="utf-8") != text:
            print(f"{PAGE.name} isn't current: run tools/build_uncertainty_docs.py")
            return 1
        return 0
    PAGE.write_text(text, encoding="utf-8", newline="\n")
    print(f"{PAGE.name}: written, {text.count(chr(10))} lines")
    return 0


if __name__ == "__main__":
    sys.exit(main())
