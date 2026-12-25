"""Problem banks (roadmap feature 22, step 1, D127, D128, D133): banks and
their places, problem IDs, problem.toml, search and the command line;
authors, license, provenance and uses (D135)"""

import datetime
import json
import warnings

import pytest

import kilojoule as kj
from kilojoule import problems
from kilojoule.problems import _bank
from kilojoule.problems.__main__ import main

BANK = """schema = 1
prefix = "HT"
title = "Heat transfer"
description = "Test bank"

[applies_to]
geometry = ["circular cylinder", "flat plate", "tube bank"]
flow = ["external", "internal"]
"""


def _notebook(title, code="x = 1"):
    def cell(kind, text):
        return {"cell_type": kind, "metadata": {}, "source": text,
                **({"outputs": [], "execution_count": None} if kind == "code" else {})}

    return {"cells": [cell("markdown", f"# {title}\n*Jane Doe*"), cell("code", code)],
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def _problem(folder, name, title=None, code="x = 1", toml=None):
    """A problem folder in the D123 layout, with `toml` as its problem.toml"""
    source = folder / name / "Solution"
    source.mkdir(parents=True)
    (source / f"{name}-Solution.ipynb").write_text(json.dumps(_notebook(title or name, code)))
    if toml is not None:
        (source / "problem.toml").write_text(toml)
    return folder / name


def _toml(pid, title, **fields):
    lines = ["schema = 1", f'id = "{pid}"', f'title = "{title}"']
    tables = []
    for key, value in fields.items():
        if isinstance(value, dict):
            tables.append(f"[{key}]\n" + "\n".join(f"{k} = {json.dumps(v)}" for k, v in value.items()))
        else:
            lines.append(f"{key} = {json.dumps(value)}")
    return "\n".join(lines + [""] + tables) + "\n"


@pytest.fixture
def home(tmp_path, monkeypatch):
    """An empty config folder and working folder, so the user's own banks
    don't show"""
    config = tmp_path / "config"
    config.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(config))
    monkeypatch.chdir(work)
    yield tmp_path
    problems._library._banks = problems._library._start = None  # read again where the next test works


@pytest.fixture
def bank(home):
    """A course folder with a bank in its problems/ folder: three problems,
    one a variant, and one problem folder not registered"""
    course = home / "work"
    (course / "kilojoule.toml").write_text("")
    folder = course / "problems" / "heat"
    folder.mkdir(parents=True)
    (folder / "bank.toml").write_text(BANK)
    external = folder / "External"
    _problem(external, "Cylinder in Crossflow", code="Nu = kj.formulas.churchill_bernstein(Re_D=1e4, Pr=0.7)",
             toml=_toml("HT-0001", "Cylinder in Crossflow", kind=["example", "exam"], topics=["drag"], minutes=20,
                        formulas=["heat_transfer.churchill_bernstein"],
                        applies_to={"geometry": "circular cylinder", "flow": "external"}))
    _problem(external, "Cylinder Velocity",
             toml=_toml("HT-0003", "Velocity past a cylinder", kind=["homework"], derived_from="HT-0001",
                        applies_to={"geometry": "circular cylinder"}))
    _problem(folder / "Internal", "Pipe Flow",
             toml=_toml("HT-0002", "Pipe flow", kind=["homework"], applies_to={"flow": "internal"},
                        description="Pressure drop in a pipe"))
    _problem(folder / "Internal", "Duct", title="Example 8.4: Noncircular Duct")
    problems.reload()
    return folder


# ---------------------------------------------------------------- reading


def test_a_banks_problems_are_found_by_their_ids(bank):
    assert problems.all().ids() == ["HT-0001", "HT-0002", "HT-0003"]
    cylinder = problems.get("HT-0001")
    assert cylinder.title == "Cylinder in Crossflow" and cylinder.kind == ("example", "exam")
    assert cylinder.minutes == 20 and cylinder.topics == ("drag",)
    assert cylinder.folder == bank / "External" / "Cylinder in Crossflow"
    assert cylinder.solution.name == "Cylinder in Crossflow-Solution.ipynb"
    assert cylinder.bank.prefix == "HT" and cylinder.bank.place == "project"
    assert cylinder.facets() == ["geometry: circular cylinder", "flow: external"]
    # case and missing zeros forgiven
    assert problems.get("ht-1") is cylinder and problems.get("HT1") is cylinder
    with pytest.raises(KeyError, match="no problem 'HT-0099'"):
        problems.get("HT-0099")
    assert problems.variants("HT-0001").ids() == ["HT-0003"]
    assert kj.problems is problems
    assert "HT-0001  Cylinder in Crossflow" in str(cylinder) and "folder:" in str(cylinder)


def test_search_by_words_facets_kind_formula_and_bank(bank):
    assert problems.search("cylinder").ids() == ["HT-0001", "HT-0003"]
    assert problems.search("pressure drop").ids() == ["HT-0002"]  # the description
    assert problems.search("churchill").ids() == ["HT-0001"]  # a formula's name
    assert problems.search(geometry="circular cylinder").ids() == ["HT-0001", "HT-0003"]
    assert problems.search(flow=["internal", "external"]).ids() == ["HT-0001", "HT-0002"]
    assert problems.search("cylinder", kind="homework").ids() == ["HT-0003"]
    assert problems.search(formula="churchill_bernstein").ids() == ["HT-0001"]
    assert problems.search(formula="heat_transfer.churchill_bernstein").ids() == ["HT-0001"]
    assert problems.search(topic="Drag").ids() == ["HT-0001"]
    assert problems.search(bank="ht").ids() == ["HT-0001", "HT-0002", "HT-0003"]
    assert problems.search(derived_from="HT-0001").ids() == ["HT-0003"]
    with pytest.raises(ValueError, match="no bank has the facet 'shape'"):
        problems.search(shape="round")
    # the table: a variant right after the problem it's derived from
    table = str(problems.all()).splitlines()
    assert table[0].split() == ["ID", "Title", "Kind", "Min"]
    assert [row.split()[0] for row in table[1:]] == ["HT-0001", "↳", "HT-0002"]
    assert "<table>" in problems.all()._repr_html_()


# ------------------------------------------------------------- new problems


def test_new_gives_the_banks_next_number_and_keeps_it_in_bank_toml(bank):
    made = problems.new_problem(bank / "Internal" / "Duct", kind=["example"])
    assert made.id == "HT-0004" and made.title == "Noncircular Duct"  # without "Example 8.4:"
    text = made.file.read_text()
    assert 'id = "HT-0004"' in text and 'kind = ["example"]' in text and "[applies_to]" in text
    assert "last = 4" in (bank / "bank.toml").read_text()
    # bank.toml's last stays before its tables, so it's read
    assert _bank.read_bank(bank, "project")[0].last == 4
    with pytest.raises(ValueError, match="has an ID already"):
        problems.new_problem(bank / "Internal" / "Duct")
    # a number is never given twice, even after its problem is deleted
    import shutil

    shutil.rmtree(bank / "Internal" / "Duct")
    other = _problem(bank / "Internal", "Annulus")
    assert problems.new_problem(other).id == "HT-0005"
    # another ID: renumbered
    assert problems.new_problem(other, renumber=True).id == "HT-0006"
    assert 'id = "HT-0006"' in (other / "Solution" / "problem.toml").read_text()


def test_new_needs_a_bank_and_a_problem_folder(home):
    loose = _problem(home / "loose", "Fin")
    with pytest.raises(ValueError, match="isn't in a problem bank"):
        problems.new_problem(loose)
    with pytest.raises(ValueError, match="isn't a problem folder"):
        problems.new_problem(home)
    (home / "loose" / "bank.toml").write_text('prefix = "FL"\n')
    made = problems.new_problem(loose, title="Fin efficiency")
    assert made.id == "FL-0001" and made.title == "Fin efficiency"
    assert (home / "loose" / "bank.toml").read_text() == 'prefix = "FL"\nlast = 1\n'


def test_the_formulas_a_solution_calls(bank):
    folder = bank / "External" / "Cylinder in Crossflow"
    solution = folder / "Solution" / "Cylinder in Crossflow-Solution.ipynb"
    nb = json.loads(solution.read_text())
    nb["cells"][1]["source"] = ("Nu = kj.formulas.hilpert(Re_D=Re, Pr=Pr)\n"
                                "f = formulas.heat_transfer.zukauskas(Re_D=Re, Pr=Pr, Pr_s=Pr)\n"
                                "kj.formulas.search('cylinder')\nkj.formulas.nonesuch(x=1)")
    solution.write_text(json.dumps(nb))
    assert problems.formulas_used(solution) == ["heat_transfer.hilpert", "heat_transfer.zukauskas"]
    assert problems.refresh_formulas(folder) == ["heat_transfer.hilpert", "heat_transfer.zukauskas"]
    text = (folder / "Solution" / "problem.toml").read_text()
    assert 'formulas = ["heat_transfer.hilpert", "heat_transfer.zukauskas"]' in text
    assert text.count("formulas =") == 1
    assert problems.refresh_formulas(bank / "Internal" / "Duct") is None  # no problem.toml


def test_set_toml_value():
    assert _bank.set_toml_value('a = 1\nlast = 3\n', "last", "4") == 'a = 1\nlast = 4\n'
    assert _bank.set_toml_value('last = 3   # kept by new\n', "last", "4") == 'last = 4   # kept by new\n'
    assert (_bank.set_toml_value('formulas = ["a"]  # by the build\n', "formulas", '["b"]')
            == 'formulas = ["b"]  # by the build\n')
    assert _bank.set_toml_value('x = [\n  "a",\n  "b",\n]\ny = 2\n', "x", '["c"]') == 'x = ["c"]\ny = 2\n'
    assert _bank.set_toml_value('a = 1\n\n[t]\nb = 2\n', "last", "1") == 'a = 1\nlast = 1\n\n[t]\nb = 2\n'
    assert _bank.set_toml_value("", "last", "1") == "last = 1\n"
    assert _bank.set_toml_value("[t]\nb = 2\n", "last", "1") == "last = 1\n\n[t]\nb = 2\n"
    # above the comments leading into the table
    assert (_bank.set_toml_value('a = 1\n\n# the facets\n[t]\nb = 2\n', "last", "1")
            == 'a = 1\nlast = 1\n\n# the facets\n[t]\nb = 2\n')


def test_titles_lose_their_courses_numbering():
    for text in ("Example 7.2: Cylinder in Crossflow", "Ex7.2 Cylinder in Crossflow", "HW 3.1 - Cylinder in Crossflow",
                 "Problem 4: Cylinder in Crossflow", "Cylinder in Crossflow"):
        assert _bank.plain_title(text) == "Cylinder in Crossflow"
    assert _bank.plain_title("Example 7") == "Example 7"


# ------------------------------------------------------------- validating


def test_validate_lists_every_problem(bank):
    _problem(bank / "External", "Zebra Copy", toml=_toml("HT-0001", "A copy"))  # found after the first
    _problem(bank / "External", "Wrong Bank", toml=_toml("TD-0001", "Wrong bank"))
    _problem(bank / "External", "No ID", toml='title = "No ID"\n')
    _problem(bank / "External", "Odd", toml=_toml("HT-0010", "Odd", kind=["lecture"], minutes=-3, color="red",
                                                  derived_from="HT-0999", applies_to={"geometry": "sphere",
                                                                                      "shape": "round"}))
    (bank / "External" / "Broken" / "Solution").mkdir(parents=True)
    (bank / "External" / "Broken" / "Solution" / "problem.toml").write_text("id = \n")
    issues = [message for _, message in problems.validate()]
    text = "\n".join(issues)
    assert "has the ID HT-0001, which" in text
    assert "TD-0001 isn't an ID of the bank it's in" in text
    assert "needs an id" in text
    assert "kind 'lecture' isn't one of example, homework, exam" in text
    assert "minutes = -3 isn't a positive number" in text
    assert "fields kiloJoule doesn't know: color" in text
    assert "derived_from = 'HT-0999', which no bank has" in text
    assert "applies_to geometry = 'sphere' isn't one of the bank's" in text
    assert "applies_to has 'shape', which the bank's bank.toml doesn't list" in text
    assert "isn't valid TOML" in text
    assert "no Solution/problem.toml" in text  # Duct
    # the readable ones are still loaded, the first HT-0001 kept
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problems.reload()
    assert problems.get("HT-0001").title == "Cylinder in Crossflow" and "HT-0010" in problems.all().ids()
    assert main(["validate"]) == 1


def test_loading_warns_about_problems(bank):
    _problem(bank / "External", "Copy", toml=_toml("HT-0001", "A copy"))
    with pytest.warns(problems.ProblemFileWarning, match="has the ID HT-0001"):
        problems.reload()


def test_a_bank_can_leave_folders_out(bank):
    text = (bank / "bank.toml").read_text().replace('description = "Test bank"',
                                                    'description = "Test bank"\nexclude = ["Internal", "Gone"]')
    (bank / "bank.toml").write_text(text)
    issues = "\n".join(m for _, m in problems.validate())
    assert "no Solution/problem.toml" not in issues  # Duct is in Internal
    assert "exclude names 'Gone', which isn't a folder in the bank" in issues
    assert problems.all().ids() == ["HT-0001", "HT-0003"]
    assert problems.banks()["HT"].exclude == ("Internal", "Gone")


def test_a_bank_needs_a_prefix_and_its_own(home):
    course = home / "work"
    (course / "kilojoule.toml").write_text("")
    for name, prefix in (("a", "HT"), ("b", "HT"), ("c", "heat")):
        (course / "problems" / name).mkdir(parents=True)
        (course / "problems" / name / "bank.toml").write_text(f'prefix = "{prefix}"\n')
    text = "\n".join(m for _, m in problems.validate())
    assert "a second bank with the prefix HT" in text
    assert "needs a prefix of two to four capital letters" in text
    assert list(problems.banks()) == ["HT"]


# --------------------------------------------------------------- places


def test_banks_are_found_in_every_place(home):
    """the user's config folder, a course's problems/ folder, and banks a
    kilojoule.toml lists, relative to it"""
    user = home / "config" / "problems"
    user.mkdir()
    (user / "bank.toml").write_text('prefix = "US"\ntitle = "Mine"\n')
    _problem(user, "One", toml=_toml("US-0001", "One"))
    course = home / "work"
    (course / "kilojoule.toml").write_text('[problems]\nbanks = ["../Banks/thermo"]\n')
    (course / "problems" / "fluids").mkdir(parents=True)
    (course / "problems" / "fluids" / "bank.toml").write_text('prefix = "FL"\n')
    thermo = home / "Banks" / "thermo"
    thermo.mkdir(parents=True)
    (thermo / "bank.toml").write_text('prefix = "TD"\n')
    _problem(thermo / "Cycles", "Rankine", toml=_toml("TD-0001", "Rankine cycle"))
    # the user's own kilojoule.toml may list banks too, and still applies its display settings
    (home / "config" / "kilojoule.toml").write_text(f'[problems]\nbanks = ["{(home / "missing").as_posix()}"]\n')
    from kilojoule._params import user_display_settings

    assert user_display_settings(home / "config" / "kilojoule.toml") == {}
    text = "\n".join(m for _, m in problems.validate())
    assert "is listed as a problem bank" in text and "isn't a folder" in text
    found = problems.banks()
    assert {p: b.place for p, b in found.items()} == {"US": "user", "FL": "project", "TD": "listed"}
    assert problems.all().ids() == ["TD-0001", "US-0001"]
    assert main(["banks"]) == 0


# ---------------------------------------------------------- command line


def test_the_command_line(bank, capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "HT-0001" in out and "Pipe flow" in out
    assert main(["search", "cylinder", "--kind", "homework"]) == 0
    out = capsys.readouterr().out
    assert "HT-0003" in out and "HT-0001" not in out
    assert main(["search", "--where", 'geometry="circular cylinder"', "--where", "flow=external"]) == 0
    out = capsys.readouterr().out
    assert "HT-0001" in out and "HT-0003" not in out
    assert main(["search", "--where", "shape=round"]) == 2
    assert main(["show", "HT-0001"]) == 0
    out = capsys.readouterr().out
    assert "Cylinder in Crossflow" in out and "variants: HT-0003" in out
    assert main(["show", "HT-0042"]) == 1
    assert main(["new", str(bank / "Internal" / "Duct"), "--kind", "example"]) == 0
    assert "HT-0004  Noncircular Duct" in capsys.readouterr().out
    assert main(["list", "--bank", "HT"]) == 0
    assert "HT-0004" in capsys.readouterr().out
    assert main(["validate"]) == 0
    assert "0 problem(s) found; 4 problem(s) in 1 bank(s)" in capsys.readouterr().out


# ------------------------------------------- authors, license, provenance, uses (D135)


def test_terms_are_read_however_theyre_written():
    spring = _bank.Term(2023, 1)
    for text in ("sp23", "Sp23", "SP 23", "2023sp", "Spring 2023", "2023 Spring", "spring-2023", "Spr '23"):
        assert _bank.Term.parse(text) == spring, text
    assert str(spring) == "Spring 2023" and spring.short == "Sp23"
    assert _bank.Term.parse("su26") == _bank.Term(2026, 2) and _bank.Term.parse("Fall 2026").season == 3
    assert _bank.Term.parse("wi24") < _bank.Term.parse("sp24") < _bank.Term.parse("su24") < _bank.Term.parse("fa24")
    assert _bank.Term.parse("fa23") < _bank.Term.parse("wi24")
    with pytest.raises(ValueError, match="could be Spring or Summer"):
        _bank.Term.parse("s23")
    with pytest.raises(ValueError, match="isn't a term"):
        _bank.Term.parse("midterm")


USED = """
[provenance]
origin = "adapted"
source = "Bergman et al. (2011), Example 7.4"

[[used]]
course = "ME321"
term = "sp23"
assignment = "Exam 1"
kind = "exam"

[[used]]
course = "ME321"
term = "Summer 2026"
assignment = "Exam 1"
kind = "exam"
date = 2026-06-12
solutions = true
"""


def test_authors_license_provenance_and_uses(bank):
    (bank / "bank.toml").write_text(BANK.replace('description = "Test bank"', 'description = "Test bank"\n'
                                                 'authors = ["Jane Doe"]\ncopyright = "2026 Jane Doe"\n'
                                                 'license = "CC-BY-4.0"'))
    file = bank / "External" / "Cylinder in Crossflow" / "Solution" / "problem.toml"
    file.write_text(file.read_text().replace('kind = ["example", "exam"]',
                                             'kind = ["example", "exam"]\nlicense = "All rights reserved"') + USED)
    problems.reload()
    cylinder = problems.get("HT-0001")
    # the bank's authors and copyright, its own license
    assert cylinder.authors == ("Jane Doe",) and cylinder.copyright == "2026 Jane Doe"
    assert cylinder.license == "All rights reserved" and cylinder.inherited == ("authors", "copyright")
    assert problems.get("HT-0002").license == "CC-BY-4.0"
    assert cylinder.provenance.origin == "adapted" and "Bergman" in cylinder.provenance.source
    first, second = cylinder.used
    assert (first.course, first.term, first.assignment, first.kind) == ("ME321", _bank.Term(2023, 1), "Exam 1", "exam")
    assert second.date == datetime.date(2026, 6, 12) and second.solutions and not second.public
    assert cylinder.last_used() is second and cylinder.uses(since="fa23") == [second]
    assert cylinder.last_used("ME325") is None
    text = str(cylinder)
    assert "authors: Jane Doe (the bank's)" in text and "license: All rights reserved" in text
    assert "provenance: adapted (from Bergman et al. (2011), Example 7.4)" in text
    assert "ME321 Spring 2023: Exam 1" in text
    assert "ME321 Summer 2026: Exam 1, 2026-06-12 (solutions handed out)" in text
    # search
    assert problems.search(course="me321").ids() == ["HT-0001"]
    assert problems.search(term="Spring 2023").ids() == ["HT-0001"]
    assert problems.search(origin="adapted").ids() == ["HT-0001"]
    assert problems.search(license="cc-by-4.0").ids() == ["HT-0002", "HT-0003"]
    assert problems.search(author="Jane Doe").ids() == ["HT-0001", "HT-0002", "HT-0003"]
    assert problems.search(public=False).ids() == ["HT-0001", "HT-0002", "HT-0003"]
    assert problems.search("bergman").ids() == ["HT-0001"]  # the source
    assert problems.all().unused().ids() == ["HT-0002", "HT-0003"]
    assert problems.all().unused(since="fa26").ids() == ["HT-0001", "HT-0002", "HT-0003"]
    assert problems.all().unused(since="sp26", course="ME321").ids() == ["HT-0002", "HT-0003"]
    assert problems.all().unused(since="sp26", course="ME325").ids() == ["HT-0001", "HT-0002", "HT-0003"]
    table = str(problems.all()).splitlines()
    assert table[0].split()[-2:] == ["Last", "used"] and table[1].endswith("ME321 Su26 Exam 1")
    assert "<th>Last used</th>" in problems.all()._repr_html_()
    assert [path for path, _ in problems.validate()] == [bank / "Internal" / "Duct"]  # only its missing ID


def test_recording_a_use(bank):
    cylinder = problems.get("HT-0001")
    use = problems.record_use("HT-0001", "ME321", "sp23", "Exam 1", kind="exam")
    assert str(use.term) == "Spring 2023"
    assert problems.record_use("ht-1", "me321", "Spring 2023", "exam 1", kind="exam") is None  # has it already
    problems.record_use(cylinder.folder, "ME321", "su26", "Exam 1", kind="exam", date="2026-06-12", public=True,
                        version="B")
    text = cylinder.file.read_text()
    assert text.count("[[used]]") == 2 and 'term = "Summer 2026"' in text and "date = 2026-06-12" in text
    assert "public = true" in text and 'version = "B"' in text
    assert [str(u.term) for u in problems.get("HT-0001").used] == ["Spring 2023", "Summer 2026"]  # read again
    with pytest.raises(ValueError, match="isn't a term"):
        problems.record_use("HT-0001", "ME321", "next spring")
    with pytest.raises(ValueError, match="kind 'lecture'"):
        problems.record_use("HT-0001", "ME321", "sp24", kind="lecture")
    with pytest.raises(KeyError):
        problems.record_use("HT-0099", "ME321", "sp24")


def test_validating_authors_license_provenance_and_uses(bank):
    _problem(bank / "External", "Odd Uses", toml=_toml("HT-0010", "Odd uses", authors=3,
                                                       provenance={"origin": "borrowed", "page": 4}) + """
[[used]]
term = "next year"
kind = "lecture"
solutions = "yes"
date = "June"
color = "red"

[[used]]
course = "ME321"
term = "sp23"

[[used]]
course = "ME321"
term = "Spring 2023"
""")
    _problem(bank / "External", "Copied", toml=_toml("HT-0011", "Copied", provenance={"origin": "copied"}))
    text = "\n".join(m for _, m in problems.validate())
    assert "authors = 3 must be a name or a list of names" in text
    assert "origin = 'borrowed' isn't one of original, adapted, copied, unknown" in text
    assert "[provenance] has fields kiloJoule doesn't know: page" in text
    assert "[[used]] number 1 has no course" in text and "'next year' isn't a term" in text
    assert "kind 'lecture' isn't one of" in text and "solutions = 'yes' must be true or false" in text
    assert "date = 'June' isn't a date" in text and "[[used]] number 1 has fields kiloJoule doesn't know: color" in text
    assert "[[used]] number 3 repeats an earlier one" in text
    assert "says it's copied but not from what" in text
    assert "gives no provenance" not in text  # only with strict
    strict = "\n".join(m for _, m in problems.validate(strict=True))
    assert "HT-0002 gives no authors or license" in strict and "HT-0002 gives no provenance" in strict
    # an adapted problem posted publicly
    problems.record_use("HT-0011", "ME325", "fa26", "Example 2.1", kind="example", public=True)
    strict = "\n".join(m for _, m in problems.validate(strict=True))
    assert "HT-0011 is copied (source not given) and was posted publicly" in strict


def test_a_new_problem_offers_the_fields(bank):
    made = problems.new_problem(bank / "Internal" / "Duct")
    text = made.file.read_text()
    assert "# license = " in text and "[provenance]" in text and "# [[used]]" in text
    problems.reload()
    assert problems.get(made.id).provenance.origin == ""
    problems.record_use(made.id, "ME325", "sp27", "HW 3", kind="homework")
    assert problems.get(made.id).used[0].assignment == "HW 3"


def test_the_command_line_records_uses(bank, capsys):
    assert main(["used", "HT-0001", "HT-0002", "--course", "ME321", "--term", "sp23", "--as", "Exam 1",
                 "--kind", "exam"]) == 0
    out = capsys.readouterr().out
    assert "HT-0001: recorded: ME321 Spring 2023: Exam 1" in out and "HT-0002: recorded" in out
    assert main(["used", "HT-0001", "--course", "ME321", "--term", "Spring 2023", "--as", "Exam 1"]) == 0
    assert "recorded already" in capsys.readouterr().out
    assert main(["used", "HT-0001", "--course", "ME321", "--term", "soon"]) == 1
    assert main(["search", "--unused-since", "fa22", "--course", "ME321"]) == 0
    out = capsys.readouterr().out
    assert "HT-0003" in out and "HT-0001" not in out
    assert main(["search", "--unused-since", "ever"]) == 0
    assert "HT-0001" not in capsys.readouterr().out
    assert main(["search", "--where", "term=sp23", "--where", "public=no"]) == 0
    out = capsys.readouterr().out
    assert "HT-0001" in out and "HT-0003" not in out
    assert main(["search", "--course", "ME321"]) == 2
    assert main(["show", "HT-0001"]) == 0
    assert "ME321 Spring 2023: Exam 1" in capsys.readouterr().out
    assert main(["validate", "--strict"]) == 1
    assert "gives no provenance" in capsys.readouterr().out


def test_a_terminal_that_cant_show_the_variant_mark(bank, monkeypatch):
    """Windows code pages and piped output: ``->`` for the mark, ``?`` for
    other characters, rather than a UnicodeEncodeError"""
    import io
    import sys

    buffer = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(buffer, encoding="cp1252"))
    monkeypatch.setattr(_bank, "VARIANT_MARK", "↳")
    assert main(["list"]) == 0
    sys.stdout.flush()
    assert "  -> HT-0003" in buffer.getvalue().decode("cp1252")
