"""Tests for kilojoule.settings: the settings files that apply, checking
them, and what an editor is told"""

import json

import pytest

from kilojoule import _params, params, settings
from kilojoule._setup import _PROFILE_KEYS


@pytest.fixture
def own(tmp_path, monkeypatch):
    """The user's own settings file, which isn't there yet"""
    folder = tmp_path / "config"
    folder.mkdir()
    monkeypatch.setenv("KILOJOULE_CONFIG_DIR", str(folder))
    return folder / "kilojoule.toml"


@pytest.fixture
def course(tmp_path, own):
    folder = tmp_path / "course"
    folder.mkdir()
    return folder / "kilojoule.toml"


def found(path, text):
    return [(f.start[0], f.severity, f.message) for f in settings.check(path, text)]


# ------------------------------------------------------------ checking


@pytest.mark.parametrize("text, line, message", [
    ("[profiles.a]\nunit = 'kSI'\n", 1, "Did you mean 'units'"),
    ("[profiles.a]\npreset = 'heat transfr'\n", 1, "heat transfer"),
    ("[profiles.a]\nunits = { system = 'kSI', T = 'degF' }\n", 1, "degC"),
    ("[profiles.a]\ntextbook = 'bergmann7'\n", 1, "bergman7"),
    ("[profiles.a]\nconvention = 'mine'\n", 1, "[conventions.mine] would define it"),
    ("[profiles.a.display]\nsignificant_figures = 40\n", 1, "15"),
    ("[profiles.a.display]\nsignificant_figure = 4\n", 1, "significant_figures"),
    ("[profiles.a.matplotlib]\nfigure.dpi = 120\n", 1, "go in quotes"),
    ("[profile.a]\n", 0, "Did you mean 'profiles'"),
    ("[homework]\nformat = 'word'\n", 1, "one of html, pdf, both"),
    ("[homework]\nturn_in = 'canvas'\n", 1, "web address"),
    ("[homework]\ncrop = 'yes'\n", 1, "true or false"),
    ("[homework.pages]\n'HW 1' = 'file:///x'\n", 1, "page is a web address"),
    ("[walkthrough]\ntheme = 'nothere'\n", 1, "no theme 'nothere'"),
    ("[walkthrough]\ntyping = 'slow'\n", 1, "true or false"),
    ("[grading]\nclose = 'near'\n", 1, "percentage"),
    ("[problems]\nbanks = ['nowhere']\n", 1, "no folder"),
    ("[profiles.a]\nverbose = True\n", 1, "TOML writes true and false"),
    ("[profiles.a]\npreset = thermo\n", 1, "text goes in quotes"),
])
def test_a_mistake_is_found_where_it_is(course, text, line, message):
    notes = found(course, text)
    assert any(n[0] == line and message in n[2] for n in notes), notes


@pytest.mark.parametrize("section", ["display", "styles", "names", "matplotlib"])
def test_a_section_only_your_own_file_applies_is_said_to_do_nothing(course, own, section):
    """setup() passes over it in a course's file without a word"""
    [(line, severity, message)] = found(course, f"[{section}]\n")
    assert (line, severity) == (0, "warning")
    assert "does nothing here" in message
    assert found(own, f"[{section}]\n") == []


def test_what_can_change_results_applies_only_from_a_profile(course, own):
    text = "[units]\nsystem = 'SI'\n"
    assert found(course, text)[0][1] == "warning"
    assert found(own, text)[0][1] == "error"  # setup() stops at it


def test_a_name_two_files_define_differently_is_marked(course):
    course.write_text("[profiles.a]\npreset = 'thermo'\n")
    inner = course.parent / "Homework" / "kilojoule.toml"
    inner.parent.mkdir()
    assert found(inner, "[profiles.a]\npreset = 'thermo'\n") == []
    [(line, _, message)] = found(inner, "\n[profiles.a]\npreset = 'fluids'\n")
    assert line == 1 and "differently" in message


def test_a_convention_a_file_above_defines_is_known(course):
    course.write_text("[conventions.mine]\nwater = 'NBP'\n")
    inner = course.parent / "Homework" / "kilojoule.toml"
    inner.parent.mkdir()
    assert found(inner, "[profiles.a]\nconvention = 'mine'\n") == []


def test_the_settings_to_pick_from_are_ones_kilojoule_has():
    from kilojoule import params
    from kilojoule.settings._options import GROUPS

    options = [option for *_, listed in GROUPS for option in listed]
    assert len({o.key for o in options}) == len(options)
    for option in options:
        parameter, default = params._parameters[option.key], params._default(option.key)
        assert any(type(c.value) is type(default) and c.value == default for c in option.choices), option.key
        assert len({c.label for c in option.choices}) == len(option.choices), option.key
        for choice in option.choices:
            assert parameter.check(choice.value) == choice.value and option.text(choice.value) == choice.label


@pytest.mark.parametrize("call, added, removed", [
    ("setup()", 'setup(display={"vectors": "bold"})', "setup()"),
    ("setup('thermo')", "setup('thermo', display={\"vectors\": \"bold\"})", "setup('thermo')"),
    ("setup('thermo', display=None)", "setup('thermo', display={\"vectors\": \"bold\"})", "setup('thermo', display=None)"),
    ("setup(display={'vectors': 'arrow'}, T='K')", "setup(display={'vectors': \"bold\"}, T='K')", "setup(T='K')"),
    ("setup(display={'show': 'SNr', 'vectors': 'arrow',})", "setup(display={'show': 'SNr', 'vectors': \"bold\",})", "setup(display={'show': 'SNr',})"),
    # a comment stays with what it's about, and a line that's no longer needed goes
    ("setup(\n    'thermo',  # é, ±\n)", "setup(\n    'thermo',  # é, ±\n    display={\"vectors\": \"bold\"},\n)", "setup(\n    'thermo',  # é, ±\n)"),
    ("setup(\n    'thermo'  # no, comma\n)", "setup(\n    'thermo',  # no, comma\n    display={\"vectors\": \"bold\"}\n)", "setup(\n    'thermo'  # no, comma\n)"),
    ("setup(display={\n    'show': 'SNr',  # é\n    'vectors': 'arrow',  # mine\n})", "setup(display={\n    'show': 'SNr',  # é\n    'vectors': \"bold\",  # mine\n})",
     "setup(display={\n    'show': 'SNr',  # é\n})"),
    ("setup(display={'show': 'SNr',\n    'vectors': 'arrow'})", "setup(display={'show': 'SNr',\n    'vectors': \"bold\"})", "setup(display={'show': 'SNr'})"),
    ("setup(display={'show': 'SNr',  # é\n    'vectors': 'arrow'})", "setup(display={'show': 'SNr',  # é\n    'vectors': \"bold\"})",
     "setup(display={'show': 'SNr',  # é\n    })"),
    ("setup(\r\n    'thermo',\r\n)", "setup(\r\n    'thermo',\r\n    display={\"vectors\": \"bold\"},\r\n)", "setup(\r\n    'thermo',\r\n)"),
])
def test_a_setting_goes_into_a_setup_call_and_comes_out_of_it(call, added, removed):
    import ast

    from kilojoule.settings import _setup_call

    def put(value):
        text = f"µ = 1; {call}  # after"
        return _setup_call.put(text, ast.parse(text).body[1].value, "display.vectors", value)

    assert put("bold") == f"µ = 1; {added}  # after"
    assert put(None) == f"µ = 1; {removed}  # after"
    ast.parse(added), ast.parse(removed)


def test_the_templates_have_nothing_wrong(course, own):
    assert found(course, settings.template()) == []
    assert found(own, settings.template(own=True)) == []
    for path, text in ((course, settings.template()), (own, settings.template(own=True))):
        lines = [line[2:] if line.startswith("# ") and (" = " in line or line.startswith("# [")) else line
                 for line in text.splitlines()]
        assert found(path, "\n".join(lines)) == []  # with every line in use


def test_a_problem_is_checked_against_its_bank(course):
    folder = course.parent
    (folder / "bank.toml").write_text('schema = 1\nprefix = "AB"\n[applies_to]\nflow = ["internal", "external"]\n')
    assert found(folder / "bank.toml", None) == []
    problem = folder / "Fin" / "problem.toml"
    problem.parent.mkdir()
    good = 'schema = 1\nid = "AB-0001"\ntitle = "Fin"\n[applies_to]\nflow = "internal"\n'
    assert found(problem, good) == []
    notes = found(problem, good.replace("internal", "inside") + '[[used]]\ncourse = "ME 1"\nterm = "Spring 2027"\nkind = "test"\n')
    assert [n[0] for n in notes] == [4, 8]
    assert found(problem, good.replace("AB-0001", "1"))[0][:2] == (1, "error")


def test_another_programs_file_of_the_same_name_is_left_alone(course):
    assert found(course.parent / "bank.toml", '[accounts]\nchecking = 1\n') == []


def test_only_files_kilojoule_has(course):
    with pytest.raises(ValueError, match="pyproject.toml"):
        settings.check(course.parent / "pyproject.toml", "")


# ------------------------------------------------------------ the files that apply


def test_the_files_are_nearest_first_and_ones_own_last(course, own):
    course.write_text("[profiles.a]\npreset = 'thermo'\n[display]\nsignificant_figures = 3\n")
    own.write_text("[display]\nsignificant_figures = 4\n")
    inner = course.parent / "Homework"
    inner.mkdir()
    (inner / "kilojoule.toml").write_text("[homework]\nformat = 'pdf'\n")
    files = settings.files(inner)
    assert [(f.path, f.own) for f in files] == [(inner / "kilojoule.toml", False), (course, False), (own, True)]
    assert [(s.name, s.line, s.applies) for s in files[1].sections] == [("profiles.a", 0, True), ("display", 2, False)]
    assert files[2].sections[0].applies and not files[2].findings


def test_a_file_that_is_not_toml_is_listed_with_why(course):
    course.write_text("[profiles.a\n")
    [file] = settings.files(course.parent)
    assert file.sections == [] and "isn't valid TOML" in file.findings[0].message


# ------------------------------------------------------------ schemas


def test_every_setting_a_file_can_have_is_in_the_schema(course):
    schema = settings.schema()
    profile = schema["properties"]["profiles"]["additionalProperties"]["properties"]
    assert set(profile) == set(_PROFILE_KEYS)
    for key, parameter in params._parameters.items():
        section, _, name = key.partition(".")
        if section in schema["properties"]:
            assert name in schema["properties"][section]["properties"], key
        if section in profile and section != "units":
            node = profile[section]["properties"][name]
            assert "type" in node or "enum" in node, key
            assert node.get("description"), key


def test_the_schema_and_the_checks_agree(course, own):
    """A value the schema offers passes the check, and one it doesn't allow doesn't"""
    properties = settings.schema()["properties"]
    for section in _params.AUTO_SECTIONS:
        for name, node in properties[section].get("properties", {}).items():
            if section == "matplotlib" or f"{section}.{name}" not in params._parameters:
                continue
            check = params._parameters[f"{section}.{name}"].check
            for value in [*node.get("enum", ()), *([node["default"]] if node.get("default") is not None else ())]:
                check(value)
            for value in ([node["minimum"] - 1] if "minimum" in node else []) + (["no such one"] if "enum" in node else []):
                with pytest.raises(ValueError):
                    check(value)


@pytest.mark.parametrize("name", settings.FILES)
def test_a_schema_is_json(name):
    json.dumps(settings.schema(name))


# ------------------------------------------------------------ at the cursor


def offered(path, text):
    """What's offered at the | in a text, by its label"""
    before, after = text.split("|")
    line, column = before.count("\n"), len(before.rpartition("\n")[2])
    return {i["label"]: i for i in settings.complete(path, before + after, line, column)}


def applied_to(text, item):
    """The text once an offer is taken"""
    lines = text.replace("|", "").split("\n")
    (line, start), (_, end) = item["start"], item["end"]
    lines[line] = lines[line][:start] + item["text"] + lines[line][end:]
    return "\n".join(lines)


def test_tables_are_offered_by_the_names_a_file_has(course):
    items = offered(course, "[profiles.me]\n[|]")
    assert {"profiles.<name>", "profiles.me.display", "homework"} <= set(items)
    assert "profiles.me" not in items  # it has that one
    assert "display" not in items  # it would do nothing here
    assert applied_to("[profiles.me]\n[|]", items["homework"]) == "[profiles.me]\n[homework]"


def test_ones_own_file_is_offered_what_it_applies(own):
    assert "display" in offered(own, "[|")


def test_settings_are_offered_that_are_not_there_yet(course):
    text = "[profiles.me.display]\nsignificant_figures = 4\ndiff|"
    items = offered(course, text)
    assert "significant_figures" not in items
    done = applied_to(text, items["differential"])
    assert done.splitlines()[2].startswith("differential = ") and found(course, done) == []


@pytest.mark.parametrize("text, expected", [
    ("[homework]\nformat = |", '"pdf"'), ('[homework]\nformat = "|"', "pdf"), ('[homework]\nformat = "p|', "pdf"),
    ("[profiles.a]\nunits = { system = |", '"kSI"'), ('[profiles.a]\ntextbook = "|"', "bergman7"),
])
def test_a_value_is_offered_and_is_valid_where_it_goes(course, text, expected):
    done = applied_to(text, offered(course, text)[expected])
    assert found(course, done + (" }" if "{" in done else "")) == []


def test_nothing_is_offered_in_a_comment(course):
    assert offered(course, "# fo|") == {}


def test_every_setting_offered_can_be_put_in(course):
    """Each one alone, its first value as it is"""
    for section in ("display", "solver", "optimize", "properties", "matplotlib"):
        text = f"[profiles.me.{section}]\n|"
        for label, item in offered(course, text).items():
            line = applied_to(text, item)
            if item["insert"].count("$1") or line.endswith(('""', "= ")):
                continue  # nothing to go by: only a place to write
            assert not [n for n in found(course, line) if n[1] == "error"], line


def test_a_column_counts_as_an_editor_counts(course):
    """An emoji is two"""
    text = "names = '\U0001F525' # x\nunit = 1\n[display]\n"
    lines = settings._Lines(text)
    assert lines.place(text.index("#")) == (0, 13)
    assert lines.offset(0, 13) == text.index("#")


def test_hovering_says_what_a_setting_is_for(course):
    text = "[profiles.me.display]\nsignificant_figures = 4\n"
    told = settings.hover(course, text, 1, 3)
    assert 'Default: `"auto"`' in told["text"] and (told["start"], told["end"]) == ((1, 0), (1, 19))
    assert settings.hover(course, text, 2, 0) is None


# ------------------------------------------------------------ the command line


def test_the_command_line(course, capsys):
    course.write_text("[profiles.a]\npreset = 'thermo'\n[display]\n")
    assert settings.main(["files", str(course.parent)]) == 0
    assert "(not used here)" in capsys.readouterr().out
    assert settings.main(["check", str(course.parent)]) == 0  # a warning isn't an error
    course.write_text("[profiles.a]\npreset = 'therm'\n")
    assert settings.main(["check", str(course)]) == 1
    assert "line 2" in capsys.readouterr().out
    assert settings.main(["schema", "bank.toml"]) == 0
    assert json.loads(capsys.readouterr().out)["properties"]["prefix"]
