"""The ``kilojoule`` command (kilojoule/_cli.py): one name for every
command line, each still read by its own module"""

import argparse
import importlib
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import kilojoule
from kilojoule import _cli

ROOT = Path(__file__).resolve().parent.parent
COMMANDS = [command for group in _cli.COMMANDS.values() for command in group]
STEPS = [(command.name, step) for command in COMMANDS for step in command.steps]


def test_pyproject_installs_the_command():
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"]
    assert set(scripts) == {"kilojoule", "kj"}  # the name, and its short form
    for script in scripts.values():
        module, _, function = script.partition(":")
        assert getattr(importlib.import_module(module), function) is _cli.main


@pytest.mark.parametrize("command", COMMANDS, ids=lambda c: c.name)
def test_each_command_has_a_module_that_reads_its_arguments(command):
    assert callable(importlib.import_module(command.module).main)


def test_help_lists_every_command_and_its_own(capsys):
    assert _cli.main(["--help"]) == 0
    shown = capsys.readouterr().out
    assert shown.startswith("usage: kilojoule COMMAND")
    for command in COMMANDS:
        assert re.search(rf"^  {command.name}\s+{re.escape(command.does)}$", shown, re.M)
        if command.steps:
            assert ", ".join(command.steps) in " ".join(shown.split())
    assert not any(len(line) > 79 for line in shown.splitlines())  # a narrow terminal's width


def test_alone_it_shows_the_same_help(capsys):
    assert _cli.main([]) == 0
    alone = capsys.readouterr().out
    assert _cli.main(["help"]) == 0
    assert capsys.readouterr().out == alone == _cli.usage() + "\n"


def test_version(capsys):
    assert _cli.main(["--version"]) == 0
    assert capsys.readouterr().out == f"kilojoule {kilojoule.__version__}\n"


@pytest.mark.parametrize("command, step", STEPS, ids=lambda v: v)
def test_each_listed_step_is_one_the_command_takes(command, step, capsys):
    with pytest.raises(SystemExit) as stopped:
        _cli.main([command, step, "--help"])
    assert stopped.value.code == 0
    assert capsys.readouterr().out.startswith(f"usage: kilojoule {command} {step} ")


@pytest.mark.parametrize("command", [c for c in COMMANDS if c.steps and c.name != "course"], ids=lambda c: c.name)
def test_no_step_is_left_out_of_the_list(command, monkeypatch, capsys):
    """What a command's parser takes is what the help says it takes
    (course reads its own first word: its usage is checked below)"""
    taken = []
    add_parser = argparse._SubParsersAction.add_parser

    def noting(self, name, **kwargs):
        taken.append(name)
        return add_parser(self, name, **kwargs)

    monkeypatch.setattr(argparse._SubParsersAction, "add_parser", noting)
    with pytest.raises(SystemExit):
        _cli.main([command.name, "--help"])
    capsys.readouterr()
    assert tuple(taken) == command.steps


def test_course_says_what_it_takes(capsys):
    assert _cli.main(["course", "--help"]) == 0
    shown = capsys.readouterr().out
    steps = _cli._BY_NAME["course"].steps
    assert shown.startswith(f"usage: kilojoule course {{{','.join(steps)}}}")
    assert re.findall(r"^  (\S+) ", shown, re.M) == list(steps)
    assert _cli.main(["course"]) == 2  # nothing asked for
    told = capsys.readouterr()
    assert told.err == shown and not told.out


def test_help_before_a_command_is_that_commands_help(capsys):
    with pytest.raises(SystemExit) as stopped:
        _cli.main(["help", "homework"])
    assert stopped.value.code == 0
    assert capsys.readouterr().out.startswith("usage: kilojoule homework ")


def test_the_rest_of_the_line_goes_to_the_command(capsys):
    assert _cli.main(["settings", "schema", "problem.toml"]) == 0
    assert json.loads(capsys.readouterr().out)["type"] == "object"


def test_a_commands_exit_status_is_kept(tmp_path, capsys):
    assert _cli.main(["course", "update", str(tmp_path)]) == 1  # not a course folder
    assert "course folder" in capsys.readouterr().err


@pytest.mark.parametrize("typed, meant", [
    ("homwork", "Did you mean kilojoule homework?"),
    ("update", "Did you mean kilojoule course update?"),
    ("export", "Did you mean kilojoule homework export or kilojoule rubric export?"),
    ("turn-in", "Did you mean kilojoule homework turn-in?"),
    ("xyzzy", "there's no command 'xyzzy'.\n"),
])
def test_a_command_there_isnt(typed, meant, capsys):
    assert _cli.main([typed, "anything"]) == 2
    told = capsys.readouterr()
    assert meant in told.err and told.err.endswith("kilojoule --help lists them.\n") and not told.out


def test_python_m_kilojoule_is_the_same_command():
    def run(*args):
        return subprocess.run([sys.executable, "-P", "-m", *args], capture_output=True, text=True, cwd=ROOT.parent,
                              env=_environment())

    version = run("kilojoule", "--version")
    assert (version.returncode, version.stdout) == (0, f"kilojoule {kilojoule.__version__}\n"), version.stderr
    missing = run("kilojoule", "homwork")
    assert missing.returncode == 2 and "Did you mean kilojoule homework?" in missing.stderr
    # a module's own form still works, and names the command
    older = run("kilojoule.course", "build", "--help")
    assert older.returncode == 0 and older.stdout.startswith("usage: kilojoule course build "), older.stderr


def _environment():
    """This checkout's kiloJoule for a Python started elsewhere"""
    import os

    return {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))}


#: files that may spell a command as a module's: this one's subject, and a note on how Python starts a module
_MAY_NAME_MODULES = {"kilojoule/_cli.py", "kilojoule/magics.py"}


def test_the_docs_and_messages_use_the_one_command():
    """``kilojoule migrate``, not ``python -m kilojoule.migrate``: the docs
    pages, help and messages all spell a command the same way (the
    changelog, which quotes both, isn't held to it)"""
    names = "|".join(command.name for command in COMMANDS)
    older = re.compile(rf"python -m kilojoule\.({names})\b")
    pages = list((ROOT / "docs").glob("*.md"))
    sources = [p for p in (ROOT / "kilojoule").rglob("*.py") if p.relative_to(ROOT).as_posix() not in _MAY_NAME_MODULES]
    found = [f"{path.relative_to(ROOT).as_posix()}:{n}: write `kilojoule {match[1]}`, not `{match[0]}`"
             for path in pages + sources
             for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
             for match in older.finditer(line)]
    assert not found, "\n".join(found)
