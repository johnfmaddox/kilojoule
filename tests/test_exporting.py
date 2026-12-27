"""Exporting several students' notebooks at once (roadmap feature 24,
D221): the processes that do it, with a stand-in for ``export_pdf``"""

import json
import os
import time

import pytest

from kilojoule.rubric import _exporting, combine_handwork
from kilojoule.rubric._exporting import Export, export_all

#: what a worker runs in place of export_pdf: it says which process it ran in, and when
STAND_IN = '''
import json, os, time, warnings
from pathlib import Path

import kilojoule.export

def export_pdf(filename, output, engine=None, handwork=None):
    print("not an answer")
    os.system("echo nor this")
    began, source = time.time(), Path(filename)
    text = source.read_text(encoding="utf-8")
    if "first time" in text and not source.with_suffix(".tried").exists():
        source.with_suffix(".tried").touch()
        raise RuntimeError("busy")
    if "crash" in text:
        os._exit(3)
    if "broken" in text:
        raise RuntimeError("! Undefined control sequence")
    if "odd" in text:
        warnings.warn("export_pdf(handwork=...): an odd page")
        warnings.warn("nothing to do with it")
    time.sleep(0.4)
    Path(output).write_text(json.dumps([os.getpid(), began, time.time(), source.name, text]), encoding="utf-8")

kilojoule.export.export_pdf = export_pdf
'''


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    """Workers and this process export with the stand-in"""
    import kilojoule.export

    (tmp_path / "stand_in").mkdir()
    (tmp_path / "stand_in" / "kj_stand_in.py").write_text(STAND_IN, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path / "stand_in"))
    monkeypatch.setattr(kilojoule.export, "export_pdf", kilojoule.export.export_pdf)
    popen = _exporting.subprocess.Popen

    def start(command, **options):
        command = [*command[:-1], command[-1].replace("; from ", "; import kj_stand_in; from ", 1)]
        return popen(command, **options)

    monkeypatch.setattr(_exporting.subprocess, "Popen", start)
    exec(compile(STAND_IN, "stand_in", "exec"), {})  # and in this one
    folder = tmp_path / "Submissions"
    folder.mkdir()

    def notebook(name, text="fine"):
        (folder / f"{name}.ipynb").write_text(text, encoding="utf-8")
        return Export(name, folder / f"{name}.ipynb", tmp_path / f"{name}.pdf")

    return notebook


def finished(items, jobs):
    done = {i: (said, ok) for event, i, said, ok in export_all(items, jobs) if event == "done"}
    assert sorted(done) == list(range(len(items)))
    return [done[i] for i in range(len(items))]


def ran(item):
    return json.loads(item.output.read_text(encoding="utf-8"))


def test_several_are_exported_at_once_by_a_few_processes(stand_in):
    items = [stand_in(f"Student {n}", "odd" if n == 1 else "fine") for n in range(6)]
    results = finished(items, 2)
    assert all(ok for _, ok in results)
    assert [said for said, _ in results if said] == [["Student 1: export_pdf(handwork=...): an odd page"]]
    each = [ran(i) for i in items]
    assert len({pid for pid, *_ in each}) == 2 and os.getpid() not in {pid for pid, *_ in each}
    assert any(a[1] < b[2] and b[1] < a[2] for a in each for b in each if a[0] != b[0])


def test_one_at_a_time_is_done_in_this_process(stand_in):
    items = [stand_in("A"), stand_in("B")]
    assert finished(items, 1) == [([], True)] * 2
    assert {ran(i)[0] for i in items} == {os.getpid()}
    with pytest.raises(ValueError, match="1 or more"):
        finished(items, 0)
    assert list(export_all([])) == []


def test_what_fails_is_tried_again_alone(stand_in):
    items = [stand_in("Busy", "fails the first time"), stand_in("Broken", "broken"), stand_in("Good")]
    busy, broken, good = finished(items, 3)
    assert busy == ([], True) and ran(items[0])[1] > ran(items[2])[2] and good == ([], True)
    assert broken == (["Broken: not exported: ! Undefined control sequence"], False)


def test_a_process_that_stops_is_replaced(stand_in):
    items = [stand_in("Crash", "crash"), *(stand_in(f"Good {n}") for n in range(3))]
    crash, *good = finished(items, 2)
    assert crash == (["Crash: not exported: the program exporting it stopped"], False) and good == [([], True)] * 3


def test_a_notebook_two_students_share_is_exported_once_at_a_time(stand_in, tmp_path):
    first = stand_in("Doe and Roe")
    second = Export("Roe", first.notebook, tmp_path / "Roe.pdf")
    assert finished([first, second], 2) == [([], True)] * 2
    a, b = sorted((ran(first), ran(second)), key=lambda r: r[1])
    assert a[2] <= b[1]


def test_the_command_line_takes_the_number(monkeypatch, capsys):
    from kilojoule.grading import __main__ as grading

    asked = {}

    class Report:
        def report(self):
            return "done"

    monkeypatch.setattr(grading, "run", lambda step, folder, **options: asked.update(options) or Report())
    assert grading.main(["combine", "--jobs", "2"]) == 0 and asked["jobs"] == 2
    assert grading.main(["combine"]) == 0 and asked["jobs"] is None
    with pytest.raises(SystemExit):
        grading.main(["combine", "--jobs", "0"])


def test_stopping_ends_the_processes(stand_in):
    events = export_all([stand_in(f"Student {n}") for n in range(8)], 2)
    began = time.monotonic()
    next(events)
    events.close()
    assert time.monotonic() - began < 30


def test_copies_are_exported_without_names_and_reported_in_order(stand_in, tmp_path):
    folder = tmp_path / "Submissions"
    names = {"10001": "Doe, Jane", "10002": "Roe, Rick", "10003": "Poe, Ann"}
    for number, name in names.items():
        (folder / f"{name}-P1.ipynb").write_text(json.dumps({"cells": [
            {"cell_type": "code", "source": f"Name = '{name}'\nCopy = {number}", "metadata": {}, "outputs": []}],
            "metadata": {}, "nbformat": 4, "nbformat_minor": 5}), encoding="utf-8")
    # left by an export that was stopped
    (folder / "Doe, Jane-P1.pdf-export-fixed.ipynb").write_text("{}", encoding="utf-8")
    result = combine_handwork(None, ["P1"], str(folder / "{name}*{problem}*.ipynb"), None,
                              str(tmp_path / "{student}.pdf"), copies=names, jobs=3)
    assert result.files == [tmp_path / f"{n}.pdf" for n in names]
    for file, name in zip(result.files, names.values()):
        text = file.read_text(encoding="utf-8")
        assert name not in text and ".kj-copy-" in text
    assert not list(folder.glob(".kj-copy-*"))
