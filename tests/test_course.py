# -*- coding: utf-8 -*-
"""kilojoule.course.update: bringing a student's clone of a course up to
date with the instructor's copy without losing anything the student did."""

import shutil
import subprocess

import pytest

from kilojoule.course import CourseUpdateError, status, update

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def git(cwd, *args):
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True)
    return r.stdout


def commit_all(repo, message):
    git(repo, "add", "-A")
    git(repo, "commit", "--quiet", "-m", message)


@pytest.fixture
def course(tmp_path):
    """The instructor's repository (published as a bare remote) and a
    student's clone of it, each with two notebooks."""
    instructor = tmp_path / "instructor"
    instructor.mkdir()
    git(instructor, "init", "--quiet", "-b", "main")
    git(instructor, "config", "user.email", "i@example.com")
    git(instructor, "config", "user.name", "Instructor")
    (instructor / "Ex1.ipynb").write_text("ex1 v1")
    (instructor / "Ex2.ipynb").write_text("ex2 v1")
    (instructor / "pyproject.toml").write_text("v1")
    commit_all(instructor, "first")
    remote = tmp_path / "remote.git"
    git(tmp_path, "clone", "--quiet", "--bare", str(instructor), str(remote))
    git(instructor, "remote", "add", "origin", str(remote))
    git(instructor, "fetch", "--quiet", "origin")
    git(instructor, "branch", "--quiet", "-u", "origin/main")
    student = tmp_path / "student"
    git(tmp_path, "clone", "--quiet", str(remote), str(student))
    git(student, "config", "user.email", "s@example.com")
    git(student, "config", "user.name", "Student")

    def publish(files, message="update"):
        for name, text in files.items():
            if text is None:
                (instructor / name).unlink()
            else:
                (instructor / name).write_text(text)
        commit_all(instructor, message)
        git(instructor, "push", "--quiet", "origin", "main")

    return student, publish


def test_up_to_date(course, capsys):
    student, _ = course
    result = update(student)
    assert result.up_to_date
    assert "already up to date" in capsys.readouterr().out


def test_status_says_how_a_clone_stands(course, tmp_path):
    student, publish = course
    now = status(student)
    assert (now["behind"], now["ahead"], now["fetched"]) == (0, 0, None)  # never asked since it was cloned
    publish({"Ex2.ipynb": "ex2 v2"})
    assert status(student)["behind"] == 0  # nothing is fetched to say so
    git(student, "fetch", "--quiet")
    (student / "Ex1.ipynb").write_text("mine")
    commit_all(student, "mine")
    now = status(student)
    assert (now["behind"], now["ahead"]) == (1, 1) and now["fetched"]
    update(student, quiet=True)
    now = status(student)
    assert (now["behind"], now["ahead"]) == (0, 0)
    (tmp_path / "plain").mkdir()
    assert status(tmp_path / "plain") is None


def test_untouched_files_update_and_edited_ones_stay(course):
    student, publish = course
    (student / "Ex1.ipynb").write_text("ex1 with my outputs")
    publish({"Ex2.ipynb": "ex2 v2"})
    result = update(student, quiet=True)
    assert result.updated == ["Ex2.ipynb"]
    assert result.kept == {}
    assert (student / "Ex2.ipynb").read_text() == "ex2 v2"
    assert (student / "Ex1.ipynb").read_text() == "ex1 with my outputs"


def test_a_file_both_changed_keeps_the_students_copy_beside_it(course):
    student, publish = course
    (student / "Ex1.ipynb").write_text("ex1 with my work")
    (student / "Ex1 (mine).ipynb").write_text("an older copy of mine")
    publish({"Ex1.ipynb": "ex1 v2"})
    result = update(student, quiet=True)
    assert (student / "Ex1.ipynb").read_text() == "ex1 v2"
    assert result.kept == {"Ex1.ipynb": "Ex1 (mine 2).ipynb"}
    assert (student / "Ex1 (mine 2).ipynb").read_text() == "ex1 with my work"
    assert (student / "Ex1 (mine).ipynb").read_text() == "an older copy of mine"


def test_a_new_file_where_the_student_made_one_of_that_name(course):
    student, publish = course
    (student / "HW1.ipynb").write_text("my homework")
    publish({"HW1.ipynb": "homework 1"})
    result = update(student, quiet=True)
    assert (student / "HW1.ipynb").read_text() == "homework 1"
    assert (student / "HW1 (mine).ipynb").read_text() == "my homework"
    assert result.kept == {"HW1.ipynb": "HW1 (mine).ipynb"}


def test_a_deleted_file_that_was_changed_comes_back(course):
    student, publish = course
    (student / "Ex2.ipynb").unlink()
    publish({"Ex2.ipynb": "ex2 v2"})
    result = update(student, quiet=True)
    assert result.restored == ["Ex2.ipynb"]
    assert (student / "Ex2.ipynb").read_text() == "ex2 v2"


def test_student_commits_become_file_changes(course):
    student, publish = course
    (student / "Ex1.ipynb").write_text("committed work")
    (student / "notes.md").write_text("my notes")
    commit_all(student, "my work")
    publish({"Ex1.ipynb": "ex1 v2", "Ex2.ipynb": "ex2 v2"})
    result = update(student, quiet=True)
    assert result.uncommitted == 1
    assert (student / "Ex1.ipynb").read_text() == "ex1 v2"
    assert (student / "Ex1 (mine).ipynb").read_text() == "committed work"
    assert (student / "notes.md").read_text() == "my notes"
    assert (student / "Ex2.ipynb").read_text() == "ex2 v2"


def test_a_file_the_instructor_removed(course):
    student, publish = course
    publish({"Ex2.ipynb": None})
    update(student, quiet=True)
    assert not (student / "Ex2.ipynb").exists()


def test_environment_change_is_reported(course, capsys):
    student, publish = course
    publish({"pyproject.toml": "v2"})
    result = update(student)
    assert result.environment_changed
    assert "uv sync" in capsys.readouterr().out


def test_from_a_subfolder(course):
    student, publish = course
    (student / "sub").mkdir()
    publish({"Ex2.ipynb": "ex2 v2"})
    update(student / "sub", quiet=True)
    assert (student / "Ex2.ipynb").read_text() == "ex2 v2"


def test_not_a_course_folder(tmp_path):
    with pytest.raises(CourseUpdateError, match="isn't inside a course folder"):
        update(tmp_path)
