"""What's written in the repository is for whoever reads it: the docs and docstrings for kiloJoule's
users, the comments for a developer new to the code. Notes that only make sense to whoever planned a
change (the number of a decision, a feature or a step in a private plan) belong with that plan."""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
#: a decision's number in parentheses or before a colon, a feature's or a step's, or the plan itself
NOTE = re.compile(
    r"\(D\d{1,3}(?:[,;)–-]| and )|[,;] D\d{2,3}\)|# D\d{2,3}\b|\broadmap\b|\bfeature \d+\b|\(step \d+[a-z]?\)|\(guideline \d+\)",
    re.IGNORECASE)
#: "(D2)" and the like are also deuterium, a spreadsheet's cell and an ASTM standard
ALLOWED = re.compile(r"ASTM|deuter|cell|siloxane|D2O", re.IGNORECASE)
TEXT = {".py", ".md", ".rst", ".toml", ".js", ".ts", ".css", ".html", ".lua", ".sty", ".latex", ".tex", ".yml", ".yaml", ".cff"}


def test_no_notes_from_a_private_plan():
    listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True)
    if listed.returncode:
        pytest.skip("not a git checkout")
    found = []
    for name in listed.stdout.decode("utf-8").split("\0"):
        path = ROOT / name
        if path.suffix not in TEXT or path == Path(__file__).resolve() or not path.is_file():
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if len(line) < 2000 and NOTE.search(line) and not ALLOWED.search(line):
                found.append(f"{name}:{number}: {line.strip()[:120]}")
    assert not found, "write these for a reader who hasn't seen the plan:\n" + "\n".join(found)
