"""Check the formula sets' theory pages and concepts

    python tools/check_theory.py [WORD ...]

Lists what's wrong with the introductions in ``kilojoule/formulas/SET/theory``
and the concepts in ``kilojoule/formulas/concepts``: a link to a file that
isn't there, a ``builds_on`` or ``formulas`` name that nothing answers to, a
concept that isn't written yet, math that GitHub wouldn't draw. With words,
only the problems of the files whose paths have one of them. ``--missing``
also lists the topic pages that have no introduction, and ``--fix-math``
rewrites the math of the files named as ``tools/build_guides.py`` writes it.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_guides  # noqa: E402
from kilojoule.formulas import _docs, _theory  # noqa: E402
from kilojoule.formulas._sphinx import builtin_sets  # noqa: E402


def theory_files():
    """Every theory page: the sets' introductions and the concepts"""
    return sorted([*build_guides.FORMULAS.glob("*/theory/*.md"), *build_guides.FORMULAS.glob("concepts/*.md")])


def math_problems(fix=False, words=()):
    """The files whose math GitHub wouldn't draw as written; with `fix`, rewrite those named by `words`"""
    found = []
    for path in theory_files():
        text = path.read_text(encoding="utf-8")
        wanted = build_guides.github_math(text)
        inline = re.sub(f"{build_guides._CODE}|\\$\\$.*?\\$\\$", "", text, flags=re.S | re.M)
        if re.search(r"\$[^$\n]*\\begin", inline):
            found.append((path, "math with a \\begin has to be $$ math, on lines of its own"))
        if re.search(r"^(> ?\[!\w+\][+-]? +\S.*)\n> *\S", text, re.M):
            found.append((path, "a callout's title needs an empty `>` line after it"))
        if wanted == text:
            continue
        if fix and (not words or any(word in str(path).replace("\\", "/") for word in words)):
            path.write_text(wanted, encoding="utf-8", newline="\n")
        else:
            found.append((path, "its math isn't written as GitHub draws it: run this tool with --fix-math"))
    return found


def main(argv):
    words = [a for a in argv if not a.startswith("--")]
    sets = builtin_sets()
    problems = _docs.theory_problems(sets) + math_problems("--fix-math" in argv, words)
    if "--missing" in argv:
        for formula_set in sets:
            if formula_set.path is None or not len(formula_set):
                continue
            for page in (None, *formula_set.pages):
                name = _theory.INDEX if page is None else f"{page.name}.md"
                path = Path(formula_set.path) / _theory.THEORY / name
                if not path.is_file():
                    problems.append((path, "there's no such introduction yet"))
    shown = 0
    for where, message in problems:
        where = str(where).replace("\\", "/") if where else ""
        if words and not any(word in where for word in words):
            continue
        shown += 1
        print(f"{where.split('/kilojoule/formulas/')[-1]}: {message}")
    print("no problems" if not shown else f"{shown} problem(s)")
    return 1 if shown else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
