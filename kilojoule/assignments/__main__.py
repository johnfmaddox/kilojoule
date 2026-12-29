"""``kilojoule assignments``: student versions, worksheets,
assignment builds and sorting scans from the command line"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ._assignment import build_assignment
from ._layout import generated_by_layout
from ._problem import build_problem
from ._relayout import move_into_layout
from ._run import run_notebook
from ._scan import _scan_files, sort_scans
from ._student import EditedByHandError, NbgraderMetadataError, export_student
from ._worksheet import export_worksheet

#: folders whose notebooks are never solutions
_SKIP = {"student", ".ipynb_checkpoints"}


def _notebooks(paths):
    """The solution notebooks among `paths`, a folder standing for every
    notebook under it outside ``student`` folders, less the notebooks
    ``build`` wrote in a problem folder's ``Student`` and ``Solution``"""
    for path in paths:
        if path.is_dir():
            for nb in sorted(path.rglob("*.ipynb")):
                if not _SKIP & set(nb.relative_to(path).parts[:-1]) and not generated_by_layout(nb):
                    yield nb
        else:
            yield path


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(
        prog="kilojoule assignments",
        description="Make what students get from solution notebooks.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    student = commands.add_parser(
        "student", help="write the student version of each notebook (to a student folder beside it)")
    student.add_argument("notebooks", nargs="+", type=Path, metavar="NOTEBOOK",
                         help="a solution notebook, or a folder of them")
    student.add_argument("-o", "--output", type=Path,
                         help="where to write it: a .ipynb path or a folder (one notebook only)")
    student.add_argument("--overwrite", action="store_true",
                         help="replace a student version this didn't write, or one edited since")
    student.add_argument("--include", action="append", default=[], metavar="FILE",
                         help="another file to copy beside it, relative to the notebook (repeatable)")
    student.add_argument("--checks", choices=["find", "none"], default="none",
                         help="find: add a locked cell checking each part's answers against .solution_hashes "
                              "(default: none; a build adds them unless its checks are none)")
    student.add_argument("--dry-run", action="store_true", help="report what would be kept, write nothing")
    student.add_argument("--run", action="store_true",
                         help="run each student version from the top and report the errors")
    student.add_argument("-q", "--quiet", action="store_true", help="list only warnings and errors")
    worksheet = commands.add_parser(
        "worksheet", help="write the worksheet of each notebook: <name>-Worksheet.tex, .pdf and .json")
    worksheet.add_argument("notebooks", nargs="+", type=Path, metavar="NOTEBOOK",
                           help="a solution notebook, or a folder of them")
    worksheet.add_argument("-o", "--output", type=Path, help="the folder to write in (default: the notebook's)")
    worksheet.add_argument("--no-pdf", action="store_true", help="write the .tex and the page map only")
    worksheet.add_argument("--profile", help="the profile whose worksheet style to use "
                                             "(default: the one the notebook's setup() names)")
    worksheet.add_argument("--style", help="a LaTeX package to load first, such as engrpaper")
    worksheet.add_argument("--engine", help="the LaTeX engine (default: xelatex, lualatex or pdflatex)")
    worksheet.add_argument("--no-codes", action="store_true", help="leave out the pages' QR codes")
    worksheet.add_argument("--extra", type=int, default=0, metavar="N", help="add N extra-work sheets at the end")
    build = commands.add_parser(
        "build", help="build a problem folder from its <name>.ipynb (Student/: the student version, "
                      "worksheet and Markdown; Solution/: the solution handed out with its exports; Instructor/: "
                      "the rubric, the answers and the Markdown), or an assignment from its "
                      "file (the student versions, the rubrics, the worksheet with a cover page and its page "
                      "map, and the assignment's rubric)")
    build.add_argument("manifest", type=Path, metavar="PROBLEM_OR_ASSIGNMENT",
                       help="a problem folder, or the assignment file (.md) listing its notebooks under "
                            "'problems:'")
    build.add_argument("--no-pdf", action="store_true",
                       help="write the .tex, the page map and the Markdown only")
    build.add_argument("--overwrite", action="store_true",
                       help="replace student versions edited by hand, and rubrics with scores typed in")
    build.add_argument("--run", action="store_true", help="run each student version and report its errors")
    build.add_argument("--profile", help="the profile whose worksheet style to use")
    build.add_argument("--style", help="a LaTeX package to load first, such as engrpaper")
    build.add_argument("--engine", help="the LaTeX engine (default: xelatex, lualatex or pdflatex)")
    build.add_argument("--no-codes", action="store_true", help="leave out the pages' QR codes")
    build.add_argument("--extra", type=int, metavar="N",
                       help="add N extra-work sheets before the appendix (default: the file's extra:)")
    build.add_argument("--copies", type=int, metavar="N",
                       help="write N numbered copies to print, <name>-Copies.pdf (default: the file's copies:)")
    build.add_argument("--roster", type=Path, metavar="FILE",
                       help="a copy for each name in FILE (one a line, or a CSV), with the name on its cover; "
                            "the copies and the list of numbers and names are written beside FILE")
    build.add_argument("--versions", metavar="N",
                       help="an assignment: deal N versions of its problems to the numbered copies, or the "
                            "versions listed (A,C,D), or unique for a different exam on every copy (default: the "
                            "file's versions:)")
    build.add_argument("--handouts", action=argparse.BooleanOptionalAction, default=None,
                       help="an assignment: write a folder for each copy, <name>-Handouts/: its pages and its "
                            "notebooks (default: the file's handouts:, else only with versions: unique)")
    build.add_argument("--execute", action="store_true",
                       help="a problem: run its source first, in place, and save it")
    build.add_argument("--no-exports", action="store_true",
                       help="a problem: don't export the solution handed out to PDF and HTML")
    build.add_argument("--export-style", metavar="STYLE",
                       help="a problem: how the solution's PDF and HTML look: current (as the notebook does), report "
                            "(in black) or publication (in black, with no boxes) (default: what the notebook says)")
    build.add_argument("--version", metavar="LETTER",
                       help="a problem: build version LETTER (B, C ...) of it, its varied givens drawn, in "
                            "Versions/LETTER/")
    build.add_argument("--checks", choices=("find", "none"),
                       help="what students can check: the hashes of the answers they're asked for (find), or "
                            "none, for an exam (default: an assignment file's checks:, else none for numbered copies "
                            "and for a problem whose problem.toml says only kind = [\"exam\"], and find otherwise)")
    layout = commands.add_parser(
        "layout", help="move a notebook into a problem folder's layout: <name>.ipynb at the folder's top with "
                       "its files, the generated files removed (then build it); or a folder with its source in "
                       "Solution/<name>-Solution.ipynb")
    layout.add_argument("notebook", type=Path, metavar="NOTEBOOK",
                        help="the notebook, or a problem folder with its source in Solution/")
    layout.add_argument("--folder", type=Path,
                        help="the problem's folder (default: the notebook's, or its parent's for a Jupyter folder)")
    layout.add_argument("--name", help="the problem's name (default: the notebook's)")
    layout.add_argument("--dry-run", action="store_true", help="report what would move, change nothing")
    scan = commands.add_parser(
        "scan", help="sort scanned worksheets by their QR codes: one PDF per student, its pages in the "
                     "worksheet's order and labeled as its pages are")
    scan.add_argument("scans", nargs="+", type=Path, metavar="SCAN",
                      help="a scanned PDF, or a folder of them")
    scan.add_argument("-m", "--map", action="append", required=True, type=Path, dest="maps", metavar="MAP",
                      help="a worksheet's page map (-Worksheet.json), a student version, or a folder of maps "
                           "(repeatable)")
    scan.add_argument("-o", "--output", type=Path, help="the folder to write in (default: sorted, beside the scans)")
    scan.add_argument("--stack", action="store_true",
                      help="each scan is several students' worksheets, each student's pages together")
    scan.add_argument("--dpi", type=int, default=200, help="the resolution to read the codes at (default 200)")
    scan.add_argument("--dry-run", action="store_true", help="report how the pages would be sorted, write nothing")
    args = parser.parse_args(argv)

    if args.command == "layout":
        try:
            result = move_into_layout(args.notebook, folder=args.folder, name=args.name, write=not args.dry_run)
        except (ValueError, OSError) as e:
            print(f"{args.notebook}: not moved: {e}")
            return 1
        print(result.report())
        return 0
    if args.command == "scan":
        try:
            result = sort_scans(_scan_files(args.scans), args.maps, output=args.output, stack=args.stack,
                                dpi=args.dpi, write=not args.dry_run)
        except (ImportError, RuntimeError, ValueError, OSError) as e:
            print(f"not sorted: {e}")
            return 1
        print(result.report())
        return 0
    if args.command == "build" and args.manifest.suffix.lower() != ".md":
        try:
            result = build_problem(args.manifest, pdf=not args.no_pdf, exports=not args.no_exports,
                                   run=args.run, execute=args.execute, overwrite=args.overwrite,
                                   profile=args.profile, style=args.style, engine=args.engine,
                                   codes=not args.no_codes, extra=args.extra or 0, checks=args.checks,
                                   version=args.version, export_style=args.export_style)
        except (NbgraderMetadataError, EditedByHandError, RuntimeError, ValueError, OSError) as e:
            print(f"{args.manifest}: not built: {e}")
            return 1
        print(result.report())
        return 1 if any(not e.expected for e in result.run_errors) else 0
    if args.command == "build":
        if args.version:
            print(f"{args.manifest}: --version goes with a problem folder; for an assignment, --versions says how "
                  "many to deal, and version: C on a problem gives that one to everybody")
            return 2
        try:
            result = build_assignment(args.manifest, pdf=not args.no_pdf, overwrite=args.overwrite, run=args.run,
                                      profile=args.profile, style=args.style, engine=args.engine,
                                      codes=False if args.no_codes else None, extra=args.extra,
                                      copies=args.copies, roster=args.roster, checks=args.checks,
                                      versions=args.versions.split(",") if args.versions and "," in args.versions
                                      else args.versions, handouts=args.handouts)
        except (RuntimeError, ValueError, OSError) as e:
            print(f"{args.manifest}: not built: {e}")
            return 1
        print(result.report())
        return 0
    notebooks = list(_notebooks(args.notebooks))
    if args.command == "worksheet":
        return _worksheets(notebooks, args)
    if args.output and len(notebooks) > 1:
        parser.error("--output works with one notebook")
    failed = 0
    for nb in notebooks:
        try:
            result = export_student(nb, output=args.output, overwrite=args.overwrite,
                                    include=args.include, write=not args.dry_run, checks=args.checks)
        except (NbgraderMetadataError, EditedByHandError, ValueError, OSError) as e:
            print(f"{nb}: not written: {e}")
            failed += 1
            continue
        if args.quiet:
            print(f"{nb.name} -> {result.path}")
            for w in result.warnings:
                print(f"  warning: {w}")
        else:
            print(result.report())
        if args.run and result.written:
            errors = run_notebook(result.path)
            for error in errors:
                print(f"  run: {error}")
            if not errors:
                print("  run: no errors")
            failed += any(not e.expected for e in errors)
    return 1 if failed else 0


def _worksheets(notebooks, args) -> int:
    failed = 0
    for nb in notebooks:
        try:
            result = export_worksheet(nb, output=args.output, pdf=not args.no_pdf, profile=args.profile,
                                      style=args.style, engine=args.engine, codes=not args.no_codes,
                                      extra=args.extra)
        except (NbgraderMetadataError, RuntimeError, ValueError, OSError) as e:
            print(f"{nb}: not written: {e}")
            failed += 1
            continue
        print(result.report())
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
