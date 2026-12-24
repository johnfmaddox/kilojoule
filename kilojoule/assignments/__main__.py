"""``python -m kilojoule.assignments``: student versions, worksheets and
assignment builds from the command line"""

import argparse
import sys
from pathlib import Path

from ._assignment import build_assignment
from ._run import run_notebook
from ._student import EditedByHandError, NbgraderMetadataError, export_student
from ._worksheet import export_worksheet

#: folders whose notebooks are never solutions
_SKIP = {"student", ".ipynb_checkpoints"}


def _notebooks(paths):
    """The solution notebooks among `paths`, a folder standing for every
    notebook under it outside ``student`` folders"""
    for path in paths:
        if path.is_dir():
            for nb in sorted(path.rglob("*.ipynb")):
                if not _SKIP & set(nb.relative_to(path).parts[:-1]):
                    yield nb
        else:
            yield path


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(
        prog="python -m kilojoule.assignments",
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
        "build", help="build an assignment from its file: the student versions, the rubrics, the worksheet "
                      "with a cover page and its page map, and the assignment's rubric")
    build.add_argument("manifest", type=Path, metavar="ASSIGNMENT",
                       help="the assignment file (.md) listing its notebooks under 'problems:'")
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
    args = parser.parse_args(argv)

    if args.command == "build":
        try:
            result = build_assignment(args.manifest, pdf=not args.no_pdf, overwrite=args.overwrite, run=args.run,
                                      profile=args.profile, style=args.style, engine=args.engine,
                                      codes=False if args.no_codes else None, extra=args.extra)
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
                                    include=args.include, write=not args.dry_run)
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
