"""``python -m kilojoule.assignments``: student versions from the command line"""

import argparse
import sys
from pathlib import Path

from ._run import run_notebook
from ._student import EditedByHandError, NbgraderMetadataError, export_student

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
    args = parser.parse_args(argv)

    notebooks = list(_notebooks(args.notebooks))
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


if __name__ == "__main__":
    sys.exit(main())
