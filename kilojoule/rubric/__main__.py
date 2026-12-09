"""Command line for kilojoule rubrics: ``python -m kilojoule.rubric --help``"""

import argparse
import sys
from pathlib import Path

from . import combine_rubrics, render_rubric, write_rubric


def main(argv=None):
    # rubric text can hold characters (ω, →) a Windows console's code page
    # can't print; show a placeholder rather than fail after the work is done
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(
        prog="python -m kilojoule.rubric",
        description="Write, combine, and render grading rubrics for kilojoule notebooks.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    export = sub.add_parser("export", help="write NOTEBOOK-Rubric.md from a saved notebook")
    export.add_argument("notebook", help="the saved .ipynb")
    export.add_argument("-o", "--output", help="rubric .md to write (default: next to the notebook)")
    export.add_argument("--pdf", action="store_true", help="also render the rubric to PDF")
    export.add_argument("--title", help="problem title (default: the notebook's first heading)")
    export.add_argument("--overwrite", action="store_true",
                        help="replace the .md even if kilojoule didn't write it or it has scores in it")

    render = sub.add_parser("render", help="render a rubric .md to PDF (problem, assignment, or scored copy)")
    render.add_argument("rubric", help="the rubric .md")
    render.add_argument("-o", "--output", help="PDF to write (default: same name as the .md)")
    render.add_argument("--author", help='student name for the header, e.g. "Last, First"')
    render.add_argument("--engine", help="LaTeX engine for pandoc (default: pdflatex)")

    combine = sub.add_parser("combine", help="combine an assignment's problem rubrics into one .md")
    combine.add_argument("manifest", help="assignment rubric .md listing problem rubrics under 'rubrics:'")
    combine.add_argument("-o", "--output", help="combined .md to write (default: MANIFEST-Combined.md)")
    combine.add_argument("--overwrite", action="store_true", help="replace the output even if it has scores in it")

    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            result = write_rubric(args.notebook, output=args.output, pdf=args.pdf,
                                  overwrite=args.overwrite, title=args.title)
            print(result.report())
        elif args.command == "render":
            pdf, warnings = render_rubric(args.rubric, output=args.output, author=args.author, engine=args.engine)
            print(f"Wrote {pdf}")
            for warning in warnings:
                print(f"  - {warning}")
        else:
            manifest = Path(args.manifest)
            output = Path(args.output) if args.output else manifest.with_name(f"{manifest.stem}-Combined.md")
            combine_rubrics(manifest, output=output, overwrite=args.overwrite)
            print(f"Wrote {output}")
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
