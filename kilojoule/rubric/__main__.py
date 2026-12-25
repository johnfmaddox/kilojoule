"""Command line for kilojoule rubrics: ``python -m kilojoule.rubric --help``"""

import argparse
import sys
from pathlib import Path

from . import combine_rubrics, fill_rubrics, link_scores, read_covers, render_rubric, write_rubric, write_score_sheet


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
    combine.add_argument("manifest", help="assignment file (.md) listing its problems under 'problems:'")
    combine.add_argument("-o", "--output", help="combined .md to write (default: MANIFEST-Combined.md)")
    combine.add_argument("--overwrite", action="store_true", help="replace the output even if it has scores in it")
    combine.add_argument("--author", help='student name for the header, e.g. "Last, First"')

    sheet = sub.add_parser("sheet", help="write a blank score sheet (.xlsx): rubric items by students")
    sheet.add_argument("rubric", help="problem or assignment rubric .md")
    sheet.add_argument("--students", required=True,
                       help="text file with one student name per line, or a numbered exam's covers.csv "
                            "(its copy numbers, for grading without names)")
    sheet.add_argument("-o", "--output", required=True, help="score sheet .xlsx to write")
    sheet.add_argument("--codes", help="also start a mistake-codes .csv here")
    sheet.add_argument("--key", help="also render the rubric with each row's id to this PDF")
    sheet.add_argument("--overwrite", action="store_true", help="replace the sheet even if it has scores in it")

    fill = sub.add_parser("fill", help="write each student's scored rubric from a score sheet")
    fill.add_argument("rubric", help="the rubric the score sheet was made from")
    fill.add_argument("scores", help="the score sheet .xlsx")
    fill.add_argument("-o", "--output", required=True, help='rubric to write per student, e.g. "Graded/{student}.md"')
    fill.add_argument("--codes", help="mistake-codes .csv")
    fill.add_argument("--pdf", action="store_true", help="also render each rubric to PDF")
    fill.add_argument("--totals", help="also write each student's problem scores and total to this .csv")
    fill.add_argument("--overwrite", action="store_true", help="replace rubrics fill didn't write")

    link = sub.add_parser("link", help="after grading numbered copies, join their numbers to the names")
    link.add_argument("covers", help="covers.csv (from sorting the scans) with the names typed in")
    link.add_argument("--totals", help="the totals .csv fill wrote, by copy number")
    link.add_argument("-o", "--output", help="the totals .csv to write, by name")
    link.add_argument("--file", action="append", default=[], metavar="FROM=TO",
                      help='copy each copy\'s file to one named for the student, e.g. '
                           '"Return/{student}.pdf=Return_Named/{name}.pdf" (repeatable)')
    link.add_argument("--covers-pdf", help="covers.pdf: put each student's cover first in their linked PDFs")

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
        elif args.command == "sheet":
            if Path(args.students).suffix.lower() == ".csv":
                students = list(read_covers(args.students, require_names=False))
            else:
                students = [line.strip() for line in
                            Path(args.students).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
            rows = write_score_sheet(args.rubric, students, args.output, codes=args.codes,
                                     key=args.key, overwrite=args.overwrite)
            print(f"Wrote {args.output}: {len(rows)} rows for {len(students)} students")
        elif args.command == "fill":
            result = fill_rubrics(args.rubric, args.scores, args.output, codes=args.codes, pdf=args.pdf,
                                  totals=args.totals, overwrite=args.overwrite)
            print(result.report())
        elif args.command == "link":
            files = {}
            for item in args.file:
                source, sep, target = item.partition("=")
                if not sep:
                    raise ValueError(f"--file {item}: give FROM=TO")
                files[source] = target
            result = link_scores(args.covers, totals=args.totals, output=args.output, files=files,
                                 covers_pdf=args.covers_pdf)
            print(result.report())
        else:
            manifest = Path(args.manifest)
            output = Path(args.output) if args.output else manifest.with_name(f"{manifest.stem}-Combined.md")
            combine_rubrics(manifest, output=output, overwrite=args.overwrite, author=args.author)
            print(f"Wrote {output}")
    except (FileExistsError, FileNotFoundError, ImportError, PermissionError, RuntimeError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
