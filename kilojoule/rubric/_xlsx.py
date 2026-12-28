"""Score sheets as formatted Excel workbooks

Needs the ``openpyxl`` package (``pip install kilojoule[grading]``).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._scores import Row

SHEET_NAME = "Scores"
CREATOR = "kilojoule.write_score_sheet"

# column widths, in characters
_ID_WIDTH, _POINTS_WIDTH, _ITEM_WIDTH, _STUDENT_WIDTH = 10, 7, 80, 6
# white cells are for entries; shaded cells are not
_DARK, _BAND, _SHADE, _GRID = "1F4E79", "BDD7EE", "F2F2F2", "BFBFBF"


def _openpyxl():
    try:
        import openpyxl
    except ImportError as err:
        raise ImportError(
            "Score sheets need the openpyxl package: pip install openpyxl "
            "(or pip install kilojoule[grading])"
        ) from err
    return openpyxl


def check_suffix(path: str | Path) -> Path:
    path = Path(path)
    if path.suffix.lower() != ".xlsx":
        raise ValueError(f"{path.name}: a score sheet is an Excel workbook, so its name should end in .xlsx")
    return path


def _number(value):
    return int(value) if float(value).is_integer() else float(value)


def _font(size=11, **style):
    from openpyxl.styles import Font

    return Font(name="Calibri", size=size, **style)


def _style(kind):
    """(font of the id/points/item cells, their fill, fill of the student
    cells, whether entries are bold, indent of the item text) for a kind of
    row"""
    return {
        "problem": (_font(12, bold=True, color="FFFFFF"), _DARK, None, True, 0),
        # under the problem's title: its mistake codes
        "codes": (_font(10, italic=True, color="595959"), _SHADE, None, False, 0),
        "part": (_font(bold=True), _BAND, None, True, 0),
        "item": (_font(), None, None, False, 1),
        # the lines of an item's text after its first: nothing to enter
        "detail": (_font(10, italic=True, color="595959"), None, _SHADE, False, 2),
    }[kind]


def _kind(row):
    if row.kind == "codes":
        return "codes"
    return ("problem", "part", "item")[row.id.count(".")]


def write_sheet(path: str | Path, rows: list[Row], students: list[str]) -> None:
    """Write a blank score sheet for `rows` (from ``score_rows``) and
    `students` to `path` (``.xlsx``)"""
    openpyxl = _openpyxl()
    from openpyxl.styles import Alignment, Border, PatternFill, Side
    from openpyxl.utils import get_column_letter

    def fill(color):
        return PatternFill("solid", start_color=color, end_color=color) if color else PatternFill()

    thin = Side(style="thin", color=_GRID)
    wb = openpyxl.Workbook()
    wb.properties.creator = CREATOR
    ws = wb.active
    ws.title = SHEET_NAME
    first_student = 4

    # header: student names turned to read upward, so the columns stay narrow
    ws.append(["id", "points", "item", *students])
    for cell in ws[1]:
        cell.font = _font(bold=True)
        cell.border = Border(bottom=Side(style="medium"))
        cell.alignment = Alignment(vertical="bottom", horizontal="center" if cell.column > 3 else "left",
                                   text_rotation=90 if cell.column >= first_student else 0)

    # each row, then a row for each further line of its text
    lines = []  # (kind, id, points, text, last line of its group)
    for row in rows:
        kind = _kind(row)
        points = None if row.points is None else _number(row.points)
        lines.append((kind, row.id, points, row.label, not row.details))
        for k, detail in enumerate(row.details, start=1):
            lines.append(("detail", None, None, detail, k == len(row.details)))

    for r, (kind, row_id, points, text, group_end) in enumerate(lines, start=2):
        font, label_fill, entry_fill, entry_bold, indent = _style(kind)
        ws.append([row_id, points, text])
        # the id/points/item cells of an item and its detail lines read as one block
        label_border = Border(left=thin, right=thin, bottom=thin if group_end else None)
        for c in range(1, first_student):
            cell = ws.cell(row=r, column=c)
            cell.font = _font(color="7F7F7F") if c == 1 and kind in ("item", "codes") else font
            cell.fill = fill(label_fill)
            cell.border = label_border
            cell.alignment = Alignment(
                vertical="top", wrap_text=c == 3, indent=indent if c == 3 else 0,
                horizontal="center" if c == 2 else "left",
            )
        for c in range(first_student, first_student + len(students)):
            cell = ws.cell(row=r, column=c)
            cell.fill = fill(entry_fill)
            if entry_bold:  # a problem's or part's score, standing for everything under it
                cell.font = _font(bold=True)
            cell.border = Border(left=thin, right=thin, top=thin, bottom=thin)
            cell.alignment = Alignment(horizontal="center", vertical="top")

    for c, width in ((1, _ID_WIDTH), (2, _POINTS_WIDTH), (3, _ITEM_WIDTH)):
        ws.column_dimensions[get_column_letter(c)].width = width
    for c in range(first_student, first_student + len(students)):
        ws.column_dimensions[get_column_letter(c)].width = _STUDENT_WIDTH
    ws.freeze_panes = ws.cell(row=2, column=first_student)  # keep the items and names in view
    # no row heights: Excel fits each row to its wrapped text and turned names when it opens the file

    try:
        wb.save(path)
    except PermissionError as err:
        raise PermissionError(f"Can't write {Path(path).name}. If it's open in Excel, close it first.") from err


def add_students(path: str | Path, students: list[str]) -> None:
    """Add a blank column for each of `students` at the right of a score
    sheet, leaving what's in it as it is"""
    from copy import copy

    openpyxl = _openpyxl()
    from openpyxl.styles import PatternFill
    from openpyxl.utils import get_column_letter

    wb = openpyxl.load_workbook(path)
    ws = wb[SHEET_NAME] if SHEET_NAME in wb.sheetnames else wb.active
    model = 4  # the first student's column
    column = max((c.column for c in ws[1] if c.value not in (None, "")), default=model - 1)
    for n, student in enumerate(students, start=column + 1):
        for r in range(1, ws.max_row + 1):
            source, cell = ws.cell(row=r, column=model), ws.cell(row=r, column=n)
            cell._style = copy(source._style)
            if r > 1:  # not a score's own color
                row_id = str(ws.cell(row=r, column=1).value or "")
                kind = ("codes" if row_id.endswith(" codes") else ("problem", "part", "item")[row_id.count(".")]
                        if row_id else "detail")
                color = _style(kind)[2]
                cell.fill = PatternFill("solid", start_color=color, end_color=color) if color else PatternFill()
        ws.cell(row=1, column=n, value=student)
        ws.column_dimensions[get_column_letter(n)].width = _STUDENT_WIDTH
    try:
        wb.save(path)
    except PermissionError as err:
        raise PermissionError(f"Can't write {Path(path).name}. If it's open in Excel, close it first.") from err


def _text(value):
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def read_table(path: Path) -> list[list[str]]:
    """The score sheet's cells as text, a list per row (as last saved)"""
    openpyxl = _openpyxl()
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb[SHEET_NAME] if SHEET_NAME in wb.sheetnames else wb.active
    return [[_text(v) for v in row] for row in ws.iter_rows(values_only=True)]
