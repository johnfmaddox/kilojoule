"""The steps of a :class:`kilojoule.columns.Column`: how slender it is,
which formula that calls for, and the critical load, as the lines of a
``%%kilojoule`` cell with the formula library's formulas
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import _mechanics

if TYPE_CHECKING:
    from .columns import Column
    from .display._steps import Steps


def column_steps(column: Column) -> Steps:
    """The steps of a column's critical load

    :param column: the column
    :returns: the steps
    """
    from . import formulas
    from .display._steps import Steps

    units = column._units
    given = {"A": column._given["A"], "E": column._E}
    lines = []
    two = len(column._cases) > 1
    for axis, (length, ends, factor) in column._cases.items():
        tail = f"_{axis}" if axis else ""
        given[f"I{tail}"], given[f"L{tail}"] = column._given[f"I.{axis}"], length
        where = f"**Bending about the {axis} axis.** " if two else "**How slender the column is.** "
        lines.append(f'"{where}The {"" if two else "least "}radius of gyration of the section, with the effective length of a '
                     f'column with {ends} ends, gives the slenderness ratio:"')
        lines.append(f"r{tail} = kj.formulas.radius_of_gyration(I=I{tail}, A=A).to('{units['r']}')")
        ideal = _mechanics.number(formulas.get("solids.effective_length_factor")(ends=ends), "")
        if _mechanics.number(factor, "") == ideal:
            lines.append(f"K{tail} = kj.formulas.effective_length_factor(ends='{ends}')")
        else:
            given[f"K{tail}"] = factor
        lines.append(f"lambda_{axis or 's'} = kj.formulas.slenderness_ratio(K=K{tail}, L=L{tail}, r=r{tail})")
    tail = f"_{column._governing}" if two else ""
    if two:
        lines.append(f'"The column buckles about the axis with the larger slenderness ratio, the {column._governing} axis."')
    arguments = f"K=K{tail}, L=L{tail}, r=r{tail}"
    if column._S_y is not None:
        given["S_y"] = column._S_y
        lines += ['"**Which formula.** Euler\'s curve and Johnson\'s parabola meet at the slenderness ratio"',
                  "lambda_t = kj.formulas.transition_slenderness(E=E, S_y=S_y)"]
    if column._long:
        why = ("The column is more slender than that, so it is long and Euler\\'s formula gives its critical stress:"
               if column._S_y is not None else "**Critical load.** Euler\\'s formula gives the critical stress of a slender column:")
        lines += [f'"{why}"'.replace("\\'", "'"), f"sigma_cr = kj.formulas.critical_buckling_stress(E=E, {arguments}).to('{units['stress']}')"]
    else:
        lines += ['"The column is less slender than that, so it yields in part before it buckles, and Johnson\'s formula gives its '
                  'critical stress:"', f"sigma_cr = kj.formulas.johnson_column(S_y=S_y, E=E, {arguments}).to('{units['stress']}')"]
    lines += ['"The critical load is that stress over the whole area:"', f"P_cr = (sigma_cr*A).to('{units['P']}')"]
    return Steps("\n".join(lines), given)
