"""
    _tube_banks
    ~~~~~~~~~~~
    The charts of the pressure drop across a bank of tubes, in numbers, for
    the formula library's equations to call. Not star-exported: the names
    would clash with a notebook's own.

    Zukauskas (1972) gives the friction factor of a row and the correction
    for the pitches only as curves, in his Figures 63 (tubes in line) and
    64 (staggered). The points here were read from a 300 dpi scan of them:
    each curve was followed pixel by pixel and placed between the printed
    grid lines next to it, since the grid is drawn a little unevenly.
    Straight lines between the points, on the charts' logarithmic scales,
    are within 1.3 % of the curves as traced. Read on one regular scale for
    the whole chart instead, the friction factors would differ by up to 4 %
    below a Reynolds number of 100 in Figure 63, and by less than 3 %
    elsewhere, which is about how well the charts can be read.

    A pitch between two curves is interpolated in the logarithms of the
    friction factor and of the pitch ratio less 1, the gap between tubes
    over their diameter. Of the scales tried, that one on the whole best
    gives back a curve left out from those on either side.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..units import Quantity

#: Figure 63, a square bank in line: longitudinal pitch over diameter -> Reynolds numbers, friction factors
ALIGNED = {
    1.25: ((30, 40, 60, 80, 100, 150, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1500, 2000, 3000, 4000, 6000,
            8000, 1e4, 1.5e4, 2e4, 3e4, 4e4, 6e4, 8e4, 1e5, 1.5e5, 2e5, 3e5, 4e5, 6e5, 1e6, 2e6),
          (5.93, 4.5, 3.01, 2.33, 1.84, 1.27, 0.986, 0.733, 0.605, 0.522, 0.47, 0.443, 0.433, 0.433, 0.441, 0.497,
           0.524, 0.541, 0.534, 0.501, 0.47, 0.446, 0.41, 0.388, 0.359, 0.34, 0.316, 0.298, 0.286, 0.268, 0.261,
           0.258, 0.257, 0.257, 0.258, 0.26)),
    1.5: ((30, 40, 60, 80, 100, 150, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1500, 2000, 3000, 4000, 6000,
           8000, 1e4, 1.5e4, 2e4, 3e4, 4e4, 6e4, 8e4, 1e5, 1.5e5, 2e5, 3e5, 4e5, 6e5, 1e6, 2e6),
          (2.64, 2.01, 1.34, 1.04, 0.841, 0.6, 0.47, 0.355, 0.305, 0.276, 0.258, 0.25, 0.249, 0.252, 0.259, 0.3,
           0.326, 0.346, 0.35, 0.344, 0.335, 0.327, 0.314, 0.304, 0.289, 0.278, 0.263, 0.252, 0.244, 0.235, 0.232,
           0.23, 0.23, 0.23, 0.23, 0.23)),
    2: ((1700, 2000, 3000, 4000, 6000, 8000, 1e4, 1.5e4, 2e4, 3e4, 4e4, 6e4, 8e4, 1e5, 1.5e5, 2e5, 3e5, 4e5, 6e5,
         1e6, 2e6),
          (0.225, 0.225, 0.227, 0.229, 0.23, 0.23, 0.228, 0.22, 0.212, 0.199, 0.19, 0.182, 0.181, 0.181, 0.182,
           0.183, 0.183, 0.183, 0.183, 0.182, 0.182)),
    2.5: ((540, 600, 700, 800, 900, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 1e4, 1.5e4, 2e4, 3e4, 4e4, 6e4, 8e4,
           1e5, 1.5e5, 2e5, 3e5, 4e5, 6e5, 1e6, 2e6),
          (0.198, 0.191, 0.184, 0.18, 0.177, 0.176, 0.177, 0.178, 0.179, 0.18, 0.18, 0.181, 0.18, 0.178, 0.175,
           0.171, 0.168, 0.164, 0.161, 0.16, 0.16, 0.161, 0.161, 0.161, 0.161, 0.16, 0.161)),
}

#: Figure 64, an equilateral staggered bank: transverse pitch over diameter -> Reynolds numbers, friction factors
STAGGERED = {
    1.25: ((10, 15, 20, 30, 40, 60, 80, 100, 150, 200, 300, 400, 600, 800, 1000, 1500, 2000, 3000, 4000, 6000, 8000,
            1e4, 1.5e4, 2e4, 3e4, 4e4, 6e4, 8e4, 1e5, 1.5e5, 2e5, 2.5e5, 3e5, 3.5e5, 4e5, 5e5, 6e5, 8e5, 1e6, 2e6,
            3e6),
          (24.3, 16.3, 12.3, 8.29, 6.25, 4.28, 3.32, 2.76, 1.98, 1.63, 1.3, 1.14, 0.988, 0.897, 0.84, 0.762, 0.718,
           0.67, 0.632, 0.573, 0.532, 0.508, 0.449, 0.412, 0.37, 0.343, 0.306, 0.286, 0.268, 0.239, 0.224, 0.221,
           0.221, 0.222, 0.222, 0.222, 0.222, 0.222, 0.223, 0.223, 0.225)),
    1.5: ((10, 15, 20, 30, 40, 60, 80, 100, 150, 200, 300, 400, 600, 800, 1000, 1500, 2000, 3000, 4000, 6000, 8000,
           1e4, 1.5e4, 2e4, 3e4, 4e4, 6e4, 8e4, 1e5, 1.5e5, 2e5, 2.5e5, 3e5, 3.5e5, 4e5, 5e5, 6e5, 8e5, 1e6, 2e6,
           3e6),
          (9.45, 6.36, 4.95, 3.54, 2.78, 2, 1.67, 1.48, 1.2, 1.05, 0.877, 0.786, 0.691, 0.637, 0.605, 0.56, 0.535,
           0.502, 0.479, 0.443, 0.414, 0.398, 0.357, 0.33, 0.296, 0.274, 0.243, 0.224, 0.209, 0.185, 0.171, 0.17,
           0.177, 0.187, 0.195, 0.201, 0.202, 0.202, 0.202, 0.203, 0.203)),
    2: ((105, 150, 200, 300, 400, 600, 800, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 1e4, 1.5e4, 2e4, 3e4, 4e4,
         6e4, 8e4, 1e5, 1.5e5, 2e5, 2.5e5, 3e5, 3.5e5, 4e5, 5e5, 6e5, 8e5, 1e6, 2e6, 3e6),
          (1.06, 0.883, 0.777, 0.662, 0.6, 0.54, 0.506, 0.485, 0.455, 0.439, 0.417, 0.407, 0.395, 0.367, 0.35,
           0.313, 0.289, 0.26, 0.241, 0.214, 0.199, 0.186, 0.165, 0.153, 0.151, 0.159, 0.17, 0.179, 0.186, 0.188,
           0.189, 0.19, 0.192, 0.192)),
    2.5: ((110, 150, 200, 300, 400, 600, 800, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 1e4, 1.5e4, 2e4, 3e4, 4e4,
           6e4, 8e4, 1e5, 1.5e5, 2e5, 2.5e5, 3e5, 3.5e5, 4e5, 5e5, 6e5, 8e5, 1e6, 2e6, 3e6),
          (0.819, 0.723, 0.646, 0.562, 0.513, 0.465, 0.439, 0.423, 0.402, 0.391, 0.371, 0.364, 0.349, 0.331, 0.319,
           0.287, 0.266, 0.24, 0.222, 0.197, 0.182, 0.169, 0.15, 0.138, 0.137, 0.143, 0.151, 0.16, 0.174, 0.179,
           0.182, 0.182, 0.182, 0.182)),
}

#: the inset of Figure 64: Reynolds number -> transverse over longitudinal pitch, correction factor. It's 1 for
#: equilateral triangles, where the ratio is 2/3**0.5
CORRECTION = {
    100: ((0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.1547, 1.3, 1.5, 1.75, 2, 2.5, 3, 3.3),
          (1, 1.001, 1, 0.999, 0.998, 0.999, 1, 1.061, 1.148, 1.246, 1.329, 1.471, 1.588, 1.649)),
    1000: ((0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.1547, 1.3, 1.5, 1.75, 2, 2.5, 3, 3.3),
          (1.022, 1.006, 1, 0.998, 0.999, 0.999, 1, 1.034, 1.077, 1.123, 1.164, 1.236, 1.295, 1.326)),
    1e4: ((0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.1547, 1.3, 1.5, 1.75, 2, 2.5, 3, 3.3),
          (1.166, 1.114, 1.076, 1.049, 1.029, 1.016, 1, 1.007, 1.016, 1.028, 1.042, 1.07, 1.098, 1.115)),
    1e5: ((0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.1547, 1.3, 1.5, 1.75, 2, 2.5, 3, 3.3),
          (1.402, 1.315, 1.242, 1.178, 1.121, 1.073, 1, 0.967, 0.948, 0.937, 0.933, 0.933, 0.937, 0.939)),
}

#: how far past the first and last curves' pitches the end curve is used, for pitches that are rounded
MARGIN = 0.011


def _plain(x):
    """`x` as a float array: a quantity's magnitude once dimensionless"""
    if hasattr(x, "magnitude") and hasattr(x, "to"):
        x = x.to("").magnitude
    return np.asarray(x, dtype=float)


def _over_arrays(function, *arguments):
    values = np.broadcast_arrays(*(_plain(argument) for argument in arguments))
    out = np.vectorize(function, otypes=[float])(*values)
    return out.item() if out.ndim == 0 else out


def _friction(curves, Re, pitch):
    """The friction factor at a pitch ratio, from the curves drawn at this Reynolds number"""
    drawn = [p for p, (x, _) in curves.items() if x[0] <= Re <= x[-1]]
    if not drawn or not drawn[0] - MARGIN <= pitch <= drawn[-1] + MARGIN:
        return float("nan")
    logs = [np.interp(np.log(Re), np.log(curves[p][0]), np.log(curves[p][1])) for p in drawn]
    gap = min(max(pitch, drawn[0]), drawn[-1]) - 1
    return float(np.exp(np.interp(np.log(gap), np.log(np.array(drawn) - 1), logs)))


def aligned_bank_friction(Re: Quantity | float | np.ndarray,
                          pitch: Quantity | float | np.ndarray) -> float | np.ndarray:
    """Friction factor of a row of a square bank of tubes in line, from
    the Reynolds number at the largest velocity and the longitudinal pitch
    over the diameter; ``nan`` where the chart has no curve"""
    return _over_arrays(lambda R, p: _friction(ALIGNED, R, p), Re, pitch)


def staggered_bank_friction(Re: Quantity | float | np.ndarray,
                            pitch: Quantity | float | np.ndarray) -> float | np.ndarray:
    """Friction factor of a row of a bank of tubes staggered in
    equilateral triangles, from the Reynolds number at the largest velocity
    and the transverse pitch over the diameter; ``nan`` where the chart has
    no curve"""
    return _over_arrays(lambda R, p: _friction(STAGGERED, R, p), Re, pitch)


def _correction(Re, ratio):
    first, last = CORRECTION[100][0][0], CORRECTION[100][0][-1]
    if not Re >= 100 or not first - MARGIN <= ratio <= last + MARGIN:
        return float("nan")
    at = [np.interp(np.log(ratio), np.log(x), chi) for x, chi in CORRECTION.values()]
    return float(np.interp(np.log10(Re), np.log10(list(CORRECTION)), at))


def staggered_bank_correction(Re: Quantity | float | np.ndarray,
                              ratio: Quantity | float | np.ndarray) -> float | np.ndarray:
    """Correction of a staggered bank's friction factor for pitches that
    aren't equilateral, from the Reynolds number at the largest velocity and
    the transverse pitch over the longitudinal one; between the chart's
    Reynolds numbers it's interpolated in their logarithm. ``nan`` where the
    chart has no curve"""
    return _over_arrays(_correction, Re, ratio)


#: the functions, by the names the formula grammar knows them by
FUNCTIONS = {
    "aligned_bank_friction": aligned_bank_friction,
    "staggered_bank_friction": staggered_bank_friction,
    "staggered_bank_correction": staggered_bank_correction,
}


def _written(table):
    """A table as the lines of Python that define it, for copied code"""
    return "{\n" + "".join(f"    {key}: ({x},\n        {y}),\n" for key, (x, y) in table.items()) + "}"


_COPIED_FRICTION = """import numpy as _np

# read from Figure {figure} of Zukauskas (1972): pitch ratio -> Reynolds numbers, friction factors
_{name} = {table}


def {name}(Re, pitch):
    drawn = [p for p, (x, _) in _{name}.items() if x[0] <= Re <= x[-1]]
    if not drawn or not drawn[0] - {margin} <= pitch <= drawn[-1] + {margin}:
        return float("nan")
    logs = [_np.interp(_np.log(Re), _np.log(_{name}[p][0]), _np.log(_{name}[p][1])) for p in drawn]
    gap = min(max(pitch, drawn[0]), drawn[-1]) - 1
    return float(_np.exp(_np.interp(_np.log(gap), _np.log(_np.array(drawn) - 1), logs)))

"""

#: what code copied from a formula needs in place of each function: its points and the interpolation
CODES = {
    "aligned_bank_friction": _COPIED_FRICTION.format(
        figure=63, name="aligned_bank_friction", table=_written(ALIGNED), margin=MARGIN),
    "staggered_bank_friction": _COPIED_FRICTION.format(
        figure=64, name="staggered_bank_friction", table=_written(STAGGERED), margin=MARGIN),
    "staggered_bank_correction": f"""import numpy as _np

# read from the inset of Figure 64 of Zukauskas (1972): Reynolds number -> S_T/S_L, correction factors
_staggered_bank_correction = {_written(CORRECTION)}


def staggered_bank_correction(Re, ratio):
    curves = _staggered_bank_correction
    if not Re >= 100 or not curves[100][0][0] - {MARGIN} <= ratio <= curves[100][0][-1] + {MARGIN}:
        return float("nan")
    at = [_np.interp(_np.log(ratio), _np.log(x), chi) for x, chi in curves.values()]
    return float(_np.interp(_np.log10(Re), _np.log10(list(curves)), at))

""",
}
