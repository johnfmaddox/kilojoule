"""
    symbols
    ~~~~~~~
    The names written in calculations, for a notebook's second line
    (D56)::

        import kilojoule as kj
        from kilojoule.symbols import *
        kj.setup("thermo", units="kSI", T="degC")

    ``from kilojoule.symbols import *`` gives:

    - the math functions and constants: ``pi``, ``e``, ``sqrt``, ``exp``,
      ``log``, ``ln``, ``log10``, the trigonometric and hyperbolic
      functions with ``sec``, ``csc`` and ``cot``, and the special
      functions: Bessel ``I_0``, ``I_1``, ``I_2``, ``K_0``, ``K_1``,
      ``J_0``, ``J_1``, ``Y_0``, ``Y_1``; ``erf``, ``erfc``, ``erfinv``,
      ``ierfc``; ``Gamma`` (``gamma`` is the heat capacity ratio);
      ``exp1``, the exponential integral $E_1$; and
      ``blackbody_fraction``, the fraction of a blackbody's emission
      below a wavelength, a function of λT
    - ``Quantity``, its short name ``qty`` (D61), ``Unknown``, and
      ``cancel``, a term struck through and left out (D176)
    - every table column, whatever the preset: the ``states`` columns
      (``T``, ``p``, ``h``, ...), the ``processes`` columns (``q``, ``w``,
      ``Q``, ``W``, ``Qdot``, ``Wdot``) and their ``Delta_`` columns (D60)

    Each is the same object as ``kj.<name>``, so a notebook that reuses a
    name rebinds only its own. ``from kilojoule import *`` gives the same
    minus the columns. Everything else is reached as ``kj.<name>``
    (``kj.setup``, ``kj.states``, ``kj.Summary()``, ``kj.realfluid``).

    Names are written out, not generated, so editors (Pylance) see each
    one; tests check the lists against :mod:`kilojoule._setup`.
"""

from kilojoule import _math
from kilojoule._math import *
from kilojoule import Quantity, qty, Unknown, cancel

# the states columns (kilojoule._setup.COLUMNS)
from kilojoule import (
    T, p, v, u, h, s, x, phase, m, mdot, Vol, Vdot, Vel, X, Xdot, phi, psi, y, mf, M, N, R,
    c_v, c_p, gamma, m_a, m_w, mdot_a, mdot_w, k, T_wb, T_dp, p_w, rel_hum, omega,
    density, volume, p_i, h_molar, s_molar, g_molar,
)

# the processes columns (kilojoule._setup.PROCESS_COLUMNS) and the change
# over a process in each states column (DIFFERENCE_COLUMNS, D60)
from kilojoule import (
    q, w, Q, W, Qdot, Wdot,
    Delta_T, Delta_p, Delta_v, Delta_u, Delta_h, Delta_s, Delta_m, Delta_mdot, Delta_Vol,
    Delta_Vdot, Delta_Vel, Delta_X, Delta_Xdot, Delta_phi, Delta_psi, Delta_N, Delta_m_a,
    Delta_m_w, Delta_mdot_a, Delta_mdot_w, Delta_k, Delta_T_wb, Delta_T_dp, Delta_p_w,
    Delta_omega, Delta_density, Delta_volume, Delta_h_molar, Delta_s_molar,
    Delta_g_molar, Delta_g,
    # flow-weighted, over a process's streams (FLOW_COLUMNS, D65)
    Delta_U, Delta_H, Delta_S, Delta_G, Delta_Udot, Delta_Hdot, Delta_Sdot, Delta_Gdot,
    H_in, H_out, Hdot_in, Hdot_out,
)

__all__ = [
    "Quantity", "qty", "Unknown", "cancel",
    # states columns
    "T", "p", "v", "u", "h", "s", "x", "phase", "m", "mdot", "Vol", "Vdot", "Vel", "X", "Xdot",
    "phi", "psi", "y", "mf", "M", "N", "R", "c_v", "c_p", "gamma", "m_a", "m_w",
    "mdot_a", "mdot_w", "k", "T_wb", "T_dp", "p_w", "rel_hum", "omega", "density", "volume",
    "p_i", "h_molar", "s_molar", "g_molar",
    # processes columns
    "q", "w", "Q", "W", "Qdot", "Wdot",
    "Delta_T", "Delta_p", "Delta_v", "Delta_u", "Delta_h", "Delta_s", "Delta_m", "Delta_mdot",
    "Delta_Vol", "Delta_Vdot", "Delta_Vel", "Delta_X", "Delta_Xdot", "Delta_phi", "Delta_psi",
    "Delta_N", "Delta_m_a", "Delta_m_w", "Delta_mdot_a", "Delta_mdot_w", "Delta_k",
    "Delta_T_wb", "Delta_T_dp", "Delta_p_w", "Delta_omega", "Delta_density", "Delta_volume",
    "Delta_h_molar", "Delta_s_molar", "Delta_g_molar", "Delta_g",
    "Delta_U", "Delta_H", "Delta_S", "Delta_G", "Delta_Udot", "Delta_Hdot", "Delta_Sdot",
    "Delta_Gdot", "H_in", "H_out", "Hdot_in", "Hdot_out",
]
__all__ += _math.__all__  # a form editors (Pylance) follow
