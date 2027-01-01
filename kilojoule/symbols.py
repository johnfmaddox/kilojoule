"""
    symbols
    ~~~~~~~
    The names written in calculations, for a notebook's second line::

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
    - ``Quantity``, its short name ``qty``, ``Unknown``,
      ``cancel``, a term struck through and left out, and ``d``, the
      derivative: ``d(T)/d(t)``. In a ``%%kilojoule`` cell only a call is
      the derivative, and ``d`` alone is a name of your own
    - every table column, whatever the preset, under its full name and
      its short name: the ``states`` columns (``temperature`` and ``T``,
      ``specific_enthalpy`` and ``h``, ...), the ``processes`` columns
      (``specific_work`` and ``w``, ``heat_transfer_rate`` and ``Qdot``,
      ...) and their ``Delta_`` columns. The short names are the
      default nomenclature's (:mod:`kilojoule.nomenclature`); ``kj.setup()``
      rebinds the ones a course's nomenclature changes

    Each is the same object as ``kj.<name>``, so a notebook that reuses a
    name rebinds only its own. ``from kilojoule import *`` gives the same
    minus the columns. Everything else is reached as ``kj.<name>``
    (``kj.setup``, ``kj.states``, ``kj.Summary()``, ``kj.realfluid``).

    Names are written out, not generated, so editors (Pylance) see each
    one; tests check the lists against :mod:`kilojoule._setup`.
"""

from kilojoule import _math
from kilojoule._math import *
from kilojoule import Quantity, qty, Unknown, cancel, d

# the states columns (kilojoule._setup.COLUMNS)
from kilojoule import (
    T, p, v, u, h, s, x, phase, m, mdot, Vol, Vdot, Vel, X, Xdot, phi, psi, y, mf, M, N, R,
    c_v, c_p, gamma, m_a, m_w, mdot_a, mdot_w, k, T_wb, T_dp, p_w, rel_hum, omega,
    density, p_i, h_molar, s_molar, g_molar,
)

# the processes columns (kilojoule._setup.PROCESS_COLUMNS) and the change
# over a process in each states column (DIFFERENCE_COLUMNS)
from kilojoule import (
    q, w, Q, W, Qdot, Wdot,
    Delta_T, Delta_p, Delta_v, Delta_u, Delta_h, Delta_s, Delta_m, Delta_mdot, Delta_Vol,
    Delta_Vdot, Delta_Vel, Delta_X, Delta_Xdot, Delta_phi, Delta_psi, Delta_N, Delta_m_a,
    Delta_m_w, Delta_mdot_a, Delta_mdot_w, Delta_k, Delta_T_wb, Delta_T_dp, Delta_p_w,
    Delta_omega, Delta_density, Delta_h_molar, Delta_s_molar,
    Delta_g_molar, Delta_g,
    # flow-weighted, over a process's streams (FLOW_COLUMNS)
    Delta_U, Delta_H, Delta_S, Delta_G, Delta_Udot, Delta_Hdot, Delta_Sdot, Delta_Gdot,
    H_in, H_out, Hdot_in, Hdot_out,
)

# every column under its full name (kilojoule._setup.FULL_NAMES), and
# the short names the default nomenclature adds to the ones above
from kilojoule import (
    temperature, pressure, specific_volume, specific_internal_energy, specific_enthalpy,
    specific_entropy, quality, mass, mass_flow_rate, volume, volumetric_flow_rate, velocity,
    exergy, exergy_rate, specific_exergy, specific_flow_exergy, mole_fraction, mass_fraction,
    molar_mass, amount, specific_gas_constant, isochoric_specific_heat, isobaric_specific_heat,
    heat_capacity_ratio, dry_air_mass, water_mass, dry_air_mass_flow_rate, water_mass_flow_rate,
    thermal_conductivity, wet_bulb_temperature, dew_point_temperature, water_vapor_pressure,
    relative_humidity, humidity_ratio, density, partial_pressure, molar_enthalpy, molar_entropy,
    molar_gibbs_energy, specific_gibbs_energy,
    rho,
    specific_heat_transfer, specific_work, heat_transfer, work, heat_transfer_rate, power,
    Delta_temperature, Delta_pressure, Delta_specific_volume, Delta_specific_internal_energy,
    Delta_specific_enthalpy, Delta_specific_entropy, Delta_mass, Delta_mass_flow_rate,
    Delta_volume, Delta_volumetric_flow_rate, Delta_velocity, Delta_exergy, Delta_exergy_rate,
    Delta_specific_exergy, Delta_specific_flow_exergy, Delta_amount, Delta_dry_air_mass,
    Delta_water_mass, Delta_dry_air_mass_flow_rate, Delta_water_mass_flow_rate,
    Delta_thermal_conductivity, Delta_wet_bulb_temperature, Delta_dew_point_temperature,
    Delta_water_vapor_pressure, Delta_humidity_ratio, Delta_density, Delta_molar_enthalpy,
    Delta_molar_entropy, Delta_molar_gibbs_energy, Delta_specific_gibbs_energy,
    Delta_internal_energy, Delta_enthalpy, Delta_entropy, Delta_gibbs_energy,
    Delta_internal_energy_rate, Delta_enthalpy_rate, Delta_entropy_rate,
    Delta_gibbs_energy_rate, enthalpy_in, enthalpy_out, enthalpy_rate_in, enthalpy_rate_out,
    Delta_rho,
)

__all__ = [
    "Quantity", "qty", "Unknown", "cancel", "d",
    # states columns
    "T", "p", "v", "u", "h", "s", "x", "phase", "m", "mdot", "Vol", "Vdot", "Vel", "X", "Xdot",
    "phi", "psi", "y", "mf", "M", "N", "R", "c_v", "c_p", "gamma", "m_a", "m_w",
    "mdot_a", "mdot_w", "k", "T_wb", "T_dp", "p_w", "rel_hum", "omega", "density",
    "p_i", "h_molar", "s_molar", "g_molar",
    # processes columns
    "q", "w", "Q", "W", "Qdot", "Wdot",
    "Delta_T", "Delta_p", "Delta_v", "Delta_u", "Delta_h", "Delta_s", "Delta_m", "Delta_mdot",
    "Delta_Vol", "Delta_Vdot", "Delta_Vel", "Delta_X", "Delta_Xdot", "Delta_phi", "Delta_psi",
    "Delta_N", "Delta_m_a", "Delta_m_w", "Delta_mdot_a", "Delta_mdot_w", "Delta_k",
    "Delta_T_wb", "Delta_T_dp", "Delta_p_w", "Delta_omega", "Delta_density",
    "Delta_h_molar", "Delta_s_molar", "Delta_g_molar", "Delta_g",
    "Delta_U", "Delta_H", "Delta_S", "Delta_G", "Delta_Udot", "Delta_Hdot", "Delta_Sdot",
    "Delta_Gdot", "H_in", "H_out", "Hdot_in", "Hdot_out",
]
__all__ += [
    # the columns' full names
    "temperature", "pressure", "specific_volume", "specific_internal_energy",
    "specific_enthalpy", "specific_entropy", "quality", "mass", "mass_flow_rate", "volume",
    "volumetric_flow_rate", "velocity", "exergy", "exergy_rate", "specific_exergy",
    "specific_flow_exergy", "mole_fraction", "mass_fraction", "molar_mass", "amount",
    "specific_gas_constant", "isochoric_specific_heat", "isobaric_specific_heat",
    "heat_capacity_ratio", "dry_air_mass", "water_mass", "dry_air_mass_flow_rate",
    "water_mass_flow_rate", "thermal_conductivity", "wet_bulb_temperature",
    "dew_point_temperature", "water_vapor_pressure", "relative_humidity", "humidity_ratio",
    "partial_pressure", "molar_enthalpy", "molar_entropy", "molar_gibbs_energy",
    "specific_gibbs_energy",
    "rho",
    "specific_heat_transfer", "specific_work", "heat_transfer", "work", "heat_transfer_rate",
    "power", "Delta_temperature", "Delta_pressure", "Delta_specific_volume",
    "Delta_specific_internal_energy", "Delta_specific_enthalpy", "Delta_specific_entropy",
    "Delta_mass", "Delta_mass_flow_rate", "Delta_volume", "Delta_volumetric_flow_rate",
    "Delta_velocity", "Delta_exergy", "Delta_exergy_rate", "Delta_specific_exergy",
    "Delta_specific_flow_exergy", "Delta_amount", "Delta_dry_air_mass", "Delta_water_mass",
    "Delta_dry_air_mass_flow_rate", "Delta_water_mass_flow_rate", "Delta_thermal_conductivity",
    "Delta_wet_bulb_temperature", "Delta_dew_point_temperature", "Delta_water_vapor_pressure",
    "Delta_humidity_ratio", "Delta_molar_enthalpy", "Delta_molar_entropy",
    "Delta_molar_gibbs_energy", "Delta_specific_gibbs_energy", "Delta_internal_energy",
    "Delta_enthalpy", "Delta_entropy", "Delta_gibbs_energy", "Delta_internal_energy_rate",
    "Delta_enthalpy_rate", "Delta_entropy_rate", "Delta_gibbs_energy_rate", "enthalpy_in",
    "enthalpy_out", "enthalpy_rate_in", "enthalpy_rate_out",
    "Delta_rho",
]
__all__ += _math.__all__  # a form editors (Pylance) follow

# kj.setup() adds the short names of a course's nomenclature here, so
# running the import again after it gives them too
import kilojoule._setup as _setup

_setup.bind_names()
del _setup
