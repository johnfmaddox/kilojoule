"""
    combustion
    ~~~~~~~~~~
    Combustion property tables built from public data and shipped with
    kiloJoule:

    ``Table("formation")``
        Enthalpy of formation, Gibbs function of formation, absolute
        entropy and molar mass at 25 degC and 1 bar, for the reactants and
        products of common combustion problems.
    ``Table("fuels")``
        Molar mass, density, enthalpy of vaporization, specific heat, and
        higher and lower heating values of common fuels.

    Their columns are named like the textbook tables they stand in for
    (Cengel and Boles, Tables A-26 and A-27), so a notebook written for
    :mod:`kilojoule.tables.Cengel` works with them after one change to
    how the table is opened::

        from kilojoule.tables import combustion

        A26 = combustion.Table("formation")
        A27 = combustion.Table("fuels")
        A26.ho_f_molar("CO2")       # -393,508 kJ/kmol
        A26.ho_f_molar("H2O", "l")  # by formula and phase
        A27.HHV("CH4")              # 55,513 kJ/kg

    A row is picked by any of its text columns (name, formula or phase);
    give the phase when a formula has both a gas and a liquid row, or the
    lookup returns both. A name or phase that matches no row raises
    ValueError.

    Sources: the NASA Glenn thermodynamic database (McBride, Zehe and
    Gordon, NASA/TP-2002-211556) as distributed with NASA CEA; measured
    values from the NIST Chemistry WebBook for n-decane and n-dodecane;
    and CoolProp's reference equations of state for liquid properties.
    Each file's header gives the details. The files are built by
    ``tools/build_combustion_tables.py``; rebuild them there rather than
    editing them.

    Values are for a 1 bar standard state, as in the NASA and NIST data.
    Tables that use 1 atm give a gas's absolute entropy 0.11 kJ/(kmol K)
    lower, R ln(1.01325).
"""
from pathlib import Path

from kilojoule.tables import Cengel

DATA_DIR = Path(__file__).resolve().parent / "combustion_data"
TABLES = ("formation", "fuels")


class Table(Cengel.Table):
    """One of kiloJoule's combustion tables, ``"formation"`` or ``"fuels"``.

    Each column is a lookup method named after it, as in
    :class:`kilojoule.tables.Cengel.Table`.

    Formation table columns: ``substance``, ``formula``, ``phase``
    (``s``, ``l`` or ``g``), ``M``, ``ho_f_molar``, ``go_f_molar``,
    ``so_molar``.

    Fuels table columns: ``fuel``, ``phase``, ``formula``, ``M``,
    ``density``, ``h_fg``, ``c_p``, ``HHV``, ``LHV``. Values a fuel does not
    have (the density of a gas, the enthalpy of vaporization of carbon)
    are NaN.
    """

    def __init__(self, name, unit_system="kSI_K", verbose=False):
        """
        :param name: ``"formation"`` or ``"fuels"``
        :param unit_system: unit system used for return values (Default value = "kSI_K")
        :param verbose: show debug messages from this table's lookups
            (see :func:`kilojoule.debug_logging`) (Default value = False)
        """
        if name not in TABLES:
            raise ValueError(
                f"no combustion table named {name!r}; choose one of {TABLES}"
            )
        super().__init__(
            material=name,
            file=DATA_DIR / f"{name}.csv",
            unit_system=unit_system,
            verbose=verbose,
        )
