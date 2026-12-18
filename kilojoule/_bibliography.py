"""
    _bibliography
    ~~~~~~~~~~~~~
    Every source kiloJoule's data and correlations cite, one
    :class:`~kilojoule.references.Reference` each. Modules and data files
    cite them by key through :func:`kilojoule.references.get`. Add a new
    source here (see :mod:`kilojoule.references` for the conventions).
"""

from .references import Reference

_NBS = "National Bureau of Standards, Washington, DC"
_PUBLIC = "public domain (US Government work)"
_CC_BY = "open access (CC BY 4.0)"

REFERENCES = (
    # ---- thermal conductivity of solids and of mercury
    Reference(
        key="Powell1966", authors=("R. W. Powell", "C. Y. Ho", "P. E. Liley"), year=1966,
        title="Thermal Conductivity of Selected Materials", publication=_NBS,
        volume="NSRDS-NBS 8", doi="10.6028/NBS.NSRDS.8", label="NSRDS-NBS 8", access=_PUBLIC,
    ),
    Reference(
        key="Ho1968", authors=("C. Y. Ho", "R. W. Powell", "P. E. Liley"), year=1968,
        title="Thermal Conductivity of Selected Materials, Part 2", publication=_NBS,
        volume="NSRDS-NBS 16", doi="10.6028/NBS.NSRDS.16", label="NSRDS-NBS 16", access=_PUBLIC,
    ),
    # ---- specific heats of solids and of mercury
    Reference(
        key="McBride2002", authors=("B. J. McBride", "M. J. Zehe", "S. Gordon"), year=2002,
        title="NASA Glenn Coefficients for Calculating Thermodynamic Properties of "
              "Individual Species",
        publication="NASA Glenn Research Center, Cleveland, OH", volume="NASA/TP-2002-211556",
        url="https://github.com/nasa/cea", label="NASA Glenn",
        access="Apache License 2.0 (NASA CEA)",
        note="thermo.inp as distributed with NASA CEA, commit 62ecfcc",
    ),
    Reference(
        key="Martin2015", authors=("C. R. Martin",), year="2015-2026",
        title="PYroMat: Thermodynamic Properties in Python", publication="pyromat.org",
        url="https://pyromat.org", label="PYroMat", access="GNU General Public License v3",
        note="version 3.0.1; its ideal-gas fits adapt NASA's 1993 data (TM-4513); kiloJoule "
             "calls the installed package and copies none of its data",
    ),
    Reference(
        key="Chase1998", authors=("M. W. Chase, Jr.",), year=1998,
        title="NIST-JANAF Thermochemical Tables, 4th ed.",
        publication="J. Phys. Chem. Ref. Data Monograph 9", url="https://janaf.nist.gov",
        label="NIST-JANAF", access="free to read (NIST Standard Reference Database 13)",
    ),
    # ---- densities of solids
    Reference(
        key="Swanson1953",
        authors=("H. E. Swanson", "E. Tatge", "R. K. Fuyat", "G. M. Ugrinic", "N. T. Gilfrich"),
        year="1953-1955",
        title="Standard X-ray Diffraction Powder Patterns", publication=_NBS,
        volume="NBS Circular 539, vols. 1-5",
        url="https://nvlpubs.nist.gov/nistpubs/Legacy/circ/nbscircular539v1.pdf",
        label="NBS Circular 539", access=_PUBLIC,
        note="the co-authors differ by volume; densities calculated from lattice "
             "constants at 25-26 degC; volumes 2-5 at the same address with v2 to v5",
    ),
    Reference(
        key="PubChem", authors=(), year=2026, title="Periodic Table of Elements",
        publication="PubChem, National Library of Medicine",
        url="https://pubchem.ncbi.nlm.nih.gov/periodic-table/", label="PubChem",
        access=_PUBLIC,
    ),
    # ---- engineering alloys
    Reference(
        key="Touloukian1966", authors=("Y. S. Touloukian",), year=1966,
        title="Recommended Values of the Thermophysical Properties of Eight Alloys, Major "
              "Constituents and Their Oxides",
        publication="Thermophysical Properties Research Center, Purdue University, "
                    "Lafayette, IN",
        volume="NASA CR-71699", url="https://ntrs.nasa.gov/citations/19660014513",
        access="public (NASA NTRS: government public use permitted)",
        note="Touloukian is the editor; prepared for NASA under NBS subcontract CST-7590",
    ),
    Reference(
        key="Kim1975", authors=("C. S. Kim",), year=1975,
        title="Thermophysical Properties of Stainless Steels",
        publication="Argonne National Laboratory, Argonne, IL", volume="ANL-75-55",
        doi="10.2172/4152287", url="https://www.osti.gov/servlets/purl/4152287",
        access="public (US ERDA report, unlimited distribution)",
    ),
    Reference(
        key="NISTCryogenics", authors=(), year=2026,
        title="Material Properties",
        publication="Cryogenic Technologies Group, National Institute of Standards and "
                    "Technology, Boulder, CO",
        url="https://trc.nist.gov/cryogenics/materials/materialproperties.htm",
        label="NIST cryogenic material properties", access=_PUBLIC,
        note="curve fits to measured data, one page per material; copied 2026-12-15 by "
             "tools/fetch_nist_cryogenic.py",
    ),
    # ---- building and insulation materials
    Reference(
        key="NISTInsulation",
        authors=("R. R. Zarr", "J. A. Chavez", "A. Y. Lee", "G. Dalton", "S. L. Young"),
        year=2015, title="NIST Heat Transmission Properties of Insulating and Building Materials",
        publication="NIST Standard Reference Database 81, Version 2.0, National Institute "
                    "of Standards and Technology, Gaithersburg, MD",
        doi="10.18434/T4RC7M", url="https://srdata.nist.gov/insulation/", label="NIST SRD 81",
        access="free to read online; (c) U.S. Department of Commerce under the Standard "
               "Reference Data Act, so kiloJoule copies only the measurements it uses",
        note="guarded-hot-plate measurements by NBS and NIST, 1932-1983; the records used "
             "were retrieved 2026-12-15 by tools/fetch_nist_srd81.py",
    ),
    # ---- gases: equations of state, and transport where CoolProp has no model
    Reference(
        key="Bell2014", authors=("I. H. Bell", "J. Wronski", "S. Quoilin", "V. Lemort"),
        year=2014,
        title="Pure and Pseudo-pure Fluid Thermophysical Property Evaluation and the "
              "Open-Source Thermophysical Property Library CoolProp",
        publication="Ind. Eng. Chem. Res.", volume="53", pages="2498-2508",
        doi="10.1021/ie4033999", url="https://coolprop.org",
        access="CoolProp is open source (MIT License); the paper is free to read (ACS AuthorChoice)",
        note="CoolProp implements the reference equations of state and transport models "
             "its documentation cites for each fluid",
    ),
    Reference(
        key="Svehla1995", authors=("R. A. Svehla",), year=1995,
        title="Transport Coefficients for the NASA Lewis Chemical Equilibrium Program",
        publication="NASA Lewis Research Center, Cleveland, OH", volume="NASA TM-4647",
        url="https://ntrs.nasa.gov/citations/19950021761",
        access="public (NASA NTRS: government public use permitted)",
        note="the fits as distributed with NASA CEA (github.com/nasa/cea, commit 62ecfcc, "
             "data/trans.inp, Apache License 2.0); ln(y) = A ln(T) + B/T + C/T^2 + D, "
             "viscosity in micropoise and conductivity in microwatts/(cm K)",
    ),
    # ---- mercury
    Reference(
        key="Holman1994", authors=("G. J. F. Holman", "C. A. ten Seldam"), year=1994,
        title="A Critical Evaluation of the Thermophysical Properties of Mercury",
        publication="J. Phys. Chem. Ref. Data", volume="23", pages="807-827",
        doi="10.1063/1.555952", url="https://srd.nist.gov/jpcrdreprint/1.555952.pdf",
        access="free to read (NIST reprint)",
    ),
    Reference(
        key="Assael2012",
        authors=("M. J. Assael", "I. J. Armyra", "J. Brillo", "S. V. Stankus", "J. Wu",
                 "W. A. Wakeham"),
        year=2012,
        title="Reference Data for the Density and Viscosity of Liquid Cadmium, Cobalt, "
              "Gallium, Indium, Mercury, Silicon, Thallium, and Zinc",
        publication="J. Phys. Chem. Ref. Data", volume="41", pages="033101",
        doi="10.1063/1.4729873", url="https://elib.dlr.de/76579/1/Metal-Pub.pdf",
        access="free to read (author copy, DLR elib)",
    ),
    # ---- engine oil
    Reference(
        key="Cragoe1929", authors=("C. S. Cragoe",), year=1929,
        title="Thermal Properties of Petroleum Products", publication=_NBS,
        volume="Miscellaneous Publication 97", doi="10.6028/NBS.MP.97", label="NBS MP 97",
        access=_PUBLIC,
    ),
    Reference(
        key="NBS1925", authors=(), year=1925,
        title="Abridged Volume Correction Table for Petroleum Oils (Supplement to "
              "Circular No. 154, National Standard Petroleum Oil Tables)",
        publication=_NBS, volume="Circular 154 supplement", doi="10.6028/NBS.CIRC.154sup",
        label="NBS Circular 154 supplement", access=_PUBLIC,
    ),
    Reference(
        key="Chybowski2023", authors=("L. Chybowski",), year=2023,
        title="Study of the Relationship between the Level of Lubricating Oil Contamination "
              "with Distillation Fuel and the Risk of Explosion in the Crankcase of a Marine "
              "Trunk Type Engine",
        publication="Energies", volume="16", pages="683", doi="10.3390/en16020683",
        access=_CC_BY,
    ),
    Reference(
        key="ASTMD341", authors=(), year=2020,
        title="Standard Practice for Viscosity-Temperature Equations and Charts for Liquid "
              "Petroleum or Hydrocarbon Products",
        publication="ASTM International, West Conshohocken, PA", volume="ASTM D341-20e1",
        doi="10.1520/D0341-20E01", label="ASTM D341", access="sold by ASTM; kiloJoule uses only the form of its equation",
        note="the Walther equation, log10(log10(nu + 0.7)) = A - B log10(T), "
             "nu in mm^2/s and T in K",
    ),
    # ---- glycerin
    Reference(
        key="Volk2018", authors=("A. Volk", "C. J. Kähler"), year=2018,
        title="Density model for aqueous glycerol solutions", publication="Exp. Fluids",
        volume="59", pages="75", doi="10.1007/s00348-018-2527-y", access=_CC_BY,
    ),
    Reference(
        key="Cheng2008", authors=("N.-S. Cheng",), year=2008,
        title="Formula for the Viscosity of a Glycerol-Water Mixture",
        publication="Ind. Eng. Chem. Res.", volume="47", pages="3285-3288",
        doi="10.1021/ie071349z",
        access="paywalled; its Eq. (22) is restated in the open supplementary code of "
               "Volk and Kähler (2018)",
    ),
    Reference(
        key="BergerBioucas2024", authors=("F. E. Berger Bioucas", "T. M. Koller", "A. P. Fröba"),
        year=2024,
        title="Thermal Conductivity of Glycerol at Atmospheric Pressure Between 268 K and "
              "363 K by Using a Steady-State Parallel-Plate Instrument",
        publication="Int. J. Thermophys.", volume="45", pages="52",
        doi="10.1007/s10765-024-03347-x", access=_CC_BY,
    ),
    # ---- ethylene glycol
    Reference(
        key="Mebelli2021a", authors=("M. Mebelli", "D. Velliadou", "M. J. Assael", "M. L. Huber"),
        year=2021,
        title="Reference Correlation for the Viscosity of Ethane-1,2-diol (Ethylene Glycol) "
              "from the Triple Point to 465 K and up to 100 MPa",
        publication="Int. J. Thermophys.", volume="42", pages="116",
        doi="10.1007/s10765-021-02867-0",
        url="https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=932178",
        access="free to read (NIST author manuscript)",
    ),
    Reference(
        key="Mebelli2021b",
        authors=("M. Mebelli", "D. Velliadou", "M. J. Assael", "K. D. Antoniadis", "M. L. Huber"),
        year=2021,
        title="Reference Correlation for the Thermal Conductivity of Ethane-1,2-diol "
              "(Ethylene Glycol) from the Triple Point to 475 K and Pressures up to 100 MPa",
        publication="Int. J. Thermophys.", volume="42", pages="151",
        doi="10.1007/s10765-021-02904-y",
        url="https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=932714",
        access="free to read (NIST author manuscript)",
    ),
    # ---- heat capacities of organic liquids
    Reference(
        key="Zabransky2001", authors=("M. Zábranský", "V. Růžička", "E. S. Domalski"), year=2001,
        title="Heat Capacity of Liquids: Critical Review and Recommended Values. Supplement I",
        publication="J. Phys. Chem. Ref. Data", volume="30", pages="1199-1689",
        doi="10.1063/1.1407866", url="https://srd.nist.gov/jpcrdreprint/1.1407866.pdf",
        access="free to read (NIST reprint)",
    ),
)
