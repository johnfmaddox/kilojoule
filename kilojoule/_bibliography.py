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
_PAYWALLED = "paywalled"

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
        key="Gordon1994", authors=("S. Gordon", "B. J. McBride"), year=1994,
        title="Computer Program for Calculation of Complex Chemical Equilibrium Compositions "
              "and Applications. I. Analysis",
        publication="NASA Lewis Research Center, Cleveland, OH", volume="NASA RP-1311",
        url="https://ntrs.nasa.gov/citations/19950013764", label="NASA RP-1311",
        access="public domain (US Government work)",
        note="the Gibbs minimization of kj.equilibrium, sections 2.2, 2.3 and 3",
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
    # ---- humid air transport (CoolProp's HAPropsSI mixes dry air and water
    # vapor); DOIs checked against Crossref 2026-12-23. HAPropsSI's source
    # comment cites Tsilingiris as 2009, pages 1098-1010.
    Reference(
        key="Tsilingiris2008", authors=("P. T. Tsilingiris",), year=2008,
        title="Thermophysical and transport properties of humid air at temperature "
              "range between 0 and 100 °C",
        publication="Energy Convers. Manage.", volume="49", pages="1098-1110",
        doi="10.1016/j.enconman.2007.09.015", access=_PAYWALLED,
        note="CoolProp evaluates the water vapor as saturated vapor at the total pressure, "
             "not at the mixture temperature: under 1% different below 40 °C, up to about "
             "3% for saturated air at 60-90 °C",
    ),
    Reference(
        key="Wilke1950", authors=("C. R. Wilke",), year=1950,
        title="A Viscosity Equation for Gas Mixtures",
        publication="J. Chem. Phys.", volume="18", pages="517-519",
        doi="10.1063/1.1747673", access=_PAYWALLED,
        note="the mixing rule Tsilingiris (2008) uses for viscosity, and its interaction "
             "factors for conductivity",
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
    # ---- convection correlations (kilojoule.formulas, heat_transfer); DOIs
    # checked against Crossref 2026-12-22
    Reference(
        key="Dittus1930", authors=("F. W. Dittus", "L. M. K. Boelter"), year=1930,
        title="Heat Transfer in Automobile Radiators of the Tubular Type",
        publication="University of California Publications in Engineering", volume="2",
        pages="443-461", doi="10.1016/0735-1933(85)90003-X", access=_PAYWALLED,
        note="the DOI is the reprint, Int. Commun. Heat Mass Transfer 12 (1985) 3-22",
    ),
    Reference(
        key="Winterton1998", authors=("R. H. S. Winterton",), year=1998,
        title="Where Did the Dittus and Boelter Equation Come From?",
        publication="Int. J. Heat Mass Transfer", volume="41", pages="809-810",
        doi="10.1016/S0017-9310(97)00177-4", access=_PAYWALLED,
    ),
    Reference(
        key="Gnielinski1975", authors=("V. Gnielinski",), year=1975,
        title="Neue Gleichungen für den Wärme- und den Stoffübergang in turbulent "
              "durchströmten Rohren und Kanälen",
        publication="Forsch. Ingenieurwes.", volume="41", pages="8-16",
        doi="10.1007/BF02559682", access=_PAYWALLED,
        note="in English as New Equations for Heat and Mass Transfer in Turbulent Pipe and "
             "Channel Flow, Int. Chem. Eng. 16 (1976) 359-368",
    ),
    Reference(
        key="Shah1978", authors=("R. K. Shah", "A. L. London"), year=1978,
        title="Laminar Flow Forced Convection in Ducts",
        publication="Academic Press, New York (Advances in Heat Transfer, Supplement 1)",
        doi="10.1016/C2013-0-06152-X", access=_PAYWALLED,
    ),
    Reference(
        key="Kays1984", authors=("W. M. Kays", "A. L. London"), year=1984,
        title="Compact Heat Exchangers", publication="3rd ed., McGraw-Hill, New York",
        url="https://search.worldcat.org/search?q=Compact+Heat+Exchangers+Kays+London",
        access="print book (libraries)",
    ),
    Reference(
        key="Bowman1940", authors=("R. A. Bowman", "A. C. Mueller", "W. M. Nagle"), year=1940,
        title="Mean Temperature Difference in Design",
        publication="Trans. ASME", volume="62", pages="283-293",
        doi="10.1115/1.4021450", access=_PAYWALLED,
    ),
    Reference(
        key="Hilpert1933", authors=("R. Hilpert",), year=1933,
        title="Wärmeabgabe von geheizten Drähten und Rohren im Luftstrom",
        publication="Forsch. Ingenieurwes.", volume="4", pages="215-224",
        doi="10.1007/BF02719754", access=_PAYWALLED,
    ),
    Reference(
        key="Knudsen1958", authors=("J. G. Knudsen", "D. L. Katz"), year=1958,
        title="Fluid Dynamics and Heat Transfer", publication="McGraw-Hill, New York",
        url="https://search.worldcat.org/search?q=Fluid+Dynamics+and+Heat+Transfer+Knudsen+Katz",
        access="print book (libraries)",
    ),
    Reference(
        key="Churchill1977", authors=("S. W. Churchill", "M. Bernstein"), year=1977,
        title="A Correlating Equation for Forced Convection From Gases and Liquids to a "
              "Circular Cylinder in Crossflow",
        publication="J. Heat Transfer", volume="99", pages="300-306",
        doi="10.1115/1.3450685", access=_PAYWALLED,
    ),
    Reference(
        key="Sieder1936", authors=("E. N. Sieder", "G. E. Tate"), year=1936,
        title="Heat Transfer and Pressure Drop of Liquids in Tubes",
        publication="Ind. Eng. Chem.", volume="28", pages="1429-1435",
        doi="10.1021/ie50324a027", access=_PAYWALLED,
    ),
    Reference(
        key="Blasius1908", authors=("H. Blasius",), year=1908,
        title="Grenzschichten in Flüssigkeiten mit kleiner Reibung",
        publication="Z. Math. Phys.", volume="56", pages="1-37",
        url="https://ntrs.nasa.gov/citations/20050028493", access=_PUBLIC,
        note="the link is the English translation, The Boundary Layers in Fluids with Little "
             "Friction, NACA TM 1256 (1950)",
    ),
    Reference(
        key="Pohlhausen1921", authors=("E. Pohlhausen",), year=1921,
        title="Der Wärmeaustausch zwischen festen Körpern und Flüssigkeiten mit kleiner "
              "Reibung und kleiner Wärmeleitung",
        publication="Z. Angew. Math. Mech.", volume="1", pages="115-121",
        doi="10.1002/zamm.19210010205", access=_PAYWALLED,
    ),
    Reference(
        key="Karman1921", authors=("Th. von Kármán",), year=1921,
        title="Über laminare und turbulente Reibung",
        publication="Z. Angew. Math. Mech.", volume="1", pages="233-252",
        doi="10.1002/zamm.19210010401", access=_PAYWALLED,
    ),
    Reference(
        key="Colburn1933", authors=("A. P. Colburn",), year=1933,
        title="A Method of Correlating Forced Convection Heat-Transfer Data and a Comparison "
              "with Fluid Friction",
        publication="Trans. Am. Inst. Chem. Eng.", volume="29", pages="174-210",
        doi="10.1016/0017-9310(64)90125-5", access=_PAYWALLED,
        note="the DOI is the reprint, Int. J. Heat Mass Transfer 7 (1964) 1359-1384",
    ),
    Reference(
        key="Bergman2011", authors=("T. L. Bergman", "A. S. Lavine", "F. P. Incropera", "D. P. DeWitt"),
        year=2011, title="Fundamentals of Heat and Mass Transfer", publication="7th ed., Wiley, Hoboken, NJ",
        url="https://search.worldcat.org/search?q=Fundamentals+of+Heat+and+Mass+Transfer+Bergman+Lavine+Incropera+DeWitt",
        access="print book (libraries)",
    ),
    Reference(
        key="Kays2005", authors=("W. M. Kays", "M. E. Crawford", "B. Weigand"), year=2005,
        title="Convective Heat and Mass Transfer", publication="4th ed., McGraw-Hill, New York",
        url="https://search.worldcat.org/search?q=Convective+Heat+and+Mass+Transfer+Kays+Crawford+Weigand",
        access="print book (libraries)",
    ),
    Reference(
        key="Zukauskas1972", authors=("A. Žukauskas",), year=1972,
        title="Heat Transfer from Tubes in Crossflow",
        publication="Adv. Heat Transfer", volume="8", pages="93-160",
        doi="10.1016/S0065-2717(08)70038-8", access=_PAYWALLED,
    ),
    Reference(
        key="Martin1977", authors=("H. Martin",), year=1977,
        title="Heat and Mass Transfer between Impinging Gas Jets and Solid Surfaces",
        publication="Adv. Heat Transfer", volume="13", pages="1-60",
        doi="10.1016/S0065-2717(08)70221-1", access=_PAYWALLED,
    ),
    Reference(
        key="Whitaker1972", authors=("S. Whitaker",), year=1972,
        title="Forced Convection Heat Transfer Correlations for Flow in Pipes, Past Flat "
              "Plates, Single Cylinders, Single Spheres, and for Flow in Packed Beds and Tube "
              "Bundles",
        publication="AIChE J.", volume="18", pages="361-371",
        doi="10.1002/aic.690180219", access=_PAYWALLED,
    ),
    Reference(
        key="Langhaar1942", authors=("H. L. Langhaar",), year=1942,
        title="Steady Flow in the Transition Length of a Straight Tube",
        publication="J. Appl. Mech.", volume="9", pages="A55-A58",
        doi="10.1115/1.4009183", access=_PAYWALLED,
    ),
    Reference(
        key="Hausen1943", authors=("H. Hausen",), year=1943,
        title="Darstellung des Wärmeüberganges in Rohren durch verallgemeinerte Potenzbeziehungen",
        publication="Z. VDI Beih. Verfahrenstech.", volume="4", pages="91-98",
        url="https://search.worldcat.org/search?q=Zeitschrift+VDI+Beiheft+Verfahrenstechnik+1943",
        access="print journal (libraries)",
    ),
    Reference(
        key="Churchill1975a", authors=("S. W. Churchill", "H. H. S. Chu"), year=1975,
        title="Correlating Equations for Laminar and Turbulent Free Convection from a "
              "Vertical Plate",
        publication="Int. J. Heat Mass Transfer", volume="18", pages="1323-1329",
        doi="10.1016/0017-9310(75)90243-4", access=_PAYWALLED,
    ),
    Reference(
        key="Churchill1975b", authors=("S. W. Churchill", "H. H. S. Chu"), year=1975,
        title="Correlating Equations for Laminar and Turbulent Free Convection from a "
              "Horizontal Cylinder",
        publication="Int. J. Heat Mass Transfer", volume="18", pages="1049-1053",
        doi="10.1016/0017-9310(75)90222-7", access=_PAYWALLED,
    ),
    Reference(
        key="Lloyd1974", authors=("J. R. Lloyd", "W. R. Moran"), year=1974,
        title="Natural Convection Adjacent to Horizontal Surface of Various Planforms",
        publication="J. Heat Transfer", volume="96", pages="443-447",
        doi="10.1115/1.3450224", access=_PAYWALLED,
    ),
    Reference(
        key="Radziemska2001", authors=("E. Radziemska", "W. M. Lewandowski"), year=2001,
        title="Heat Transfer by Natural Convection from an Isothermal Downward-Facing Round "
              "Plate in Unlimited Space",
        publication="Appl. Energy", volume="68", pages="347-366",
        doi="10.1016/S0306-2619(00)00061-1", access=_PAYWALLED,
    ),
    Reference(
        key="Morgan1975", authors=("V. T. Morgan",), year=1975,
        title="The Overall Convective Heat Transfer from Smooth Circular Cylinders",
        publication="Adv. Heat Transfer", volume="11", pages="199-264",
        doi="10.1016/S0065-2717(08)70075-3", access=_PAYWALLED,
    ),
    # ---- friction factors (kilojoule.formulas, fluids)
    Reference(
        key="Swamee1976", authors=("P. K. Swamee", "A. K. Jain"), year=1976,
        title="Explicit Equations for Pipe-Flow Problems",
        publication="J. Hydraul. Div. (ASCE)", volume="102", pages="657-664",
        doi="10.1061/JYCEAJ.0004542", access=_PAYWALLED,
        note="erratum: doi:10.1061/JYCEAJ.0004941",
    ),
    Reference(
        key="Colebrook1939", authors=("C. F. Colebrook",), year=1939,
        title="Turbulent Flow in Pipes, with Particular Reference to the Transition Region "
              "between the Smooth and Rough Pipe Laws",
        publication="J. Inst. Civ. Eng.", volume="11", pages="133-156",
        doi="10.1680/ijoti.1939.13150", access=_PAYWALLED,
    ),
    Reference(
        key="Moody1944", authors=("L. F. Moody",), year=1944,
        title="Friction Factors for Pipe Flow",
        publication="Trans. ASME", volume="66", pages="671-678",
        doi="10.1115/1.4018140", access=_PAYWALLED,
    ),
    Reference(
        key="Haaland1983", authors=("S. E. Haaland",), year=1983,
        title="Simple and Explicit Formulas for the Friction Factor in Turbulent Pipe Flow",
        publication="J. Fluids Eng.", volume="105", pages="89-90",
        doi="10.1115/1.3240948", access=_PAYWALLED,
    ),
    Reference(
        key="Petukhov1970", authors=("B. S. Petukhov",), year=1970,
        title="Heat Transfer and Friction in Turbulent Pipe Flow with Variable Physical "
              "Properties",
        publication="Adv. Heat Transfer", volume="6", pages="503-564",
        doi="10.1016/S0065-2717(08)70153-9", access=_PAYWALLED,
    ),
    # ---- software, for kj.Sources() (feature 19); keyed by name when there's
    # no paper to cite; kiloJoule's own comes from CITATION.cff (kilojoule._citation).
    # A long author list ends in "et al." (BibTeX "and others").
    Reference(
        key="Pint", authors=(), year="2012-2026", title="Pint: makes units easy",
        publication="Python package", url="https://github.com/hgrecco/pint", label="Pint",
        access="BSD 3-Clause License",
    ),
    Reference(
        key="Harris2020",
        authors=("C. R. Harris", "K. J. Millman", "S. J. van der Walt", "et al."), year=2020,
        title="Array programming with NumPy", publication="Nature", volume="585",
        pages="357-362", doi="10.1038/s41586-020-2649-2", access=_CC_BY,
    ),
    Reference(
        key="Meurer2017", authors=("A. Meurer", "C. P. Smith", "M. Paprocki", "et al."),
        year=2017, title="SymPy: symbolic computing in Python",
        publication="PeerJ Comput. Sci.", volume="3", pages="e103",
        doi="10.7717/peerj-cs.103", access=_CC_BY,
    ),
    Reference(
        key="Virtanen2020", authors=("P. Virtanen", "R. Gommers", "T. E. Oliphant", "et al."),
        year=2020,
        title="SciPy 1.0: fundamental algorithms for scientific computing in Python",
        publication="Nat. Methods", volume="17", pages="261-272",
        doi="10.1038/s41592-019-0686-2", access=_CC_BY,
    ),
    Reference(
        key="McKinney2010", authors=("W. McKinney",), year=2010,
        title="Data Structures for Statistical Computing in Python",
        publication="Proceedings of the 9th Python in Science Conference", pages="56-61",
        doi="10.25080/Majora-92bf1922-00a", access="open access",
    ),
    Reference(
        key="Hunter2007", authors=("J. D. Hunter",), year=2007,
        title="Matplotlib: A 2D Graphics Environment",
        publication="Comput. Sci. Eng.", volume="9", pages="90-95",
        doi="10.1109/MCSE.2007.55", access=_PAYWALLED,
    ),
)
