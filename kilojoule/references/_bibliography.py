"""
    _bibliography
    ~~~~~~~~~~~~~
    Every source kiloJoule's data and correlations cite, one
    :class:`~kilojoule.references.Reference` each. Modules and data files
    cite them by key through :func:`kilojoule.references.get`. Add a new
    source here (see :mod:`kilojoule.references` for the conventions).
"""

from . import Reference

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
    # ---- solids: steels, graphite, wood, ice, building materials and surfaces
    Reference(
        key="Robie1995", authors=("R. A. Robie", "B. S. Hemingway"), year=1995,
        title="Thermodynamic Properties of Minerals and Related Substances at 298.15 K and "
              "1 Bar (10^5 Pascals) Pressure and at Higher Temperatures",
        publication="U.S. Geological Survey, Reston, VA", volume="USGS Bulletin 2131",
        doi="10.3133/b2131", label="USGS Bulletin 2131", access=_PUBLIC,
    ),
    Reference(
        key="MILHDBK5J", authors=(), year=2003,
        title="Metallic Materials and Elements for Aerospace Vehicle Structures",
        publication="U.S. Department of Defense", volume="MIL-HDBK-5J, 31 January 2003",
        label="MIL-HDBK-5J",
        url="https://everyspec.com/MIL-HDBK/MIL-HDBK-0001-0099/MIL_HDBK_5J_139/",
        access="public (approved for public release, distribution unlimited)",
        note="typical (not guaranteed) physical properties. kiloJoule reads its curves of K "
             "and C against temperature with tools/digitize_milhdbk5.py",
    ),
    Reference(
        key="Banovic2005", authors=("S. W. Banovic", "C. N. McCowan", "W. E. Luecke"), year=2005,
        title="Physical Properties of Structural Steels",
        publication="National Institute of Standards and Technology, Gaithersburg, MD",
        volume="NIST NCSTAR 1-3E", doi="10.6028/NIST.NCSTAR.1-3E", label="NIST NCSTAR 1-3E",
        access=_PUBLIC,
    ),
    Reference(
        key="Shelton1934", authors=("S. M. Shelton",), year=1934,
        title="Thermal Conductivity of Some Irons and Steels over the Temperature Range "
              "100 to 500 C",
        publication="Bureau of Standards J. Res.", volume="12", pages="441-450",
        doi="10.6028/jres.012.042", access=_PUBLIC, note="Research Paper RP669",
    ),
    Reference(
        key="Klein1963", authors=("A. H. Klein", "H. R. Shanks", "G. C. Danielson"), year=1963,
        title="Thermal Conductivity of Silicon and Iron from 300 to 1400 K",
        publication="Ames Laboratory, Iowa State University, U.S. Atomic Energy Commission",
        volume="IS-835", url="https://digital.library.unt.edu/ark:/67531/metadc1201591/",
        access=_PUBLIC,
    ),
    Reference(
        key="Glass2021", authors=("S. V. Glass", "S. L. Zelinka"), year=2021,
        title="Moisture Relations and Physical Properties of Wood",
        publication="Ch. 4 of Wood Handbook: Wood as an Engineering Material, U.S. Forest "
                    "Service, Forest Products Laboratory, Madison, WI",
        volume="FPL-GTR-282", doi="10.2737/FPL-GTR-282", label="Wood Handbook",
        access=_PUBLIC,
    ),
    Reference(
        key="Senalik2021", authors=("C. A. Senalik", "B. Farber"), year=2021,
        title="Mechanical Properties of Wood",
        publication="Ch. 5 of Wood Handbook: Wood as an Engineering Material, U.S. Forest "
                    "Service, Forest Products Laboratory, Madison, WI",
        volume="FPL-GTR-282", url="https://research.fs.usda.gov/treesearch/62244",
        label="Wood Handbook", access=_PUBLIC,
    ),
    Reference(
        key="Luecke2005", authors=("W. E. Luecke", "J. D. McColskey", "C. N. McCowan",
                                   "S. W. Banovic"), year=2005,
        title="Mechanical Properties of Structural Steels",
        publication="National Institute of Standards and Technology, Gaithersburg, MD",
        volume="NIST NCSTAR 1-3D", doi="10.6028/NIST.NCSTAR.1-3D", label="NIST NCSTAR 1-3D",
        access=_PUBLIC,
    ),
    Reference(
        key="Gross1985", authors=("D. Gross",), year=1985,
        title="Data Sources for Parameters Used in Predictive Modeling of Fire Growth and "
              "Smoke Spread",
        publication="National Bureau of Standards, Gaithersburg, MD", volume="NBSIR 85-3223",
        doi="10.6028/NBS.IR.85-3223", label="NBSIR 85-3223", access=_PUBLIC,
        note="rounded values selected from the sources the report lists",
    ),
    Reference(
        key="MarreroMason1972", authors=("T. R. Marrero", "E. A. Mason"), year=1972,
        title="Gaseous Diffusion Coefficients",
        publication="J. Phys. Chem. Ref. Data", volume="1", pages="3-118",
        doi="10.1063/1.3253094", url="https://srd.nist.gov/JPCRD/jpcrd1.pdf",
        access="free at srd.nist.gov",
    ),
    Reference(
        key="Yen1981", authors=("Y.-C. Yen",), year=1981,
        title="Review of Thermal Properties of Snow, Ice and Sea Ice",
        publication="U.S. Army Cold Regions Research and Engineering Laboratory, Hanover, NH",
        volume="CRREL Report 81-10", url="https://apps.dtic.mil/sti/citations/ADA103734",
        access=_PUBLIC,
    ),
    Reference(
        key="Henninger1984", authors=("J. H. Henninger",), year=1984,
        title="Solar Absorptance and Thermal Emittance of Some Common Spacecraft "
              "Thermal-Control Coatings",
        publication="NASA Goddard Space Flight Center, Greenbelt, MD", volume="NASA RP-1121",
        url="https://ntrs.nasa.gov/citations/19840015630", label="NASA RP-1121", access=_PUBLIC,
    ),
    Reference(
        key="Wade1959", authors=("W. R. Wade",), year=1959,
        title="Measurements of Total Hemispherical Emissivity of Several Stably Oxidized "
              "Metals and Some Refractory Oxide Coatings",
        publication="NASA Langley Research Center, Langley Field, VA",
        volume="NASA Memorandum 1-20-59L",
        url="https://ntrs.nasa.gov/citations/19980228304", access=_PUBLIC,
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
    # vapor). HAPropsSI's source comment cites Tsilingiris as 2009, pages
    # 1098-1010; Crossref has 2008, as here.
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
        key="FinkLeibowitz1995", authors=("J. K. Fink", "L. Leibowitz"), year=1995,
        title="Thermodynamic and Transport Properties of Sodium Liquid and Vapor",
        publication="Argonne National Laboratory, Argonne, IL", volume="ANL/RE-95/2",
        doi="10.2172/94649", url="https://www.osti.gov/biblio/94649",
        access="public (OSTI: a U.S. Department of Energy report)",
    ),
    Reference(
        key="Zavoico2001", authors=("A. B. Zavoico",), year=2001,
        title="Solar Power Tower Design Basis Document, Revision 0",
        publication="Sandia National Laboratories, Albuquerque, NM", volume="SAND2001-2100",
        url="https://www.osti.gov/biblio/786629",
        access="public (OSTI: a U.S. Department of Energy report)",
        note="section 1.6: the properties of the 60/40 sodium and potassium nitrate salt",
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
    # ---- convection correlations (kilojoule.formulas, heat_transfer)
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
        key="Gedeon1996", authors=("D. Gedeon", "J. G. Wood"), year=1996,
        title="Oscillating-Flow Regenerator Test Rig: Hardware and Theory With Derived Correlations "
              "for Screens and Felts",
        publication="Gedeon Associates, Athens, OH, for NASA Lewis Research Center",
        volume="NASA CR-198442", url="https://ntrs.nasa.gov/citations/19960015878", label="NASA CR-198442",
        access="public (NASA NTRS: government public use permitted)",
    ),
    Reference(
        key="Westwater1962", authors=("J. W. Westwater", "B. P. Breen"), year=1962,
        title="Effect of Diameter of Horizontal Tubes on Film Boiling Heat Transfer",
        publication="Chem. Eng. Prog.", volume="58", pages="67-72",
        url="https://search.worldcat.org/search?q=Chemical+Engineering+Progress+1962+Westwater+Breen+film+boiling",
        access="print journal (libraries)",
    ),
    Reference(
        key="Hamilton2005", authors=("L. J. Hamilton", "M. A. Kedzierski", "M. P. Kaul"), year=2005,
        title="Horizontal Convective Boiling of Refrigerants and Refrigerant Mixtures within a Micro-Fin Tube",
        publication="National Institute of Standards and Technology, Gaithersburg, MD",
        volume="NISTIR 7243", doi="10.6028/NIST.IR.7243", label="NISTIR 7243", access=_PUBLIC,
    ),
    Reference(
        key="Shah2003", authors=("R. K. Shah", "D. P. Sekulić"), year=2003,
        title="Fundamentals of Heat Exchanger Design", publication="Wiley, Hoboken, NJ",
        url="https://search.worldcat.org/search?q=Fundamentals+of+Heat+Exchanger+Design+Shah+Sekulic",
        access="print book (libraries)",
    ),
    Reference(
        key="Lambertson1958", authors=("T. J. Lambertson",), year=1958,
        title="Performance Factors of a Periodic-Flow Heat Exchanger",
        publication="Trans. ASME", volume="80", pages="586-592",
        url="https://search.worldcat.org/search?q=Lambertson+Performance+factors+of+a+periodic-flow+heat+exchanger",
        access="print journal (libraries)",
    ),
    Reference(
        key="Kroeger1967", authors=("P. G. Kroeger",), year=1967,
        title="Performance Deterioration in High Effectiveness Heat Exchangers Due to Axial Heat Conduction Effects",
        publication="Advances in Cryogenic Engineering", volume="12", pages="363-372",
        doi="10.1007/978-1-4757-0489-1_38", access=_PAYWALLED,
    ),
    Reference(
        key="Jaw1964", authors=("L. Jaw",), year=1964,
        title="Temperature Relations in Shell and Tube Exchangers Having One-Pass Split-Flow Shells",
        publication="J. Heat Transfer", volume="86", pages="408-415",
        doi="10.1115/1.3688709", access=_PAYWALLED,
    ),
    Reference(
        key="Domingos1969", authors=("J. D. Domingos",), year=1969,
        title="Analysis of Complex Assemblies of Heat Exchangers",
        publication="Int. J. Heat Mass Transfer", volume="12", pages="537-548",
        doi="10.1016/0017-9310(69)90037-4", access=_PAYWALLED,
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
        key="Bergman2017", authors=("T. L. Bergman", "A. S. Lavine", "F. P. Incropera", "D. P. DeWitt"),
        year=2017, title="Fundamentals of Heat and Mass Transfer", publication="8th ed., Wiley, Hoboken, NJ",
        url="https://search.worldcat.org/search?q=Fundamentals+of+Heat+and+Mass+Transfer+Bergman+Lavine+Incropera+DeWitt+8th",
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
        key="ZuckermanLior2006", authors=("N. Zuckerman", "N. Lior"), year=2006,
        title="Jet Impingement Heat Transfer: Physics, Correlations, and Numerical Modeling",
        publication="Adv. Heat Transfer", volume="39", pages="565-631",
        doi="10.1016/S0065-2717(06)39006-5", access=_PAYWALLED,
    ),
    # ---- newer correlations and exact solutions
    Reference(
        key="HuangElGenk1994", authors=("L. Huang", "M. S. El-Genk"), year=1994,
        title="Heat Transfer of an Impinging Jet on a Flat Surface",
        publication="Int. J. Heat Mass Transfer", volume="37", pages="1915-1923",
        doi="10.1016/0017-9310(94)90331-X", access=_PAYWALLED,
    ),
    Reference(
        key="Lienhard2020", authors=("J. H. Lienhard V",), year=2020,
        title="Heat Transfer in Flat-Plate Boundary Layers: A Correlation for Laminar, "
              "Transitional, and Turbulent Flow",
        publication="J. Heat Transfer", volume="142", pages="061805",
        doi="10.1115/1.4046795", access=_PAYWALLED,
    ),
    Reference(
        key="LienhardLienhard2024", authors=("J. H. Lienhard V", "J. H. Lienhard IV"), year=2024,
        title="A Heat Transfer Textbook, 6th ed.", publication="Phlogiston Press, Cambridge, MA",
        url="https://ahtt.mit.edu", access="free to read",
    ),
    Reference(
        key="Milanez2003", authors=("F. H. Milanez", "M. M. Yovanovich", "J. R. Culham"), year=2003,
        title="Comparisons Between Plastic Contact Hardness Models and Experiments",
        publication="American Institute of Aeronautics and Astronautics", volume="AIAA paper",
        url="https://lepten.ufsc.br/publicacoes/tucal/eventos/2003/AIAA/milanez_yovanovich_culham.pdf",
        access="free to read",
    ),
    Reference(
        key="Meyer2019",
        authors=("J. P. Meyer", "M. Everts", "N. Coetzee", "K. Grote", "M. Steyn"), year=2019,
        title="Heat Transfer Coefficients of Laminar, Transitional, Quasi-Turbulent and "
              "Turbulent Flow in Circular Tubes",
        publication="Int. Commun. Heat Mass Transfer", volume="105", pages="84-106",
        doi="10.1016/j.icheatmasstransfer.2019.03.016", access=_PAYWALLED,
    ),
    Reference(
        key="MuzychkaYovanovich2002", authors=("Y. S. Muzychka", "M. M. Yovanovich"), year=2002,
        title="Laminar Flow Friction and Heat Transfer in Non-Circular Ducts and Channels, "
              "Parts I and II",
        publication="Compact Heat Exchangers: A Festschrift on the 60th Birthday of Ramesh K. "
                    "Shah, Grenoble",
        url="https://www.mhtlab.uwaterloo.ca", access="free to read",
    ),
    Reference(
        key="MuzychkaYovanovich2004", authors=("Y. S. Muzychka", "M. M. Yovanovich"), year=2004,
        title="Laminar Forced Convection Heat Transfer in the Combined Entry Region of "
              "Non-Circular Ducts",
        publication="J. Heat Transfer", volume="126", pages="54-61",
        doi="10.1115/1.1643752", access=_PAYWALLED,
    ),
    Reference(
        key="MuzychkaYovanovich2009", authors=("Y. S. Muzychka", "M. M. Yovanovich"), year=2009,
        title="Pressure Drop in Laminar Developing Flow in Noncircular Ducts: A Scaling and "
              "Modeling Approach",
        publication="J. Fluids Eng.", volume="131", pages="111105",
        doi="10.1115/1.4000377", access=_PAYWALLED,
    ),
    Reference(
        key="Khan2005", authors=("W. A. Khan", "J. R. Culham", "M. M. Yovanovich"), year=2005,
        title="Fluid Flow Around and Heat Transfer From Elliptical Cylinders: Analytical Approach",
        publication="J. Thermophys. Heat Transfer", volume="19", pages="178-185",
        doi="10.2514/1.10456", access=_PAYWALLED,
    ),
    Reference(
        key="Khan2006", authors=("W. A. Khan", "J. R. Culham", "M. M. Yovanovich"), year=2006,
        title="Convection Heat Transfer from Tube Banks in Crossflow: Analytical Approach",
        publication="Int. J. Heat Mass Transfer", volume="49", pages="4831-4838",
        doi="10.1016/j.ijheatmasstransfer.2006.05.042", access=_PAYWALLED,
    ),
    Reference(
        key="Muzychka2003", authors=("Y. S. Muzychka", "J. R. Culham", "M. M. Yovanovich"), year=2003,
        title="Thermal Spreading Resistance of Eccentric Heat Sources on Rectangular Flux Channels",
        publication="J. Electron. Packag.", volume="125", pages="178-185",
        doi="10.1115/1.1568125", access=_PAYWALLED,
    ),
    Reference(
        key="Muzychka2004", authors=("Y. S. Muzychka", "M. M. Yovanovich", "J. R. Culham"), year=2004,
        title="Thermal Spreading Resistance in Compound and Orthotropic Systems",
        publication="J. Thermophys. Heat Transfer", volume="18", pages="45-51",
        doi="10.2514/1.1267", access=_PAYWALLED,
    ),
    Reference(
        key="Lienhard2019", authors=("J. H. Lienhard V",), year=2019,
        title="Exterior Shape Factors From Interior Shape Factors",
        publication="J. Heat Transfer", volume="141", pages="061301",
        doi="10.1115/1.4042912", access=_PAYWALLED,
    ),
    Reference(
        key="McKeeLienhard2024", authors=("K. I. McKee", "J. H. Lienhard V"), year=2024,
        title="Symmetry Criteria for the Equality of Interior and Exterior Shape Factors",
        publication="ASME J. Heat Mass Transfer", volume="146", pages="111401",
        doi="10.1115/1.4065741", access=_PAYWALLED,
    ),
    Reference(
        key="Cooper1984", authors=("M. G. Cooper",), year=1984,
        title="Saturation Nucleate Pool Boiling: A Simple Correlation",
        publication="1st UK National Heat Transfer Conf., IChemE Symp. Ser.", volume="86",
        pages="785-793", doi="10.1016/B978-0-85295-175-0.50013-8", access=_PAYWALLED,
    ),
    Reference(
        key="Ahmad2024",
        authors=("F. Ahmad", "S. Kim", "M. Meyer", "J. Hartwig", "I. Mudawar"), year=2024,
        title="Saturated Nucleate Pool Boiling of Cryogenic Fluids: Review of Databases, "
              "Assessment of Existing Models and Correlations, and Development of New Universal "
              "Correlation",
        publication="Int. J. Heat Mass Transfer", volume="231", pages="125807",
        doi="10.1016/j.ijheatmasstransfer.2024.125807", access=_PAYWALLED,
    ),
    Reference(
        key="Ji2015", authors=("W.-T. Ji", "C.-Y. Zhao", "Y.-L. He", "W.-Q. Tao"), year=2015,
        title="Experimental Validation of Cooper Correlation at Higher Heat Flux",
        publication="Int. J. Heat Mass Transfer", volume="90", pages="1241-1243",
        doi="10.1016/j.ijheatmasstransfer.2015.05.107", access=_PAYWALLED,
    ),
    Reference(
        key="KimMudawar2012", authors=("S.-M. Kim", "I. Mudawar"), year=2012,
        title="Universal Approach to Predicting Two-Phase Frictional Pressure Drop for Adiabatic "
              "and Condensing Mini/Micro-Channel Flows",
        publication="Int. J. Heat Mass Transfer", volume="55", pages="3246-3261",
        doi="10.1016/j.ijheatmasstransfer.2012.02.047", access=_PAYWALLED,
    ),
    Reference(
        key="KimMudawar2013a", authors=("S.-M. Kim", "I. Mudawar"), year=2013,
        title="Universal Approach to Predicting Heat Transfer Coefficient for Condensing "
              "Mini/Micro-Channel Flow",
        publication="Int. J. Heat Mass Transfer", volume="56", pages="238-250",
        doi="10.1016/j.ijheatmasstransfer.2012.09.032", access=_PAYWALLED,
    ),
    Reference(
        key="KimMudawar2013b", authors=("S.-M. Kim", "I. Mudawar"), year=2013,
        title="Universal Approach to Predicting Two-Phase Frictional Pressure Drop for "
              "Mini/Micro-Channel Saturated Flow Boiling",
        publication="Int. J. Heat Mass Transfer", volume="58", pages="718-734",
        doi="10.1016/j.ijheatmasstransfer.2012.11.045", access=_PAYWALLED,
    ),
    Reference(
        key="KimMudawar2013c", authors=("S.-M. Kim", "I. Mudawar"), year=2013,
        title="Universal Approach to Predicting Saturated Flow Boiling Heat Transfer in "
              "Mini/Micro-Channels, Part I. Dryout Incipience Quality",
        publication="Int. J. Heat Mass Transfer", volume="64", pages="1226-1238",
        doi="10.1016/j.ijheatmasstransfer.2013.04.016", access=_PAYWALLED,
    ),
    Reference(
        key="KimMudawar2013d", authors=("S.-M. Kim", "I. Mudawar"), year=2013,
        title="Universal Approach to Predicting Saturated Flow Boiling Heat Transfer in "
              "Mini/Micro-Channels, Part II. Two-Phase Heat Transfer Coefficient",
        publication="Int. J. Heat Mass Transfer", volume="64", pages="1239-1256",
        doi="10.1016/j.ijheatmasstransfer.2013.04.014", access=_PAYWALLED,
    ),
    Reference(
        key="Martin1996", authors=("H. Martin",), year=1996,
        title="A Theoretical Approach to Predict the Performance of Chevron-Type Plate Heat "
              "Exchangers",
        publication="Chem. Eng. Process.", volume="35", pages="301-310",
        doi="10.1016/0255-2701(95)04129-X", access=_PAYWALLED,
    ),
    Reference(
        key="Martin1999", authors=("H. Martin",), year=1999,
        title="Economic Optimization of Compact Heat Exchangers",
        publication="EF-Conf. on Compact Heat Exchangers and Enhancement Technology for the "
                    "Process Industries, Banff",
        url="https://publikationen.bibliothek.kit.edu/1000034866", access="free to read",
    ),
    Reference(
        key="Chan2002",
        authors=("T. L. Chan", "C. W. Leung", "K. Jambunathan", "S. Ashforth-Frost",
                 "Y. Zhou", "M. H. Liu"), year=2002,
        title="Heat Transfer Characteristics of a Slot Jet Impinging on a Semi-Circular "
              "Convex Surface",
        publication="Int. J. Heat Mass Transfer", volume="45", pages="993-1006",
        doi="10.1016/S0017-9310(01)00217-4", access=_PAYWALLED,
    ),
    Reference(
        key="Florschuetz1981",
        authors=("L. W. Florschuetz", "C. R. Truman", "D. E. Metzger"), year=1981,
        title="Streamwise Flow and Heat Transfer Distributions for Jet Array Impingement "
              "with Crossflow",
        publication="J. Heat Transfer", volume="103", pages="337-342",
        doi="10.1115/1.3244463", access=_PAYWALLED,
    ),
    Reference(
        key="Goldstein1982", authors=("R. J. Goldstein", "A. I. Behbahani"), year=1982,
        title="Impingement of a Circular Jet with and without Cross Flow",
        publication="Int. J. Heat Mass Transfer", volume="25", pages="1377-1382",
        doi="10.1016/0017-9310(82)90131-4", access=_PAYWALLED,
    ),
    Reference(
        key="Goldstein1986",
        authors=("R. J. Goldstein", "A. I. Behbahani", "K. K. Heppelmann"), year=1986,
        title="Streamwise Distribution of the Recovery Factor and the Local Heat Transfer "
              "Coefficient to an Impinging Circular Air Jet",
        publication="Int. J. Heat Mass Transfer", volume="29", pages="1227-1235",
        doi="10.1016/0017-9310(86)90155-9", access=_PAYWALLED,
    ),
    Reference(
        key="Goldstein1991", authors=("R. J. Goldstein", "W. S. Seol"), year=1991,
        title="Heat Transfer to a Row of Impinging Circular Air Jets Including the Effect "
              "of Entrainment",
        publication="Int. J. Heat Mass Transfer", volume="34", pages="2133-2147",
        doi="10.1016/0017-9310(91)90223-2", access=_PAYWALLED,
    ),
    Reference(
        key="Gori2003", authors=("F. Gori", "L. Bossi"), year=2003,
        title="Optimal Slot Height in the Jet Cooling of a Circular Cylinder",
        publication="Appl. Therm. Eng.", volume="23", pages="859-870",
        doi="10.1016/S1359-4311(03)00025-5", access=_PAYWALLED,
    ),
    Reference(
        key="Huber1994", authors=("A. M. Huber", "R. Viskanta"), year=1994,
        title="Effect of Jet-Jet Spacing on Convective Heat Transfer to Confined, Impinging"
              " Arrays of Axisymmetric Air Jets",
        publication="Int. J. Heat Mass Transfer", volume="37", pages="2859-2869",
        doi="10.1016/0017-9310(94)90340-9", access=_PAYWALLED,
    ),
    Reference(
        key="Lytle1994", authors=("D. Lytle", "B. W. Webb"), year=1994,
        title="Air Jet Impingement Heat Transfer at Low Nozzle-Plate Spacings",
        publication="Int. J. Heat Mass Transfer", volume="37", pages="1687-1697",
        doi="10.1016/0017-9310(94)90059-0", access=_PAYWALLED,
    ),
    Reference(
        key="Mohanty1993", authors=("A. K. Mohanty", "A. A. Tawfek"), year=1993,
        title="Heat Transfer Due to a Round Jet Impinging Normal to a Flat Surface",
        publication="Int. J. Heat Mass Transfer", volume="36", pages="1639-1647",
        doi="10.1016/S0017-9310(05)80073-0", access=_PAYWALLED,
    ),
    Reference(
        key="San2001", authors=("J.-Y. San", "M.-D. Lai"), year=2001,
        title="Optimum Jet-to-Jet Spacing of Heat Transfer for Staggered Arrays of "
              "Impinging Air Jets",
        publication="Int. J. Heat Mass Transfer", volume="44", pages="3997-4007",
        doi="10.1016/S0017-9310(01)00043-6", access=_PAYWALLED,
    ),
    Reference(
        key="Tawfek1996", authors=("A. A. Tawfek",), year=1996,
        title="Heat Transfer and Pressure Distributions of an Impinging Jet on a Flat "
              "Surface",
        publication="Heat Mass Transfer", volume="32", pages="49-54",
        doi="10.1007/s002310050090", access=_PAYWALLED,
    ),
    Reference(
        key="Wen2003", authors=("M.-Y. Wen", "K.-J. Jang"), year=2003,
        title="An Impingement Cooling on a Flat Surface by Using Circular Jet with "
              "Longitudinal Swirling Strips",
        publication="Int. J. Heat Mass Transfer", volume="46", pages="4657-4667",
        doi="10.1016/S0017-9310(03)00302-8", access=_PAYWALLED,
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
        key="Rich1953", authors=("B. R. Rich",), year=1953,
        title="An Investigation of Heat Transfer from an Inclined Flat Plate in Free Convection",
        publication="Trans. ASME", volume="75", pages="489-499",
        doi="10.1115/1.4015329", access=_PAYWALLED,
    ),
    Reference(
        key="Fujii1972", authors=("T. Fujii", "H. Imura"), year=1972,
        title="Natural Convection Heat Transfer from a Plate with Arbitrary Inclination",
        publication="Int. J. Heat Mass Transfer", volume="15", pages="755-767",
        doi="10.1016/0017-9310(72)90118-4", access=_PAYWALLED,
    ),
    Reference(
        key="Morgan1975", authors=("V. T. Morgan",), year=1975,
        title="The Overall Convective Heat Transfer from Smooth Circular Cylinders",
        publication="Adv. Heat Transfer", volume="11", pages="199-264",
        doi="10.1016/S0065-2717(08)70075-3", access=_PAYWALLED,
    ),
    Reference(
        key="Gnielinski2013", authors=("V. Gnielinski",), year=2013,
        title="On heat transfer in tubes",
        publication="Int. J. Heat Mass Transfer", volume="63", pages="134-140",
        doi="10.1016/j.ijheatmasstransfer.2013.04.015", access=_PAYWALLED,
        note="with the corrigendum of 2015, which adds the exponent -2 missing from Eqs. 5 and 6",
    ),
    Reference(
        key="Notter1972", authors=("R. H. Notter", "C. A. Sleicher"), year=1972,
        title="A solution to the turbulent Graetz problem—III Fully developed and entry region "
              "heat transfer rates",
        publication="Chem. Eng. Sci.", volume="27", pages="2073-2093",
        doi="10.1016/0009-2509(72)87065-9", access=_PAYWALLED,
    ),
    Reference(
        key="Webb1971", authors=("R. L. Webb", "E. R. G. Eckert", "R. J. Goldstein"), year=1971,
        title="Heat transfer and friction in tubes with repeated-rib roughness",
        publication="Int. J. Heat Mass Transfer", volume="14", pages="601-617",
        doi="10.1016/0017-9310(71)90009-3", access=_PAYWALLED,
    ),
    Reference(
        key="Han1978", authors=("J. C. Han", "L. R. Glicksman", "W. M. Rohsenow"), year=1978,
        title="An investigation of heat transfer and friction for rib-roughened surfaces",
        publication="Int. J. Heat Mass Transfer", volume="21", pages="1143-1156",
        doi="10.1016/0017-9310(78)90113-8", access=_PAYWALLED,
    ),
    Reference(
        key="Liou1993", authors=("T.-M. Liou", "J.-J. Hwang", "S.-H. Chen"), year=1993,
        title="Simulation and measurement of enhanced turbulent heat transfer in a channel with "
              "periodic ribs on one principal wall",
        publication="Int. J. Heat Mass Transfer", volume="36", pages="507-517",
        doi="10.1016/0017-9310(93)80025-P", access=_PAYWALLED,
    ),
    # ---- more convection correlations from Bergman et al., Fundamentals of Heat
    # and Mass Transfer (the sources its chapters cite)
    Reference(
        key="Churchill1973", authors=("S. W. Churchill", "H. Ozoe"), year=1973,
        title="Correlations for Laminar Forced Convection in Flow Over an Isothermal Flat "
              "Plate and in Developing and Fully Developed Flow in an Isothermal Tube",
        publication="J. Heat Transfer", volume="95", pages="416-419",
        doi="10.1115/1.3450078", access=_PAYWALLED,
        note="Bergman et al. cite J. Heat Transfer 95, 78 (1973), the authors' companion "
             "paper on a uniformly heated plate (doi:10.1115/1.3450009); the isothermal "
             "correlation is in this one",
    ),
    Reference(
        key="Ameel1997", authors=("T. A. Ameel",), year=1997,
        title="Average Effects of Forced Convection over a Flat Plate with an Unheated "
              "Starting Length",
        publication="Int. Commun. Heat Mass Transfer", volume="24", pages="1113-1120",
        doi="10.1016/S0735-1933(97)00105-X", access=_PAYWALLED,
    ),
    Reference(
        key="Schlichting2000", authors=("H. Schlichting", "K. Gersten"), year=2000,
        title="Boundary-Layer Theory", publication="8th ed., Springer, Berlin",
        doi="10.1007/978-3-642-85829-1", access=_PAYWALLED,
    ),
    Reference(
        key="Sparrow2004", authors=("E. M. Sparrow", "J. P. Abraham", "J. C. K. Tong"), year=2004,
        title="Archival Correlations for Average Heat Transfer Coefficients for Non-Circular "
              "and Circular Cylinders and for Spheres in Cross-Flow",
        publication="Int. J. Heat Mass Transfer", volume="47", pages="5285-5296",
        doi="10.1016/j.ijheatmasstransfer.2004.06.024", access=_PAYWALLED,
    ),
    Reference(
        key="Jakob1949", authors=("M. Jakob",), year=1949,
        title="Heat Transfer, Vol. 1", publication="Wiley, New York",
        url="https://search.worldcat.org/search?q=Heat+Transfer+Jakob+1949",
        access="print book (libraries)",
    ),
    Reference(
        key="Jakob1957", authors=("M. Jakob",), year=1957,
        title="Heat Transfer, Vol. 2", publication="Wiley, New York",
        url="https://search.worldcat.org/search?q=Heat+Transfer+Volume+2+Jakob+1957",
        access="print book (libraries)",
    ),
    Reference(
        key="Ranz1952", authors=("W. E. Ranz", "W. R. Marshall"), year=1952,
        title="Evaporation from Drops, Part I", publication="Chem. Eng. Prog.", volume="48",
        pages="141-146", note="Part II follows on pp. 173-180",
        url="https://search.worldcat.org/search?q=Chemical+Engineering+Progress+1952",
        access="print journal (libraries)",
    ),
    Reference(
        key="Bird2002", authors=("R. B. Bird", "W. E. Stewart", "E. N. Lightfoot"), year=2002,
        title="Transport Phenomena", publication="2nd ed., Wiley, New York",
        url="https://search.worldcat.org/search?q=Transport+Phenomena+Bird+Stewart+Lightfoot",
        access="print book (libraries)",
    ),
    Reference(
        key="Geankoplis1972", authors=("C. J. Geankoplis",), year=1972,
        title="Mass Transport Phenomena", publication="Holt, Rinehart and Winston, New York",
        url="https://search.worldcat.org/search?q=Mass+Transport+Phenomena+Geankoplis",
        access="print book (libraries)",
    ),
    Reference(
        key="Sherwood1975", authors=("T. K. Sherwood", "R. L. Pigford", "C. R. Wilke"), year=1975,
        title="Mass Transfer", publication="McGraw-Hill, New York",
        url="https://search.worldcat.org/search?q=Mass+Transfer+Sherwood+Pigford+Wilke",
        access="print book (libraries)",
    ),
    Reference(
        key="Chilton1934", authors=("T. H. Chilton", "A. P. Colburn"), year=1934,
        title="Mass Transfer (Absorption) Coefficients: Prediction from Data on Heat Transfer "
              "and Fluid Friction",
        publication="Ind. Eng. Chem.", volume="26", pages="1183-1187",
        doi="10.1021/ie50299a012", access=_PAYWALLED,
    ),
    Reference(
        key="Baehr2006", authors=("H. D. Baehr", "K. Stephan"), year=2006,
        title="Heat and Mass Transfer", publication="2nd ed., Springer, Berlin",
        doi="10.1007/3-540-29527-5", access=_PAYWALLED,
    ),
    Reference(
        key="Skupinski1965", authors=("E. Skupinski", "J. Tortel", "L. Vautrey"), year=1965,
        title="Détermination des coefficients de convection d'un alliage sodium-potassium "
              "dans un tube circulaire",
        publication="Int. J. Heat Mass Transfer", volume="8", pages="937-951",
        doi="10.1016/0017-9310(65)90077-3", access=_PAYWALLED,
    ),
    Reference(
        key="Seban1951", authors=("R. A. Seban", "T. T. Shimazaki"), year=1951,
        title="Heat Transfer to a Fluid Flowing Turbulently in a Smooth Pipe With Walls at "
              "Constant Temperature",
        publication="Trans. ASME", volume="73", pages="803-807",
        doi="10.1115/1.4016437", access=_PAYWALLED,
    ),
    Reference(
        key="Kays1993", authors=("W. M. Kays", "M. E. Crawford"), year=1993,
        title="Convective Heat and Mass Transfer", publication="3rd ed., McGraw-Hill, New York",
        url="https://search.worldcat.org/search?q=Convective+Heat+and+Mass+Transfer+Kays+Crawford+1993",
        access="print book (libraries)",
    ),
    Reference(
        key="Kays1985", authors=("W. M. Kays", "H. C. Perkins"), year=1985,
        title="Forced Convection, Internal Flow in Ducts",
        publication="in W. M. Rohsenow, J. P. Hartnett and E. N. Ganić, Eds., Handbook of Heat "
                    "Transfer Fundamentals, 2nd ed., Chap. 7, McGraw-Hill, New York",
        url="https://search.worldcat.org/search?q=Handbook+of+Heat+Transfer+Fundamentals+Rohsenow+Hartnett+Ganic",
        access="print book (libraries)",
        note="Bergman et al.'s annulus tables credit the chapter's first edition (1973)",
    ),
    Reference(
        key="Shah1987", authors=("R. K. Shah", "S. D. Joshi"), year=1987,
        title="Convective Heat Transfer in Curved Ducts",
        publication="in S. Kakaç, R. K. Shah and W. Aung, Eds., Handbook of Single-Phase "
                    "Convective Heat Transfer, Chap. 5, Wiley-Interscience, New York",
        url="https://search.worldcat.org/search?q=Handbook+of+Single-Phase+Convective+Heat+Transfer+Kakac",
        access="print book (libraries)",
    ),
    Reference(
        key="Sparrow1962", authors=("E. M. Sparrow", "S. H. Lin"), year=1962,
        title="Laminar Heat Transfer in Tubes Under Slip-Flow Conditions",
        publication="J. Heat Transfer", volume="84", pages="363-369",
        doi="10.1115/1.3684399", access=_PAYWALLED,
    ),
    Reference(
        key="Inman1964", authors=("R. M. Inman",), year=1964,
        title="Laminar Slip Flow Heat Transfer in a Parallel-Plate Channel or a Round Tube "
              "with Uniform Wall Heating",
        publication="NASA TN D-2393, Washington, DC",
        url="https://ntrs.nasa.gov/search?q=%22TN%20D-2393%22", access=_PUBLIC,
    ),
    Reference(
        key="Ostrach1953", authors=("S. Ostrach",), year=1953,
        title="An Analysis of Laminar Free-Convection Flow and Heat Transfer About a Flat "
              "Plate Parallel to the Direction of the Generating Body Force",
        publication="NACA Report 1111, Washington, DC",
        url="https://ntrs.nasa.gov/search?q=%22NACA-TR-1111%22", access=_PUBLIC,
    ),
    Reference(
        key="LeFevre1956", authors=("E. J. LeFevre",), year=1956,
        title="Laminar Free Convection from a Vertical Plane Surface",
        publication="Proc. Ninth Int. Congr. Appl. Mech., Brussels", volume="4", pages="168-174",
        url="https://search.worldcat.org/search?q=Ninth+International+Congress+of+Applied+Mechanics+Brussels+1956",
        access="print proceedings (libraries)",
    ),
    Reference(
        key="McAdams1954", authors=("W. H. McAdams",), year=1954,
        title="Heat Transmission", publication="3rd ed., McGraw-Hill, New York",
        url="https://search.worldcat.org/search?q=Heat+Transmission+McAdams+1954",
        access="print book (libraries)",
    ),
    Reference(
        key="Warner1968", authors=("C. Y. Warner", "V. S. Arpaci"), year=1968,
        title="An Experimental Investigation of Turbulent Natural Convection in Air at Low "
              "Pressure along a Vertical Heated Flat Plate",
        publication="Int. J. Heat Mass Transfer", volume="11", pages="397-406",
        doi="10.1016/0017-9310(68)90084-7", access=_PAYWALLED,
    ),
    Reference(
        key="Bayley1955", authors=("F. J. Bayley",), year=1955,
        title="An Analysis of Turbulent Free-Convection Heat-Transfer",
        publication="Proc. Inst. Mech. Eng.", volume="169", pages="361-370",
        doi="10.1243/PIME_PROC_1955_169_049_02", access=_PAYWALLED,
    ),
    Reference(
        key="Sparrow1956a", authors=("E. M. Sparrow", "J. L. Gregg"), year=1956,
        title="Laminar Free Convection from a Vertical Plate With Uniform Surface Heat Flux",
        publication="Trans. ASME", volume="78", pages="435-440",
        doi="10.1115/1.4013697", access=_PAYWALLED,
    ),
    Reference(
        key="Churchill2002", authors=("S. W. Churchill",), year=2002,
        title="Free Convection Around Immersed Bodies",
        publication="in G. F. Hewitt, Exec. Ed., Heat Exchanger Design Handbook, Section 2.5.7, "
                    "Begell House, New York",
        url="https://search.worldcat.org/search?q=Heat+Exchanger+Design+Handbook+Hewitt+2002",
        access="print book (libraries)",
    ),
    Reference(
        key="Churchill2002b", authors=("S. W. Churchill",), year=2002,
        title="Combined Free and Forced Convection around Immersed Bodies",
        publication="in G. F. Hewitt, Exec. Ed., Heat Exchanger Design Handbook, Section 2.5.9, "
                    "Begell House, New York",
        url="https://search.worldcat.org/search?q=Heat+Exchanger+Design+Handbook+Hewitt+2002",
        access="print book (libraries)",
    ),
    Reference(
        key="Elenbaas1942", authors=("W. Elenbaas",), year=1942,
        title="Heat Dissipation of Parallel Plates by Free Convection",
        publication="Physica", volume="9", pages="1-28",
        doi="10.1016/S0031-8914(42)90053-3", access=_PAYWALLED,
    ),
    Reference(
        key="BarCohen1984", authors=("A. Bar-Cohen", "W. M. Rohsenow"), year=1984,
        title="Thermally Optimum Spacing of Vertical, Natural Convection Cooled, Parallel Plates",
        publication="J. Heat Transfer", volume="106", pages="116-123",
        doi="10.1115/1.3246622", access=_PAYWALLED,
    ),
    Reference(
        key="Azevedo1985", authors=("L. F. A. Azevedo", "E. M. Sparrow"), year=1985,
        title="Natural Convection in Open-Ended Inclined Channels",
        publication="J. Heat Transfer", volume="107", pages="893-901",
        doi="10.1115/1.3247518", access=_PAYWALLED,
    ),
    Reference(
        key="Globe1959", authors=("S. Globe", "D. Dropkin"), year=1959,
        title="Natural-Convection Heat Transfer in Liquids Confined by Two Horizontal Plates "
              "and Heated From Below",
        publication="J. Heat Transfer", volume="81", pages="24-28",
        doi="10.1115/1.4008124", access=_PAYWALLED,
    ),
    Reference(
        key="Catton1978", authors=("I. Catton",), year=1978,
        title="Natural Convection in Enclosures",
        publication="Proc. 6th Int. Heat Transfer Conf., Toronto", volume="6", pages="13-31",
        doi="10.1615/IHTC6.2350", access=_PAYWALLED,
    ),
    Reference(
        key="MacGregor1969", authors=("R. K. MacGregor", "A. F. Emery"), year=1969,
        title="Free Convection Through Vertical Plane Layers: Moderate and High Prandtl Number "
              "Fluids",
        publication="J. Heat Transfer", volume="91", pages="391-401",
        doi="10.1115/1.3580194", access=_PAYWALLED,
    ),
    Reference(
        key="Hollands1976", authors=("K. G. T. Hollands", "T. E. Unny", "G. D. Raithby", "L. Konicek"),
        year=1976, title="Free Convective Heat Transfer Across Inclined Air Layers",
        publication="J. Heat Transfer", volume="98", pages="189-193",
        doi="10.1115/1.3450517", access=_PAYWALLED,
    ),
    Reference(
        key="Ayyaswamy1973", authors=("P. S. Ayyaswamy", "I. Catton"), year=1973,
        title="The Boundary-Layer Regime for Natural Convection in a Differentially Heated, "
              "Tilted Rectangular Cavity",
        publication="J. Heat Transfer", volume="95", pages="543-545",
        doi="10.1115/1.3450107", access=_PAYWALLED,
    ),
    Reference(
        key="Arnold1975", authors=("J. N. Arnold", "I. Catton", "D. K. Edwards"), year=1975,
        title="Experimental Investigation of Natural Convection in Inclined Rectangular Regions "
              "of Differing Aspect Ratios",
        publication="ASME Paper 75-HT-62, American Society of Mechanical Engineers, New York",
        url="https://search.worldcat.org/search?q=Natural+Convection+in+Inclined+Rectangular+Regions+of+Differing+Aspect+Ratios",
        access="print paper (libraries)",
    ),
    Reference(
        key="Raithby1975", authors=("G. D. Raithby", "K. G. T. Hollands"), year=1975,
        title="A General Method of Obtaining Approximate Solutions to Laminar and Turbulent "
              "Free Convection Problems",
        publication="Adv. Heat Transfer", volume="11", pages="265-315",
        doi="10.1016/S0065-2717(08)70076-5", access=_PAYWALLED,
    ),
    Reference(
        key="Gebhart1988", authors=("B. Gebhart", "Y. Jaluria", "R. L. Mahajan", "B. Sammakia"),
        year=1988, title="Buoyancy-Induced Flows and Transport",
        publication="Hemisphere, Washington, DC",
        url="https://search.worldcat.org/search?q=Buoyancy-Induced+Flows+and+Transport+Gebhart",
        access="print book (libraries)",
    ),
    # ---- boiling and condensation (Bergman, Chapter 10)
    Reference(
        key="Rohsenow1952", authors=("W. M. Rohsenow",), year=1952,
        title="A Method of Correlating Heat-Transfer Data for Surface Boiling of Liquids",
        publication="Trans. ASME", volume="74", pages="969-976",
        doi="10.1115/1.4015984", access=_PAYWALLED,
    ),
    Reference(
        key="Kutateladze1948", authors=("S. S. Kutateladze",), year=1948,
        title="On the Transition to Film Boiling under Natural Convection",
        publication="Kotloturbostroenie", volume="3", pages="10",
        note="in Russian",
        url="https://search.worldcat.org/search?q=Kotloturbostroenie",
        access="print journal (libraries)",
    ),
    Reference(
        key="Zuber1958", authors=("N. Zuber",), year=1958,
        title="On the Stability of Boiling Heat Transfer",
        publication="Trans. ASME", volume="80", pages="711-720",
        doi="10.1115/1.4012484", access=_PAYWALLED,
    ),
    Reference(
        key="Lienhard1987", authors=("J. H. Lienhard",), year=1987,
        title="A Heat Transfer Textbook", publication="2nd ed., Prentice-Hall, Englewood Cliffs, NJ",
        note="later editions (J. H. Lienhard IV and J. H. Lienhard V) are free to read online",
        url="https://ahtt.mit.edu/", access="free online (later editions)",
    ),
    Reference(
        key="Berenson1960", authors=("P. J. Berenson",), year=1960,
        title="Transition boiling heat transfer from a horizontal surface",
        publication="Heat Transfer Laboratory Technical Report No. 17, MIT",
        url="https://dspace.mit.edu/handle/1721.1/61478", access="free to read",
    ),
    Reference(
        key="Gerstmann1965", authors=("J. Gerstmann", "P. Griffith"), year=1965,
        title="The effects of surface instabilities on laminar film condensation",
        publication="Heat Transfer Laboratory Technical Report No. 5050-36, MIT",
        url="https://dspace.mit.edu/handle/1721.1/61500", access="free to read",
    ),
    Reference(
        key="HsuGraham1961", authors=("Y. Y. Hsu", "R. W. Graham"), year=1961,
        title="An Analytical and Experimental Study of the Thermal Boundary Layer and Ebullition Cycle in Nucleate Boiling",
        publication="NASA Technical Note D-594",
        url="https://catalog.hathitrust.org/Record/011449142", access="in libraries",
    ),
    Reference(
        key="Hsu1962", authors=("Y. Y. Hsu",), year=1962,
        title="On the Size Range of Active Nucleation Cavities on a Heating Surface",
        publication="J. Heat Transfer", volume="84", pages="207-216",
        doi="10.1115/1.3684339", access=_PAYWALLED,
    ),
    Reference(
        key="BerglesRohsenow1964", authors=("A. E. Bergles", "W. M. Rohsenow"), year=1964,
        title="The Determination of Forced-Convection Surface-Boiling Heat Transfer",
        publication="J. Heat Transfer", volume="86", pages="365-372",
        doi="10.1115/1.3688697", access=_PAYWALLED,
    ),
    Reference(
        key="SatoMatsumura1964", authors=("T. Sato", "H. Matsumura"), year=1964,
        title="On the Conditions of Incipient Subcooled-Boiling with Forced Convection",
        publication="Bulletin of JSME", volume="7(26)", pages="392-398",
        doi="10.1299/jsme1958.7.392", access="free to read (J-STAGE)",
    ),
    Reference(
        key="DavisAnderson1966", authors=("E. J. Davis", "G. H. Anderson"), year=1966,
        title="The Incipience of Nucleate Boiling in Forced Convection Flow",
        publication="AIChE J.", volume="12(4)", pages="774-780",
        doi="10.1002/aic.690120426", access=_PAYWALLED,
    ),
    Reference(
        key="Attinger2014", authors=("D. Attinger", "C. Frankiewicz", "A. R. Betz", "T. M. Schutzius", "R. Ganguly",
                                     "A. Das", "C.-J. Kim", "C. M. Megaridis"), year=2014,
        title="Surface Engineering for Phase Change Heat Transfer: A Review",
        publication="MRS Energy & Sustainability", volume="1",
        doi="10.1557/mre.2014.9", url="https://arxiv.org/abs/1409.5363", access="free to read (arXiv:1409.5363)",
    ),
    Reference(
        key="Forrest2016", authors=("E. C. Forrest", "S. M. Don", "L.-W. Hu", "J. Buongiorno", "T. J. McKrell"), year=2016,
        title="Effect of Surface Oxidation on the Onset of Nucleate Boiling in a Materials Test Reactor Coolant Channel",
        publication="J. Nuclear Engineering and Radiation Science", volume="2(2)", pages="021001",
        doi="10.1115/1.4031503", url="https://www.osti.gov/biblio/1259849",
        access="free to read (accepted manuscript; the equations' and pages' numbers are the manuscript's)",
    ),
    Reference(
        key="Han2024", authors=("K. Han", "B. Hardy"), year=2024,
        title="The Onset of Nucleate Boiling Prediction in a Mini Channel with the Eulerian Multiphase Flow",
        publication="International Journal of Transport Phenomena", volume="15",
        url="https://www.osti.gov/biblio/2426291", access="free to read (accepted manuscript)",
    ),
    Reference(
        key="Berenson1961", authors=("P. J. Berenson",), year=1961,
        title="Film-Boiling Heat Transfer From a Horizontal Surface",
        publication="J. Heat Transfer", volume="83", pages="351-358",
        doi="10.1115/1.3682280", access=_PAYWALLED,
    ),
    Reference(
        key="Bromley1950", authors=("L. A. Bromley",), year=1950,
        title="Heat Transfer in Stable Film Boiling",
        publication="Chem. Eng. Prog.", volume="46", pages="221-227",
        url="https://search.worldcat.org/search?q=Chemical+Engineering+Progress+1950",
        access="print journal (libraries)",
    ),
    Reference(
        key="Lienhard1976", authors=("J. H. Lienhard", "R. Eichhorn"), year=1976,
        title="Peak Boiling Heat Flux on Cylinders in a Cross Flow",
        publication="Int. J. Heat Mass Transfer", volume="19", pages="1135-1142",
        doi="10.1016/0017-9310(76)90146-0", access=_PAYWALLED,
    ),
    Reference(
        key="Kandlikar1990", authors=("S. G. Kandlikar",), year=1990,
        title="A General Correlation for Saturated Two-Phase Flow Boiling Heat Transfer Inside "
              "Horizontal and Vertical Tubes",
        publication="J. Heat Transfer", volume="112", pages="219-228",
        doi="10.1115/1.2910348", access=_PAYWALLED,
    ),
    Reference(
        key="Kandlikar1999", authors=("S. G. Kandlikar", "H. Nariai"), year=1999,
        title="Flow Boiling in Circular Tubes",
        publication="in S. G. Kandlikar, M. Shoji, and V. K. Dhir, Eds., Handbook of Phase "
                    "Change: Boiling and Condensation, Chap. 15, Taylor & Francis, New York",
        url="https://search.worldcat.org/search?q=Handbook+of+Phase+Change+Boiling+and+Condensation",
        access="print book (libraries)",
    ),
    Reference(
        key="Nusselt1916", authors=("W. Nusselt",), year=1916,
        title="Die Oberflächenkondensation des Wasserdampfes",
        publication="Z. Ver. Deut. Ing.", volume="60", pages="541-546, 569-575",
        note="in German",
        url="https://search.worldcat.org/search?q=Zeitschrift+des+Vereines+deutscher+Ingenieure+1916",
        access="print journal (libraries)",
    ),
    Reference(
        key="Rohsenow1956", authors=("W. M. Rohsenow",), year=1956,
        title="Heat Transfer and Temperature Distribution in Laminar-Film Condensation",
        publication="Trans. ASME", volume="78", pages="1645-1648",
        doi="10.1115/1.4014125", access=_PAYWALLED,
    ),
    Reference(
        key="Kutateladze1963", authors=("S. S. Kutateladze",), year=1963,
        title="Fundamentals of Heat Transfer", publication="Academic Press, New York",
        url="https://search.worldcat.org/search?q=Fundamentals+of+Heat+Transfer+Kutateladze",
        access="print book (libraries)",
    ),
    Reference(
        key="Labuntsov1957", authors=("D. A. Labuntsov",), year=1957,
        title="Heat Transfer in Film Condensation of Pure Steam on Vertical Surfaces and "
              "Horizontal Tubes",
        publication="Teploenergetika", volume="4", pages="72-80",
        note="in Russian",
        url="https://search.worldcat.org/search?q=Teploenergetika+1957",
        access="print journal (libraries)",
    ),
    Reference(
        key="Popiel1975", authors=("Cz. O. Popiel", "L. Boguslawski"), year=1975,
        title="Heat Transfer by Laminar Film Condensation on Sphere Surfaces",
        publication="Int. J. Heat Mass Transfer", volume="18", pages="1486-1488",
        doi="10.1016/0017-9310(75)90265-3", access=_PAYWALLED,
    ),
    Reference(
        key="Dhir1971", authors=("V. K. Dhir", "J. H. Lienhard"), year=1971,
        title="Laminar Film Condensation on Plane and Axisymmetric Bodies in Nonuniform Gravity",
        publication="J. Heat Transfer", volume="93", pages="97-100",
        doi="10.1115/1.3449773", access=_PAYWALLED,
    ),
    Reference(
        key="Rose1994", authors=("J. W. Rose",), year=1994,
        title="An Approximate Equation for the Vapour-Side Heat-Transfer Coefficient for "
              "Condensation on Low-Finned Tubes",
        publication="Int. J. Heat Mass Transfer", volume="37", pages="865-875",
        doi="10.1016/0017-9310(94)90122-8", access=_PAYWALLED,
    ),
    Reference(
        key="Murase2006", authors=("T. Murase", "H. S. Wang", "J. W. Rose"), year=2006,
        title="Effect of Inundation for Condensation of Steam on Smooth and Enhanced Condenser "
              "Tubes",
        publication="Int. J. Heat Mass Transfer", volume="49", pages="3180-3189",
        doi="10.1016/j.ijheatmasstransfer.2006.02.003", access=_PAYWALLED,
    ),
    Reference(
        key="Dobson1998", authors=("M. K. Dobson", "J. C. Chato"), year=1998,
        title="Condensation in Smooth Horizontal Tubes",
        publication="J. Heat Transfer", volume="120", pages="193-213",
        doi="10.1115/1.2830043", access=_PAYWALLED,
    ),
    Reference(
        key="Griffith1990", authors=("P. Griffith",), year=1990,
        title="Dropwise Condensation",
        publication="in G. F. Hewitt, Exec. Ed., Heat Exchanger Design Handbook, Section 2.6.5, "
                    "Hemisphere, New York",
        url="https://search.worldcat.org/search?q=Heat+Exchanger+Design+Handbook+Hewitt",
        access="print book (libraries)",
    ),
    Reference(
        key="Vachon1968", authors=("R. I. Vachon", "G. H. Nix", "G. E. Tanger"), year=1968,
        title="Evaluation of Constants for the Rohsenow Pool-Boiling Correlation",
        publication="J. Heat Transfer", volume="90", pages="239-246",
        doi="10.1115/1.3597489", access=_PAYWALLED,
    ),
    Reference(
        key="Collier1996", authors=("J. G. Collier", "J. R. Thome"), year=1996,
        title="Convective Boiling and Condensation",
        publication="3rd ed., Oxford University Press, New York",
        url="https://search.worldcat.org/search?q=Convective+Boiling+and+Condensation+Collier+Thome",
        access="print book (libraries)",
    ),
    # ---- fins (kilojoule.formulas, heat_transfer)
    Reference(
        key="Harper1922", authors=("D. R. Harper", "W. B. Brown"), year=1922,
        title="Mathematical Equations for Heat Conduction in the Fins of Air-Cooled Engines",
        publication="National Advisory Committee for Aeronautics, Washington, DC",
        volume="NACA Report 158", url="https://ntrs.nasa.gov/citations/19930091223", label="NACA Report 158",
        access="public (NASA NTRS: government public use permitted)",
        note="the fin of uniform cross section, its tip conditions, and the corrected length that "
             "stands in for a convecting tip",
    ),
    Reference(
        key="Gardner1945", authors=("K. A. Gardner",), year=1945,
        title="Efficiency of Extended Surface",
        publication="Transactions of the ASME", volume="67", pages="621-631",
        doi="10.1115/1.4018343", access=_PAYWALLED,
        note="the efficiencies of straight, annular and pin fins of rectangular, triangular "
             "and parabolic profile",
    ),
    Reference(
        key="Schneider1955", authors=("P. J. Schneider",), year=1955,
        title="Conduction Heat Transfer", publication="Addison-Wesley, Reading, MA",
        url="https://search.worldcat.org/search?q=Conduction+Heat+Transfer+Schneider+1955",
        access="print book (libraries)",
        note="when the corrected length's error is negligible; the semi-infinite solid; "
             "conduction shape factors",
    ),
    Reference(
        key="CarslawJaeger1959", authors=("H. S. Carslaw", "J. C. Jaeger"), year=1959,
        title="Conduction of Heat in Solids", publication="2nd ed., Oxford University Press, Oxford",
        url="https://search.worldcat.org/search?q=Conduction+of+Heat+in+Solids+Carslaw+Jaeger",
        access="print book (libraries)",
        note="the semi-infinite solid: a suddenly changed surface temperature, a constant surface "
             "flux, surface convection, and two solids brought into contact",
    ),
    Reference(
        key="Hahne1975", authors=("E. Hahne", "U. Grigull"), year=1975,
        title="Formfaktor und Formwiderstand der stationären mehrdimensionalen Wärmeleitung",
        publication="International Journal of Heat and Mass Transfer", volume="18", pages="751-767",
        doi="10.1016/0017-9310(75)90205-7", access=_PAYWALLED,
        note="conduction shape factors",
    ),
    Reference(
        key="Yovanovich1998", authors=("M. M. Yovanovich",), year=1998,
        title="Conduction and Thermal Contact Resistances (Conductances)",
        publication="Handbook of Heat Transfer, 3rd ed., W. M. Rohsenow, J. P. Hartnett and Y. I. Cho, "
                    "eds., McGraw-Hill, New York, pp. 3.1-3.73",
        url="https://search.worldcat.org/search?q=Handbook+of+Heat+Transfer+Rohsenow+Hartnett+Cho+1998",
        access="print book (libraries)",
        note="dimensionless conduction heat rates of objects in an infinite medium",
    ),
    Reference(
        key="Lavine2008", authors=("A. S. Lavine", "T. L. Bergman"), year=2008,
        title="Small and Large Time Solutions for Surface Temperature, Surface Heat Flux, and Energy "
              "Input in Transient, One-Dimensional Heat Conduction",
        publication="Journal of Heat Transfer", volume="130", pages="101302",
        doi="10.1115/1.2945902", access=_PAYWALLED,
        note="transient heat rates of a plane wall, cylinder and sphere at a constant surface "
             "temperature or heat flux, and their approximations",
    ),
    # ---- radiation (kilojoule.formulas, heat_transfer)
    Reference(
        key="SiegelHowell1968", authors=("R. Siegel", "J. R. Howell"), year=1968,
        title="Thermal Radiation Heat Transfer, Volume I: The Blackbody, Electromagnetic Theory, "
              "and Material Properties; Volume II: Radiation Exchange Between Surfaces and in Enclosures",
        publication="NASA, Washington, DC", volume="NASA SP-164",
        url="https://ntrs.nasa.gov/search?q=%22SP-164%22%20thermal%20radiation%20heat%20transfer",
        access="public (NASA NTRS: government public use permitted)",
        note="blackbody emission (Planck, Wien, Stefan-Boltzmann, band fractions), surface "
             "properties, view factor relations, and exchange in gray enclosures; Volume II is 1969",
    ),
    Reference(
        key="HamiltonMorgan1952", authors=("D. C. Hamilton", "W. R. Morgan"), year=1952,
        title="Radiant-Interchange Configuration Factors",
        publication="National Advisory Committee for Aeronautics, Washington, DC", volume="NACA TN 2836",
        url="https://ntrs.nasa.gov/search?q=%22Radiant-interchange%20configuration%20factors%22",
        access="public (NASA NTRS: government public use permitted)",
        note="view factors between rectangles, disks and other surfaces",
    ),
    Reference(
        key="DuffieBeckman2013", authors=("J. A. Duffie", "W. A. Beckman"), year=2013,
        title="Solar Engineering of Thermal Processes, 4th ed.", publication="Wiley, Hoboken, NJ",
        url="https://search.worldcat.org/search?q=Solar+Engineering+of+Thermal+Processes+Duffie+Beckman",
        access="print book (libraries)",
        note="sun angles, solar time, sky temperature, radiation on tilted surfaces and flat-plate collectors",
    ),
    # ---- thermodynamics
    Reference(
        key="Smith2018", authors=("J. M. Smith", "H. C. Van Ness", "M. M. Abbott", "M. T. Swihart"), year=2018,
        title="Introduction to Chemical Engineering Thermodynamics, 8th ed.", publication="McGraw-Hill, New York",
        url="https://search.worldcat.org/search?q=Introduction+to+Chemical+Engineering+Thermodynamics+Smith+Van+Ness+Abbott+Swihart", access="print book (libraries)",
        note="the cubic equations of state and the generalized second virial coefficient",
    ),
    Reference(
        key="PengRobinson1976", authors=("D.-Y. Peng", "D. B. Robinson"), year=1976,
        title="A New Two-Constant Equation of State",
        publication="Industrial & Engineering Chemistry Fundamentals", volume="15", pages="59-64",
        doi="10.1021/i160057a011", access=_PAYWALLED,
    ),
    Reference(
        key="ASHRAE2021", authors=("ASHRAE",), year=2021,
        title="ASHRAE Handbook: Fundamentals, ch. 1, Psychrometrics",
        publication="American Society of Heating, Refrigerating and Air-Conditioning Engineers, Peachtree Corners, GA",
        url="https://search.worldcat.org/search?q=ASHRAE+Handbook+Fundamentals+2021", access="print book (libraries)",
    ),
    Reference(
        key="Braun1989", authors=("J. E. Braun", "S. A. Klein", "J. W. Mitchell"), year=1989,
        title="Effectiveness Models for Cooling Towers and Cooling Coils",
        publication="ASHRAE Transactions", volume="95 (2)", pages="164-174",
        url="https://search.worldcat.org/search?q=ASHRAE+Transactions+1989+Braun+Klein+Mitchell+Effectiveness+models+for+cooling+towers+and+cooling+coils",
        access="print (libraries)",
    ),
    Reference(
        key="Merkel1925", authors=("F. Merkel",), year=1925,
        title="Verdunstungskühlung", publication="VDI-Forschungsheft 275, VDI-Verlag, Berlin",
        url="https://search.worldcat.org/search?q=Merkel+Verdunstungsk%C3%BChlung+1925",
        access="print (libraries)",
    ),
    Reference(
        key="Kloppers2005", authors=("J. C. Kloppers", "D. G. Kröger"), year=2005,
        title="A Critical Investigation into the Heat and Mass Transfer Analysis of Counterflow Wet-Cooling Towers",
        publication="Int. J. Heat Mass Transfer", volume="48", pages="765-777",
        doi="10.1016/j.ijheatmasstransfer.2004.09.004", access=_PAYWALLED,
    ),
    Reference(
        key="Erens1989", authors=("P. J. Erens", "A. A. Dreyer"), year=1989,
        title="A General Approach for the Rating of Evaporative Closed Circuit Coolers",
        publication="R&D Journal", volume="5", pages="1-10",
        url="https://scielo.org.za/scielo.php?script=sci_arttext&pid=S2309-89881989000100001",
        access="free to read",
    ),
    Reference(
        key="Mizushina1967", authors=("T. Mizushina", "R. Ito", "H. Miyashita"), year=1967,
        title="Experimental Study of an Evaporative Cooler",
        publication="International Chemical Engineering", volume="7 (4)",
        url="https://search.worldcat.org/search?q=Mizushina+Ito+Miyashita+Experimental+study+of+an+evaporative+cooler",
        access="print (libraries)",
    ),
    Reference(
        key="Parker1961", authors=("R. O. Parker", "R. E. Treybal"), year=1961,
        title="The Heat, Mass Transfer Characteristics of Evaporative Coolers",
        publication="Chemical Engineering Progress Symposium Series", volume="57 (32)",
        url="https://search.worldcat.org/search?q=Parker+Treybal+heat+mass+transfer+characteristics+of+evaporative+coolers",
        access="print (libraries)",
    ),
    Reference(
        key="AHRI2018", authors=("AHRI",), year=2018,
        title="Performance Rating of Air-to-Air Exchangers for Energy Recovery Ventilation Equipment",
        publication="AHRI Standard 1060 (I-P), Air-Conditioning, Heating, and Refrigeration Institute, Arlington, VA",
        url="https://www.ahrinet.org/system/files/2023-06/AHRI_Standard_1060_I-P_2018_0.pdf",
        access="free to read",
    ),
    Reference(
        key="Threlkeld1970", authors=("J. L. Threlkeld",), year=1970,
        title="Thermal Environmental Engineering", publication="2nd ed., Prentice-Hall, Englewood Cliffs, NJ",
        url="https://search.worldcat.org/search?q=Thermal+Environmental+Engineering+Threlkeld",
        access="print book (libraries)",
    ),
    # ---- fluid mechanics
    Reference(
        key="USStandardAtmosphere1976", authors=("NOAA", "NASA", "USAF"), year=1976,
        title="U.S. Standard Atmosphere, 1976",
        publication="U.S. Government Printing Office, Washington, DC", volume="NOAA-S/T 76-1562",
        url="https://ntrs.nasa.gov/search?q=%22U.S.%20Standard%20Atmosphere%2C%201976%22",
        access="public (NASA NTRS: a work of the U.S. government)",
    ),
    Reference(
        key="White2016", authors=("F. M. White",), year=2016,
        title="Fluid Mechanics, 8th ed.", publication="McGraw-Hill, New York",
        url="https://search.worldcat.org/search?q=Fluid+Mechanics+White+8th+edition", access="print book (libraries)",
    ),
    Reference(
        key="White2006", authors=("F. M. White",), year=2006,
        title="Viscous Fluid Flow, 3rd ed.", publication="McGraw-Hill, New York",
        url="https://search.worldcat.org/search?q=Viscous+Fluid+Flow+White+3rd+edition", access="print book (libraries)",
    ),
    Reference(
        key="Miller1983", authors=("R. W. Miller",), year=1983,
        title="Flow Measurement Engineering Handbook", publication="McGraw-Hill, New York",
        url="https://search.worldcat.org/search?q=Flow+Measurement+Engineering+Handbook+Miller", access="print book (libraries)",
    ),
    Reference(
        key="Churchill1977b", authors=("S. W. Churchill",), year=1977,
        title="Friction-Factor Equation Spans All Fluid-Flow Regimes",
        publication="Chemical Engineering", volume="84 (24)", pages="91-92",
        url="https://search.worldcat.org/search?q=Chemical+Engineering+1977+Churchill+Friction-factor+equation+spans+all+fluid-flow+regimes",
        access="print (libraries)",
    ),
    Reference(
        key="CliftGraceWeber1978", authors=("R. Clift", "J. R. Grace", "M. E. Weber"), year=1978,
        title="Bubbles, Drops, and Particles", publication="Academic Press, New York",
        url="https://search.worldcat.org/search?q=Bubbles+Drops+and+Particles+Clift+Grace+Weber", access="print book (libraries)",
    ),
    Reference(
        key="Hoerner1965", authors=("S. F. Hoerner",), year=1965,
        title="Fluid-Dynamic Drag", publication="published by the author, Midland Park, NJ",
        url="https://search.worldcat.org/search?q=Fluid-Dynamic+Drag+Hoerner", access="print book (libraries)",
    ),
    Reference(
        key="WilliamsHazen1933", authors=("G. S. Williams", "A. Hazen"), year=1933,
        title="Hydraulic Tables, 3rd ed.", publication="Wiley, New York",
        url="https://search.worldcat.org/search?q=Hydraulic+Tables+Williams+Hazen", access="print book (libraries)",
    ),
    Reference(
        key="Chow1959", authors=("V. T. Chow",), year=1959,
        title="Open-Channel Hydraulics", publication="McGraw-Hill, New York",
        url="https://search.worldcat.org/search?q=Open-Channel+Hydraulics+Chow+1959", access="print book (libraries)",
    ),
    Reference(
        key="Ames1953", authors=("Ames Research Staff",), year=1953,
        title="Equations, Tables, and Charts for Compressible Flow",
        publication="National Advisory Committee for Aeronautics, Washington, DC", volume="NACA Report 1135",
        url="https://ntrs.nasa.gov/search?q=%22Equations%2C%20tables%2C%20and%20charts%20for%20compressible%20flow%22",
        access="public (NASA NTRS: government public use permitted)",
        note="isentropic flow, normal and oblique shocks, the Prandtl-Meyer function",
    ),
    Reference(
        key="Ergun1952", authors=("S. Ergun",), year=1952,
        title="Fluid Flow Through Packed Columns",
        publication="Chemical Engineering Progress", volume="48 (2)", pages="89-94",
        url="https://search.worldcat.org/search?q=Chemical+Engineering+Progress+1952+Ergun+Fluid+flow+through+packed+columns", access="print (libraries)",
    ),
    Reference(
        key="WenYu1966", authors=("C. Y. Wen", "Y. H. Yu"), year=1966,
        title="A Generalized Method for Predicting the Minimum Fluidization Velocity",
        publication="AIChE Journal", volume="12", pages="610-612",
        doi="10.1002/aic.690120343", access=_PAYWALLED,
    ),
    Reference(
        key="ReaderHarris1990", authors=("M. J. Reader-Harris", "J. A. Sattary"), year=1990,
        title="The orifice plate discharge coefficient equation",
        publication="Flow Meas. Instrum.", volume="1", pages="67-76",
        doi="10.1016/0955-5986(90)90031-2", access=_PAYWALLED,
    ),
    # ---- compact surfaces, two-phase flow, heat sinks
    Reference(
        key="ManglikBergles1995", authors=("R. M. Manglik", "A. E. Bergles"), year=1995,
        title="Heat Transfer and Pressure Drop Correlations for the Rectangular Offset Strip Fin Compact Heat Exchanger",
        publication="Experimental Thermal and Fluid Science", volume="10", pages="171-180",
        url="https://www.sciencedirect.com/journal/experimental-thermal-and-fluid-science/vol/10/issue/2", access=_PAYWALLED,
    ),
    Reference(
        key="ChangWang1997", authors=("Y.-J. Chang", "C.-C. Wang"), year=1997,
        title="A Generalized Heat Transfer Correlation for Louver Fin Geometry",
        publication="Int. J. Heat Mass Transfer", volume="40", pages="533-544",
        doi="10.1016/0017-9310(96)00116-0", access=_PAYWALLED,
    ),
    Reference(
        key="BriggsYoung1963", authors=("D. E. Briggs", "E. H. Young"), year=1963,
        title="Convection Heat Transfer and Pressure Drop of Air Flowing Across Triangular Pitch Banks of Finned Tubes",
        publication="Chemical Engineering Progress Symposium Series", volume="59 (41)", pages="1-10",
        url="https://search.worldcat.org/search?q=Chemical+Engineering+Progress+Symposium+Series+59+1963+heat+transfer+Houston",
        access="print (libraries)",
    ),
    Reference(
        key="Schmidt1949", authors=("T. E. Schmidt",), year=1949,
        title="Heat Transfer Calculations for Extended Surfaces",
        publication="Refrigerating Engineering", volume="57", pages="351-357",
        url="https://search.worldcat.org/search?q=Refrigerating+Engineering+1949+Schmidt+Heat+transfer+calculations+for+extended+surfaces",
        access="print (libraries)",
        note="the equivalent annular fin of a plate fin around a tube",
    ),
    Reference(
        key="Teertstra1999", authors=("P. Teertstra", "M. M. Yovanovich", "J. R. Culham", "T. Lemczyk"), year=1999,
        title="Analytical Forced Convection Modeling of Plate Fin Heat Sinks",
        publication="Proc. 15th IEEE Semiconductor Thermal Measurement and Management Symposium (SEMI-THERM), San Diego",
        url="https://scilit.com/publications/d6a5eabeeffd6d8022d13649ef2899cb", access=_PAYWALLED,
    ),
    Reference(
        key="Chen1966", authors=("J. C. Chen",), year=1966,
        title="Correlation for Boiling Heat Transfer to Saturated Fluids in Convective Flow",
        publication="Industrial & Engineering Chemistry Process Design and Development", volume="5", pages="322-329",
        doi="10.1021/i260019a023", access=_PAYWALLED,
    ),
    Reference(
        key="KimMudawar2014", authors=("S.-M. Kim", "I. Mudawar"), year=2014,
        title="Review of Databases and Predictive Methods for Heat Transfer in Condensing and Boiling "
              "Mini/Micro-Channel Flows",
        publication="Int. J. Heat Mass Transfer", volume="77", pages="627-652",
        doi="10.1016/j.ijheatmasstransfer.2014.05.036", access=_PAYWALLED,
        note="its Tables 2 and 10 set out the earlier correlations of Shah, Gungor and Winterton, Liu and Winterton and others",
    ),
    Reference(
        key="Butterworth1975", authors=("D. Butterworth",), year=1975,
        title="A Comparison of Some Void-Fraction Relationships for Co-Current Gas-Liquid Flow",
        publication="Int. J. Multiphase Flow", volume="1", pages="845-850",
        doi="10.1016/0301-9322(75)90038-5", access=_PAYWALLED,
    ),
    Reference(
        key="MullerSteinhagenHeck1986", authors=("H. Müller-Steinhagen", "K. Heck"), year=1986,
        title="A Simple Friction Pressure Drop Correlation for Two-Phase Flow in Pipes",
        publication="Chemical Engineering and Processing", volume="20", pages="297-308",
        doi="10.1016/0255-2701(86)80008-3", access=_PAYWALLED,
    ),
    # ---- melting and freezing, bioheat, thermoelectrics, mixtures, heat pipes
    Reference(
        key="AlexiadesSolomon1993", authors=("V. Alexiades", "A. D. Solomon"), year=1993,
        title="Mathematical Modeling of Melting and Freezing Processes",
        publication="Hemisphere, Washington, DC",
        url="https://search.worldcat.org/search?q=Mathematical+Modeling+of+Melting+and+Freezing+Processes+Alexiades+Solomon",
        access="print book (libraries)",
        note="the Stefan and Neumann solutions and the quasi-stationary approximations for slabs, cylinders and spheres",
    ),
    Reference(
        key="Pennes1948", authors=("H. H. Pennes",), year=1948,
        title="Analysis of Tissue and Arterial Blood Temperatures in the Resting Human Forearm",
        publication="Journal of Applied Physiology", volume="1", pages="93-122",
        doi="10.1152/jappl.1948.1.2.93", access=_PAYWALLED,
        note="the bioheat equation",
    ),
    Reference(
        key="Ioffe1957", authors=("A. F. Ioffe",), year=1957,
        title="Semiconductor Thermoelements and Thermoelectric Cooling",
        publication="Infosearch, London",
        url="https://search.worldcat.org/oclc/600476276", access="print book (libraries)",
        note="the figure of merit and the best efficiency and coefficient of performance of thermoelectric devices",
    ),
    Reference(
        key="Maxwell1873", authors=("J. C. Maxwell",), year=1873,
        title="A Treatise on Electricity and Magnetism, vol. 1",
        publication="Clarendon Press, Oxford",
        url="https://search.worldcat.org/search?q=Treatise+on+Electricity+and+Magnetism+Maxwell+1873",
        access="public domain (scans in libraries and online archives)",
        note="art. 314: the conductivity of a medium with small spheres of another dispersed in it",
    ),
    Reference(
        key="Bruggeman1935", authors=("D. A. G. Bruggeman",), year=1935,
        title="Berechnung verschiedener physikalischer Konstanten von heterogenen Substanzen. I. "
              "Dielektrizitätskonstanten und Leitfähigkeiten der Mischkörper aus isotropen Substanzen",
        publication="Annalen der Physik", volume="416", pages="636-679",
        url="https://search.worldcat.org/search?q=Annalen+der+Physik+1935+Bruggeman+Berechnung+verschiedener+physikalischer+Konstanten",
        access=_PAYWALLED,
        note="the effective-medium conductivity of a random mixture",
    ),
    Reference(
        key="HashinShtrikman1962", authors=("Z. Hashin", "S. Shtrikman"), year=1962,
        title="A Variational Approach to the Theory of the Effective Magnetic Permeability of Multiphase Materials",
        publication="Journal of Applied Physics", volume="33", pages="3125-3131",
        doi="10.1063/1.1728579", access=_PAYWALLED,
        note="the tightest bounds on the conductivity of an isotropic mixture of two materials",
    ),
    Reference(
        key="HamiltonCrosser1962", authors=("R. L. Hamilton", "O. K. Crosser"), year=1962,
        title="Thermal Conductivity of Heterogeneous Two-Component Systems",
        publication="Industrial & Engineering Chemistry Fundamentals", volume="1", pages="187-191",
        doi="10.1021/i160003a005", access=_PAYWALLED,
    ),
    Reference(
        key="FlikTien1990", authors=("M. I. Flik", "C. L. Tien"), year=1990,
        title="Size Effect on the Thermal Conductivity of High-Tc Thin-Film Superconductors",
        publication="Journal of Heat Transfer", volume="112", pages="872-881",
        url="https://scilit.com/publications/5bf9a2112b5fd67e311b5c66ceda880b", access=_PAYWALLED,
        note="the conductivity of a film across and along it, from the carriers' mean free path",
    ),
    Reference(
        key="Chi1971", authors=("S. W. Chi",), year=1971,
        title="Mathematical Modeling of High and Low Temperature Heat Pipes",
        publication="George Washington University, Washington, DC, for NASA", volume="NASA CR-122419",
        url="https://ntrs.nasa.gov/citations/19720019313",
        access="public (NASA NTRS: government public use permitted)",
        note="the heat-transfer limits of heat pipes and the properties of wrapped-screen and grooved wicks",
    ),
    Reference(
        key="VanParidon2024", authors=("A. van Paridon", "G. D'Orazio", "W. R. Sixel", "S. Sobhani"), year=2024,
        title="Intermediate Temperature Ceramic Heat Pipe Modeling and Optimization",
        publication="Thermal and Fluids Analysis Workshop (TFAWS), NASA Glenn Research Center", volume="TFAWS2024-PT-23",
        url="https://tfaws.nasa.gov/wp-content/uploads/TFAWS2024-PT-23-Paper.pdf",
        access="free to read (NASA TFAWS proceedings)",
        note="the limits and wick properties in one place, after Faghri",
    ),
    Reference(
        key="EhlertSmith1993", authors=("J. R. Ehlert", "T. F. Smith"), year=1993,
        title="View Factors for Perpendicular and Parallel Rectangular Plates",
        publication="Journal of Thermophysics and Heat Transfer", volume="7", pages="173-175",
        url="https://ntrs.nasa.gov/citations/19930039496", access=_PAYWALLED,
        note="closed forms for rectangles of any size and offset, after Gross, Spindler and Hahne (1981)",
    ),
    Reference(
        key="Walton2002", authors=("G. N. Walton",), year=2002,
        title="Calculation of Obstructed View Factors by Adaptive Integration",
        publication="National Institute of Standards and Technology, Gaithersburg, MD", volume="NISTIR 6925",
        doi="10.6028/NIST.IR.6925", access="public (NIST: a work of the U.S. government)",
        note="view factors between polygons by contour integration, the inner integral in closed form",
    ),
    Reference(
        key="HowellCatalog", authors=("J. R. Howell",), year=2010,
        title="A Catalog of Radiation Heat Transfer Configuration Factors",
        publication="3rd ed., online, University of Texas at Austin",
        url="https://search.worldcat.org/search?q=Catalog+of+Radiation+Heat+Transfer+Configuration+Factors",
        access="free online (thermalradiation.net); the 1982 print edition in libraries",
        note="view factors of two- and three-dimensional geometries, with the sources of each; "
             "the 1982 McGraw-Hill catalog is the one Bergman cites",
    ),
    Reference(
        key="Hottel1954", authors=("H. C. Hottel",), year=1954,
        title="Radiant-Heat Transmission",
        publication="chapter 4 of W. H. McAdams, Heat Transmission, 3rd ed., McGraw-Hill, New York",
        url="https://search.worldcat.org/search?q=Heat+Transmission+McAdams+1954",
        access="print book (libraries)",
        note="mean beam lengths and the emissivities of water vapor and carbon dioxide; the crossed-strings method",
    ),
    Reference(
        key="KoppLean2011", authors=("G. Kopp", "J. L. Lean"), year=2011,
        title="A new, lower value of total solar irradiance: Evidence and climate significance",
        publication="Geophysical Research Letters", volume="38, L01706",
        doi="10.1029/2010GL045777", access="free to read (AGU)",
        note="the solar constant, 1360.8 W/m^2",
    ),
    # ---- the law of the wall, and dimensional analysis (kilojoule.formulas, fluids)
    Reference(
        key="Spalding1961", authors=("D. B. Spalding",), year=1961,
        title="A Single Formula for the \"Law of the Wall\"",
        publication="J. Appl. Mech.", volume="28", pages="455-458", doi="10.1115/1.3641728", access=_PAYWALLED,
    ),
    Reference(
        key="Buckingham1914", authors=("E. Buckingham",), year=1914,
        title="On Physically Similar Systems; Illustrations of the Use of Dimensional Equations",
        publication="Phys. Rev.", volume="4", pages="345-376", doi="10.1103/PhysRev.4.345", access=_PAYWALLED,
    ),
    # ---- liquids that aren't Newtonian (kilojoule.formulas, fluids)
    Reference(
        key="MetznerReed1955", authors=("A. B. Metzner", "J. C. Reed"), year=1955,
        title="Flow of Non-Newtonian Fluids: Correlation of the Laminar, Transition, and Turbulent-Flow Regions",
        publication="AIChE J.", volume="1", pages="434-440", doi="10.1002/aic.690010409", access=_PAYWALLED,
    ),
    Reference(
        key="DodgeMetzner1959", authors=("D. W. Dodge", "A. B. Metzner"), year=1959,
        title="Turbulent Flow of Non-Newtonian Systems",
        publication="AIChE J.", volume="5", pages="189-204", doi="10.1002/aic.690050214", access=_PAYWALLED,
    ),
    Reference(
        key="Buckingham1921", authors=("E. Buckingham",), year=1921,
        title="On Plastic Flow Through Capillary Tubes",
        publication="Proc. Am. Soc. Test. Mater.", volume="21", pages="1154-1156",
        url="https://search.worldcat.org/search?q=Proceedings+American+Society+for+Testing+Materials+1921",
        access="print journal (libraries)",
    ),
    Reference(
        key="Hanks1963", authors=("R. W. Hanks",), year=1963,
        title="The Laminar-Turbulent Transition for Fluids with a Yield Stress",
        publication="AIChE J.", volume="9", pages="306-309", doi="10.1002/aic.690090307", access=_PAYWALLED,
    ),
    # ---- pipe networks (kilojoule.formulas, fluids)
    Reference(
        key="Cross1936", authors=("H. Cross",), year=1936,
        title="Analysis of Flow in Networks of Conduits or Conductors",
        publication="Univ. of Illinois Engineering Experiment Station Bulletin 286",
        url="https://www.ideals.illinois.edu/items/4876", access="free to read (University of Illinois IDEALS)",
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
    # ---- solid mechanics (kilojoule.formulas, solids)
    Reference(
        key="Timoshenko1955", authors=("S. Timoshenko",), year=1955,
        title="Strength of Materials, Part I: Elementary Theory and Problems, 3rd ed.",
        publication="Van Nostrand, Princeton, NJ",
        url="https://search.worldcat.org/search?q=Strength+of+Materials+Part+I+Timoshenko+3rd+edition",
        access="print book (libraries)",
    ),
    Reference(
        key="Timoshenko1956", authors=("S. Timoshenko",), year=1956,
        title="Strength of Materials, Part II: Advanced Theory and Problems, 3rd ed.",
        publication="Van Nostrand, Princeton, NJ",
        url="https://search.worldcat.org/search?q=Strength+of+Materials+Part+II+Timoshenko+3rd+edition",
        access="print book (libraries)",
        note="curved beams, thick-walled cylinders and shrink fits",
    ),
    Reference(
        key="Timoshenko1959", authors=("S. Timoshenko", "S. Woinowsky-Krieger"), year=1959,
        title="Theory of Plates and Shells, 2nd ed.",
        publication="McGraw-Hill, New York",
        url="https://search.worldcat.org/search?q=Theory+of+Plates+and+Shells+Timoshenko+Woinowsky-Krieger",
        access="print book (libraries)",
    ),
    Reference(
        key="Timoshenko1961", authors=("S. P. Timoshenko", "J. M. Gere"), year=1961,
        title="Theory of Elastic Stability, 2nd ed.",
        publication="McGraw-Hill, New York",
        url="https://search.worldcat.org/search?q=Theory+of+Elastic+Stability+Timoshenko+Gere",
        access="print book (libraries)",
    ),
    Reference(
        key="Timoshenko1970", authors=("S. P. Timoshenko", "J. N. Goodier"), year=1970,
        title="Theory of Elasticity, 3rd ed.",
        publication="McGraw-Hill, New York",
        url="https://search.worldcat.org/search?q=Theory+of+Elasticity+Timoshenko+Goodier+3rd+edition",
        access="print book (libraries)",
        note="torsion of rectangular bars, thick-walled cylinders, rotating disks, the hole in a plate",
    ),
    Reference(
        key="Ramberg1943", authors=("W. Ramberg", "W. R. Osgood"), year=1943,
        title="Description of Stress-Strain Curves by Three Parameters",
        publication="National Advisory Committee for Aeronautics, Washington, DC",
        volume="NACA Technical Note 902",
        url="https://ntrs.nasa.gov/citations/19930081614",
        access="public (NASA NTRS: government public use permitted)",
    ),
    Reference(
        key="Bredt1896", authors=("R. Bredt",), year=1896,
        title="Kritische Bemerkungen zur Drehungselastizität",
        publication="Zeitschrift des Vereines Deutscher Ingenieure",
        volume="40",
        pages="785-790, 813-817",
        url="https://search.worldcat.org/search?q=Zeitschrift+des+Vereines+Deutscher+Ingenieure+1896",
        access="public domain (published before 1929); print (libraries)",
    ),
    Reference(
        key="VonMises1913", authors=("R. von Mises",), year=1913,
        title="Mechanik der festen Körper im plastisch-deformablen Zustand",
        publication="Nachrichten von der Gesellschaft der Wissenschaften zu Göttingen, Mathematisch-Physikalische Klasse",
        pages="582-592",
        url="https://search.worldcat.org/search?q=Mises+Mechanik+der+festen+Körper+im+plastisch-deformablen+Zustand",
        access="public domain (published before 1929); print (libraries)",
    ),
    Reference(
        key="Tresca1864", authors=("H. Tresca",), year=1864,
        title="Mémoire sur l'écoulement des corps solides soumis à de fortes pressions",
        publication="Comptes Rendus de l'Académie des Sciences",
        volume="59",
        pages="754-758",
        url="https://search.worldcat.org/search?q=Tresca+Mémoire+sur+l'écoulement+des+corps+solides+soumis+à+de+fortes+pressions",
        access="public domain (published before 1929); print (libraries)",
    ),
    Reference(
        key="Mohr1900", authors=("O. Mohr",), year=1900,
        title="Welche Umstände bedingen die Elastizitätsgrenze und den Bruch eines Materials?",
        publication="Zeitschrift des Vereines Deutscher Ingenieure",
        volume="44",
        pages="1524-1530, 1572-1577",
        url="https://search.worldcat.org/search?q=Zeitschrift+des+Vereines+Deutscher+Ingenieure+1900",
        access="public domain (published before 1929); print (libraries)",
    ),
    Reference(
        key="Lame1852", authors=("G. Lamé",), year=1852,
        title="Leçons sur la théorie mathématique de l'élasticité des corps solides",
        publication="Bachelier, Paris",
        url="https://search.worldcat.org/search?q=Lamé+Leçons+sur+la+théorie+mathématique+de+l'élasticité+des+corps+solides",
        access="public domain (published before 1929); print (libraries)",
    ),
    Reference(
        key="Euler1744", authors=("L. Euler",), year=1744,
        title="Methodus inveniendi lineas curvas maximi minimive proprietate gaudentes, Additamentum I: De curvis elasticis",
        publication="Bousquet, Lausanne and Geneva",
        url="https://scholarlycommons.pacific.edu/euler-works/65/",
        access="public domain; free to read (Euler Archive, E65)",
    ),
    Reference(
        key="Johnson1893", authors=("J. B. Johnson", "C. W. Bryan", "F. E. Turneaure"), year=1893,
        title="The Theory and Practice of Modern Framed Structures",
        publication="Wiley, New York",
        url="https://search.worldcat.org/search?q=Theory+and+Practice+of+Modern+Framed+Structures+Johnson+Bryan+Turneaure",
        access="public domain (published before 1929); print (libraries)",
        note="the parabolic column formula",
    ),
    Reference(
        key="Castigliano1879", authors=("A. Castigliano",), year=1879,
        title="Théorie de l'équilibre des systèmes élastiques et ses applications",
        publication="A. F. Negro, Turin",
        url="https://search.worldcat.org/search?q=Castigliano+Théorie+de+l'équilibre+des+systèmes+élastiques+et+ses+applications",
        access="public domain (published before 1929); print (libraries)",
    ),
    Reference(
        key="Basquin1910", authors=("O. H. Basquin",), year=1910,
        title="The Exponential Law of Endurance Tests",
        publication="Proceedings of the American Society for Testing Materials",
        volume="10",
        pages="625-630",
        url="https://search.worldcat.org/search?q=Basquin+The+exponential+law+of+endurance+tests",
        access="public domain (published before 1929); print (libraries)",
    ),
    Reference(
        key="Coffin1954", authors=("L. F. Coffin, Jr.",), year=1954,
        title="A Study of the Effects of Cyclic Thermal Stresses on a Ductile Metal",
        publication="Transactions of the ASME",
        volume="76",
        pages="931-950",
        url="https://search.worldcat.org/search?q=Coffin+A+study+of+the+effects+of+cyclic+thermal+stresses+on+a+ductile+metal",
        access="print (libraries)",
    ),
    Reference(
        key="Manson1953", authors=("S. S. Manson",), year=1953,
        title="Behavior of Materials Under Conditions of Thermal Stress",
        publication="National Advisory Committee for Aeronautics, Washington, DC",
        volume="NACA Technical Note 2933",
        url="https://ntrs.nasa.gov/citations/19930092197",
        access="public (NASA NTRS: government public use permitted)",
    ),
    Reference(
        key="Goodman1899", authors=("J. Goodman",), year=1899,
        title="Mechanics Applied to Engineering",
        publication="Longmans, Green and Co., London",
        url="https://search.worldcat.org/search?q=Goodman+Mechanics+Applied+to+Engineering",
        access="public domain (published before 1929); print (libraries)",
    ),
    Reference(
        key="Gerber1874", authors=("W. Gerber",), year=1874,
        title="Bestimmung der zulässigen Spannungen in Eisen-Constructionen",
        publication="Zeitschrift des Bayerischen Architekten- und Ingenieur-Vereins",
        volume="6",
        pages="101-110",
        url="https://search.worldcat.org/search?q=Gerber+Bestimmung+der+zulässigen+Spannungen+in+Eisen-Constructionen",
        access="public domain (published before 1929); print (libraries)",
    ),
    Reference(
        key="Soderberg1930", authors=("C. R. Soderberg",), year=1930,
        title="Factor of Safety and Working Stress",
        publication="Transactions of the ASME",
        volume="52 (APM-52-2)",
        pages="13-28",
        url="https://search.worldcat.org/search?q=Soderberg+Factor+of+safety+and+working+stress",
        access="print (libraries)",
    ),
    Reference(
        key="Palmgren1924", authors=("A. Palmgren",), year=1924,
        title="Die Lebensdauer von Kugellagern",
        publication="Zeitschrift des Vereines Deutscher Ingenieure",
        volume="68 (14)",
        pages="339-341",
        url="https://search.worldcat.org/search?q=Palmgren+Die+Lebensdauer+von+Kugellagern",
        access="public domain (published before 1929); print (libraries)",
    ),
    Reference(
        key="Miner1945", authors=("M. A. Miner",), year=1945,
        title="Cumulative Damage in Fatigue",
        publication="Journal of Applied Mechanics",
        volume="12 (3)",
        pages="A159-A164",
        url="https://search.worldcat.org/search?q=Miner+Cumulative+damage+in+fatigue+Journal+of+Applied+Mechanics+1945",
        access="print (libraries)",
    ),
    Reference(
        key="Peterson1959", authors=("R. E. Peterson",), year=1959,
        title="Notch Sensitivity",
        publication="in G. Sines and J. L. Waisman (eds.), Metal Fatigue, McGraw-Hill, New York",
        pages="293-306",
        url="https://search.worldcat.org/search?q=Metal+Fatigue+Sines+Waisman+1959",
        access="print book (libraries)",
    ),
    Reference(
        key="Kuhn1952", authors=("P. Kuhn", "H. F. Hardrath"), year=1952,
        title="An Engineering Method for Estimating Notch-Size Effect in Fatigue Tests on Steel",
        publication="National Advisory Committee for Aeronautics, Washington, DC",
        volume="NACA Technical Note 2805",
        url="https://ntrs.nasa.gov/citations/19930083528",
        access="public (NASA NTRS: government public use permitted)",
        note="Neuber's form of the notch sensitivity",
    ),
    Reference(
        key="Kirsch1898", authors=("G. Kirsch",), year=1898,
        title="Die Theorie der Elastizität und die Bedürfnisse der Festigkeitslehre",
        publication="Zeitschrift des Vereines Deutscher Ingenieure",
        volume="42",
        pages="797-807",
        url="https://search.worldcat.org/search?q=Zeitschrift+des+Vereines+Deutscher+Ingenieure+1898",
        access="public domain (published before 1929); print (libraries)",
    ),
    Reference(
        key="Heywood1952", authors=("R. B. Heywood",), year=1952,
        title="Designing by Photoelasticity",
        publication="Chapman and Hall, London",
        url="https://search.worldcat.org/search?q=Heywood+Designing+by+Photoelasticity",
        access="print book (libraries)",
    ),
    Reference(
        key="Inglis1913", authors=("C. E. Inglis",), year=1913,
        title="Stresses in a Plate Due to the Presence of Cracks and Sharp Corners",
        publication="Transactions of the Institution of Naval Architects",
        volume="55",
        pages="219-241",
        url="https://search.worldcat.org/search?q=Inglis+Stresses+in+a+plate+due+to+the+presence+of+cracks+and+sharp+corners",
        access="public domain (published before 1929); print (libraries)",
    ),
    Reference(
        key="Griffith1921", authors=("A. A. Griffith",), year=1921,
        title="The Phenomena of Rupture and Flow in Solids",
        publication="Philosophical Transactions of the Royal Society of London A",
        volume="221",
        pages="163-198",
        doi="10.1098/rsta.1921.0006",
        access="free to read (Royal Society)",
    ),
    Reference(
        key="Irwin1957", authors=("G. R. Irwin",), year=1957,
        title="Analysis of Stresses and Strains Near the End of a Crack Traversing a Plate",
        publication="Journal of Applied Mechanics",
        volume="24 (3)",
        pages="361-364",
        url="https://search.worldcat.org/search?q=Irwin+Analysis+of+stresses+and+strains+near+the+end+of+a+crack+traversing+a+plate",
        access="print (libraries)",
    ),
    Reference(
        key="Irwin1960", authors=("G. R. Irwin",), year=1960,
        title="Plastic Zone Near a Crack and Fracture Toughness",
        publication="Proceedings of the 7th Sagamore Ordnance Materials Research Conference, Syracuse University",
        pages="IV-63 to IV-78",
        url="https://search.worldcat.org/search?q=Irwin+Plastic+zone+near+a+crack+and+fracture+toughness+Sagamore+1960",
        access="print (libraries)",
    ),
    Reference(
        key="Feddersen1966", authors=("C. E. Feddersen",), year=1966,
        title="Discussion of 'Plane Strain Crack Toughness Testing of High Strength Metallic Materials'",
        publication="ASTM Special Technical Publication 410, American Society for Testing and Materials, Philadelphia",
        pages="77-79",
        url="https://search.worldcat.org/search?q=Plane+Strain+Crack+Toughness+Testing+of+High+Strength+Metallic+Materials+ASTM+STP+410",
        access="print (libraries)",
        note="the secant form of the finite-width correction",
    ),
    Reference(
        key="ASTME399", authors=(), year=2022,
        title="Standard Test Method for Linear-Elastic Plane-Strain Fracture Toughness of Metallic Materials",
        publication="ASTM International, West Conshohocken, PA",
        volume="ASTM E399",
        url="https://www.astm.org/standards/e399",
        label="ASTM E399",
        access="sold by ASTM; kiloJoule uses only its size requirement",
    ),
    Reference(
        key="Paris1963", authors=("P. Paris", "F. Erdogan"), year=1963,
        title="A Critical Analysis of Crack Propagation Laws",
        publication="Journal of Basic Engineering",
        volume="85 (4)",
        pages="528-533",
        doi="10.1115/1.3656900",
        access="paywalled",
    ),
    Reference(
        key="Hertz1882", authors=("H. Hertz",), year=1882,
        title="Ueber die Berührung fester elastischer Körper",
        publication="Journal für die reine und angewandte Mathematik",
        volume="92",
        pages="156-171",
        doi="10.1515/crll.1882.92.156",
        access="public domain (published before 1929)",
    ),
    Reference(
        key="Johnson1985", authors=("K. L. Johnson",), year=1985,
        title="Contact Mechanics",
        publication="Cambridge University Press, Cambridge",
        doi="10.1017/CBO9781139171731",
        access="paywalled; print book (libraries)",
    ),
    Reference(
        key="Wahl1929", authors=("A. M. Wahl",), year=1929,
        title="Stresses in Heavy Closely Coiled Helical Springs",
        publication="Transactions of the ASME",
        volume="51 (APM-51-17)",
        pages="185-200",
        url="https://search.worldcat.org/search?q=Wahl+Stresses+in+heavy+closely+coiled+helical+springs",
        access="print (libraries)",
    ),
    # ---- software, for kj.Sources(); keyed by name when there's
    # no paper to cite; kiloJoule's own comes from CITATION.cff (kilojoule.references._citation).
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
    Reference(
        key="Schemdraw", authors=("C. J. Delker",), year="2014-2026",
        title="Schemdraw: Electrical circuit schematic drawing", publication="Python package",
        url="https://schemdraw.readthedocs.io", access="MIT License",
    ),
)
