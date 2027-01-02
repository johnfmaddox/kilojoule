---
title: Uncertainty data
updated: 2026-12-29
---

# Uncertainty data

The uncertainties [property values carry](uncertainty.md#properties) and [correlations add](#correlations): what each source reports, where the figure was read, and kiloJoule's own estimates for the sources that state none. This page is written from the data in the package (`tools/build_uncertainty_docs.py`), so it shows what kiloJoule uses.

205 sources and 1041 figures: 74 sources read in full, 67 from the abstract, 27 as quoted by another publication (mostly NIST's WebBook), and 37 that state no uncertainty.

> [!warning] Check before relying on one
>
> The figures have been spot-checked against their sources, not checked one by one. A figure read from an abstract or from another publication is the weakest. To correct one, edit `kilojoule/_uncertainty/data/reported.json` and run this tool.

## kiloJoule's estimates

Used where a source states no uncertainty for a kind of property. A value that uses one says so in its `uncertainty_budget()`, and `kj.Sources()` lists it.

| For | Kind of property | Estimate |
| --- | --- | --- |
| a fluid with an equation of state (CoolProp) | density | 0.5 % |
| a fluid with an equation of state (CoolProp) | heat capacity | 2 % |
| a fluid with an equation of state (CoolProp) | speed of sound | 1 % |
| a fluid with an equation of state (CoolProp) | vapor pressure | 0.5 % |
| a fluid with an equation of state (CoolProp) | viscosity | 5 % |
| a fluid with an equation of state (CoolProp) | thermal conductivity | 5 % |
| a fluid with an equation of state (CoolProp) | surface tension | 3 % |
| a fluid with an equation of state (CoolProp) | expansion coefficient | 3 % |
| an ideal gas (NASA's fits) | heat capacity | 1 % |
| an ideal gas (NASA's fits) | speed of sound | 0.5 % |
| humid air | density | 0.2 % |
| humid air | heat capacity | 1 % |
| humid air | viscosity | 3 % |
| humid air | thermal conductivity | 5 % |
| humid air | humidity | 0.5 % |
| humid air | wet-bulb and dew-point temperature | ±0.1 K |
| a liquid with its own correlations | density | 0.5 % |
| a liquid with its own correlations | heat capacity | 3 % |
| a liquid with its own correlations | viscosity | 5 % |
| a liquid with its own correlations | thermal conductivity | 5 % |
| a liquid with its own correlations | expansion coefficient | 5 % |
| a solid or a surface | density | 1 % |
| a solid or a surface | heat capacity | 5 % |
| a solid or a surface | thermal conductivity | 10 % |
| a solid or a surface | emissivity | ±0.05 |
| a solid or a surface | solar absorptivity | ±0.05 |
| a solid or a surface | electrical conductivity | 5 % |
| a pair of gases | diffusion coefficient | 10 % |

NASA's dilute-gas fits for viscosity and thermal conductivity, which CoolProp's fluids without a transport model and the ideal gases use, state none: kiloJoule uses how far they are from CoolProp's reference models, 1 % and 3 % for simple gases (N2, O2, Ar, He, H2, CH4, Xe, CO2, air) and 7 % and 23 % for polar and many-atom gases.

## What the sources report

For each source: where its figures were read, what it's used for, and each figure with the range it's stated for. Outside every range a source states, the middle one of its figures is used.

### `Herrmann-2009`

Read from: nothing found.

The short version of the RP-1485 final report states no uncertainty for enthalpy, entropy, volume or saturation humidity ratio. The full report and the HVAC&R Research article (2009) weren't available, and may state them.

Seen at: <https://f-m.hszg.de/fileadmin/Redakteure/Fakultaeten/Thermodynamik/Dateien/RP_1485_FINAL_090423_short.pdf>

### `IUPAC-standard-atomic-weights`

Read from: another publication quoting it.

Typical size only, from excerpts of the CIAAW tables: H 1.0080(2), C 12.011(2), N 14.007(1), O 15.999(1), i.e. relative about 0.006 % to 0.02 %; argon (interval 39.792 to 39.963) is the outlier at about 0.2-0.4 %. These are intervals for natural variation, not standard uncertainties.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| molar mass (not used: molar masses are exact in kiloJoule) | 0.006 to 0.02 % (the larger is used) | H, C, N, O |
| molar mass (not used: molar masses are exact in kiloJoule) | 0.4 % | argon (abridged value 39.95 +/- 0.16) |

Seen at: <https://ciaaw.org/abridged-atomic-weights.htm>

### `Schmidt-FPE-1985,Stewart-JPCRD-1991`

Read from: its abstract. Used for: Oxygen.

Abstract of Stewart et al. 1991, which tabulates the Schmidt-Wagner equation. Outside the critical region. Schmidt-Wagner 1985 itself not seen.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.1 % | T ≤ 300 K; p ≤ 80 MPa |
| heat capacity | 2 % | T ≤ 300 K; p ≤ 80 MPa |
| speed of sound | 1 % | T ≤ 300 K; p ≤ 80 MPa |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.555897.pdf>

### `Thol-CES-2015,Thol-CES-2015-CORR,Thol-THESIS-2015`

Read from: the source itself. Used for: EthyleneOxide.

Author preprint of the CES 2015 paper (corrigendum and thesis not seen). Saturated liquid density is called hard to assess. Liquid region rests on simulation data, no uncertainty; larger near critical point.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.1 % | T ≥ 360 K; vapor |
| density | 0.1 to 0.6 % (the larger is used) | T ≤ 360 K; vapor |
| vapor pressure | 0.5 % | T ≤ 300 K |
| vapor pressure | 0.5 to 0.8 % (the larger is used) | T ≥ 300 K |
| saturated liquid density | 0.25 % | T ≤ 300 K; liquid |
| saturated liquid density | 0.25 to 1.5 % (the larger is used) | T ≥ 300 K; liquid |
| speed of sound | 0.15 % | T ≤ 360 K; vapor |
| speed of sound | 0.1 % | T ≥ 360 K; vapor |

Seen at: <https://mb.uni-paderborn.de/fileadmin-mb/tdy/Publikationen/Veroeffentlichungen/eox_feos.pdf>

### `Thol-FPE-2016-MM,Thol-THESIS-2015`

Read from: the source itself. Used for: MM.

Author preprint, conclusions (cp phases recorded as printed there). Valid 220-570 K to 130 MPa; only rough estimates in the simulation-based extension.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| vapor pressure | 0.2 % | T ≤ 410 K |
| vapor pressure | 2 % | T ≥ 410 K |
| density | 0.2 % | liquid |
| density | 1 % | vapor |
| speed of sound | 0.5 % | liquid |
| heat capacity | 0.2 % | vapor |
| heat capacity | 1 % | liquid |

Seen at: <https://mb.uni-paderborn.de/fileadmin-mb/tdy/Publikationen/Veroeffentlichungen/FEOS_Siloxanes.pdf>

### `Velliadou-IJT-2021-xenon,Velliadou-IJT-2021-xenon-CORR`

Read from: the source itself (k=2). Used for: Xenon.

3.6 % over the validated range. Read from the original article; the 2023 correction was not seen. T_min 161.4 K is the xenon triple point, added for the range edge.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 0.2 % | 100 to 5000 K; dilute |
| viscosity | 0.2 to 3.6 % (the larger is used) | 161.4 to 750 K; p ≤ 86 MPa |

Seen at: <https://pmc.ncbi.nlm.nih.gov/articles/PMC8356199>

### Aleksandrov et al. (2011) (`Aleksandrov-TE-2011`)

Read from: nothing found. Used for: n-Undecane.

A summary of the abstract has no figures; the paper wasn't available.

Seen at: <https://link.springer.com/article/10.1134/S0040601511080027>

### Arno Laesecke et al. (1996) (`Laesecke-IJR-1996`)

Read from: its abstract (95 %). Used for: R123.

Stated as how closely the correlation represents the NIST data set, not as a full uncertainty.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 2.22 % | 180 to 480 K; p ≤ 67 MPa |

Seen at: <https://iifiir.org/en/fridoc/an-improved-correlation-for-the-thermal-conductivity-of-hcfc-123-108186>

### Arp et al. (1998) (`Arp-NIST-1998`)

Read from: the source itself. Used for: Helium.

10 % is an estimated maximum for T above 100 K. 8 % is a possible uncertainty proposed by Steward for the low-temperature correlation (data 4-20 K).

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 8 % | 3.5 to 100 K |
| viscosity | 10 % | T ≥ 100 K |

Seen at: <https://nvlpubs.nist.gov/nistpubs/Legacy/TN/nbstechnicalnote1334.pdf>

### Assael et al. (2011) (`Assael-JPCRD-2011-Hydrogen`)

Read from: the source itself (k=2). Used for: Hydrogen, ParaHydrogen.

Lower limit is the triple point where T_min is null. Critical region excluded (much larger there).

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 4 % | 100 to 1000 K; p ≤ 100 MPa; Hydrogen |
| thermal conductivity | 7 % | T ≤ 100 K; p ≤ 12 MPa; Hydrogen |
| thermal conductivity | 4 % | T ≤ 300 K; p ≤ 20 MPa; ParaHydrogen |
| thermal conductivity | 6 % | 400 to 1000 K; p ≤ 100 MPa; ParaHydrogen |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.3606499.pdf>

### Assael et al. (2012) (`Assael-JPCRD-2012-Benzene`)

Read from: the source itself (k=2). Used for: Benzene.

Stated as 'less than'; one passage gives the pressure limit as 500 MPa instead of 350. Much larger in the critical region.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 4.4 % | T ≤ 725 K; p ≤ 350 MPa |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.4755781.pdf>

### Assael et al. (2012) (`Assael-JPCRD-2012-SF6`)

Read from: the source itself (k=2). Used for: SulfurHexafluoride.

Stated as 'less than'. Larger in the critical region.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 4 % | T ≤ 1000 K; p ≤ 150 MPa |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.4708620.pdf>

### Assael et al. (2012) (`Assael-JPCRD-2012-Toluene`)

Read from: the source itself (k=2). Used for: Toluene.

The last 2 % row is for values along the saturation line. 10 % is stated for T>700 K and 500-1000 MPa.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 3 % | T ≤ 550 K; p ≤ 700 MPa; liquid |
| thermal conductivity | 4 % | 550 to 700 K; p ≤ 700 MPa |
| thermal conductivity | 10 % | 700 to 1000 K; 500 to 1000 MPa |
| thermal conductivity | 2 % | liquid |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.3700155.pdf>

### Assael et al. (2013) (`Assael-JPCRD-2013-Ethanol`)

Read from: the source itself (95 %). Used for: Ethanol.

4.6 % is 'less than'; above 473 K and below 298 K at high pressure it is not validated. 2.5 % is for the separate atmospheric-pressure liquid equation.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 4.6 % | 298 to 473 K; p ≤ 245 MPa |
| thermal conductivity | 1.6 % | dilute |
| thermal conductivity | 2.5 % | 275 to 340 K; p ≤ 0.101 MPa; liquid |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.4797368.pdf>

### Assael et al. (2013) (`Assael-JPCRD-2013-Heptane`)

Read from: the source itself (95 %). Used for: n-Heptane.

Stated as 'less than'; abstract calls it coverage factor 2.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 4 % | T ≤ 600 K; p ≤ 250 MPa |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.4794091.pdf>

### Assael et al. (2013) (`Assael-JPCRD-2013-Hexane`)

Read from: the source itself (k=2). Used for: n-Hexane.

Stated as 'less than'.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 6 % | T ≤ 600 K; p ≤ 500 MPa |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.4793335.pdf>

### Assael et al. (2016) (`Assael-JPCRD-2016-Ethylene-Propylene`)

Read from: the source itself (95 %). Used for: Ethylene, Propylene.

Ethylene: authors suggest about 10 % at 200-300 MPa where there are no data. Propylene figure covers gas, liquid and supercritical. Larger in the critical region.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 5 % | 110 to 520 K; p ≤ 200 MPa; liquid; Ethylene |
| thermal conductivity | 5 % | 110 to 520 K; p ≤ 200 MPa; supercritical; Ethylene |
| thermal conductivity | 4 % | 270 to 680 K; p ≤ 0.1 MPa; vapor; Ethylene |
| thermal conductivity | 5 % | 180 to 625 K; p ≤ 50 MPa; Propylene |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.4958984.pdf>

### Assael et al. (2017) (`Assael-JPCRD-2017-undecane`)

Read from: the source itself (95 %). Used for: n-Undecane.

Larger outside validated range and in the critical region. Confidence level: abstract does not restate it for every number. Larger outside validated range and near critical.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 2.4 % | dilute |
| viscosity | 5 % | 260 to 520 K; p ≤ 60 MPa; liquid |
| thermal conductivity | 3 % | dilute |
| thermal conductivity | 3 % | 284 to 677 K; p ≤ 400 MPa; liquid |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.4996885.pdf>

### ASTM D341 (2020) (`ASTMD341`)

Read from: nothing found.

The standard is sold; no percent accuracy seen. Accuracy of extrapolation depends on the two input viscosities.

Seen at: <https://store.astm.org/d0341-20e01.html>

### Avgeri et al. (2014) (`Avgeri-JPCRD-2014-Benzene`)

Read from: the source itself (95 %). Used for: Benzene.

Liquid 288-373 K: 1.8 % to 80 MPa, rising to 3.4 % at 200 MPa. 373-523 K: 2.7 % to 50 MPa, rising to 3.6 % at 300 MPa. Pressure limited to 200 MPa below 350 K.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 1.8 to 3.4 % (the larger is used) | 288 to 373 K; p ≤ 200 MPa; liquid |
| viscosity | 5 % | 288 to 373 K; 200 to 300 MPa; liquid |
| viscosity | 2.7 to 3.6 % (the larger is used) | 373 to 523 K; p ≤ 300 MPa; liquid |
| viscosity | 5 % | 523 to 675 K; liquid |
| viscosity | 0.2 % | 305 to 640 K; p ≤ 0.3 MPa; dilute |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.4892935.pdf>

### Avgeri et al. (2015) (`Avgeri-JPCRD-2015-Toluene`)

Read from: the source itself (95 %). Used for: Toluene.

0.7 % is for saturated liquid. Last row is the overall span given in abstract; intermediate regions are only shown in a figure of the paper.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 0.3 % | 305 to 640 K; p ≤ 0.3 MPa; dilute |
| viscosity | 0.7 % | 263 to 373 K; liquid |
| viscosity | 5 % | 187 to 210 K; p ≤ 15 MPa; liquid |
| viscosity | 0.3 to 5 % (the larger is used) | 178 to 675 K; p ≤ 500 MPa |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.4926955.pdf>

### Axel Polt et al. (1992) (`Polt-CT-1992`)

Read from: nothing found. Used for: CycloPropane, Propyne.

The article wasn't available.

### Balogun et al. (2015) (`Balogun-JPCRD-2015-pxylene`)

Read from: its abstract (k=2). Used for: p-Xylene.

0.5 % dilute gas to 5 % at highest T and p. The later ethylbenzene paper (Meng 2017) finds the uncertainty at very high T larger than stated here and gives a revised p-xylene correlation.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 0.5 to 5 % (the larger is used) | p ≤ 110 MPa |

Seen at: <https://spiral.imperial.ac.uk/entities/publication/5456e5d1-fcc4-494f-bbf6-856922b63690>

### Beckmüller et al. (2022) (`Beckmueller-JPCRD-2022-octane`)

Read from: its abstract. Used for: n-Octane.

0.5 % liquid density applies outside the 0.1 % region. Valid 216.37-650 K, to 1000 MPa.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.03 % | p = 0.101325 MPa; liquid |
| density | 0.1 % | 270 to 440 K; p ≤ 200 MPa; liquid |
| density | 0.5 % | liquid |
| density | 0.5 % | vapor |
| vapor pressure | 0.02 to 0.4 % (the larger is used) |  |
| speed of sound | 0.1 % | T ≤ 500 K; liquid |
| heat capacity | 0.1 % | liquid |
| heat capacity | 0.2 % | vapor |

Seen at: <https://www.nist.gov/node/1726656>

### Ben Younglove (1994) (`Younglove-JPCRD-1994`)

Read from: nothing found. Used for: R123.

The paper gives fit statistics, but states no uncertainty. Fit bias/std dev: PVT 0.04/0.07 %, vapor pressure 0.00/0.06 %. Weak below 180 K for cp and sound speed and near critical.

Seen at: <https://srd.nist.gov/jpcrdreprint/1.555950.pdf>

### Berger Bioucas et al. (2024) (`BergerBioucas2024`)

Read from: the source itself (k=2 for the measurements).

Abstract and conclusions: the paper's own measurements have an average expanded (k=2) uncertainty of 2.3 % (3.2 % for thinner-sample runs on water-containing glycerol). The correlation (268-413 K) fits four data sets within -1.61 to +1.64 %; no separate uncertainty of the correlation is stated. Water up to 2 % by mass raises k by about 1.5 %.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 2.3 % | 268 to 363 K; liquid; measurements, average |
| thermal conductivity | 1.64 % | 268 to 413 K; liquid; largest deviation of fitted data from the correlation |

Seen at: <https://doi.org/10.1007/s10765-024-03347-x>

### Buecker and Wagner (2006) (`Buecker-JPCRD-2006`)

Read from: another publication quoting it (k=2). Used for: Ethane.

From a summary of the abstract, not the paper itself. No figures for other properties.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.02 to 0.03 % (the larger is used) | T ≤ 520 K; p ≤ 30 MPa |

Seen at: <https://doi.org/10.1063/1.1859286>

### Buecker and Wagner (2006) (`Buecker-JPCRD-2006B`)

Read from: its abstract (k=2). Used for: IsoButane, n-Butane.

Both butanes, melting line to 340 K and 12 MPa. From a summary of the abstract, not the paper itself. No figures for other properties.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.02 % | T ≤ 340 K; p ≤ 12 MPa |

Seen at: <https://www.semanticscholar.org/paper/Reference-Equations-of-State-for-the-Thermodynamic-B%C3%BCcker-Wagner/236a8cd13a0267b9c0209a5444359f869fa145e8>

### C-M Vassiliou et al. (2015) (`Vassiliou-JPCRD-2015-pentanes`)

Read from: the source itself (95 %). Used for: Cyclopentane, Isopentane, n-Pentane.

Cyclopentane liquid: 2.4 % down to 240 K, rising to 4 % below (abstract: 218-240 K, up to 250 MPa). Isopentane 4-5 % applies to liquid and supercritical outside the 307-355 K window. n-Pentane lower limit is the triple point. Much larger in the critical region.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 2.4 % | T ≥ 240 K; liquid; Cyclopentane |
| thermal conductivity | 4 % | 218 to 240 K; p ≤ 250 MPa; liquid; Cyclopentane |
| thermal conductivity | 2.8 % | 330 to 430 K; dilute; Cyclopentane |
| thermal conductivity | 1 % | 307 to 355 K; p ≤ 400 MPa; liquid; Isopentane |
| thermal conductivity | 4 to 5 % (the larger is used) | Isopentane |
| thermal conductivity | 4.5 % | 273 to 673 K; dilute; Isopentane |
| thermal conductivity | 3.6 % | T ≤ 624 K; p ≤ 70 MPa; n-Pentane |
| thermal conductivity | 3.8 % | dilute; n-Pentane |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.4927095.pdf>

### Cao et al. (2016) (`Cao-JPCRD-2016-mxylene`)

Read from: its abstract (k=2). Used for: m-Xylene.

1 % at atmospheric pressure rising to 5 % at the highest T and p.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 1 to 5 % (the larger is used) | 273 to 673 K; p ≤ 200 MPa |

Seen at: <https://spiral.imperial.ac.uk/entities/publication/cd3e6522-edd2-4ec8-a23c-41369f644eba>

### Cao et al. (2016) (`Cao-JPCRD-2016-oxylene`)

Read from: its abstract (k=2). Used for: o-Xylene.

1 % at atmospheric pressure rising to 5 % at the highest T and p.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 1 to 5 % (the larger is used) | 273 to 673 K; p ≤ 110 MPa |

Seen at: <https://spiral.imperial.ac.uk/entities/publication/0cb170e0-a430-4ec7-a396-5d5c8c4f0fb9>

### Ch. Tegeler et al. (1999) (`Tegeler-JPCRD-1999`)

Read from: another publication quoting it. Used for: Argon.

NIST WebBook. Critical region excluded from the density figures; 0.2 % is 'elsewhere'; 1 % sound speed also covers supercritical.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.02 % | T ≤ 340 K; p ≤ 12 MPa |
| density | 0.03 % | 235 to 520 K; p ≤ 30 MPa |
| density | 0.2 % |  |
| speed of sound | 0.02 % | 90 to 450 K; vapor |
| speed of sound | 1 % | liquid |
| heat capacity | 0.3 % | vapor |
| heat capacity | 2 % | liquid |

Seen at: <https://webbook.nist.gov/cgi/fluid.cgi?Action=Load&ID=C7440371>

### Ch. Tsolakidou et al. (2017) (`Tsolakidou-JPCRD-2017-R161`)

Read from: the source itself (95 %). Used for: R161.

Larger outside these ranges, especially near the critical point. Larger outside these ranges and near critical.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 2 % | p ≤ 0.5 MPa; dilute |
| viscosity | 3 % | 243 to 363 K; p ≤ 30 MPa; liquid |
| thermal conductivity | 3 % | dilute |
| thermal conductivity | 3 % | 234 to 374 K; p ≤ 20 MPa; liquid |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.4983027.pdf>

### Cheng (2008) (`Cheng2008`)

Read from: nothing found.

The paper wasn't read. Summaries say only that it compares well with three sets of data, and give no figure.

Seen at: <https://doi.org/10.1021/ie071349z>

### Chenyang Wen et al. (2017) (`Wen-JCED-2017-Novec649`)

Read from: its abstract (95 %). Used for: Novec649.

From a summary of the abstract, not the paper itself.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 2 % | 240 to 400 K; p ≤ 40 MPa; liquid |

Seen at: <https://pmc.ncbi.nlm.nih.gov/articles/PMC5755718>

### Chieko Kondou et al. (2015) (`Kondou-IJR-2015`)

Read from: its abstract. Used for: R1234ze(Z).

Estimated propagated uncertainty of the measurements. The correlations fit the data within 0.14 mN/m.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| surface tension | 0.2 mN/m | 270 to 360 K |

Seen at: <https://iifiir.org/en/fridoc/surface-tension-of-low-gwp-refrigerants-r1243zf-r1234ze-z-and-138286>

### Chris Muzny et al. (2013) (`Muzny-JCED-2013`)

Read from: its abstract. Used for: Hydrogen, ParaHydrogen.

Source is for normal hydrogen; nothing stated for parahydrogen. 4 % liquid is saturated liquid from triple point to 31 K. An erratum (2022) exists for the correlation.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 0.1 % | 200 to 400 K; p ≤ 0.1 MPa; dilute; Hydrogen |
| viscosity | 4 % | T ≤ 31 K; liquid; Hydrogen |
| viscosity | 4 % | p ≤ 200 MPa; supercritical; Hydrogen |

Seen at: <https://www.nist.gov/node/574776>

### Chybowski (2023) (`Chybowski2023`)

Read from: nothing found.

The oil properties kiloJoule uses (Table 4 / A4) are manufacturer-declared with no tolerance. The paper's stated accuracies (density 5e-5 g/cm^3, viscosity 0.1 mm^2/s) are for the author's own measurements, not for those values.

Seen at: <https://www.mdpi.com/1996-1073/16/2/683>

### Colonna et al. (2008) (`Colonna-FPE-2008`)

Read from: nothing found. Used for: D6.

No stated uncertainty found for the D6 equation. The later Paderborn siloxane paper gives none for D6.

### Danai Velliadou et al. (2021) (`Velliadou-IJT-2021-xenon-conductivity`)

Read from: its abstract. Used for: Xenon.

Overall span: 0.2 % (dilute gas) up to 2.6 %, depending on state point. From a summary of the abstract, not the paper itself.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 0.2 to 2.6 % (the larger is used) | T ≤ 606 K; p ≤ 400 MPa |

Seen at: <https://www.nist.gov/publications/reference-correlation-thermal-conductivity-xenon-triple-point-606-k-and-pressures-400>

### Danai Velliadou et al. (2022) (`Velliadou-IJT-2022-propyleneglycol`)

Read from: its abstract (95 %). Used for: PropyleneGlycol.

15 % for dilute gas because no data exist there. Valid triple point to 452 K. From a summary of the abstract, not the paper itself.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 4.5 % | p ≤ 245 MPa |
| viscosity | 15 % | dilute |

Seen at: <https://link.springer.com/10.1007/s10765-021-02970-2>

### Danai Velliadou et al. (2022) (`Velliadou-IJT-2022-R32`)

Read from: its abstract (95 %). Used for: R32.

From a summary of the abstract, not the paper itself.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 3.4 % | 220 to 425 K; p ≤ 70 MPa |
| viscosity | 2 % | p = 0.101325 MPa; vapor |

Seen at: <https://www.nist.gov/publications/reference-correlation-viscosity-difluoromethane-r-32-triple-point-425-k-and-70-mpa>

### Daniel Friend et al. (1989) (`Friend-JPCRD-1989`)

Read from: the source itself. Used for: Methane.

Accuracy, no coverage factor stated. About 2 % over most of the range; about 5 % near the critical point and both saturation boundaries (more for 185-196 K at 7.6-12.7 mol/dm3); errors near 10 % possible for low-temperature vapor and dense liquid near the triple point.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 2 % | 110 to 725 K; p ≤ 70 MPa |
| thermal conductivity | 5 % | critical |
| thermal conductivity | 2.5 % | 130 to 625 K; dilute |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.555828.pdf>

### Daniel Friend et al. (1991) (`Friend-JPCRD-1991`)

Read from: the source itself. Used for: Ethane.

Correlation range about 90-500 K, below 60 MPa. Supercritical rises to 5 % above 50 MPa. Critical temperature bound 305.3 K added by me for the region edges. Supercritical 4 % is for densities below 2 mol/dm3 and 2 % above. 5 % for 307-360 K at 5-8.5 mol/dm3. Critical band is 5-8.5 mol/dm3. The boundary 305.3 K stands for the paper's 'Tc'. Overall figure quoted in the introduction: about 2 %.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 5 % | 90 to 250 K; vapor |
| viscosity | 2.5 % | 250 to 305.3 K; vapor |
| viscosity | 2 % | 90 to 305.3 K; p ≤ 30 MPa; liquid |
| viscosity | 5 % | p ≥ 30 MPa; liquid |
| viscosity | 2 % | 305.3 to 500 K; p ≤ 50 MPa; supercritical |
| viscosity | 5 % | 305 to 307 K; critical |
| thermal conductivity | 10 % | T ≤ 200 K; vapor |
| thermal conductivity | 3 % | 200 to 305.3 K; vapor |
| thermal conductivity | 2 % | T ≤ 305.3 K; p ≤ 70 MPa; liquid |
| thermal conductivity | 4 % | T ≥ 305.3 K; p ≤ 70 MPa; supercritical |
| thermal conductivity | 2 % | T ≥ 305.3 K; p ≤ 70 MPa; supercritical |
| thermal conductivity | 10 % | 305 to 307 K; critical |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.555881.pdf>

### de Reuck (1990) (`deReuck-BOOK-1990`)

Read from: another publication quoting it. Used for: Fluorine.

NIST WebBook. Except critical region. No vapor pressure figure.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.2 % |  |
| heat capacity | 2 % |  |
| speed of sound | 1.5 % |  |

Seen at: <https://webbook.nist.gov/cgi/fluid.cgi?Action=Load&ID=C7782414>

### de Reuck and Craven (1993) (`deReuck-BOOK-1993`)

Read from: another publication quoting it. Used for: Methanol.

Quoted by the Sykioti et al. 2013 methanol thermal-conductivity paper (single phase and saturation). Same paper gives < 0.1 % for the ideal-gas cp.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.1 % | 175.61 to 620 K; p ≤ 800 MPa |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.4829449.pdf>

### de Vries et al. (1995) (`deVries-ICR-1995`)

Read from: nothing found. Used for: R124.

No uncertainty statement found.

Seen at: <https://iifiir.org/en/fridoc/thermodynamic-properties-of-hcfc124-14011>

### Eric Lemmon and Christian Ihmels (2005) (`Lemmon-FPE-2005`)

Read from: its abstract. Used for: 1-Butene, cis-2-Butene, IsoButene, trans-2-Butene.

Typical values for all four butenes (T up to 525 K, p up to 50 MPa); cp is for saturated liquid; larger near critical except vapor pressure. From a summary of the abstract, not the paper itself.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.1 % | liquid |
| heat capacity | 0.5 % | liquid |
| vapor pressure | 0.25 to 0.5 % (the larger is used) |  |

Seen at: <https://doi.org/10.1016/j.fluid.2004.09.004>

### Eric Lemmon and Marcia Huber (2004) (`Lemmon-EF-2004`)

Read from: another publication quoting it. Used for: n-Dodecane.

From summaries quoting the abstract and later papers, not the paper itself. One of them gives other figures (0.1 % density, 0.5 % cp), which look like another fluid's.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.2 % | p ≤ 200 MPa; liquid |
| density | 0.5 % | 200 to 500 MPa; liquid |
| heat capacity | 1 % |  |
| speed of sound | 0.5 % |  |
| vapor pressure | 0.2 % |  |

Seen at: <https://doi.org/10.1021/ef0341062>

### Eric Lemmon and Richard Jacobsen (2000) (`LemmonJacobsen-JPCRD-2000`)

Read from: the source itself. Used for: R143a.

Except in the critical region. 450-650 K rows are extrapolation estimates.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.1 % | 161.34 to 450 K; p ≤ 50 MPa |
| heat capacity | 0.5 % | 161.34 to 450 K; p ≤ 50 MPa |
| speed of sound | 0.02 % | p ≤ 1 MPa; vapor |
| speed of sound | 0.5 % |  |
| vapor pressure | 0.1 % |  |
| saturated liquid density | 0.1 % | liquid |
| saturated vapor density | 0.2 % | vapor |
| density | 0.2 % | 450 to 650 K |
| heat capacity | 1 % | 450 to 650 K |
| speed of sound | 1 % | 450 to 650 K |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.1318909.pdf>

### Eric Lemmon and Richard T Jacobsen (2005) (`Lemmon-JPCRD-2005`)

Read from: another publication quoting it. Used for: R125.

NIST WebBook. 0.5 % density also in 340-400 K at 4-10 MPa; critical region 0.2 % in pressure; vapor sound speed is data representation.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.1 % | T ≤ 400 K; p ≤ 60 MPa |
| density | 0.5 % | T ≥ 400 K |
| density | 0.04 % | T ≤ 330 K; p ≤ 30 MPa; liquid |
| vapor pressure | 0.1 % |  |
| saturated liquid density | 0.1 % |  |
| saturated vapor density | 0.2 % |  |
| heat capacity | 0.5 % |  |
| speed of sound | 0.5 % | T ≥ 250 K; liquid |
| speed of sound | 0.05 % | p ≤ 1 MPa; vapor |

Seen at: <https://webbook.nist.gov/cgi/fluid.cgi?Action=Load&ID=C354336>

### Eric Lemmon and Roland Span (2016, submitted) (`Lemmon-JCED-2016-365227`)

Read from: its abstract (k=2). Used for: R115, R13I1, R227EA, R365MFC.

Typical values (first density, cp, speed of sound, vp 0.2 rows) from the NIST abstract. The region-specific R227ea and R365mfc rows, and the level k=2, are secondary: from a summary quoting the paper. R365mfc density 1 % is near the critical point. No figures for R115 or R13I1, which are only in an appendix.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.2 % | R227EA, R365MFC |
| density | 0.05 % | T ≤ 360 K; liquid; R227EA |
| density | 0.3 % | vapor; R227EA |
| density | 0.5 % | supercritical; R227EA |
| density | 0.1 to 1 % (the larger is used) | R365MFC |
| heat capacity | 1 to 2 % (the larger is used) | R227EA, R365MFC |
| speed of sound | 1 to 2 % (the larger is used) | liquid; R227EA, R365MFC |
| speed of sound | 0.1 % | vapor; R227EA, R365MFC |
| vapor pressure | 0.2 % | R227EA, R365MFC |
| vapor pressure | 0.1 % | T ≥ 270 K; R227EA |
| vapor pressure | 0.4 % | 240 to 270 K; R227EA |

Seen at: <https://www.nist.gov/node/786606>

### Eric Lemmon and Ryo Akasaka (2022) (`Lemmon-IJT-2022`)

Read from: its abstract (k=2). Used for: R1234yf.

Valid 121.6 K to 410 K, up to 100 MPa.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| vapor pressure | 0.1 % | T ≥ 270 K |
| vapor pressure | 0.3 % | T ≤ 270 K |
| density | 0.1 % | liquid |
| density | 0.2 % | vapor |
| density | 0.25 % | p = 100 MPa |
| speed of sound | 0.02 % | vapor |
| speed of sound | 0.05 % | liquid |
| heat capacity | 1 % | vapor |
| heat capacity | 2 % | liquid |
| isochoric heat capacity (not used: the heat capacity's figure is used) | 2 % | liquid |

Seen at: <https://www.nist.gov/node/1716986>

### Eric Lemmon et al. (2000) (`Lemmon-JPCRD-2000`)

Read from: the source itself. Used for: Air.

1.0 % at 2000 K and 2000 MPa. vapor_pressure row is the stated accuracy of calculated dew and bubble-point pressures (mixture model).

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.1 % | 59.75 to 873 K; p ≤ 70 MPa |
| density | 0.5 to 1 % (the larger is used) | 873 to 2000 K; 70 to 2000 MPa |
| speed of sound | 0.2 % | 59.75 to 873 K; p ≤ 70 MPa |
| heat capacity | 1 % | 59.75 to 873 K; p ≤ 70 MPa |
| vapor pressure | 1 % |  |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.1285884.pdf>

### Eric Lemmon et al. (2009) (`Lemmon-JCED-2009`)

Read from: its abstract. Used for: n-Propane.

NIST record of the abstract; higher in the critical region except for vapor pressure. A summary of the published abstract gives region limits, e.g. density 0.01-0.03 % below 350 K, sound speed 0.03 % for 260-420 K, vapor pressure above 180 K.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.02 % |  |
| heat capacity | 0.5 % |  |
| speed of sound | 0.03 % |  |
| vapor pressure | 0.01 % | T ≥ 170 K |

Seen at: <https://www.nist.gov/node/611346>

### Felix Fiedler et al. (2023) (`Fiedler-IJT-2023-THF`)

Read from: its abstract. Used for: Tetrahydrofuran.

Larger above atmospheric pressure. Vapor pressure depends on temperature.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.015 % | p = 0.101325 MPa; liquid |
| speed of sound | 0.03 % | p = 0.101325 MPa; liquid |
| heat capacity | 0.4 % | p = 0.101325 MPa; liquid |
| heat capacity | 0.2 % | vapor |
| vapor pressure | 0.02 to 3 % (the larger is used) |  |

Seen at: <https://www.nist.gov/publications/fundamental-equation-state-fluid-tetrahydrofuran>

### Fink and Leibowitz (1995) (`FinkLeibowitz1995`)

Read from: the source itself.

Estimated uncertainties from Tables 1.1-7 (c_p), 2.1-2 (k), 1.3-2 (density) and 2.2-2 (viscosity). For c_p, kiloJoule's polynomial (Eq. 35) adds up to 0.3 %.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| heat capacity | 2 % | 371 to 1000 K; liquid |
| heat capacity | 3 % | 1000 to 1600 K; liquid |
| thermal conductivity | 5 % | 371 to 700 K; liquid |
| thermal conductivity | 5 to 12 % (the larger is used) | 700 to 1100 K; liquid; percent = -7.25 + 0.0175 T/K |
| thermal conductivity | 12 to 15 % (the larger is used) | 1100 to 1500 K; liquid; percent = 3.75 + 0.0075 T/K |
| viscosity | 3 to 5 % (the larger is used) | 371 to 1500 K; liquid; percent = 2.3 + 0.0018 T/K |
| density | 0.3 % | 371 to 700 K; liquid |
| density | 0.4 % | 700 to 1400 K; liquid |

Seen at: <https://doi.org/10.2172/94649>

### Gao et al. (2023) (`Gao-JPCRD-2023`)

Read from: another publication quoting it. Used for: Ammonia.

Quoted by the NIST ammonia thermal conductivity correlation. The paper abstract gives no numbers. Nothing verified for vapor pressure, cp or speed of sound.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.05 % | 200 to 404 K; vapor |
| saturated liquid density | 0.1 % | 195 to 400 K; liquid |
| saturated vapor density | 2 % | 220 to 395 K; vapor |

Seen at: <https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=925858>

### Geller (2000) (`Geller-PURDUE-2000`)

Read from: nothing found. Used for: R404A, R407C, R410A, R507A.

The record has no abstract, and the paper wasn't read.

Seen at: <https://docs.lib.purdue.edu/iracc/508>

### Geller et al. (2001) (`Geller-IJT-2001`)

Read from: nothing found. Used for: R404A, R407C, R410A, R507A.

Only an experimental-data uncertainty of about 1.5 % (from a mirror copy of the abstract, garbled) was seen; no figure for the correlation.

Seen at: <https://link.springer.com/article/10.1023/A:1010691504352>

### Guder and Wagner (2009) (`Guder-JPCRD-2009`)

Read from: nothing found. Used for: SulfurHexafluoride.

The abstract wasn't available.

### Hands and Arp (1981) (`Hands-CRYO-1981`)

Read from: nothing found. Used for: Helium.

The paper wasn't available. NIST TN 1334 uses this correlation but gives no number; it says validity is unknown below 3.5 K and above 100 MPa.

Seen at: <https://nvlpubs.nist.gov/nistpubs/Legacy/TN/nbstechnicalnote1334.pdf>

### Herrig et al. (2019) (`Herrig-JPCRD-2019`)

Read from: the source itself (k=2 (expanded)). Used for: HeavyWater.

Heavy water. Values are mostly-or-better limits from the abstract (JPCRD 47, 043102, 2018); cp holds for a large part of the liquid; larger in the critical region. Finer regions in paper figures 9, 13, 23, 27.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.1 % | liquid |
| density | 0.1 % | vapor |
| density | 0.01 % | p = 0.101325 MPa; liquid |
| speed of sound | 0.1 % | liquid |
| heat capacity | 1 % | liquid |
| vapor pressure | 0.05 % |  |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.5053993.pdf>

### Holger Gedanitz et al. (2015) (`Gedanitz-JCED-2015`)

Read from: its abstract. Used for: Cyclopentane.

Valid 179.7-550 K, to 250 MPa.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.2 % | liquid |
| speed of sound | 0.2 % | liquid |
| heat capacity | 1 % |  |
| vapor pressure | 0.5 % |  |

Seen at: <https://www.nist.gov/node/554321>

### Hong Wei Xiang et al. (2006) (`Xiang-JPCRD-2006`)

Read from: the source itself (k=2). Used for: Methanol.

Abstract; 2 % is stated as an upper bound.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 0.6 % | 298 to 630 K; dilute |
| viscosity | 2 % | 273 to 343 K; p ≤ 30 MPa; liquid |
| viscosity | 3 % | 273 to 343 K; 30 to 100 MPa; liquid |
| viscosity | 5 % | 100 to 500 MPa; liquid |
| viscosity | 10 % | 500 to 4000 MPa; liquid |
| viscosity | 30 % | 4000 to 8000 MPa; liquid |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.2360605.pdf>

### Huber and Perkins (2005) (`Huber-FPE-2005`)

Read from: the source itself (k=2). Used for: n-Decane, n-Nonane, n-Octane.

Liquid figures include the saturated liquid; n-decane liquid up to 200 MPa. For n-nonane vapor the conclusions say 3 % but the body says 5 %. No critical-region data.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 3 % | liquid; n-Octane |
| thermal conductivity | 5 % | vapor; n-Octane |
| thermal conductivity | 5 % | supercritical; n-Octane |
| thermal conductivity | 3 % | liquid; n-Nonane, n-Decane |
| thermal conductivity | 5 % | vapor; n-Decane |
| thermal conductivity | 5 % | supercritical; n-Nonane, n-Decane |

Seen at: <https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=50051>

### Huber et al. (2009) (`Huber-JPCRD-2009`)

Read from: the source itself (k=2). Used for: Water.

Regions read from Fig. 1 of IAPWS R12-08. 2 % region also covers vapor below 773 K (including below 573 K above the saturation line side) and a narrow strip 573-613 K up to 100 MPa; 3 % covers T above 773 K at low pressure and above 613 K for 45-100 MPa; 3 % also along the melting line below 273.16 K. 7 % upper pressure: 500 MPa to 433 K, 350 MPa to 873 K, 300 MPa to 1173 K. 0.17 % is the ISO value uncertainty at 293.15 K, within which the formulation agrees. About 5 % for subcooled liquid down to 250 K.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 1 % | 273.16 to 573.15 K; p ≤ 100 MPa; liquid |
| viscosity | 2 % | 573.15 to 773.15 K; p ≤ 45 MPa |
| viscosity | 3 % | 613.15 to 1173.15 K; p ≤ 100 MPa; supercritical |
| viscosity | 3 % | T ≤ 373.15 K; 100 to 1000 MPa; liquid |
| viscosity | 7 % | 373.15 to 1173.15 K; 100 to 500 MPa |
| viscosity | 0.17 % | 288.15 to 313.15 K; p = 0.101325 MPa; liquid |

Seen at: <https://iapws.org/documents/release/viscosity.download>

### Huber et al. (2012) (`Huber-JPCRD-2012`)

Read from: the source itself (k=2). Used for: Water.

Regions read from Figure 1 of IAPWS R15-11 (more than 6 rows to keep the regions). Where p_min is null the region starts at zero pressure or saturation. 500-1000 MPa 5 % region upper limits: 1000 MPa to 348 K, 785 MPa to 403 K, 687 MPa to 573 K. The 0.7 % row applies only to liquid along the saturation line (recommended values). Vapor below 523 K is not separately labelled in the figure. May be larger near the critical point.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 1.5 % | 273.16 to 523 K; p ≤ 50 MPa; liquid |
| thermal conductivity | 2 % | T ≤ 298 K; 50 to 200 MPa; liquid |
| thermal conductivity | 2 % | 298 to 403 K; 50 to 500 MPa; liquid |
| thermal conductivity | 2 % | 403 to 699 K; p ≤ 250 MPa |
| thermal conductivity | 3 % | 403 to 523 K; 250 to 350 MPa |
| thermal conductivity | 4 % | 403 to 573 K; 350 to 500 MPa |
| thermal conductivity | 4 % | 523 to 573 K; 250 to 350 MPa |
| thermal conductivity | 4 % | 699 to 824 K; p ≤ 250 MPa |
| thermal conductivity | 5 % | T ≤ 298 K; 200 to 1000 MPa; liquid |
| thermal conductivity | 5 % | 298 to 573 K; 500 to 1000 MPa |
| thermal conductivity | 6 % | 824 to 874 K; p ≤ 250 MPa |
| thermal conductivity | 6 % | 874 to 1173 K; p ≤ 100 MPa |
| thermal conductivity | 0.7 % | liquid |

Seen at: <https://iapws.org/documents/release/ThCond.download>

### Huber et al. (2016) (`Huber-JPCRD-2016-CO2`)

Read from: the source itself (95 %). Used for: CarbonDioxide.

Last row is the overall range (1 % to 5 %, highest at the highest pressures). Dilute-gas uncertainty rises to 2 % at 150 K and 2000 K. Uncertainty map in Fig. 19; much larger near critical.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 1 % | 300 to 700 K; p ≤ 0.1 MPa; dilute |
| thermal conductivity | 1 % | 224 to 299 K; p ≤ 70 MPa; liquid |
| thermal conductivity | 3 % | 0.1 to 7 MPa; vapor |
| thermal conductivity | 3 % | T ≤ 750 K; p ≤ 70 MPa; supercritical |
| thermal conductivity | 1 to 5 % (the larger is used) | p ≤ 200 MPa |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.4940892.pdf>

### Ian Bell and Arno Laesecke (2016) (`Bell-PURDUE-2016-ETA`)

Read from: its abstract. Used for: R1233zd(E), R124, R152A, R22.

Average absolute relative deviation over all studied fluids, not a stated uncertainty; no per-fluid numbers for R1233zd(E), R124, R152A, R22 seen.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 10 % |  |

Seen at: <https://www.nist.gov/publications/viscosity-refrigerants-and-other-working-fluids-residual-entropy-scaling>

### IAPWS (1994) (`IAPWS-SurfaceTension-1994`)

Read from: the source itself. Used for: HeavyWater.

Heavy water, IAPWS R5-85(1994) Table 1 uncertainty column, grouped by temperature (temperature of each value matched using the release's equation).

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| surface tension | 0.48 to 0.53 mN/m (the larger is used) | 276.95 to 323.15 K |
| surface tension | 0.41 to 0.48 mN/m (the larger is used) | 323.15 to 373.15 K |
| surface tension | 0.26 to 0.41 mN/m (the larger is used) | 373.15 to 473.15 K |
| surface tension | 0.26 mN/m | 473.15 to 523.15 K |
| surface tension | 0.18 to 0.26 mN/m (the larger is used) | 523.15 to 573.15 K |
| surface tension | 0.1 to 0.18 mN/m (the larger is used) | 573.15 to 643.15 K |

Seen at: <https://iapws.org/documents/release/surfd2o.download>

### IAPWS (2020) (`IAPWS-D2O-2020-Viscosity`)

Read from: the source itself (k=2). Used for: HeavyWater.

Regions from Fig. 1 of IAPWS R17-20. 2 % covers vapor and supercritical to 775 K and 100 MPa and liquid above 473 K; also 2 % between 100 and 200 MPa (up to 400 MPa below 373 K per figure). Above 2 % near the critical point. Subcooled liquid: 3.5 % to 260 K, 7 % 250-260 K, rising to 13 % (14 %) at 244 K.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 1 % | T ≤ 473 K; p ≤ 100 MPa; liquid |
| viscosity | 2 % | T ≤ 473 K; 100 to 200 MPa; liquid |
| viscosity | 2 % | T ≤ 775 K; p ≤ 100 MPa |
| viscosity | 5 % | T ≤ 373 K; 400 to 960 MPa; liquid |
| viscosity | 3.5 % | T ≥ 260 K; p = 0.101325 MPa; liquid |
| viscosity | 13 to 14 % (the larger is used) | 244 to 250 K; p = 0.101325 MPa; liquid |

Seen at: <https://iapws.org/documents/release/D2Ovisc.download>

### IAPWS (2021) (`IAPWS-D2O-2021-ThermalConductivity`)

Read from: the source itself (k=2). Used for: HeavyWater.

Regions read by eye from Figure 1 of R18-21, so boundaries are approximate. 2 % liquid covers states outside the 1.5 % box up to 100 MPa (up to 484 K above 50 MPa). 2 % vapor also covers below 513 K up to saturation. No definitive estimate above 825 K or 250 MPa. May be larger near critical.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 1.5 % | T ≤ 353 K; p ≤ 40 MPa; liquid |
| thermal conductivity | 2 % | T ≤ 623 K; p ≤ 100 MPa; liquid |
| thermal conductivity | 2 % | T ≤ 603 K; p ≤ 0.1 MPa; vapor |
| thermal conductivity | 4 % | 513 to 603 K; p ≥ 1 MPa; vapor |
| thermal conductivity | 4 % | 484 to 785 K; 50 to 100 MPa; supercritical |
| thermal conductivity | 5 % | 603 to 825 K; p ≤ 100 MPa |
| thermal conductivity | 6 % | T ≤ 825 K; 100 to 250 MPa |

Seen at: <https://iapws.org/documents/release/D2OThCond.download>

### Jacobsen et al. (1992) (`Jacobsen-FPE-1992`)

Read from: nothing found. Used for: R11.

Neither the paper nor its abstract was available.

Seen at: <https://doi.org/10.1016/0378-3812(92)87054-Q>

### Jiang Pan et al. (2012) (`Pan-FPE-2012`)

Read from: its abstract. Used for: R236FA.

Abstract seen on an index mirror. Valid 179.6-400 K, up to 70 MPa; liquid figure is for the compressed liquid.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.1 % | liquid |
| density | 0.5 % | vapor |
| vapor pressure | 0.2 % | 280 to 380 K |
| vapor pressure | 0.4 % | T ≥ 380 K |
| speed of sound | 0.1 % | vapor |

Seen at: <https://manuscript.isc.ac/Inventory/10/1988979.htm>

### Jiangtao Wu and Yong Zhou (2012) (`Wu-IJT-2012`)

Read from: its abstract. Used for: R161.

Valid 130-450 K, 5 MPa; vp larger below 200 K; higher near critical. From a summary of the abstract, not the paper itself. A newer R161 equation exists (Qi et al. 2016).

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 2 % | liquid |
| density | 0.5 % | vapor |
| density | 0.5 % | supercritical |
| vapor pressure | 0.5 % | T ≥ 200 K |

Seen at: <https://doi.org/10.1007/s10765-011-1151-3>

### Jiangtao Wu et al. (2011) (`Wu-JPCRD-2011`)

Read from: the source itself (k=2). Used for: DimethylEther.

Excludes very near the critical point; vapor-pressure uncertainty rises below 230 K.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.1 % | liquid |
| density | 0.3 % | vapor |
| density | 0.5 % | critical |
| vapor pressure | 0.2 % | T ≥ 230 K |
| saturated liquid density | 0.05 % | liquid |
| heat capacity | 2 % |  |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.3582533.pdf>

### Kamei et al. (1995) (`Kamei-IJT-1995`)

Read from: its abstract. Used for: R22.

Except in the critical region. From a summary of the abstract, not the paper itself.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.1 % | 115.73 to 550 K; p ≤ 60 MPa |
| speed of sound | 0.3 % | 115.73 to 550 K; p ≤ 60 MPa |
| heat capacity | 1 % | 115.73 to 550 K; p ≤ 60 MPa |

Seen at: <https://bvbvf1.bib-bvb.de/vufind/PrimoRecord/cdi_crossref_primary_10_1007_BF02081283>

### Kehui Gao et al. (2016) (`Gao-JCED-2016`)

Read from: another publication quoting it. Used for: SulfurDioxide.

NIST WebBook. Valid 197.7-523 K, 35 MPa.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.1 % | liquid |
| density | 0.25 % | vapor |
| density | 1 % | critical |
| vapor pressure | 0.2 % |  |
| saturated liquid density | 0.2 % | T ≤ 410 K |
| heat capacity | 2 % | 200 to 290 K |

Seen at: <https://webbook.nist.gov/cgi/fluid.cgi?Action=Load&ID=C7446095>

### Kehui Gao et al. (2021) (`Gao-2022-CxFy`)

Read from: the source itself (k=2). Used for: n-Perfluorobutane, n-Perfluorohexane, n-Perfluoropentane.

NIST manuscript of the paper. Saturated-liquid density figure for butane/pentane also covers atmospheric-pressure liquid. Ideal-gas cp equation uncertainty given separately (11 % stated for one fluid, 2 % for n-perfluorohexane). No uncertainty stated for real-fluid heat capacities.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 1 % | 338 to 455 K; vapor; n-Perfluorobutane |
| vapor pressure | 0.2 % | 260 to 380 K; n-Perfluorobutane |
| saturated liquid density | 0.2 % | 230 to 360 K; liquid; n-Perfluorobutane |
| saturated vapor density | 2 % | 230 to 360 K; vapor; n-Perfluorobutane |
| speed of sound | 0.4 % | 255 to 303 K; n-Perfluorobutane |
| density | 0.9 % | 333 to 504 K; n-Perfluoropentane |
| vapor pressure | 0.1 % | 220 to 410 K; n-Perfluoropentane |
| saturated liquid density | 0.3 % | 180 to 410 K; liquid; n-Perfluoropentane |
| saturated vapor density | 2 % | 330 to 410 K; vapor; n-Perfluoropentane |
| density | 0.2 % | 283 to 313 K; n-Perfluorohexane |
| vapor pressure | 0.2 % | 280 to 345 K; n-Perfluorohexane |
| saturated liquid density | 0.15 % | 275 to 315 K; liquid; n-Perfluorohexane |
| speed of sound | 1 % | 278 to 298 K; p = 0.101325 MPa; liquid; n-Perfluorohexane |

Seen at: <https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=932118>

### Kenneth Marsh et al. (2002) (`Marsh-JCED-2002`)

Read from: its abstract (95 %). Used for: n-Propane.

Figures are for the correlation; 5 % near the critical point and for the dilute gas.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 3 % | 85.5 to 600 K; p ≤ 70 MPa |
| thermal conductivity | 5 % | critical |
| thermal conductivity | 5 % | dilute |

Seen at: <https://www.nist.gov/publications/measurement-and-correlation-thermal-conductivity-propane-86-k-600-k-pressures-70-mpa>

### Kim (1975) (`Kim1975`)

Read from: nothing found.

Section D: a straight line through measured data (type 316 up to 1200 K), extrapolated to melting; no uncertainty stated. c_p: least-squares smoothing of measured enthalpies (316 up to 1170 K), no uncertainty stated. Density: polynomial through measured data, no uncertainty stated; the ±1.6 % in the report is for a composition-mixing estimate against experiment, not for the recommended values.

Seen at: <https://www.osti.gov/servlets/purl/4152287>

### Kiselev et al. (2005) (`Kiselev-IECR-2005`)

Read from: nothing found. Used for: Ethanol.

No viscosity accuracy in the abstract found.

Seen at: <https://www.nist.gov/node/759916>

### Klein et al. (1963) (`Klein1963`)

Read from: nothing found.

No accuracy statement was found, and the journal version (Phys. Rev. 130, 1743) wasn't read. The values are read from Figure 3 to about 3 %, which is a reading error, not the source's uncertainty.

Seen at: <https://digital.library.unt.edu/ark:/67531/metadc1201591/>

### Klein et al. (1997) (`Klein-IJR-1997`)

Read from: nothing found. Used for: R11, R12, R143a.

No accuracy number found for R11, R12, R143a or overall.

Seen at: <https://www.nist.gov/publications/improved-extended-corresponding-states-method-estimation-viscosity-pure-refrigerants>

### Koutian et al. (2017) (`Koutian-JPCRD-2017-Cyclohexane`)

Read from: the source itself (95 %). Used for: CycloHexane.

Upper temperature for the 4 % figure is 650 K in the abstract/conclusion and 680 K elsewhere in the text. Larger in the critical region.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 4 % | 279.86 to 650 K; p ≤ 175 MPa; liquid |
| thermal conductivity | 4 % | 279.86 to 650 K; p ≤ 175 MPa; supercritical |
| thermal conductivity | 2.5 % | 280 to 680 K; p ≤ 0.1 MPa; vapor |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.4974325.pdf>

### Krauss et al. (1996) (`Krauss-IJT-1996`)

Read from: nothing found. Used for: R152A.

Abstract record gives range only (240-440 K, to 20 MPa). A different 1995 congress paper by Krauss and Stephan quotes about 5 % for conductivity background terms; not used.

Seen at: <https://iifiir.org/en/fridoc/transport-properties-of-1-1-difluoroethane-r152a-13029>

### Laesecke and Muzny (2017) (`Laesecke-JPCRD-2017-CO2`)

Read from: the source itself. Used for: CarbonDioxide.

4 % is the liquid between vapor-pressure and melting curves, triple to critical point. Critical region 2 % (carried from Fenghour et al.). Conclusions appear to give 0.6 % for 100-1500 K (wording ambiguous). Last row is for a region with no data.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 0.2 % | 200 to 700 K; p ≤ 0.5 MPa; dilute |
| viscosity | 1 % | 1500 to 2000 K; p ≤ 0.5 MPa; dilute |
| viscosity | 1 % | T ≤ 450 K; p ≤ 3 MPa; vapor |
| viscosity | 4 % | liquid |
| viscosity | 3 % | T ≤ 550 K; p ≤ 100 MPa; supercritical |
| viscosity | 5 to 10 % (the larger is used) | T ≥ 550 K; 0.5 to 700 MPa; supercritical |

Seen at: <https://pmc.ncbi.nlm.nih.gov/articles/PMC5514612/>

### Leachman et al. (2009) (`Leachman-JPCRD-2009`)

Read from: the source itself (k=2). Used for: Hydrogen, OrthoHydrogen, ParaHydrogen.

Density above 300 MPa rises to 1 % at 2000 MPa (WebBook says 8 % for 300-2000 MPa, which conflicts with the paper). Critical region: 0.2 % in pressure. Orthohydrogen: paper says only that its deviations are expected to be similar to para/normal (no own data), so ortho rows are an assignment. ParaHydrogen vp/sat. liquid 0.1 % from the WebBook page.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.1 % | T ≤ 250 K; p ≤ 40 MPa |
| density | 0.04 % | 250 to 450 K; p ≤ 300 MPa |
| density | 1 % | 450 to 1000 K |
| vapor pressure | 0.2 % | Hydrogen, OrthoHydrogen |
| saturated liquid density | 0.2 % | Hydrogen, OrthoHydrogen |
| vapor pressure | 0.1 % | ParaHydrogen |
| saturated liquid density | 0.1 % | ParaHydrogen |
| heat capacity | 1 % |  |
| speed of sound | 0.5 % | p ≤ 100 MPa |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.3160306.pdf>

### Lemmon (2003) (`Lemmon-IJT-2003`)

Read from: its abstract. Used for: R404A, R407C, R410A, R507A.

NOT experimental uncertainties: maximum differences of the pseudo-pure equations from the full mixture model (averages 0.01 % density, 0.1 % cp and sound speed), except near the critical region. Valid 200-450 K. No experimental uncertainty found for density or bubble/dew pressure; the abstract only says differences are consistent with data accuracy.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.1 % |  |
| heat capacity | 0.5 % |  |
| speed of sound | 0.5 % |  |

Seen at: <https://www.nist.gov/node/739171>

### Lemmon and Span (2006) (`Lemmon-JCED-2006`)

Read from: another publication quoting it. Used for: Acetone, CarbonMonoxide, CarbonylSulfide, HydrogenSulfide, Isohexane, Isopentane, Krypton, n-Decane, n-Nonane, Neopentane, NitrousOxide, R116, R141b, R142b, R218, R41, Toluene, Xenon.

17 of the 18 fluids' figures are quoted for this equation by the NIST WebBook's page for each fluid. Acetone has no WebBook page: density only, quoted in a 2025 Int. J. Thermophys. acetone transport correlation (https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=958815), where the 1 % covers all other states incl. above 100 MPa. Paper abstract gives typical values (0.2 % density up to 30 MPa, 0.5 % above, 1-2 % heat capacity, 0.2 % vapor pressure), usable for acetone cp and vapor pressure as generic values. N2O liquid sound speed: 'within 5 %' is an estimate (liquid-phase value otherwise unknown). Sound speed unknown for CO and COS.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| saturated liquid density | 0.1 % | 280 to 310 K; liquid; Acetone |
| density | 0.5 % | T ≤ 380 K; liquid; Acetone |
| density | 1 % | Acetone |
| density | 0.3 to 1 % (the larger is used) | T ≤ 500 K; p ≤ 100 MPa; CarbonMonoxide |
| vapor pressure | 0.2 % | CarbonMonoxide |
| heat capacity | 2 % | CarbonMonoxide |
| density | 0.1 % | T ≤ 450 K; liquid; CarbonylSulfide |
| density | 1 % | 450 to 500 K; CarbonylSulfide |
| density | 3 % | T ≥ 500 K; CarbonylSulfide |
| density | 1 % | T ≤ 450 K; p ≤ 10 MPa; vapor; CarbonylSulfide |
| vapor pressure | 0.5 % | CarbonylSulfide |
| heat capacity | 2 % | CarbonylSulfide |
| density | 0.1 % | liquid; HydrogenSulfide |
| density | 0.4 % | vapor; HydrogenSulfide |
| density | 1 % | T ≤ 500 K; supercritical; HydrogenSulfide |
| density | 2.5 % | T ≥ 500 K; supercritical; HydrogenSulfide |
| vapor pressure | 0.25 % | HydrogenSulfide |
| heat capacity | 1 % | HydrogenSulfide |
| density | 0.2 % | liquid; Isohexane |
| density | 0.5 % | vapor; Isohexane |
| density | 1 % | supercritical; Isohexane |
| vapor pressure | 0.2 % | 280 to 350 K; Isohexane |
| vapor pressure | 0.5 % | T ≥ 350 K; Isohexane |
| heat capacity | 2 % | Isohexane |
| speed of sound | 1 % | Isohexane |
| density | 0.2 % | T ≤ 320 K; Isopentane |
| density | 0.5 % | T ≥ 320 K; Isopentane |
| heat capacity | 2 % | T ≥ 250 K; Isopentane |
| heat capacity | 4 % | T ≤ 250 K; Isopentane |
| speed of sound | 0.1 % | vapor; Isopentane |
| speed of sound | 3 % | liquid; Isopentane |
| vapor pressure | 0.4 % | T ≥ 200 K; Isopentane |
| density | 0.2 % | p ≤ 100 MPa; Krypton |
| density | 0.2 to 1 % (the larger is used) | 100 to 200 MPa; Krypton |
| vapor pressure | 0.2 % | Krypton |
| speed of sound | 0.01 % | vapor; Krypton |
| speed of sound | 1 % | p ≤ 20 MPa; liquid; Krypton |
| speed of sound | 3 % | p ≤ 100 MPa; Krypton |
| heat capacity | 1 to 2 % (the larger is used) | p ≤ 20 MPa; Krypton |
| density | 0.2 % | p ≤ 10 MPa; liquid; Neopentane |
| density | 1 % | T ≤ 550 K; 10 to 200 MPa; Neopentane |
| density | 0.5 % | vapor; Neopentane |
| vapor pressure | 0.1 % | Neopentane |
| heat capacity | 2 % | liquid; Neopentane |
| heat capacity | 0.5 % | vapor; Neopentane |
| speed of sound | 1 % | liquid; Neopentane |
| speed of sound | 0.02 % | 250 to 350 K; vapor; Neopentane |
| density | 0.1 % | 220 to 300 K; NitrousOxide |
| density | 0.25 % | T ≥ 300 K; NitrousOxide |
| density | 0.25 % | T ≤ 220 K; NitrousOxide |
| density | 0.5 % | critical; NitrousOxide |
| vapor pressure | 0.2 % | NitrousOxide |
| heat capacity | 3 % | NitrousOxide |
| speed of sound | 0.05 % | T ≥ 220 K; vapor; NitrousOxide |
| speed of sound | 5 % | liquid; NitrousOxide |
| density | 0.5 % | R116 |
| density | 1 % | supercritical; R116 |
| vapor pressure | 0.3 % | R116 |
| speed of sound | 0.2 % | vapor; R116 |
| heat capacity | 5 % | R116 |
| density | 0.2 % | 180 to 400 K; p ≤ 100 MPa; R141b |
| density | 0.5 % | p ≥ 100 MPa; R141b |
| vapor pressure | 0.2 % | 270 to 400 K; R141b |
| speed of sound | 0.01 % | vapor; R141b |
| speed of sound | 0.5 % | liquid; R141b |
| heat capacity | 5 % | R141b |
| density | 0.3 % | T ≤ 370 K; liquid; R142b |
| density | 1 % | T ≥ 370 K; R142b |
| density | 0.5 % | vapor; R142b |
| vapor pressure | 0.5 % | R142b |
| heat capacity | 2 % | R142b |
| speed of sound | 2 % | liquid; R142b |
| speed of sound | 0.2 % | vapor; R142b |
| density | 0.2 % | liquid; R218 |
| density | 0.5 % | vapor; R218 |
| density | 1 % | supercritical; R218 |
| vapor pressure | 0.5 % | R218 |
| heat capacity | 1 % | R218 |
| speed of sound | 1 % | R218 |
| density | 0.1 % | R41 |
| vapor pressure | 0.25 % | T ≤ 290 K; R41 |
| vapor pressure | 0.25 to 0.5 % (the larger is used) | T ≥ 290 K; R41 |
| heat capacity | 1 % | R41 |
| speed of sound | 0.2 % | vapor; R41 |
| speed of sound | 3 % | liquid; R41 |
| density | 0.05 % | T ≤ 540 K; liquid; Toluene |
| density | 0.5 % | 540 to 591.75 K; liquid; Toluene |
| density | 1 % | T ≥ 591.75 K; Toluene |
| density | 0.5 % | 100 to 500 MPa; Toluene |
| density | 0.2 % | vapor; Toluene |
| saturated liquid density | 0.01 % | T = 300 K; Toluene |
| vapor pressure | 0.3 % | 270 to 305 K; Toluene |
| vapor pressure | 0.05 % | 305 to 425 K; Toluene |
| vapor pressure | 0.1 % | 425 to 555 K; Toluene |
| vapor pressure | 0.15 % | 555 to 591.75 K; Toluene |
| heat capacity | 0.5 % | Toluene |
| heat capacity | 3 % | critical; Toluene |
| speed of sound | 1 % | T ≤ 500 K; p ≤ 100 MPa; Toluene |
| speed of sound | 2 % | Toluene |
| density | 0.2 % | p ≤ 100 MPa; Xenon |
| density | 1 % | p ≥ 100 MPa; Xenon |
| vapor pressure | 0.2 % | Xenon |
| speed of sound | 1 % | Xenon |
| heat capacity | 2 % | Xenon |
| saturated liquid density | 0.05 % | 290 to 320 K; n-Decane |
| density | 0.2 to 0.5 % (the larger is used) | T ≤ 400 K; liquid; n-Decane |
| density | 1 % | 400 to 500 K; liquid; n-Decane |
| density | 2 % | T ≥ 500 K; n-Decane |
| density | 2 % | vapor; n-Decane |
| vapor pressure | 0.2 % | n-Decane |
| heat capacity | 1 % | liquid; n-Decane |
| speed of sound | 1 % | liquid; n-Decane |
| saturated liquid density | 0.05 % | 280 to 335 K; n-Nonane |
| density | 0.2 % | T ≤ 430 K; p ≤ 10 MPa; liquid; n-Nonane |
| density | 0.3 to 0.5 % (the larger is used) | T ≤ 430 K; 10 to 800 MPa; liquid; n-Nonane |
| density | 0.5 % | T ≥ 430 K; liquid; n-Nonane |
| density | 1 % | vapor; n-Nonane |
| vapor pressure | 0.2 % | 300 to 430 K; n-Nonane |
| vapor pressure | 0.5 % | T ≥ 430 K; n-Nonane |
| heat capacity | 2 % | T ≤ 550 K; n-Nonane |
| heat capacity | 5 % | T ≥ 550 K; n-Nonane |
| speed of sound | 1 % | T ≤ 430 K; liquid; n-Nonane |

Seen at: <https://webbook.nist.gov/cgi/fluid.cgi?Action=Load&ID=C108883>

### Lemmon and T Jacobsen (2004) (`Lemmon-IJT-2004`)

Read from: its abstract. Used for: Air, Argon, Oxygen.

First two rows: abstract (also 2 % for nitrogen); generally within, higher in critical region. Argon region rows are secondary: Sotiriadou et al. (2025 argon correlation, https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=960065) quoting Lemmon and Jacobsen; 0.5 % rises near the triple point. Abstract gives one figure per fluid covering both viscosity and conductivity ('generally within'); 2 % also for nitrogen. Higher in the critical region.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 2 % | Argon |
| viscosity | 5 % | Oxygen, Air |
| viscosity | 0.5 % | p ≤ 1 MPa; dilute; Argon |
| viscosity | 1 % | 270 to 300 K; 1 to 100 MPa; Argon |
| viscosity | 2 % | 180 to 270 K; p ≤ 100 MPa; Argon |
| viscosity | 2 to 5 % (the larger is used) | 83.8058 to 180 K; Argon |
| thermal conductivity | 2 % | Argon |
| thermal conductivity | 5 % | Oxygen, Air |

Seen at: <https://www.nist.gov/publications/viscosity-and-thermal-conductivity-equations-nitrogen-oxygen-argon-and-air>, <https://www.nist.gov/node/737361>

### Lemmon et al. (2010) (`Lemmon-PROPYLENE-2013`)

Read from: another publication quoting it. Used for: Propylene.

NIST WebBook text for the pre-publication version of this equation (Lemmon, McLinden, Overhoff, Wagner). 0.1 % density also applies above 30 MPa. Vapor sound speed is an estimate; cp higher in supercritical region; vp grows below 150 K.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.02 % | T ≤ 400 K; p ≤ 30 MPa |
| density | 0.1 % | T ≥ 400 K |
| speed of sound | 0.05 % | 260 to 420 K; liquid |
| speed of sound | 0.1 % | liquid |
| speed of sound | 0.2 % | vapor |
| vapor pressure | 0.02 % | T ≥ 150 K |
| heat capacity | 1 % |  |

Seen at: <https://webbook.nist.gov/cgi/fluid.cgi?Action=Load&ID=C115071>

### Marcia Huber (2018) (`Huber-NISTIR-8209`)

Read from: nothing found. Used for: R1132a.

CoolProp cites NISTIR 8209 (August 2018) for R1132a, but the report doesn't cover that fluid (it lists R1123, R1140 and others), so the citation may be meant for another model.

Seen at: <https://nvlpubs.nist.gov/nistpubs/ir/2018/NIST.IR.8209.pdf>

### Marcia Huber and Arno Laesecke (2006) (`Huber-IECR-2006`)

Read from: its abstract (k=2). Used for: R125.

3 % applies to saturated and compressed liquid to 60 MPa. From a summary of the abstract, not the paper itself.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 3 % | 172.52 to 500 K; p ≤ 60 MPa; liquid |
| viscosity | 0.8 % | vapor |

Seen at: <https://www.nist.gov/node/634856>

### Marcia Huber and Marc Assael (2016) (`Huber-IJR-2016-R1234`)

Read from: the source itself (95 %). Used for: R1234yf, R1234ze(E).

Larger near the triple point, at high pressure and where there are no data.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 2 % | 243 to 363 K; p ≤ 30 MPa; liquid; R1234yf |
| viscosity | 3 % | p = 0.101325 MPa; vapor; R1234yf |
| viscosity | 2 % | p ≤ 30 MPa; liquid; R1234ze(E) |
| viscosity | 3 % | vapor; R1234ze(E) |

Seen at: <https://pmc.ncbi.nlm.nih.gov/articles/PMC5103321>

### Marcia Huber et al. (2003) (`Huber-IECR-2003`)

Read from: its abstract. Used for: Propylene, R116, R124, R13, R134a, R14, R141b, R142b, R218, R227EA, R236EA, R236FA, R32, RC318.

R134a figures as quoted by Velliadou, Assael and Huber (2022 R134a correlation). No figures for the other fluids (extended corresponding states predictions). The same source says the 2003 correlation behaves unphysically when extrapolated to high pressure. Average absolute deviations from data (not expanded uncertainties): 3.75 % over 17 fluids, range 1.37 % (R116) to 6.78 % (R115). From a summary of the abstract, not the paper itself.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 3 % | 213 to 438 K; p ≤ 40 MPa; R134a |
| viscosity | 8 % | 170 to 200 K; R134a |
| viscosity | 8 % | p ≥ 40 MPa; R134a |
| thermal conductivity | 3.75 % |  |
| thermal conductivity | 1.37 % | R116 |

Seen at: <https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=934107>, <https://www.nist.gov/node/575711>

### Marcia Huber et al. (2004) (`Huber-EF-2004`)

Read from: its abstract (k=2). Used for: n-Dodecane.

0.5 % along the saturation boundary, 3 % compressed liquid and vapor. From a summary of the abstract, not the paper itself. EES's documentation repeats below 3 % up to 200 MPa. A later NIST TN 1949 reportedly gives looser values (3-10 %) for its preliminary model. Stated as below 5 %; EES documentation attributing it to this paper.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 0.5 % | 263.59 to 800 K; liquid |
| viscosity | 3 % | p ≤ 200 MPa; liquid |
| viscosity | 3 % | vapor |
| thermal conductivity | 5 % | p ≤ 200 MPa |

Seen at: <https://pubs.acs.org/doi/10.1021/ef034109e>, <https://fchartsoftware.com/ees/eeshelp/n_dodecane.htm>

### Marcia Huber et al. (2004) (`Huber-FPE-2004`)

Read from: its abstract (k=2). Used for: n-Decane, n-Nonane, n-Octane.

n-Octane only: 0.6 % saturated liquid, rising to 2 % in liquid at 200 MPa (from a summary of the abstract, not the paper itself). n-Nonane and n-decane have no figures here: the summaries available don't agree (nonane about 1 % at saturation and 5 % supercritical; decane 1-2 % at saturation, up to 5 % in vapor).

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 0.6 % | liquid; n-Octane |
| viscosity | 2 % | p ≤ 200 MPa; liquid; n-Octane |

Seen at: <https://www.sciencedirect.com/science/article/abs/pii/S0378381204003528>

### Marcia Huber et al. (2009) (`Huber-EF-2009`)

Read from: the source itself. Used for: MethylLinoleate, MethylLinolenate, MethylOleate, MethylPalmitate, MethylStearate.

Only stated EOS-related figure for the pure esters: 10 % for the ideal-gas cp equation (all five). No uncertainties given for the pure-fluid equations (AADs only; called preliminary, limited data). For biodiesel mixtures (not pure fluids) the model matched density within 0.6 %, sound speed 0.4 %, bubble point 0.4 %.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| heat capacity | 10 % | dilute |

Seen at: <https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=901096>

### Marcia Huber et al. (2024) (`Huber-IJT-2024-nitrogen`)

Read from: its abstract (95 %). Used for: Nitrogen.

0.2 % is the dilute gas near room temperature; 4 % saturated liquid to 34 MPa; 8 % maximum above 650 MPa. T_min 63.151 K (triple point) added for the range edge.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 0.2 % | dilute |
| viscosity | 4 % | p ≤ 34 MPa; liquid |
| viscosity | 8 % | 650 to 2200 MPa |
| viscosity | 0.2 to 8 % (the larger is used) | 63.151 to 1000 K; p ≤ 2200 MPa |

Seen at: <https://www.nist.gov/publications/reference-correlation-viscosity-nitrogen-triple-point-1000-k-and-2200-mpa>

### Marcia Huber et al. (2025) (`Huber-IJT-2025-R1130E`)

Read from: its abstract (k=2). Used for: R1130(E).

Larger outside these ranges and in the critical region.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| vapor pressure | 0.25 % | 300 to 454 K |
| vapor pressure | 0.25 to 1.5 % (the larger is used) | 265 to 300 K |
| density | 0.14 % | 270 to 410 K; p ≤ 30 MPa; liquid |
| density | 3 % | vapor |
| heat capacity | 1 % | 268 to 309 K; p = 0.101325 MPa; liquid |
| speed of sound | 0.25 % | 230 to 420 K; p ≤ 30 MPa; liquid |

Seen at: <https://www.nist.gov/publications/equation-state-thermodynamic-properties-trans-12-dichloroethene-r-1130e>

### Mark McLinden and Ryo Akasaka (2020) (`McLinden-JCED-2020-R1336mzzZ`)

Read from: another publication quoting it. Used for: R1336mzz(Z).

Quoted by a NIST thermal conductivity paper; EOS valid 182.65-500 K, to 46 MPa. The source abstract gives only average absolute deviations (0.0081 % density, 0.027 % vapor pressure, 0.017 % vapor sound speed), not uncertainties.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.01 % | liquid |
| density | 0.02 % | vapor |

Seen at: <https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=928683>

### Mark McLinden et al. (2000) (`McLinden-IJR-2000`)

Read from: its abstract. Used for: R11, R12, R134a, R143a, R22.

Average absolute deviation (a mean deviation, not an expanded uncertainty) across 14 pure fluids; per-fluid values not seen. Grows near the critical point. Mixtures 2.98-9.40 %.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 1.08 to 5.57 % (the larger is used) |  |

Seen at: <https://iifiir.org/en/fridoc/an-extended-corresponding-states-model-for-the-thermal-conductivity-of-113292>

### Mark McLinden et al. (2015) (`McLinden-JCED-2015-Novec649`)

Read from: nothing found. Used for: Novec649.

Abstract has no uncertainty figures; ThermoML lists RMS deviations only (about 0.07 % vapor pressure and density, 0.03 % sound speed), which are not stated EOS uncertainties.

Seen at: <https://www.nist.gov/publications/thermodynamic-properties-111224555-nonafluoro-4-trifluoromethyl-3-pentanone-vapor>

### Meng et al. (2017) (`Meng-JPCRD-2017-ethylbenzene`)

Read from: its abstract (k=2). Used for: EthylBenzene.

1 % at atmospheric pressure to 5 % at the highest T and p. T_min is the triple point, not stated numerically in the abstract: treat as approximate.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 1 to 5 % (the larger is used) | 178 to 673 K; p ≤ 110 MPa |

Seen at: <https://spiral.imperial.ac.uk/entities/publication/2a77e70f-936e-4e21-89dd-adf7202785a0>

### Michailidou et al. (2013) (`Michailidou-JPCRD-2013-Hexane`)

Read from: the source itself (95 %). Used for: n-Hexane.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 2 % | T ≤ 450 K; p ≤ 100 MPa; liquid |
| viscosity | 6 % | 450 to 600 K; p ≤ 100 MPa; liquid |
| viscosity | 0.3 % | p ≤ 0.3 MPa; dilute |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.4818980.pdf>

### Michailidou et al. (2014) (`Michailidou-JPCRD-2014-Heptane`)

Read from: the source itself (95 %). Used for: n-Heptane.

3.5 % over the whole range except near-critical; the three liquid rows are along the saturated liquid curve.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 3.5 % | 182.55 to 600 K; p ≤ 248 MPa |
| viscosity | 1 % | T ≤ 292 K; liquid |
| viscosity | 0.6 % | 292 to 346 K; liquid |
| viscosity | 2 % | 346 to 363 K; liquid |
| viscosity | 0.3 % | 317 to 600 K; p ≤ 0.3 MPa; dilute |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.4875930.pdf>

### MIL-HDBK-5J (2003) (`MILHDBK5J`)

Read from: nothing found.

Sections 9.2.3.4.2 and 9.8.3.3: physical properties (density, specific heat, conductivity, expansion) are on a 'typical' basis; no uncertainty is given. kiloJoule also digitizes the curves, which adds a reading error not stated by the source. Same: 'typical' values, no uncertainty.

Seen at: <https://everyspec.com/MIL-HDBK/MIL-HDBK-0001-0099/MIL_HDBK_5J_139/>

### Monika Thol and Eric Lemmon (2016) (`Thol-IJT-2016-R1234zeE`)

Read from: its abstract. Used for: R1234ze(E).

Larger outside 200-420 K and in the critical region.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.1 % | 200 to 420 K; liquid |
| density | 0.1 % | 200 to 420 K; vapor |
| speed of sound | 0.05 % | vapor |
| speed of sound | 0.1 % | liquid |
| heat capacity | 5 % | liquid |
| vapor pressure | 0.1 % |  |

Seen at: <https://www.nist.gov/node/786191>

### Monika Thol et al. (2012) (`Thol-2012`)

Read from: nothing found. Used for: SES36.

Unpublished work; no uncertainty found.

Seen at: <https://coolprop.org/fluid_properties/fluids/SES36.html>

### Monika Thol et al. (2014) (`Thol-IJT-2014`)

Read from: nothing found. Used for: DiethylEther, R40.

Neither the paper nor its abstract was available, so no figures for diethyl ether or R40.

Seen at: <https://doi.org/10.1007/s10765-014-1633-1>

### Monika Thol et al. (2017) (`Thol-JCED-2017-siloxanes`)

Read from: the source itself. Used for: MD2M, MDM.

Author preprint conclusions. No heat capacity figure. Valid to about 570 K (MDM), 600 K (MD2M), 130 MPa.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.15 % |  |
| speed of sound | 0.3 % | MDM |
| speed of sound | 0.2 % | MD2M |
| vapor pressure | 0.5 % |  |

Seen at: <https://mb.uni-paderborn.de/fileadmin-mb/tdy/Publikationen/Veroeffentlichungen/2017_MDM_MD2M_FEOS.pdf>

### Monika Thol et al. (2018) (`Thol-JCED-2018-HCl`)

Read from: the source itself. Used for: HydrogenChloride.

At higher T, p and density than the data, at least 6 % in density. Ideal-gas cp 0.1 %. No firm statement for saturated vapor density or real-fluid heat capacity.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.5 % | liquid |
| density | 1 % | supercritical |
| vapor pressure | 0.5 % | T ≤ 250 K |
| vapor pressure | 1 % | T ≥ 250 K |
| saturated liquid density | 0.5 % | T ≤ 240 K; liquid |
| saturated liquid density | 1 % | T ≥ 240 K; liquid |

Seen at: <https://mb.uni-paderborn.de/fileadmin-mb/tdy/Publikationen/Veroeffentlichungen/HCl.pdf>

### Monika Thol et al. (2022) (`Thol-IJT-2022-VinylChloride`)

Read from: the source itself (k=2). Used for: VinylChloride.

No statement for vapor density or heat capacity; vp 1 % is from deviations only. Uncertainty statements only above 190 K.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| vapor pressure | 1 % |  |
| density | 0.15 % | 210 to 365 K; p ≤ 100 MPa; liquid |
| speed of sound | 0.15 % | 283 to 362 K; p ≤ 91 MPa; liquid |

Seen at: <https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=933698>

### Monogenidou et al. (2018) (`Monogenidou-JPCRD-2018-ammonia-conductivity`)

Read from: the source itself (95 %). Used for: Ammonia.

Larger outside the validated range and in the critical region. Conclusion states 200-680 K for the 6.8 % figure.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 6.8 % | 200 to 680 K; p ≤ 80 MPa |
| thermal conductivity | 4 % | 285 to 575 K; dilute |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.5053087.pdf>

### Monogenidou et al. (2018) (`Monogenidou-JPCRD-2018-ammonia`)

Read from: the source itself (95 % (expanded)). Used for: Ammonia.

Abstract overall range 0.6 % to 5 %. 2 % and 3.3 % liquid rows are near atmospheric/saturation pressure. 4 % also for supercritical up to 600 K and 12 MPa. Larger in critical region; up to about 25 % if extrapolated to 100 MPa near the triple point.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 0.6 % | 293 to 408 K; dilute |
| viscosity | 2 % | T ≤ 293 K; dilute |
| viscosity | 2 % | T ≤ 285 K; liquid |
| viscosity | 3.3 % | 285 to 335 K; liquid |
| viscosity | 4 % | 310 to 480 K; p ≤ 40 MPa |
| viscosity | 5 % | p ≤ 50 MPa; liquid |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.5036724.pdf>

### Mulero and Cachadiña (2014) (`Mulero-JPCRD-2014`)

Read from: its abstract. Used for: cis-2-Butene, Cyclopentane, CycloPropane, D4, D5, D6, DiethylEther, DimethylCarbonate, EthylBenzene, m-Xylene, MD2M, MD3M, MD4M, MDM, MethylLinoleate, MethylOleate, MethylPalmitate, MethylStearate, MM, n-Undecane, Neopentane, o-Xylene, p-Xylene, R1234ze(E), R143a, R40, trans-2-Butene.

It's a mean deviation, not an expanded uncertainty: below 1 % for 19 fluids and 1-2 % for 16 more (of 37); which fluids is not identified, so 2 % is an upper figure covering 35 of 37. From a summary of the abstract, not the paper itself.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| surface tension | 2 % |  |

Seen at: <https://scite.ai/authors/m-isabel-parra-wbv1Nr>

### Mulero et al. (2012) (`Mulero-JPCRD-2012`)

Read from: another publication quoting it. Used for: 1-Butene, Acetone, Ammonia, Argon, Benzene, CarbonDioxide, CarbonMonoxide, CarbonylSulfide, CycloHexane, Deuterium, DimethylEther, Ethane, Ethanol, Ethylene, Fluorine, Helium, Hydrogen, HydrogenSulfide, IsoButane, IsoButene, Isohexane, Isopentane, Krypton, Methane, Methanol, n-Butane, n-Decane, n-Dodecane, n-Heptane, n-Hexane, n-Nonane, n-Octane, n-Pentane, n-Propane, Neon, Nitrogen, NitrousOxide, Oxygen, ParaHydrogen, Propylene, Propyne, R11, R113, R114, R116, R12, R123, R1234yf, R124, R125, R13, R134a, R14, R141b, R142b, R152A, R161, R21, R218, R22, R227EA, R23, R236EA, R236FA, R245ca, R245fa, R32, R365MFC, R41, RC318, SulfurDioxide, SulfurHexafluoride, Toluene, Water, Xenon.

Water only: tolerances of the recommended values in IAPWS R1-76(2014), Table 1 (not a figure from Mulero). The paper's per-fluid mean deviations are in its full text, which wasn't available, so no other fluid has a figure here.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| surface tension | 0.34 to 0.38 mN/m (the larger is used) | 273.16 to 323.15 K; Water |
| surface tension | 0.29 to 0.34 mN/m (the larger is used) | 323.15 to 373.15 K; Water |
| surface tension | 0.22 to 0.29 mN/m (the larger is used) | 373.15 to 473.15 K; Water |
| surface tension | 0.22 mN/m | 473.15 to 523.15 K; Water |
| surface tension | 0.18 to 0.22 mN/m (the larger is used) | 523.15 to 573.15 K; Water |
| surface tension | 0.1 to 0.18 mN/m (the larger is used) | 573.15 to 643.15 K; Water |

Seen at: <https://iapws.org/documents/release/Surf-H2O.download>

### Mylona et al. (2014) (`Mylona-JPCRD-2014-xylenes`)

Read from: the source itself (95 %). Used for: EthylBenzene, m-Xylene, o-Xylene, p-Xylene.

Upper limit 700 K; maximum pressure 200 MPa (m-, p-xylene), 60 MPa (ethylbenzene), 70 MPa (o-xylene). Much larger in the critical region. Lower temperature limit is the triple point. Non-dilute rows are for liquid and supercritical densities.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 2.6 % | T ≤ 400 K; p ≤ 70 MPa; o-Xylene |
| thermal conductivity | 4 % | 400 to 700 K; p ≤ 70 MPa; o-Xylene |
| thermal conductivity | 2 % | dilute; o-Xylene |
| thermal conductivity | 3.6 % | T ≤ 375 K; p ≤ 200 MPa; m-Xylene |
| thermal conductivity | 5 % | 375 to 700 K; p ≤ 200 MPa; m-Xylene |
| thermal conductivity | 6 % | dilute; m-Xylene |
| thermal conductivity | 3.6 % | T ≤ 700 K; p ≤ 200 MPa; p-Xylene |
| thermal conductivity | 2.5 % | dilute; p-Xylene |
| thermal conductivity | 2.8 % | T ≤ 400 K; p ≤ 60 MPa; EthylBenzene |
| thermal conductivity | 2.5 % | dilute; EthylBenzene |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.4901166.pdf>

### NASA Glenn (2002) (`McBride2002`)

Read from: nothing found.

NASA/TP-2002-211556 gives no numeric accuracy for the fits or for the underlying data; it says condensed-phase ranges and breakpoints were chosen according to the data and the accuracy of the fits. solids.json records a per-material check of the fit against JANAF. No numeric accuracy for c_p, h or s fits found. Uncertainty would have to come from the per-species source data. Hg(L) c_p: no uncertainty found.

Seen at: <https://ntrs.nasa.gov/citations/20020085330>

### NASA RP-1121 (1984) (`Henninger1984`)

Read from: the source itself.

Conclusion of the report: tabulated values are averages that generally reflect a tolerance of ±0.02 (absolute units) on both solar absorptance and emittance. Instrument accuracies quoted: solar reflectometer ±0.015, normal emittance ±0.02 (nonselective) and ±0.04 (most selective materials). The report stresses that many factors affect the values.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| emissivity | 0.02 emissivity units |  |
| solar absorptivity | 0.02 absorptance units |  |

Seen at: <https://ntrs.nasa.gov/citations/19840015630>

### NBS Circular 154 supplement (1925) (`NBS1925`)

Read from: nothing found.

The supplement gives no accuracy figure; it says it is meant for use where extreme accuracy is not needed. kiloJoule's quadratic reproduces the table within 0.00008 (its own figure).

Seen at: <https://doi.org/10.6028/NBS.CIRC.154sup>

### NBS Circular 539 (1953-1955) (`Swanson1953`)

Read from: nothing found.

Density is calculated from the measured lattice constant; volume 1's introduction gives no numeric uncertainty, only that the last digit of the density is usually limited by the atomic weights rather than the lattice constant. These are ideal (pore-free) crystal densities. Only volume 1 was read.

Seen at: <https://nvlpubs.nist.gov/nistpubs/Legacy/circ/nbscircular539v1.pdf>

### NBSIR 85-3223 (1985) (`Gross1985`)

Read from: nothing found.

A compilation of rounded values from other sources (Table 2; emissivity in Table 4); no uncertainty or accuracy found in the text. Values printed with a tilde are marked approximate. Concrete figure values were read by eye (about 3 %, kiloJoule's own reading).

Seen at: <https://doi.org/10.6028/NBS.IR.85-3223>

### NIST cryogenic material properties (2026) (`NISTCryogenics`)

Read from: the source itself.

Curve-fit % error relative to the data, as listed on each material's page (read 2026-12-15). It is the fit's error, not the measurement uncertainty of the underlying data. 310 stainless c_p: the two fits disagree by 13 % where they meet at 47 K.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 2 % | 4 to 300 K; aluminum 1100 |
| thermal conductivity | 2 % | 1 to 300 K; aluminum 3003-F |
| thermal conductivity | 1 % | 1 to 300 K; aluminum 5083 |
| thermal conductivity | 2 % | 4 to 295 K; aluminum 6063-T5 |
| thermal conductivity | 2 % | 1 to 300 K; stainless steel 310 |
| thermal conductivity | 2 % | 1 to 300 K; stainless steel 316, cryogenic |
| thermal conductivity | 2 % | 4 to 300 K; 2.25% nickel steel |
| thermal conductivity | 2 % | 4 to 300 K; 3.25% nickel steel |
| thermal conductivity | 2 % | 4 to 300 K; 5% nickel steel |
| thermal conductivity | 2 % | 4 to 300 K; 9% nickel steel |
| thermal conductivity | 2 % | 4 to 300 K; Inconel 718, cryogenic |
| thermal conductivity | 2 % | 4 to 300 K; Invar |
| thermal conductivity | 2 % | 20 to 300 K; Ti-6Al-4V, cryogenic |
| thermal conductivity | 3 % | 1.4 to 300 K; Ti-15V-3Cr-3Sn-3Al |
| thermal conductivity | 1.5 % | 5 to 110 K; cartridge brass |
| thermal conductivity | 2 % | 1 to 120 K; beryllium copper, cryogenic |
| thermal conductivity | 2 % | 1 to 300 K; nylon |
| thermal conductivity | 2 % | 4 to 300 K; Kapton |
| thermal conductivity | 5 % | 4 to 300 K; Teflon |
| thermal conductivity | 1 % | 2 to 80 K; polyethylene terephthalate |
| thermal conductivity | 5 % | 10 to 300 K; G-10CR, normal direction |
| thermal conductivity | 5 % | 12 to 300 K; G-10CR, warp direction |
| heat capacity | 5 % | 4 to 300 K; aluminum 3003-F |
| heat capacity | 5 % | 4 to 300 K; aluminum 5083 |
| heat capacity | 2.5 % | 4 to 300 K; stainless steel 310 |
| heat capacity | 2 % | 4 to 300 K; stainless steel 316, cryogenic |
| heat capacity | 1.5 % | 55 to 300 K; 2.25% nickel steel |
| heat capacity | 1.5 % | 55 to 300 K; 3.25% nickel steel |
| heat capacity | 1.5 % | 55 to 300 K; 5% nickel steel |
| heat capacity | 1.5 % | 55 to 300 K; 9% nickel steel |
| heat capacity | 2 % | 4 to 27 K; Invar |
| heat capacity | 4 % | 4 to 300 K; nylon |
| heat capacity | 3 % | 4 to 300 K; Kapton |
| heat capacity | 1.5 % | 4 to 300 K; Teflon |
| heat capacity | 2 % | 4 to 300 K; G-10CR, normal direction |
| heat capacity | 2 % | 4 to 300 K; G-10CR, warp direction |

Seen at: <https://trc.nist.gov/cryogenics/materials/materialproperties.htm>

### NIST NCSTAR 1-3E (2005) (`Banovic2005`)

Read from: the source itself.

Section 7.4.2: the composition-based equation (7-14) is usually within 10 % of measurements, sometimes off by more than 20 %; A36 conductivity varies widely with composition (the report would not claim better than 20 % for an unidentified core steel). For plain and low-alloy structural steels, 0 to 700 °C. Sections 7.2 and 7.2.2: using pure iron's c_p for structural steels errs by no more than 3 %; the measurement behind the fit (Wallace et al. 1960) has 2 % uncertainty. Eq. 7-2 fits 0 to 650 °C.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 10 to 20 % (the larger is used) | 273.15 to 973.15 K; carbon steel 1010; usually within 10 %, occasionally over 20 % |
| thermal conductivity | 10 to 20 % (the larger is used) | 273.15 to 973.15 K; carbon steel 1020; usually within 10 %, occasionally over 20 % |
| thermal conductivity | 10 to 20 % (the larger is used) | 273.15 to 973.15 K; carbon steel A36; usually within 10 %, occasionally over 20 % |
| heat capacity | 3 % | 273.15 to 923.15 K |

Seen at: <https://doi.org/10.6028/NIST.NCSTAR.1-3E>

### NIST SRD 81 (2015) (`NISTInsulation`)

Read from: the source itself (expanded (coverage factor not stated)).

Database web page: each estimate has a relative expanded uncertainty field, typically 2 % to 3 % for heat insulators and 10 % for other materials unless an entry states otherwise; the coverage factor is not given on the page. Separate from the scatter of the records about kiloJoule's fits (stored in solids.json). Density: no statement found.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 2 to 3 % (the larger is used) | heat insulators |
| thermal conductivity | 10 % | other materials |

Seen at: <https://srdata.nist.gov/insulation/>

### NIST-JANAF (1998) (`Chase1998`)

Read from: nothing found.

The JANAF tables for Si and SiO2 give no c_p uncertainty; the 4th edition's discussion text for these species was not read.

Seen at: <https://janaf.nist.gov>

### NSRDS-NBS 16 (1968) (`Ho1968`)

Read from: the source itself.

Per-material estimates, accuracy relative to 'true values'. 'Moderate/high/low temperatures' are not defined numerically. No estimate for ATJ graphite density. Pyrolytic graphite perpendicular to the layers: stated to indicate only the general trend, no number.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 4 % | cadmium; moderate temperatures |
| thermal conductivity | 15 % | cadmium; low temperatures |
| thermal conductivity | 6 % | cadmium; high temperatures |
| thermal conductivity | 10 % | liquid; cadmium |
| thermal conductivity | 3 % | chromium; moderate temperatures |
| thermal conductivity | 5 % | T ≤ 40 K; chromium |
| thermal conductivity | 10 % | 40 to 200 K; chromium |
| thermal conductivity | 10 % | T ≥ 700 K; chromium |
| thermal conductivity | 3 % | lead; moderate temperatures |
| thermal conductivity | 10 % | lead; low temperatures |
| thermal conductivity | 5 % | lead; high temperatures |
| thermal conductivity | 3 % | magnesium; moderate temperatures |
| thermal conductivity | 10 % | magnesium; low temperatures and near the melting point |
| thermal conductivity | 4 % | molybdenum; near normal temperatures |
| thermal conductivity | 10 % | molybdenum; low temperatures |
| thermal conductivity | 15 % | molybdenum; approaching the melting point |
| thermal conductivity | 10 % | nickel; much of the curve |
| thermal conductivity | 5 to 10 % (the larger is used) | niobium; moderate temperatures |
| thermal conductivity | 15 % | niobium; low and high temperatures |
| thermal conductivity | 5 % | tantalum; room temperature |
| thermal conductivity | 10 % | tantalum; highest temperature |
| thermal conductivity | 3 % | tin; moderate temperatures (polycrystalline) |
| thermal conductivity | 15 % | tin; low temperatures |
| thermal conductivity | 5 % | tin; high temperatures |
| thermal conductivity | 10 % | titanium; moderate temperatures |
| thermal conductivity | 15 % | titanium; low and high temperatures |
| thermal conductivity | 3 % | zinc; moderate temperatures |
| thermal conductivity | 15 % | zinc; low temperatures |
| thermal conductivity | 5 % | zinc; high temperatures |
| thermal conductivity | 10 % | T ≤ 800 K; zirconium |
| thermal conductivity | 20 to 25 % (the larger is used) | zirconium; approaching the melting point |
| thermal conductivity | 10 to 20 % (the larger is used) | ATJ graphite, with grain; values from experimental data |
| thermal conductivity | 20 to 40 % (the larger is used) | ATJ graphite, with grain; extensively extrapolated values (stated as about twice as great) |
| thermal conductivity | 10 to 20 % (the larger is used) | ATJ graphite, across grain; values from experimental data |
| thermal conductivity | 20 to 40 % (the larger is used) | ATJ graphite, across grain; extensively extrapolated values (stated as about twice as great) |
| thermal conductivity | 10 to 20 % (the larger is used) | T ≤ 1500 K; pyrolytic graphite, parallel to layers |
| thermal conductivity | 20 to 40 % (the larger is used) | T ≥ 1500 K; pyrolytic graphite, parallel to layers |

Seen at: <https://nvlpubs.nist.gov/nistpubs/Legacy/NSRDS/nbsnsrds16.pdf>

### NSRDS-NBS 8 (1966) (`Powell1966`)

Read from: the source itself.

Per-material estimates in the text; no coverage factor. The 3rd significant figure in the tables is stated not to indicate accuracy. 'x!' values in Table 2b are estimated. No numeric accuracy for platinum (curve called very tentative; two laboratories differ by about 9-10 %) or for diamond (authors decline to estimate). Probable uncertainty of the recommended liquid mercury curve (the report text).

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 4 % | T ≤ 300 K; aluminum; below room temperature |
| thermal conductivity | 2 to 3 % (the larger is used) | T ≥ 300 K; aluminum; above room temperature, solid |
| thermal conductivity | 5 % | liquid; aluminum |
| thermal conductivity | 3 % | copper; near room temperature |
| thermal conductivity | 5 % | copper; low and high temperatures |
| thermal conductivity | 3 % | gold; normal temperature |
| thermal conductivity | 6 % | gold; higher and lower temperatures |
| thermal conductivity | 3 % | T ≤ 300 K; iron; below room temperature (pure iron: stated similar to Armco iron) |
| thermal conductivity | 2 % | 300 to 1000 K; iron |
| thermal conductivity | 8 % | T = 1600 K; iron; uncertainty grows from 2 % at 1000 K to about 8 % at 1600 K |
| thermal conductivity | 3 % | T ≤ 300 K; Armco iron; below room temperature |
| thermal conductivity | 2 % | 300 to 1000 K; Armco iron |
| thermal conductivity | 8 % | T = 1600 K; Armco iron; uncertainty grows from 2 % at 1000 K to about 8 % at 1600 K |
| thermal conductivity | 2 % | silver; moderate temperatures |
| thermal conductivity | 5 % | silver; extreme temperatures |
| thermal conductivity | 3 to 5 % (the larger is used) | tungsten |
| thermal conductivity | 8 % | 500 to 1000 K; aluminum oxide |
| thermal conductivity | 15 % | T ≤ 250 K; aluminum oxide |
| thermal conductivity | 15 % | T ≥ 1800 K; aluminum oxide |
| thermal conductivity | 8 % | 500 to 1000 K; beryllium oxide |
| thermal conductivity | 15 % | T ≤ 300 K; beryllium oxide |
| thermal conductivity | 15 % | T ≥ 1800 K; beryllium oxide |
| thermal conductivity | 8 % | 500 to 1000 K; magnesium oxide |
| thermal conductivity | 15 % | T ≤ 300 K; magnesium oxide |
| thermal conductivity | 15 % | 1650 to 2000 K; magnesium oxide |
| thermal conductivity | 20 % | T ≥ 2100 K; magnesium oxide |
| thermal conductivity | 10 % | 400 to 1000 K; titanium dioxide |
| thermal conductivity | 15 % | T = 250 K; titanium dioxide |
| thermal conductivity | 15 % | T = 1400 K; titanium dioxide |
| thermal conductivity | 15 % | 350 to 1000 K; thorium dioxide |
| thermal conductivity | 20 % | T = 250 K; thorium dioxide |
| thermal conductivity | 25 % | T = 1900 K; thorium dioxide |
| thermal conductivity | 5 % | 300 to 500 K; quartz, parallel to c-axis |
| thermal conductivity | 10 % | 40 to 800 K; quartz, parallel to c-axis; rises to 10 % at 40 K and at 800 K |
| thermal conductivity | 5 % | 300 to 500 K; quartz, perpendicular to c-axis |
| thermal conductivity | 10 % | 40 to 800 K; quartz, perpendicular to c-axis; rises to 10 % at 40 K and at 800 K |
| thermal conductivity | 4 % | 200 to 500 K; fused quartz |
| thermal conductivity | 8 % | 50 to 900 K; fused quartz; at 50 K and 900 K |
| thermal conductivity | 15 % | fused quartz; below 10 K and at 1400 K |
| thermal conductivity | 5 % | Corning 7740 glass; moderate temperatures |
| thermal conductivity | 10 % | Corning 7740 glass; below 200 K and above 700 K |
| thermal conductivity | 5 % | 200 to 1000 K; Pyroceram 9606 |
| thermal conductivity | 10 % | Pyroceram 9606; at 100 K and 1400 K |
| thermal conductivity | 5 % | liquid; mercury |

Seen at: <https://nvlpubs.nist.gov/nistpubs/Legacy/NSRDS/nbsnsrds8.pdf>

### Okada et al. (1999) (`Okada-IJT-1999`)

Read from: its abstract. Used for: R404A, R407C, R410A, R507A.

Upper bound ('at most') on measurement uncertainty; no correlation figure seen. From a summary of the abstract, not the paper itself.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| surface tension | 0.2 mN/m | 273 to 323 K |

Seen at: <https://link.springer.com/article/10.1023/A:1021482231102>

### Ortiz-Vega et al. (2023) (`OrtizVega-NISTIR-2023`)

Read from: the source itself. Used for: Helium.

The report explicitly makes NO definitive uncertainty claim (preliminary equation); rows are its stated levels of agreement with data. vp: deviations only in a figure. NIST WebBook quotes an earlier 2018 draft with claims: density 0.25 % below 50 K (to 10 MPa), 0.2->0.05 % 50-200 K (to 50 MPa), 0.03 % 200-500 K to 40 MPa, 0.1 % 40-100 MPa, else 0.5 %; sound 0.01 % vapor, 0.2 % liquid; vp <0.02 %; cp about 2 % (https://webbook.nist.gov/cgi/fluid.cgi?Action=Load&ID=C7440597).

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.02 % | p ≤ 40 MPa; vapor |
| saturated liquid density | 0.2 % | liquid |
| density | 2 % | p ≤ 100 MPa; liquid |
| speed of sound | 0.02 % | p ≤ 60 MPa; vapor |
| speed of sound | 2 % | liquid |
| heat capacity | 3 % | liquid |

Seen at: <https://nvlpubs.nist.gov/nistpubs/ir/2023/NIST.IR.8474.pdf>

### Perkins (2002) (`Perkins-JCED-2002-Isobutane`)

Read from: its abstract (95 %). Used for: IsoButane.

Figures are for the correlation; 5 % near the critical point and for the dilute gas.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 3 % | 113.55 to 600 K; p ≤ 70 MPa |
| thermal conductivity | 5 % | critical |
| thermal conductivity | 5 % | dilute |

Seen at: <https://www.nist.gov/publications/measurement-and-correlation-thermal-conductivity-isobutane-114-k-600-k-pressures-70-mpa>

### Perkins et al. (2002.) (`Perkins-JCED-2002-nButane`)

Read from: its abstract (95 %). Used for: n-Butane.

Figures are for the correlation; 5 % near the critical point and for the dilute gas.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 3 % | 135.86 to 600 K; p ≤ 70 MPa |
| thermal conductivity | 5 % | critical |
| thermal conductivity | 5 % | dilute |

Seen at: <https://www.nist.gov/node/575721>

### Platzer et al. (1990) (`Platzer-BOOK-1990`)

Read from: nothing found. Used for: R114, R13, R14, R21, RC318.

The book wasn't available.

Seen at: <https://www.osti.gov/etdeweb/biblio/6707477>

### Quiñones-Cisneros et al. (2012) (`QuinonesCisneros-JPCRD-2012`)

Read from: the source itself (k=2). Used for: SulfurHexafluoride.

1 % is stated as an upper bound.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 0.3 % | 300 to 700 K; p ≤ 0.33 MPa; vapor |
| viscosity | 1 % | 300 to 425 K; p ≤ 20 MPa |
| viscosity | 2 % | 230 to 575 K; p ≤ 50 MPa |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.3702441.pdf>

### Reiner Tillner-Roth and Hans Dieter Baehr (1994) (`TillnerRoth-JPCRD-1994`)

Read from: another publication quoting it. Used for: R134a.

NIST WebBook. Except critical region. Valid 170-455 K, 70 MPa.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.05 % |  |
| vapor pressure | 0.02 % |  |
| heat capacity | 0.5 to 1 % (the larger is used) |  |
| speed of sound | 0.05 % | vapor |
| speed of sound | 1 % | liquid |

Seen at: <https://webbook.nist.gov/cgi/fluid.cgi?Action=Load&ID=C811972>

### Richard Perkins and Marcia Huber (2006) (`Perkins-JCED-2006`)

Read from: its abstract (95 %). Used for: R125.

5 % near the critical point and for the dilute gas.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 3 % | 190 to 512 K; p ≤ 70 MPa |
| thermal conductivity | 5 % | critical |
| thermal conductivity | 5 % | dilute |

Seen at: <https://www.nist.gov/node/664836>

### Richard Perkins and Marcia Huber (2011) (`Perkins-JCED-2011`)

Read from: its abstract (95 %). Used for: R1234yf, R1234ze(E).

Conflicting versions of the abstract: the ThermoML copy gives 3 % (95 %) for both correlations; the NIST page gives the per-fluid figures recorded here. 3 % is the safer choice.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 2 % | R1234yf |
| thermal conductivity | 1 % | liquid; R1234ze(E) |
| thermal conductivity | 3 % | p ≤ 1 MPa; vapor; R1234ze(E) |

Seen at: <https://www.nist.gov/node/596016>

### Richard Perkins et al. (2016) (`Perkins-JCED-2016-R245fa`)

Read from: its abstract (95 %). Used for: R245fa.

'About 2 %' relative expanded uncertainty for the conductivity correlation; no range given.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 3 % | p ≤ 40 MPa; liquid |
| viscosity | 2 % | vapor |
| thermal conductivity | 2 % |  |

Seen at: <https://trc.nist.gov/ThermoML/10.1021/acs.jced.6b00350.html>

### Richard Perkins et al. (2017) (`Perkins-JCED-2017-R1233zdE`)

Read from: its abstract (95 %). Used for: R1233zd(E).

1 % to 4 % depending on T and p; larger in the critical region. T and p limits are those of the measurements.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 1 to 4 % (the larger is used) | 204 to 453 K; p ≤ 67 MPa |

Seen at: <https://www.nist.gov/publications/measurement-and-correlation-thermal-conductivity-trans-1-chloro-333-trifluoropropene>

### Richard Perkins et al. (2018) (`Perkins-JCED-2018-Novec649`)

Read from: its abstract (95 %). Used for: Novec649.

1 % to about 4 % depending on T and p; larger in the critical region.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 1 to 4 % (the larger is used) | 183 to 501 K; p ≤ 69 MPa |

Seen at: <https://www.nist.gov/node/1523571>

### Richardson et al. (2014) (`Richardson-JPCRD-2013`)

Read from: the source itself (k=2 (stated for primary data sets)). Used for: Deuterium, OrthoDeuterium, ParaDeuterium.

Region rows from the paper conclusions; the abstract states 0.5 % density up to 300 MPa overall. Vapor pressure of pure ortho/para D2 may deviate up to 5 % near the triple point. Same real-fluid equation for all three spin forms.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 1 % | T ≤ 90 K; p ≤ 300 MPa |
| density | 0.1 % | 90 to 425 K; p ≤ 300 MPa |
| density | 1 % | 425 to 600 K; p ≤ 300 MPa |
| density | 2.5 to 4 % (the larger is used) | 300 to 2000 MPa |
| vapor pressure | 2 % |  |
| saturated liquid density | 3 % | liquid |
| speed of sound | 1 % | liquid |
| speed of sound | 5 % | p ≤ 2000 MPa; supercritical |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.4864752.pdf>

### Roland Span et al. (2000) (`Span-JPCRD-2000`)

Read from: another publication quoting it. Used for: Nitrogen.

NIST WebBook. 0.02 % density: to 523 K at p<=12 MPa, and 240-523 K below 30 MPa. Critical region: 0.02 % in pressure.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.02 % | 63.151 to 523 K; p ≤ 30 MPa |
| density | 0.01 % | 270 to 350 K; p ≤ 12 MPa |
| density | 0.6 % | 1000 to 2200 MPa |
| vapor pressure | 0.02 % |  |
| saturated liquid density | 0.02 % |  |
| saturated vapor density | 0.02 % |  |
| speed of sound | 0.005 to 0.1 % (the larger is used) | vapor |
| speed of sound | 0.5 to 1.5 % (the larger is used) | liquid |
| heat capacity | 0.3 to 0.8 % (the larger is used) | p ≤ 30 MPa |
| heat capacity | 2 % | 30 to 200 MPa |

Seen at: <https://webbook.nist.gov/cgi/fluid.cgi?Action=Load&ID=C7727379>

### Ryo Akasaka and Eric Lemmon (2019, submitted) (`Akasaka-JCED-2019`)

Read from: its abstract. Used for: R1234ze(Z).

R1234ze(Z), 238-440 K, up to 34 MPa. Paper also covers R1243zf; abstract page gave none for it. No heat capacity figure.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| vapor pressure | 0.1 % | 300 to 440 K |
| vapor pressure | 0.3 % | 238 to 300 K |
| density | 0.1 % | p ≤ 35 MPa; liquid |
| density | 0.3 % | vapor |
| density | 1 % | critical |
| speed of sound | 0.02 % | vapor |
| speed of sound | 0.05 % | liquid |

Seen at: <https://www.nist.gov/node/1582166>

### Ryo Akasaka and Eric Lemmon (2022) (`Akasaka-JPCRD-2022-R1233zdE`)

Read from: its abstract (k=2). Used for: R1233zd(E).

Valid 165.75-450 K, 100 MPa; figures stated for 215-444 K, up to 35 MPa.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| vapor pressure | 0.07 % | 291 to 444 K |
| vapor pressure | 0.2 % | 215 to 291 K |
| density | 0.05 % | 215 to 444 K; p ≤ 35 MPa; liquid |
| density | 0.15 % | 215 to 444 K; p ≤ 35 MPa; vapor |
| saturated liquid density | 0.1 % | 215 to 444 K |
| speed of sound | 0.05 % | 215 to 444 K; p ≤ 35 MPa; liquid |
| speed of sound | 0.08 % | 215 to 444 K; p ≤ 35 MPa; vapor |

Seen at: <https://www.nist.gov/node/1716981>

### Ryo Akasaka and Eric Lemmon (2023) (`Akasaka-IJT-2023-R1224ydZ`)

Read from: its abstract (k=2). Used for: R1224YDZ.

Valid 157.8 K to 473 K, up to 35 MPa. Critical-region density figure is an upper value.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| vapor pressure | 0.04 % |  |
| saturated liquid density | 0.1 % | liquid |
| saturated vapor density | 2 % | vapor |
| density | 0.05 % | liquid |
| density | 0.3 % | vapor |
| density | 2 % | critical |
| speed of sound | 0.02 % | vapor |
| speed of sound | 0.04 % | liquid |

Seen at: <https://www.nist.gov/node/1830291>

### Ryo Akasaka and Eric Lemmon (2024) (`Akasaka-IJT-2024-R1132E`)

Read from: its abstract (k=2 (95 %)). Used for: R1132(E).

Vapor pressure larger below 275 K. From a summary of the abstract, not the paper itself.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.1 % | liquid |
| density | 0.4 % | vapor |
| speed of sound | 0.1 % | vapor |
| vapor pressure | 0.15 % | T ≥ 275 K |
| density | 2 % | critical |

Seen at: <https://link.springer.com/article/10.1007/s10765-024-03447-8>

### Ryo Akasaka and Eric Lemmon (2025) (`Akasaka-IJT-2025-R1243zf`)

Read from: its abstract (k=2). Used for: R1243zf.

From a summary of the abstract, not the paper itself.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| vapor pressure | 0.1 % |  |
| density | 0.1 % | liquid |
| density | 1 % | vapor |
| saturated liquid density | 0.3 % | liquid |
| saturated vapor density | 1 % | vapor |
| speed of sound | 0.06 % | vapor |
| heat capacity | 2 % | liquid |

Seen at: <https://link.springer.com/article/10.1007/s10765-024-03481-6>

### Ryo Akasaka and Yohei Kayukawa (2012) (`Akasaka-IJR-2012`)

Read from: its abstract. Used for: HFE143m.

Vapor phase is stated as 0.3 % in pressure (not in density). Valid 240-420 K, up to 7.2 MPa.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.1 % | liquid |
| vapor pressure | 0.1 % |  |

Seen at: <https://iifiir.org/en/fridoc/a-fundamental-equation-of-state-for-trifluoromethyl-methyl-ether-134845>

### Ryo Akasaka et al. (2015) (`Akasaka-JPCRD-2015-R245fa`)

Read from: another publication quoting it. Used for: R245fa.

NIST WebBook. Critical region higher except vp. No heat capacity figure.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| vapor pressure | 0.1 % |  |
| saturated liquid density | 0.1 % |  |
| density | 0.1 % | p ≤ 70 MPa; liquid |
| density | 0.2 % | p ≥ 70 MPa; liquid |
| density | 0.3 % | vapor |
| speed of sound | 0.3 % | liquid |
| speed of sound | 0.1 % | vapor |

Seen at: <https://webbook.nist.gov/cgi/fluid.cgi?Action=Load&ID=C460731>

### Ryo Akasaka et al. (2020) (`Akasaka-IJR-2020-R1123`)

Read from: its abstract. Used for: R1123.

cp figure is for the ideal-gas cp. Critical 1.5 % is a deviation level. Valid 200-480 K, 20 MPa.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| vapor pressure | 0.1 % |  |
| density | 0.1 % | liquid |
| density | 0.2 % | vapor |
| density | 1.5 % | critical |
| speed of sound | 0.03 % | vapor |
| heat capacity | 1 % | dilute |

Seen at: <https://www.nist.gov/node/1731031>

### Ryo Akasaka et al. (2023) (`Akasaka-IJT-2023`)

Read from: its abstract (k=2). Used for: R1336mzz(E).

Valid 287 K to 410 K, up to 5.7 MPa. Critical-region density figure is an upper value.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| vapor pressure | 0.1 % |  |
| saturated liquid density | 1 % | liquid |
| saturated vapor density | 1 % | vapor |
| density | 0.15 % | liquid |
| density | 0.5 % | vapor |
| density | 2 % | critical |
| speed of sound | 0.05 % | vapor |

Seen at: <https://www.nist.gov/node/1733886>

### Ryo Akasaka et al. (2026a) (`Akasaka-IJT-2026-R1132a`)

Read from: its abstract (k=2). Used for: R1132a.

Valid 111.0-400 K, 30 MPa. Abstract read via OpenAlex/Semantic Scholar. No heat capacity figure. The abstract record gives no surface tension information; publisher page not reachable.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| vapor pressure | 0.3 % |  |
| density | 0.3 % | liquid |
| density | 0.5 % | vapor |
| saturated liquid density | 0.8 % |  |
| saturated vapor density | 2 % |  |
| speed of sound | 0.5 % | liquid |
| speed of sound | 0.2 % | vapor |

Seen at: <https://doi.org/10.1007/s10765-026-03794-8>, <https://www.nist.gov/node/1872246>

### Schroeder et al. (2014) (`Schroeder-JPCRD-2014`)

Read from: its abstract. Used for: Ethanol.

Higher in critical region and near triple point. Valid 160-650 K, 280 MPa.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.2 % |  |
| heat capacity | 1 to 2 % (the larger is used) |  |
| speed of sound | 1 % |  |
| vapor pressure | 1 % | T ≥ 300 K |
| saturated vapor density | 1 % | T ≥ 300 K |
| saturated liquid density | 0.3 % | T ≥ 200 K |

Seen at: <https://api.openalex.org/works/https://doi.org/10.1063/1.4895394>

### Sergio Quiñones-Cisneros and Ulrich Deiters (2006) (`QuinonesCisneros-JPCB-2006`)

Read from: nothing found. Used for: n-Pentane.

Neither the paper nor its abstract was available.

### Sergio Quiñones-Cisneros et al. (2012) (`QuinonesCisneros-JCED-2012`)

Read from: its abstract. Used for: HydrogenSulfide.

From a summary of the abstract, not the paper itself: better than 0.2 % at low density to an estimated 5 % at 100 MPa and 373-423 K.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 0.2 % | dilute |
| viscosity | 5 % | 373 to 423 K; p = 100 MPa |

Seen at: <https://pubs.acs.org/jceaax/article-abstract/57/11/3014/1666901/Reference-Correlation-for-the-Viscosity-Surface-of?redirectedFrom=fulltext>

### Setzmann and Wagner (1991) (`Setzmann-JPCRD-1991`)

Read from: another publication quoting it. Used for: Methane.

NIST WebBook. 0.03 % sound speed end is the vapor phase. No vapor pressure figure there.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.03 % | T ≤ 350 K; p ≤ 12 MPa |
| density | 0.07 % | p ≤ 50 MPa |
| speed of sound | 0.03 to 0.3 % (the larger is used) |  |
| heat capacity | 1 % |  |

Seen at: <https://webbook.nist.gov/cgi/fluid.cgi?Action=Load&ID=C74828>

### Shelton (1934) (`Shelton1934`)

Read from: the source itself.

Values relative to a lead reference standard are believed accurate within 2 %; the lead's own conductivity is stated to be known to 3 % or better (the two are not combined in the paper). One specimen per material.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 2 % | high-carbon steel; relative to the lead standard (itself known to 3 %) |
| thermal conductivity | 2 % | wrought iron; relative to the lead standard (itself known to 3 %) |
| thermal conductivity | 2 % | gray cast iron; relative to the lead standard (itself known to 3 %) |

Seen at: <https://doi.org/10.6028/jres.012.042>

### Smukala et al. (2000) (`Smukala-JPCRD-2000`)

Read from: its abstract. Used for: Ethylene.

Excludes the critical region. No figures for other properties seen.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.02 % | T ≤ 340 K; p ≤ 12 MPa |
| density | 0.03 % | 235 to 350 K; p ≤ 30 MPa |

Seen at: <https://aipp.silverchair-cdn.com/article-minimal/241922>

### Sofia Polychroniadou et al. (2022) (`Polychroniadou-IJT-2022-Krypton`)

Read from: its abstract (95 %). Used for: Krypton.

Stated as less than 2.0 %, excluding the extended critical region. Validity T range from a catalog record.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 2 % | 115.775 to 750 K |

Seen at: <https://www.nist.gov/node/1716451>

### Sofia Sotiriadou et al. (2024) (`Sotiriadou-IJT-2024-ethene`)

Read from: its abstract (95 %). Used for: Ethylene.

The published title found says up to 580 K (the library reference says 450 K). Critical enhancement below 1 % outside a small region near the critical point.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 3.3 % | T ≤ 580 K; p ≤ 195 MPa |
| viscosity | 0.5 % | 296 to 477 K; p ≤ 0.1 MPa; dilute |

Seen at: <https://www.nist.gov/publications/reference-correlations-viscosity-ethene-triple-point-580-k-and-195-mpa>

### Sofia Sotiriadou et al. (2024) (`Sotiriadou-IJT-2024-THF`)

Read from: its abstract (95 %). Used for: Tetrahydrofuran.

A predictive-correlative engineering model. Checked range 195-353 K. From a summary of the abstract, not the paper itself. Validated 174-332 K, up to 110 MPa. Liquid lower limit is the triple point.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 10 % | p ≤ 0.101325 MPa; dilute |
| viscosity | 6 % | T ≤ 353 K; p ≤ 30 MPa; liquid |
| thermal conductivity | 15 % | dilute |
| thermal conductivity | 2 % | T ≤ 330 K; p ≤ 15 MPa; liquid |
| thermal conductivity | 4 % | T ≤ 330 K; 15 to 110 MPa; liquid |

Seen at: <https://www.nist.gov/node/1857801>

### Sofia Sotiriadou et al. (2025) (`Sotiriadou-IJT-2025-methane`)

Read from: the source itself (k=2). Used for: Methane.

Low-pressure gas: 1 % (90-150 K), 0.3 % (150-210 K), 0.2 % (392-700 K), 0.5 % (700-1100 K), 1 % (to 1500 K). 1-50 MPa: 0.8-2 % by temperature, 2.5 % below 260 K.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 0.134 % | 210 to 392 K; p ≤ 1 MPa; vapor |
| viscosity | 0.2 to 1 % (the larger is used) | T ≤ 1500 K; p ≤ 1 MPa; vapor |
| viscosity | 0.8 to 2.5 % (the larger is used) | 1 to 50 MPa |
| viscosity | 4 % | 223 to 625 K; 50 to 1000 MPa |
| viscosity | 3 % | p ≤ 33 MPa; liquid |

Seen at: <https://pmc.ncbi.nlm.nih.gov/articles/PMC12686087/>

### Sofia Sotiriadou et al. (2025) (`Sotiriadou-IJT-2025-nitrogen`)

Read from: its abstract (95 %). Used for: Nitrogen.

Only the best and highest figures seen in the NIST abstract record. Range of correlation: triple point to 1000 K, 2200 MPa.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 1 % | 102 to 700 K; p ≤ 1 MPa; dilute |
| thermal conductivity | 4 % | 500 to 744 K; 1 to 40 MPa |

Seen at: <https://www.nist.gov/node/1879441>

### Span and Wagner (1996) (`Span-JPCRD-1996`)

Read from: its abstract. Used for: CarbonDioxide.

Technically most important region; larger near the critical point.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.03 to 0.05 % (the larger is used) | T ≤ 523 K; p ≤ 30 MPa |
| speed of sound | 0.03 to 1 % (the larger is used) | T ≤ 523 K; p ≤ 30 MPa |
| heat capacity | 0.15 to 1.5 % (the larger is used) | T ≤ 523 K; p ≤ 30 MPa |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.555991.pdf>

### Span and Wagner (2003) (`Span-IJT-2003B`)

Read from: another publication quoting it. Used for: n-Heptane.

n-Heptane density only, quoted by the NIST-hosted n-heptane viscosity correlation (JPCRD 2014); range is triple point to 600 K, 100 MPa. Nothing found for vp, cp, sound speed.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.2 % | T ≤ 600 K; p ≤ 100 MPa |

Seen at: <https://www.nist.gov/system/files/documents/2018/03/13/6reference_correlation_of_the_viscosity_of_n-heptane_from_the_triple_point_to_600_k_and_up_to_248_mpa.pdf>

### Stephanie Outcalt and Mark McLinden (1996) (`Outcalt-JPCRD-1996-R152A`)

Read from: nothing found. Used for: R152A.

The paper gives only deviations from data (density max 0.2 %, cp mostly within 2 %, sound speed AAD 0.07 %), no stated uncertainty.

Seen at: <https://srd.nist.gov/jpcrdreprint/1.555979.pdf>

### Steven Penoncello et al. (2003) (`Penoncello-JPCRD-2003`)

Read from: its abstract. Used for: R23.

Except near the critical point. Valid 118.02-475 K, to 120 MPa.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.1 % |  |
| heat capacity | 0.5 % |  |
| speed of sound | 0.5 % |  |
| vapor pressure | 0.2 % |  |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.1559671.pdf>

### Svehla (1995) (`Svehla1995`)

Read from: nothing found.

TM-4647 gives no percent figure: accuracy is said to vary greatly between species, most have data only to about 400-500 K (some to about 2000 K), and extrapolated values are likely less accurate. kiloJoule's own comparison with CoolProp (1 % / 3 % simple gases, up to 7 % / 23 % others) is the usable number.

Seen at: <https://ntrs.nasa.gov/citations/19950021761>

### Sykioti et al. (2013) (`Sykioti-JPCRD-2013-Methanol`)

Read from: the source itself (95 %). Used for: Methanol.

4.4 % is 'less than', excluding the critical region; may be larger where no data exist (dense gas). 2 % is for the liquid at atmospheric pressure. Range: triple point to 660 K, to 245 MPa.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 4.4 % | liquid |
| thermal conductivity | 4.4 % | supercritical |
| thermal conductivity | 3 % | dilute |
| thermal conductivity | 2 % | p ≤ 0.101 MPa; liquid |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.4829449.pdf>

### Tanaka and Sotani (1996) (`Tanaka-IJT-1996`)

Read from: its abstract. Used for: R123.

Scarce, somewhat contradictory vapor data. From a summary of the abstract, not the paper itself.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 5 % | 253 to 423 K; p ≤ 20 MPa |

Seen at: <https://www.osti.gov/biblio/212867>

### Tariq et al. (2014) (`Tariq-JPCRD-2014-Cyclohexane`)

Read from: another publication quoting it (k=2). Used for: CycloHexane.

About 0.5 % (dilute gas and liquid at ambient pressure) to 5 % (highest T and p). From a summary of the abstract, not the paper itself. Another listing gives 1 % at the low end.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 0.5 to 5 % (the larger is used) | T ≤ 700 K; p ≤ 110 MPa |

Seen at: <https://pubs.aip.org/aip/jpr/article-abstract/43/3/033101/379179/Reference-Correlation-of-the-Viscosity-of?redirectedFrom=fulltext>

### Thol et al. (2012) (`Thol-HTHP-2012`)

Read from: the source itself (k=2). Used for: Benzene.

Larger in the critical region except for vapor pressure. heat_capacity covers isobaric and saturated.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| vapor pressure | 0.1 % | 278.678 to 350 K |
| vapor pressure | 0.2 % | T ≥ 350 K |
| saturated liquid density | 0.1 % | 278.678 to 350 K; liquid |
| saturated liquid density | 0.2 % | T ≥ 350 K; liquid |
| saturated vapor density | 1 % | vapor |
| density | 0.1 % | T ≤ 350 K; p ≤ 100 MPa |
| density | 0.1 to 0.5 % (the larger is used) | T ≥ 350 K |
| heat capacity | 1 % |  |
| speed of sound | 0.5 % |  |

Seen at: <https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=907687>

### Thol et al. (2016) (`Thol-JCED-2016-D4`)

Read from: the source itself. Used for: D4.

0.7 % density is for high pressure; cp 1 % is for saturated liquid. No vapor density statement. vp split at 460 K read from text extraction (inequality signs lost).

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| vapor pressure | 1.5 % | T ≤ 460 K |
| vapor pressure | 2 % | T ≥ 460 K |
| saturated liquid density | 0.1 % | T ≤ 360 K |
| saturated liquid density | 0.5 % | T ≥ 360 K |
| density | 0.1 % | p = 0.101325 MPa; liquid |
| density | 0.7 % |  |
| speed of sound | 0.5 % |  |
| heat capacity | 1 % | liquid |

Seen at: <https://mb.uni-paderborn.de/fileadmin-mb/tdy/Publikationen/Veroeffentlichungen/Octamethylcyclotetrasiloxane.pdf>

### Thol et al. (2017) (`Thol-MP-2017-Dichloroethane`)

Read from: the source itself. Used for: Dichloroethane.

Author preprint conclusions. No statement possible for saturated densities. Range beyond 560 K / 100 MPa rests on simulation only.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| vapor pressure | 0.1 % | T ≤ 400 K |
| vapor pressure | 4 % | T ≥ 400 K |
| density | 0.05 % | T ≤ 320 K; p ≤ 20 MPa; liquid |
| density | 0.05 to 0.5 % (the larger is used) | 320 to 560 K; p ≤ 100 MPa |
| speed of sound | 0.5 % | p = 0.101325 MPa |
| heat capacity | 1 % | vapor |
| heat capacity | 0.2 % | liquid |

Seen at: <https://mb.uni-paderborn.de/fileadmin-mb/tdy/Publikationen/Veroeffentlichungen/2017_FEOS_DCE.pdf>

### Thol et al. (2019) (`Thol-FPE-2019-alkanes-hexane`)

Read from: another publication quoting it. Used for: n-Hexane.

Low confidence: the figures come from a summary of a 2026 paper that quotes this one, and neither paper was read. Check them before relying on them.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.03 % | p = 0.101325 MPa; liquid |
| density | 0.1 % | 263 to 473 K; p ≤ 60 MPa; liquid |
| density | 0.6 % | p ≥ 60 MPa; liquid |

Seen at: <https://link.springer.com/content/pdf/10.1007/s10765-026-03823-6.pdf>

### Thol et al. (2019) (`Thol-FPE-2019-alkanes-pentane`)

Read from: nothing found. Used for: n-Pentane.

No uncertainty statement found for this n-pentane equation (WebBook page lists it as 'to be published' with no uncertainty text).

### Thol et al. (2019) (`Thol-FPE-2019-siloxanes`)

Read from: the source itself. Used for: D5, MD3M, MD4M.

Preprint of the paper (published in Ind. Eng. Chem. Res. 2019, doi 10.1021/acs.iecr.9b00608, not Fluid Phase Equilib. as the batch reference says). Gas-phase and other properties not assessable. Vapor-pressure range from conclusions (380-550 K).

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| vapor pressure | 0.5 % | 380 to 550 K |
| density | 0.15 % | T ≤ 360 K; liquid |
| density | 0.2 % | 360 to 440 K; liquid; D5 |
| speed of sound | 0.2 % | liquid |
| heat capacity | 1 % | p = 0.101325 MPa; liquid; D5 |

Seen at: <https://mb.uni-paderborn.de/fileadmin-mb/tdy/Publikationen/Veroeffentlichungen/2019_Ind_Eng_Chem_Res_MDxM_v7_rev.pdf>

### Thol et al. (2019, Submitted) (`Thol-JPCRD-2019-Neon`)

Read from: another publication quoting it. Used for: Neon.

From a summary of a later study of neon's density, which gives both 0.03 % and 0.05 %. Weak, and no figures for other properties.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.03 to 0.05 % (the larger is used) | 200 to 500 K; p ≤ 40 MPa |

Seen at: <https://link.springer.com/article/10.1007/s10765-026-03836-1>

### Thol et al. (2021) (`Thol-AICHE-2021`)

Read from: the source itself (k=2). Used for: Chlorine.

Near-critical and supercritical density 'more than 0.2 %'. cp 5 % is a conservative estimate. No saturation density uncertainty. Valid 172.17-440 K, 20 MPa.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| vapor pressure | 1 % | T ≤ 205 K |
| vapor pressure | 0.5 % | 205 to 270 K |
| vapor pressure | 3 % | T ≥ 270 K |
| density | 0.15 % | liquid |
| density | 0.2 % | critical |
| speed of sound | 0.02 % | vapor |
| heat capacity | 5 % |  |

Seen at: <https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=931225>

### Tillner-Roth and Yokozeki (1997) (`TillnerRoth-JPCRD-1997`)

Read from: the source itself. Used for: R32.

Called typical uncertainties; heat capacity and sound speed are exceptions near the critical region.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.05 % | 136.34 to 435 K; p ≤ 70 MPa |
| vapor pressure | 0.02 % |  |
| heat capacity | 0.5 to 1 % (the larger is used) | 136.34 to 435 K; p ≤ 70 MPa |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.556002.pdf>

### Tim Eisenbach et al. (2021) (`Eisenbach-JPCRD-2021`)

Read from: the source itself (k=2). Used for: PropyleneGlycol.

Vapor-pressure uncertainty grows at lower T (very small pressures). The elevated-pressure 1 % in cp is tentative according to the authors.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.06 % | 270 to 380 K; p = 0.101325 MPa; liquid |
| density | 0.1 % | T ≤ 270 K; p = 0.101325 MPa; liquid |
| density | 0.06 % | 270 to 460 K; p ≤ 100 MPa; liquid |
| speed of sound | 0.03 % | 290 to 360 K; p ≤ 30 MPa; liquid |
| speed of sound | 0.07 % | 290 to 360 K; 30 to 100 MPa; liquid |
| vapor pressure | 5 % | 290 to 500 K |
| heat capacity | 1.5 % | 270 to 360 K; p = 0.101325 MPa; liquid |
| heat capacity | 1 % | 270 to 360 K; liquid |

Seen at: <https://srd.nist.gov/jpcrdreprint/5.0050021.pdf>

### Ting Horng Chung et al. (1988) (`Chung-IECR-1988`)

Read from: another publication quoting it. Used for: Cyclopentane, Isopentane.

Weak: a summary of a book chapter says dense-fluid deviations stayed under 4 % over 37 test fluids (nonpolar, polar, associating). Not specific to cyclopentane or isopentane, and not checked in the paper. Another review quoted typical errors of 5-7 % for nonpolar compounds.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 4 % |  |

Seen at: <https://link.springer.com/chapter/10.1007/978-1-4020-5482-2_3>

### Touloukian (1966) (`Touloukian1966`)

Read from: the source itself.

General statement for the recommended values of chapter I (p. 5), for values derived from experimental data; values marked extrapolated or estimated have no number. No per-alloy figure. Read from a local copy of the NTRS scan. Specific heat: chapter V data analysis (p. 272), at most about ±5 % for all materials. Density: remarks under each table of chapter VI; where the remarks say no accuracy can be stated (the aluminum alloys) or give none (Inconel X-750, Ti-5Al-2.5Sn, stainless 304) there is no number. Each table of chapter III prints a ± in emittance units (absolute, not percent) on some rows; kiloJoule already stores them per material and temperature in solids.json (values 0.01 to 0.04). For clean, smooth, ideal surfaces only.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 4 % | room and moderate temperatures |
| thermal conductivity | 10 % | extreme temperatures |
| heat capacity | 5 % |  |
| density | 0.5 % | beryllium; solid |
| density | 0.5 % | dilute beryllium alloy; report says accuracy can be taken as that of pure beryllium |
| density | 0.5 % | stainless steel 347; ±0.5 % or better |
| emissivity | 0.01 to 0.04 emissivity units (the larger is used) | per material and temperature |

Seen at: <https://ntrs.nasa.gov/citations/19660014513>

### Tsilingiris (2008) (`Tsilingiris2008`)

Read from: nothing found.

The paper and its abstract weren't available, so no figure for viscosity or conductivity. CoolProp also evaluates the water vapor at a different state from the paper.

Seen at: <https://doi.org/10.1016/j.enconman.2007.09.015>

### USGS Bulletin 2131 (1995) (`Robie1995`)

Read from: the source itself (calorimetric uncertainties are by convention twice the standard deviation of the mean).

Uncertainties are given only at 298.15 K, for entropy, molar volume and enthalpy of formation; none for heat capacity. Density figures below are the listed molar volume uncertainty divided by the volume. The pyrolytic graphite and fused quartz values are for ideal graphite and silica glass; real material varies more than this.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.017 % | T = 298.15 K; silicon |
| density | 0.019 % | T = 298.15 K; pyrolytic graphite (both directions) |
| density | 0.37 % | T = 298.15 K; fused quartz |

Seen at: <https://doi.org/10.3133/b2131>

### Vogel et al. (1998) (`Vogel-JPCRD-1998`)

Read from: the source itself. Used for: n-Propane.

4 % applies to points outside the other two regions. Critical enhancement not modelled.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 0.4 % | 293 to 600 K; dilute |
| viscosity | 2.5 % | 100 to 475 K; p ≤ 30 MPa |
| viscosity | 4 % | T ≤ 600 K; p ≤ 100 MPa |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.556025.pdf>

### Vogel et al. (1999) (`Vogel-HTHP-1999`)

Read from: its abstract. Used for: n-Butane.

3 % where the equation of state is valid and primary data exist. From a summary of the abstract, not the paper itself.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 0.4 % | 293 to 600 K; dilute |
| viscosity | 3 % |  |

Seen at: <https://www.oldcitypublishing.com/?p=13853>

### Vogel et al. (2000) (`Vogel-IJT-2000`)

Read from: its abstract. Used for: IsoButane.

3 % where the equation of state is valid and primary data exist. From a summary of the abstract, not the paper itself. T_min 113.55 K is the isobutane triple point, added for the range edge.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 0.4 % | 293 to 600 K; dilute |
| viscosity | 3 % | 113.55 to 600 K; p ≤ 35 MPa |

Seen at: <https://acnpsearch.tweb-dev.unibo.it/singlejournalindex/71552795>

### Volker Marx et al. (1992) (`Marx-BOOK-1992`)

Read from: another publication quoting it. Used for: R113, R12.

NIST WebBook pages (R12: ID=C75718). R113 values higher in and above the critical region. R12 0.2 % density is 'below the critical temperature' (not strictly liquid only), 1 % in and above critical region; R12 vp below 200 K is 'greater than 1 %'.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.2 % | R113 |
| vapor pressure | 0.3 % | R113 |
| heat capacity | 2 % | R113 |
| density | 0.2 % | liquid; R12 |
| density | 1 % | critical; R12 |
| vapor pressure | 0.2 % | T ≥ 200 K; R12 |
| vapor pressure | 1 % | T ≤ 200 K; R12 |
| heat capacity | 1 % | R12 |
| speed of sound | 1 % | R12 |

Seen at: <https://webbook.nist.gov/cgi/fluid.cgi?Action=Load&ID=C76131>

### Wade (1959) (`Wade1959`)

Read from: another publication quoting it.

No statement of the measurements' accuracy was found in the 1959 memorandum. The figure here is from the same author's method paper (NACA TN 4121, about 1957), for the same kind of measurement: random error 1-2 %, a possible one-sided systematic error making values at most 5 % too high. Whether the memorandum used the identical apparatus was not confirmed. Separately, kiloJoule takes the middle of measured ranges (0.87-0.91, 0.90-0.96, 0.85-0.89), a spread of about ±0.02 to ±0.03.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| emissivity | 1 to 2 % (the larger is used) | random error (method paper) |
| emissivity | 5 % | upper bound on systematic error, values may be high (method paper) |

Seen at: <https://ntrs.nasa.gov/citations/19980228304>

### Wagner and Pruß (2002) (`Wagner-JPCRD-2002`)

Read from: another publication quoting it. Used for: Water.

IAPWS-95 release (same formulation as the paper), Figs. 1-4; boundaries read from the figures, approximate; no statistical meaning attached ("tolerance"). Uncertainty rises sharply near the critical point; enthalpy uncertainties are in IAPWS AN1-03. Water, IAPWS-95 (extra entry, not in batch list). From IAPWS R6-95(2018) Figs. 1-4 and AN1-03 Figs. 1, 2, 4, read from the figures; region lines approximate. Enthalpy and vaporization enthalpy rows are absolute (kJ/kg), enthalpy referenced to saturated liquid at the triple point; use enthalpy_difference rows for differences. Saturation rows with value/to vary with T within the range. Critical region: density uncertainty is 0.1 % in pressure instead; enthalpy up to 15 kJ/kg; speed of sound >1 %. Low-pressure vapor is better than listed.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.0001 % | 273 to 359 K; p = 0.101325 MPa; liquid |
| density | 0.001 to 0.003 % (the larger is used) | 273 to 423 K; p ≤ 100 MPa; liquid |
| density | 0.01 % | 423 to 593 K; p ≤ 100 MPa; liquid |
| density | 0.03 to 0.05 % (the larger is used) | T ≤ 773 K; vapor |
| density | 0.1 % | 773 to 1273 K; p ≤ 5 MPa; vapor |
| density | 0.1 to 0.25 % (the larger is used) | 773 to 1273 K; 5 to 400 MPa; supercritical |
| vapor pressure | 0.025 % | 273.16 to 647 K |
| saturated liquid density | 0.001 to 0.0025 % (the larger is used) | 273.16 to 470 K; liquid |
| saturated liquid density | 0.0025 to 0.1 % (the larger is used) | 470 to 623 K; liquid |
| saturated vapor density | 0.1 % | 273.16 to 530 K; vapor |
| saturated vapor density | 0.1 to 0.3 % (the larger is used) | 530 to 623 K; vapor |
| heat capacity | 0.1 % | liquid |
| heat capacity | 0.2 % | vapor |
| heat capacity | 2 % | critical |
| speed of sound | 0.15 % | vapor |
| speed of sound | 0.05 to 0.1 % (the larger is used) | 273 to 473 K; p ≤ 100 MPa; liquid |
| speed of sound | 0.5 % | 623 to 1273 K; p ≤ 300 MPa; supercritical |
| density | 0.0001 % | 273.15 to 359 K; p = 0.1 MPa; liquid |
| density | 0.001 to 0.003 % (the larger is used) | 273.15 to 423 K; p ≤ 100 MPa; liquid |
| density | 0.03 % | T ≤ 573 K; p ≤ 100 MPa; vapor |
| density | 0.01 % | 423 to 573 K; p ≤ 100 MPa; liquid |
| density | 0.05 % | 573 to 773 K; p ≤ 30 MPa; vapor |
| density | 0.02 to 0.1 % (the larger is used) | 573 to 773 K; p ≤ 100 MPa; supercritical |
| density | 0.1 to 0.25 % (the larger is used) | 773 to 1273 K; p ≤ 100 MPa |
| density | 0.02 to 0.1 % (the larger is used) | T ≤ 723 K; 100 to 1000 MPa |
| density | 0.2 to 0.5 % (the larger is used) | T ≤ 1273 K; 100 to 1000 MPa |
| speed of sound | 0.005 % | 273.15 to 353 K; p = 0.1 MPa; liquid |
| speed of sound | 0.03 to 0.1 % (the larger is used) | 273.15 to 473 K; 0.1 to 100 MPa; liquid |
| speed of sound | 0.15 % | T ≤ 1273 K; p ≤ 11 MPa; vapor |
| speed of sound | 0.1 to 0.2 % (the larger is used) | 473 to 623 K; p ≤ 100 MPa; liquid |
| speed of sound | 0.5 % | 623 to 1273 K; 11 to 300 MPa; supercritical |
| speed of sound | 0.05 to 0.4 % (the larger is used) | 300 to 453 K; 100 to 400 MPa; liquid |
| heat capacity | 0.1 % | 273.15 to 623 K; p ≤ 60 MPa; liquid |
| heat capacity | 0.2 % | T ≤ 1273 K; p ≤ 100 MPa; vapor |
| heat capacity | 0.2 % | 623 to 1273 K; p ≤ 100 MPa; supercritical |
| heat capacity | 2 % | p ≤ 30 MPa; critical |
| heat capacity | 0.15 to 20 % (the larger is used) | 250 to 300 K; 20 to 400 MPa; liquid |
| vapor pressure | 0.007 to 0.017 % (the larger is used) | 273.16 to 373 K |
| vapor pressure | 0.025 % | 373 to 647 K |
| saturated liquid density | 0.001 to 0.0025 % (the larger is used) | 273.16 to 470 K; liquid |
| saturated liquid density | 0.0025 to 0.1 % (the larger is used) | 470 to 623 K; liquid |
| saturated liquid density | 0.3 % | 623 to 647 K; critical |
| saturated vapor density | 0.1 % | 273.16 to 530 K; vapor |
| saturated vapor density | 0.1 to 0.3 % (the larger is used) | 530 to 623 K; vapor |
| saturated vapor density | 0.5 % | 623 to 647 K; critical |
| enthalpy (not used: in kJ/kg: an enthalpy's uncertainty is taken from the heat capacity's) | 0.1 kJ/kg | 273.15 to 380 K; p ≤ 50 MPa; liquid |
| enthalpy (not used: in kJ/kg: an enthalpy's uncertainty is taken from the heat capacity's) | 0.2 kJ/kg | 380 to 500 K; p ≤ 100 MPa; liquid |
| enthalpy (not used: in kJ/kg: an enthalpy's uncertainty is taken from the heat capacity's) | 0.4 kJ/kg | 500 to 650 K; p ≤ 100 MPa; liquid |
| enthalpy (not used: in kJ/kg: an enthalpy's uncertainty is taken from the heat capacity's) | 1 kJ/kg | T ≤ 1273 K; p ≤ 1 MPa; vapor |
| enthalpy (not used: in kJ/kg: an enthalpy's uncertainty is taken from the heat capacity's) | 2 kJ/kg | 450 to 900 K; 1 to 100 MPa; vapor |
| enthalpy (not used: in kJ/kg: an enthalpy's uncertainty is taken from the heat capacity's) | 2 kJ/kg | 650 to 900 K; p ≤ 100 MPa; supercritical |
| enthalpy (not used: in kJ/kg: an enthalpy's uncertainty is taken from the heat capacity's) | 8 to 15 kJ/kg (the larger is used) | p ≤ 30 MPa; critical |
| enthalpy (not used: in kJ/kg: an enthalpy's uncertainty is taken from the heat capacity's) | 3 kJ/kg | 900 to 1273 K; 30 to 100 MPa |
| enthalpy (not used: in kJ/kg: an enthalpy's uncertainty is taken from the heat capacity's) | 0.3 to 1 kJ/kg (the larger is used) | 270 to 500 K; 100 to 500 MPa; liquid |
| enthalpy (not used: in kJ/kg: an enthalpy's uncertainty is taken from the heat capacity's) | 5 to 7 kJ/kg (the larger is used) | 270 to 900 K; 500 to 1000 MPa |
| enthalpy (not used: in kJ/kg: an enthalpy's uncertainty is taken from the heat capacity's) | 10 to 15 kJ/kg (the larger is used) | 900 to 1273 K; 100 to 1000 MPa |
| enthalpy of vaporization (not used: likewise) | 0.4 kJ/kg | 273.16 to 620 K |
| enthalpy of vaporization (not used: likewise) | 0.8 kJ/kg | 620 to 640 K |
| enthalpy of vaporization (not used: likewise) | 1 kJ/kg | 640 to 644 K |
| enthalpy of vaporization (not used: likewise) | 3 kJ/kg | 644 to 646 K |
| enthalpy of vaporization (not used: likewise) | 4 kJ/kg | 646 to 647 K |
| enthalpy difference at constant pressure (not used: likewise) | 0.1 % | T ≤ 650 K; p ≤ 60 MPa; liquid |
| enthalpy difference at constant pressure (not used: likewise) | 0.3 % | T ≤ 300 K; 20 to 100 MPa; liquid |
| enthalpy difference at constant pressure (not used: likewise) | 0.15 % | T ≤ 1273 K; p ≤ 1 MPa; vapor |
| enthalpy difference at constant pressure (not used: likewise) | 0.2 % | 450 to 1273 K; 1 to 100 MPa; vapor |
| enthalpy difference at constant pressure (not used: likewise) | 2 % | p ≤ 30 MPa; critical |

Seen at: <https://iapws.org/technical-guidance/release/IAPWS-95.download>, <https://iapws.org/documents/release/IAPWS95-2018.download>, <https://iapws.org/documents/release/Advise1.download>

### Wilke (1950) (`Wilke1950`)

Read from: nothing found.

The paper wasn't read; its abstract gives no average deviation.

Seen at: <https://doi.org/10.1063/1.1747673>

### Wood Handbook (2021) (`Glass2021`)

Read from: the source itself.

Eq. (4-17), across the grain: actual conductivity may differ by up to 20 % from the tabulated (equation) values. Density: coefficient of variation of about 10 % for ovendry density within a species (one standard deviation, natural variability). Heat capacity (Eqs. 4-18 to 4-20): called approximate; no number.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| thermal conductivity | 20 % | up to 20 %, a variability bound |
| density | 10 % | coefficient of variation within a species |

Seen at: <https://doi.org/10.2737/FPL-GTR-282>

### Xianyang Meng et al. (2012) (`Meng-JCED-2012`)

Read from: its abstract. Used for: DimethylEther.

Correlation uncertainty; experimental data about 2 % (k=2, 95 %).

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| viscosity | 2 % | 243 to 373 K; p ≤ 30 MPa; liquid |
| viscosity | 3 % | 243 to 373 K; p ≤ 30 MPa; vapor |

Seen at: <https://trc.nist.gov/ThermoML/10.1021/je201297j.html>

### Xinfang Rui et al. (2013) (`Rui-FPE-2013`)

Read from: another publication quoting it. Used for: R236EA.

NIST WebBook. Liquid density is compressed liquid. No heat capacity figure.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.1 % | liquid |
| density | 0.5 % | vapor |
| vapor pressure | 0.2 % | 280 to 370 K |
| vapor pressure | 0.4 % | T ≤ 280 K |
| vapor pressure | 0.4 % | T ≥ 370 K |
| speed of sound | 0.1 % | vapor |
| speed of sound | 2 % | liquid |

Seen at: <https://webbook.nist.gov/cgi/fluid.cgi?Action=Load&ID=C431630>

### Yen (1981) (`Yen1981`)

Read from: the source itself.

Eq. (32) regression over scattered data: only correlation coefficients are given (0.60 for the >195 K fit, 0.93 for the all-temperature fit), no percent uncertainty. The two fits differ by about 6 % at 0 °C. c_p linear fits (Table 2): correlation coefficient 0.974 above 150 K, no percent uncertainty. Density: the report quotes 0.9167 ± 0.00005 Mg/m^3 at 0 °C (Ginnings and Corruccini 1947) for pure ice, and natural ice spans about 916 to 917 kg/m^3.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.05 kg/m^3 | T = 273.15 K; ice; pure ice, quoted from Ginnings and Corruccini |

Seen at: <https://apps.dtic.mil/sti/citations/ADA103734>

### Yong Zhou & Eric Lemmon (2016) (`Zhou-IJT-2016-R245ca`)

Read from: its abstract. Used for: R245ca.

Other regions and properties stated unknown for lack of data.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.1 % | 243 to 373 K; p ≤ 6.5 MPa; liquid |
| speed of sound | 0.1 % | vapor |
| vapor pressure | 0.2 % | 270 to 393 K |

Seen at: <https://www.nist.gov/publications/equation-state-thermodynamic-properties-11223-pentafluoropropane-r-245ca>

### Yong Zhou et al. (2011) (`Zhou-JPCRD-2011`)

Read from: the source itself (k=2). Used for: DimethylCarbonate.

Liquid cp and sound speed at saturation or atmospheric pressure.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| saturated liquid density | 0.05 % | T ≤ 350 K; liquid |
| density | 0.1 % | 278 to 400 K; p ≤ 60 MPa |
| density | 0.5 to 1 % (the larger is used) | vapor |
| density | 0.5 to 1 % (the larger is used) | critical |
| vapor pressure | 0.6 % | 310 to 400 K |
| vapor pressure | 1 % | T ≥ 400 K |
| vapor pressure | 2 % | T ≤ 310 K |
| heat capacity | 0.5 % | 280 to 335 K; liquid |
| speed of sound | 0.5 % | 280 to 335 K; liquid |

Seen at: <https://www.nist.gov/document/jpcrd402011thepdf>

### Yong Zhou et al. (2012) (`Zhou-JPCRD-2012`)

Read from: the source itself (k=2). Used for: EthylBenzene, m-Xylene, o-Xylene, p-Xylene.

Per-fluid statements; vapor-pressure uncertainty rises at low T; all larger in the critical region. cp rows also cover saturation heat capacity.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| vapor pressure | 0.5 % | T ≥ 300 K; o-Xylene |
| saturated liquid density | 0.1 % | T ≤ 500 K; liquid; o-Xylene |
| saturated liquid density | 0.5 % | T ≥ 500 K; liquid; o-Xylene |
| density | 0.1 % | liquid; o-Xylene |
| density | 1 % | vapor; o-Xylene |
| density | 1 % | critical; o-Xylene |
| speed of sound | 1 % | o-Xylene |
| enthalpy of vaporization (not used: likewise) | 0.5 % | o-Xylene |
| heat capacity | 1 % | o-Xylene |
| vapor pressure | 0.2 % | T ≥ 300 K; m-Xylene |
| saturated liquid density | 0.1 % | 230 to 400 K; liquid; m-Xylene |
| saturated liquid density | 0.2 % | liquid; m-Xylene |
| density | 0.2 % | liquid; m-Xylene |
| density | 1 % | vapor; m-Xylene |
| density | 1 % | critical; m-Xylene |
| speed of sound | 0.5 % | liquid; m-Xylene |
| heat capacity | 0.5 % | m-Xylene |
| vapor pressure | 0.2 % | T ≥ 300 K; p-Xylene |
| saturated liquid density | 0.02 % | 290 to 350 K; liquid; p-Xylene |
| saturated liquid density | 0.2 % | liquid; p-Xylene |
| density | 0.2 % | liquid; p-Xylene |
| density | 1 % | vapor; p-Xylene |
| density | 1 % | critical; p-Xylene |
| speed of sound | 0.3 % | liquid; p-Xylene |
| heat capacity | 1 % | p-Xylene |
| vapor pressure | 0.3 % | EthylBenzene |
| saturated liquid density | 0.1 % | T ≤ 350 K; liquid; EthylBenzene |
| saturated liquid density | 0.2 % | T ≥ 350 K; liquid; EthylBenzene |
| density | 0.1 % | p ≤ 5 MPa; liquid; EthylBenzene |
| density | 0.2 % | p ≥ 5 MPa; liquid; EthylBenzene |
| density | 1 % | vapor; EthylBenzene |
| density | 1 % | critical; EthylBenzene |
| speed of sound | 1 % | EthylBenzene |
| heat capacity | 1 % | EthylBenzene |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.3703506.pdf>

### Yong Zhou et al. (2014) (`Zhou-JPCRD-2014`)

Read from: the source itself (k=2). Used for: CycloHexane.

Larger in the critical region. The introduction of the same paper quotes looser density (0.1 liquid / 0.2 vapor) and sound speed 0.2 %; rows follow abstract and conclusions.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.1 % | T ≤ 500 K |
| density | 0.2 % | T ≥ 500 K |
| density | 0.03 % | 283 to 473 K; p ≤ 30 MPa; liquid |
| saturated liquid density | 0.02 % | T ≤ 500 K; liquid |
| speed of sound | 0.2 % | 283 to 323 K; liquid |
| speed of sound | 1 % |  |
| vapor pressure | 0.05 % |  |
| heat capacity | 2 % |  |

Seen at: <https://srd.nist.gov/jpcrdreprint/1.4900538.pdf>

### Zavoico (2001) (`Zavoico2001`)

Read from: another publication quoting it.

Section 1.6 gives correlations for density, c_p, viscosity and conductivity with no uncertainty. The figures here are from a later review, by Serrano-Lopez et al., 'Molten salts database for energy applications'. They are deviations or spreads among published correlations, not measurement uncertainties. Zavoico uses Nissen's correlations. Conductivity figure is the spread about a constant 0.45 W/(m K); c_p figure is for the review's own fit 1396.044 + 0.172 T (T in K). Density row: correlation 2263.628 - 0.636 T, 573-873 K. Bauer et al. (2013) and the DLR follow-up were not read.

| Property | Uncertainty | Stated for |
| --- | --- | --- |
| density | 0.03 % | 573 to 873 K; liquid |
| viscosity | 2.33 % | 573 to 873 K; liquid |
| thermal conductivity | 10.12 % | liquid |
| heat capacity | 2.36 % | liquid |

Seen at: <https://www.osti.gov/biblio/786629>, <https://arxiv.org/pdf/1307.7343>

### Zhengjun Shan et al. (2000) (`Shan-ASHRAE-2000`)

Read from: nothing found. Used for: R23.

Abstract states good agreement over 153-570 K to 60 MPa but no uncertainty figure. Only a qualitative agreement statement (170-433 K, to 60 MPa).

Seen at: <https://iifiir.org/en/fridoc/a-generalized-model-for-viscosity-and-thermal-conductivity-of-18758>

## Correlations

What a [correlation](uncertainty.md#correlations) of the formula library adds to the uncertainty of what it gives. Of 229, 66 have a published figure, for 116 none was found, and 47 add none.

**Used** is the interval that holds about 95 % of the data, worked out from what's **stated** ([how](uncertainty-theory.md#correlations)). **Source** is where the figure was read, which is often a textbook or a review and not the paper the correlation comes from.

| Correlation | For | Used | Stated | Source | Note |
| --- | --- | --- | --- | --- | --- |
| Azevedo–Sparrow, inclined parallel-plate channel (`heat_transfer.azevedo_sparrow`) | all of it | ±10 % | within 10 % | Azevedo and Sparrow (1985) | For water |
| Bubble diameter in film boiling (`heat_transfer.film_boiling_bubble_diameter`) | all of it | ±20 % | within 20 % | Berenson (1960), Table 17 | All 24 diameters measured with n-pentane and carbon tetrachloride; the two averages are within 3.5 % |
| Churchill, sphere, free convection (`heat_transfer.churchill_sphere_free_convection`) | `Pr <= 1` | ±5 % | within 5 % | Lienhard V and Lienhard IV (2024), p. 433 | For air |
| Churchill, sphere, free convection (`heat_transfer.churchill_sphere_free_convection`) | `Pr > 1` | ±20 % | standard deviation 10 % | Lienhard V and Lienhard IV (2024), p. 433 |  |
| Churchill–Bernstein (`heat_transfer.churchill_bernstein`) | `4e4 < Re_D < 4e5` | ±20 % | within 20 % | Lienhard V and Lienhard IV (2024), p. 391 | It gives values too low by about this much for most of the data there |
| Churchill–Bernstein (`heat_transfer.churchill_bernstein`) | `Re_D <= 4e4` | ±10 % | within 10 % | Lienhard V and Lienhard IV (2024), p. 392 | The scatter for Re_D of a few hundred; the agreement is called quite good at other Reynolds numbers |
| Condensation in a tube (Shah) (`heat_transfer.shah_condensation`) | `D <= 6.22e-3` | ±76 % | mean absolute deviation 30.8 % | Kim and Mudawar (2013a), p. 247 | In small channels, which it wasn't fitted to; 76 % of the data are within 50 % |
| Critical heat flux on a finite body (Lienhard and Dhir) (`heat_transfer.critical_heat_flux_body`) | all of it | ±20 % | within 20 % | Lienhard V and Lienhard IV (2024), p. 497 | Close to the scatter of the data themselves |
| Critical heat flux, pool boiling (`heat_transfer.critical_heat_flux`) | all of it | ±20 % | within 20 % | Lienhard V and Lienhard IV (2024), p. 497 | Close to the scatter of the data themselves |
| Discharge coefficient of an orifice plate (Reader-Harris and Sattary) (`fluids.orifice_discharge_coefficient`) | all of it | ±0.6 % | standard deviation 0.285 % | Reader-Harris and Sattary (1990) | The data's standard deviation, over 11,346 points; it's larger for small pipes, large beta and low Re_D |
| Dittus–Boelter (`heat_transfer.dittus_boelter`) | all of it | ±25 % | within 25 % | Lienhard V and Lienhard IV (2024), p. 369 | The largest errors of the early power laws, from +25 % to -40 % for 0.67 < Pr < 100; usually they are much closer |
| Dobson-Chato, annular condensation in a horizontal tube (`heat_transfer.dobson_chato`) | `D <= 6.22e-3` | ±83 % | mean absolute deviation 33.6 % | Kim and Mudawar (2013a) | In small channels |
| Film condensation under a horizontal plate (`heat_transfer.condensation_under_horizontal_plate`) | all of it | ±15 % | within 15 % | Gerstmann and Griffith (1965), p. 83 | Freon-113, for T* from 4e-8 to 4e-7; all the measured coefficients are below the equation, by 10 to 15 % |
| Film condensation under a slightly inclined plate (`heat_transfer.condensation_under_inclined_plate`) | all of it | ±10 % | within 10 % | Gerstmann and Griffith (1965), p. 83 | Freon-113 under plates at 2.75 and 5 degrees |
| Film pool boiling, horizontal plate (`heat_transfer.film_boiling_horizontal_plate`) | all of it | ±10 % | within 10 % | Berenson (1960), p. 49 | For n-pentane and carbon tetrachloride at 1 atm, near the minimum heat flux |
| Flat plate, mixed boundary layer, average friction coefficient (`fluids.flat_plate_mixed_friction_average`) | all of it | ±15 % | within 15 % | Schlichting and Gersten (2000) | Stated for the local coefficient it integrates |
| Flat plate, turbulent, local friction coefficient (`fluids.flat_plate_turbulent_friction_local`) | all of it | ±15 % | within 15 % | Schlichting and Gersten (2000) |  |
| Florschuetz et al., array of round jets with cross flow (`heat_transfer.florschuetz_jet_array`) | arrangement = in-line | ±11 % | 95 % of the data within 11 % | Florschuetz et al. (1981) |  |
| Florschuetz et al., array of round jets with cross flow (`heat_transfer.florschuetz_jet_array`) | arrangement = staggered | ±12 % | 95 % of the data within 12 % | Florschuetz et al. (1981) |  |
| Flow boiling in a tube (Chen) (`heat_transfer.chen_flow_boiling`) | all of it | ±30 % | within 30 % | Lienhard V and Lienhard IV (2024), p. 515 | For water; it does less well with most other fluids |
| Flow boiling in a tube (Gungor and Winterton) (`heat_transfer.gungor_winterton`) | `D <= 6.5e-3` | ±100 % | mean absolute deviation 58.9 % | Kim and Mudawar (2013d) | In small channels, where nucleate boiling dominates; 46 % where convection does |
| Flow boiling in a tube (Liu and Winterton) (`heat_transfer.liu_winterton`) | `D <= 6.5e-3` | ±79 % | mean absolute deviation 32 % | Kim and Mudawar (2013d) | In small channels, where convection dominates; 27 % where nucleate boiling does |
| Flow boiling in a tube (Shah) (`heat_transfer.shah_flow_boiling`) | `D <= 6.5e-3` | ±84 % | mean absolute deviation 34.2 % | Kim and Mudawar (2013d) | In small channels, where convection dominates; 31 % where nucleate boiling does |
| Flow rate of a pipe at a head loss (Swamee–Jain) (`fluids.pipe_flow_rate_swamee_jain`) | all of it | ±8 % | within 8 % | White (2016), Sec. 6.6 | The Moody chart's 15 % in the friction factor, as a flow rate, which goes as its inverse square root |
| Friction factor for all regimes (Churchill) (`fluids.churchill_friction_factor`) | all of it | ±15 % | within 15 % | White (2016), Sec. 6.6 | Of the Moody chart as a whole |
| Friction factor of a screen or felt matrix (`fluids.matrix_friction_factor`) | matrix = woven screens | ±10 % | within 10 % | NASA CR-198442 (1996), p. 8 | the worst pressure drop error of the one fit to all three screens |
| Friction factor of a screen or felt matrix (`fluids.matrix_friction_factor`) | matrix = metal felt | ±27 % | within 27 % | NASA CR-198442 (1996), p. 8 | the worst pressure drop error of the one fit to all five felts |
| Gnielinski (`heat_transfer.gnielinski`) | all of it | ±24 % | 90 % of the data within 20 % | Lienhard V and Lienhard IV (2024), p. 369 | For liquids; it's closer for gases |
| Gnielinski, laminar to turbulent (`heat_transfer.gnielinski_all_regimes`) | `2300 < Re_D < 4000` | ±30 % | within 30 % | Gnielinski (2013), section 5 | The largest difference from another author's computations, for a uniform heat flux at Pr = 0.7; the paper found no measurements to check the interpolation with |
| Gnielinski, laminar to turbulent (`heat_transfer.gnielinski_all_regimes`) | `Re_D >= 4000` | ±24 % | 90 % of the data within 20 % | Lienhard V and Lienhard IV (2024), p. 369 | For liquids; it's closer for gases |
| Haaland (`fluids.haaland`) | all of it | ±15 % | within 15 % | White (2016), Sec. 6.6 | Of the Moody chart as a whole; Haaland's equation is within 2 % of Colebrook's |
| Hamilton, Kedzierski and Kaul, flow boiling in a micro-fin tube (`heat_transfer.hamilton_microfin_boiling`) | all of it | ±9 % | 95 % of the data within 9 % | NISTIR 7243 (2005), p. 11 | of the report's own measurements on pure refrigerants and near-azeotropes |
| Kandlikar, saturated flow boiling in a tube (`heat_transfer.kandlikar_flow_boiling`) | all of it | ±47 % | mean absolute deviation 19 % | Lienhard V and Lienhard IV (2024), p. 518 | For refrigerants; 16 % for water |
| Kim and Mudawar, condensation in small channels (`heat_transfer.kim_mudawar_condensation`) | all of it | ±39 % | mean absolute deviation 16 % | Kim and Mudawar (2013a) |  |
| Kim and Mudawar, dryout quality in small channels (`heat_transfer.kim_mudawar_dryout_quality`) | all of it | ±32 % | 93.6 % of the data within 30 % | Kim and Mudawar (2013c) | The mean absolute deviation is 12.5 % |
| Kim and Mudawar, flow boiling in small channels (`heat_transfer.kim_mudawar_flow_boiling`) | all of it | ±49 % | 95.5 % of the data within 50 % | Kim and Mudawar (2013d) | The mean absolute deviation is 20.3 % |
| Laminar film condensation on a sphere or horizontal tube (`heat_transfer.radial_film_condensation`) | geometry = sphere | ±10 % | within 10 % | Lienhard V and Lienhard IV (2024), p. 442 |  |
| Lienhard, flat plate from laminar to turbulent, average for gases (`heat_transfer.lienhard_flat_plate_average`) | all of it | ±11 % | 95 % of the data within 11 % | Lienhard V (2020), abstract |  |
| Lienhard, flat plate from laminar to turbulent, local (`heat_transfer.lienhard_flat_plate_local`) | `Pr <= 1` | ±11 % | 95 % of the data within 11 % | Lienhard V (2020), abstract | For the turbulent part, in air |
| Lienhard, flat plate from laminar to turbulent, local (`heat_transfer.lienhard_flat_plate_local`) | `Pr > 1` | ±15 % | within 15 % | Lienhard V and Lienhard IV (2024), p. 327 | For the turbulent part, in liquids |
| Lienhard-Eichhorn, critical heat flux on a cylinder in cross flow (`heat_transfer.lienhard_eichhorn`) | all of it | ±20 % | within 20 % | Lienhard and Eichhorn (1976) | About the normal scatter of the data |
| Lockhart–Martinelli, two-phase friction (`fluids.two_phase_friction_gradient`) | all of it | ±30 % | within 30 % | Lienhard V and Lienhard IV (2024), p. 520 | The best to expect of two-phase friction correlations. With kim_mudawar_chisholm_parameter, in channels under 6.2 mm, the mean absolute deviation is 23 %, and 94 % of the data are within 50 % (Kim and Mudawar 2012); with lockhart_martinelli_parameter there, 81 % |
| Louvered fin, Colburn factor (Chang and Wang) (`heat_transfer.louvered_fin_colburn`) | all of it | ±18 % | 89 % of the data within 15 % | Chang and Wang (1997) |  |
| Martin, friction in a chevron plate heat exchanger (`fluids.martin_chevron_friction`) | all of it | ±100 % | within 100 % | Martin (1996) | The measurements of different plates are from half to twice the formula |
| Martin, heat transfer in a chevron plate heat exchanger (`heat_transfer.martin_chevron`) | all of it | ±20 % | within 20 % | Martin (1996) |  |
| Meyer et al., smooth tube from laminar to turbulent (`heat_transfer.meyer_tube`) | all of it | ±31 % | 79 % of the data within 20 % | Meyer et al. (2019) | The average deviation is 18 % |
| Meyer et al., transitional flow in a smooth tube (`heat_transfer.meyer_transitional`) | all of it | ±38 % | 70 % of the data within 20 % | Meyer et al. (2019) | The average deviation is 15 % |
| Meyer et al., turbulent flow in a smooth tube (`heat_transfer.meyer_turbulent`) | all of it | ±10 % | 95 % of the data within 10 % | Meyer et al. (2019) | Of the authors' own data; 76 % of others' are within 20 % |
| Minimum heat flux, film pool boiling (`heat_transfer.minimum_heat_flux`) | all of it | ±50 % | within 50 % | Berenson (1961) | For most fluids at moderate pressures; more at high pressures |
| Moody friction factor (`fluids.moody_friction_factor`) | all of it | ±15 % | within 15 % | White (2016), Sec. 6.6 | Of the Moody chart as a whole |
| Muzychka and Yovanovich, laminar flow in a duct of any shape (`heat_transfer.muzychka_yovanovich_duct`) | all of it | ±15 % | within 15 % | Muzychka and Yovanovich (2004), abstract |  |
| Muzychka and Yovanovich, laminar friction in a duct of any shape (`fluids.muzychka_yovanovich_friction`) | flow = fully developed | ±10 % | within 10 % | Muzychka and Yovanovich (2009), abstract |  |
| Muzychka and Yovanovich, laminar friction in a duct of any shape (`fluids.muzychka_yovanovich_friction`) | flow = developing | ±12 % | within 12 % | Muzychka and Yovanovich (2009), abstract of the 1998 paper it extends |  |
| Notter–Sleicher (`heat_transfer.notter_sleicher`) | `Pr < 0.1 and Re_D <= 5e5` | ±5 % | within 5 % | Notter and Sleicher (1972) | The equation's deviation from the authors' calculation, which agrees with the measurements they compare it with |
| Notter–Sleicher (`heat_transfer.notter_sleicher`) | `Pr < 0.1 and Re_D > 5e5` | ±10 % | within 10 % | Notter and Sleicher (1972) | The equation's deviation from the authors' calculation, which agrees with the measurements they compare it with |
| Notter–Sleicher (`heat_transfer.notter_sleicher`) | `Pr >= 0.1` | ±10 % | within 10 % | Notter and Sleicher (1972) | The equation's deviation from the authors' calculation, which agrees with the measurements they compare it with |
| Offset strip fin, Colburn factor (Manglik and Bergles) (`heat_transfer.offset_strip_fin_colburn`) | all of it | ±20 % | within 20 % | Manglik and Bergles (1995) |  |
| Offset strip fin, friction factor (Manglik and Bergles) (`fluids.offset_strip_fin_friction`) | all of it | ±20 % | within 20 % | Manglik and Bergles (1995) |  |
| Onset of nucleate boiling of water in a flow (Bergles-Rohsenow) (`heat_transfer.onset_of_nucleate_boiling_water`) | all of it | ±25 % | within 25 % | Forrest et al. (2016), p. 45 | For water at 1.3 bar in a narrow channel with an aluminum wall, with the wall's temperature from the coefficient of the liquid alone |
| Petukhov friction factor (`fluids.petukhov_friction_factor`) | all of it | ±15 % | within 15 % | White (2016), Sec. 6.6 | Of the Moody chart as a whole, whose smooth-pipe line this is; for smooth pipes alone it's probably less |
| Pipe diameter for a flow rate and head loss (Swamee–Jain) (`fluids.pipe_diameter_swamee_jain`) | all of it | ±3 % | within 3 % | White (2016), Sec. 6.6 | The Moody chart's 15 % in the friction factor, as a diameter, which goes as its fifth root |
| Plate-fin heat sink, forced convection (Teertstra et al.) (`heat_transfer.teertstra_heat_sink`) | all of it | ±4.1 % | standard deviation 2.1 % | Teertstra et al. (1999), abstract |  |
| Raithby–Hollands, concentric cylinders and spheres (`heat_transfer.raithby_hollands_concentric`) | all of it | ±10 % | within 10 % | Raithby and Hollands (1975), as course notes of the University of Waterloo quote it |  |
| Ribbed tube, friction factor (Webb, Eckert and Goldstein) (`fluids.ribbed_tube_friction`) | all of it | ±6 % | within 6 % | Webb et al. (1971) | With f and Re_D on the diameter D - e; on D, the tube with the smallest ribs is about 7 % lower |
| Ribs on one wall of a channel (Liou, Hwang and Chen) (`heat_transfer.liou_ribbed_wall`) | all of it | ±7.5 % | within 7.5 % | Liou et al. (1993) | The largest deviation from the authors' computations, not from measurements; their computed local values are within 11 % of another's measurements on average |
| Rohsenow, nucleate pool boiling (`heat_transfer.rohsenow_nucleate_boiling`) | all of it | ±100 % | within 100 % | Lienhard V and Lienhard IV (2024), p. 483 | Typical errors; the wall superheat found from a heat flux is within about 25 % |
| Sieder–Tate, turbulent (`heat_transfer.sieder_tate_turbulent`) | all of it | ±25 % | within 25 % | Lienhard V and Lienhard IV (2024), p. 369 | The largest errors of the early power laws, from +25 % to -40 % for 0.67 < Pr < 100; usually they are much closer |
| Skupinski, liquid metal, uniform heat flux (`heat_transfer.skupinski`) | all of it | ±39 % | 68 % of the data within 20 % | Lienhard V and Lienhard IV (2024), p. 379 | Of the data Pacio and others accepted in 2015, who found it the best of those they compared |
| Swamee–Jain (`fluids.swamee_jain`) | all of it | ±15 % | within 15 % | White (2016), Sec. 6.6 | Of the Moody chart as a whole; Swamee and Jain's equation is within 1 % of Colebrook's |
| Temperature difference at the minimum heat flux (`heat_transfer.minimum_film_boiling_temperature_difference`) | all of it | ±10 % | within 10 % | Berenson (1960), p. 49 | For n-pentane and carbon tetrachloride at 1 atm |
| Thermal contact conductance of rough surfaces (`heat_transfer.contact_conductance`) | all of it | ±31 % | standard deviation 16 % | Milanez et al. (2003), Fig. 1 | For stainless steel in vacuum, with the microhardness estimated rather than measured |
| Tube flow, fully developed, Sherwood number (`mass_transfer.tube_flow_sherwood`) | `Re_D >= 1e4` | ±25 % | within 25 % | Lienhard V and Lienhard IV (2024), p. 369 | Stated for heat transfer, of the same form |
| Turbulent friction factor of a power-law fluid (Dodge and Metzner) (`fluids.dodge_metzner_friction_factor`) | all of it | ±4.7 % | mean absolute deviation 1.9 % | Dodge and Metzner (1959), abstract | Of the authors' own turbulent data for non-Newtonian systems |
| Two-phase friction multiplier (Friedel) (`fluids.friedel_multiplier`) | all of it | ±30 % | within 30 % | Lienhard V and Lienhard IV (2024), p. 520 | The best to expect of two-phase friction correlations. In channels under 6.2 mm its mean absolute deviation is 182 % (Kim and Mudawar 2012): use theirs there |
| Two-phase frictional pressure gradient (Müller-Steinhagen and Heck) (`fluids.muller_steinhagen_heck`) | all of it | ±30 % | within 30 % | Lienhard V and Lienhard IV (2024), p. 520 | The best to expect of two-phase friction correlations; in channels under 6.2 mm its mean absolute deviation is 30 % (Kim and Mudawar 2012) |

### No figure found

These add nothing, and say so where they're used.

**None is given in the texts searched; the original paper may state one:** Bar-Cohen–Rohsenow, optimum plate spacing (`heat_transfer.bar_cohen_rohsenow_spacing`); Bar-Cohen–Rohsenow, vertical parallel-plate channel (`heat_transfer.bar_cohen_rohsenow`); Catton, vertical cavity (`heat_transfer.catton_vertical_cavity`); Churchill–Chu, horizontal cylinder (`heat_transfer.churchill_chu_horizontal_cylinder`); Churchill–Chu, vertical plate (`heat_transfer.churchill_chu_vertical_plate`); Churchill–Chu, vertical plate, laminar (`heat_transfer.churchill_chu_vertical_plate_laminar`); Drag coefficient of a circular cylinder (`fluids.cylinder_drag_coefficient`); Drag coefficient of a sphere (`fluids.sphere_drag_coefficient`); Drag coefficients of bluff bodies (`fluids.bluff_body_drag_coefficient`); Dropwise condensation of steam on copper (`heat_transfer.dropwise_condensation`); Effective sky temperature (`heat_transfer.sky_temperature`); Effective thermal conductivity, geometric mean (`heat_transfer.geometric_mean_conductivity`); Elenbaas, vertical parallel-plate channel (`heat_transfer.elenbaas`); Ergun equation (`fluids.ergun`); Film boiling with radiation (`heat_transfer.film_boiling_radiation`); Film condensation on a vertical plate, from the parameter P (`heat_transfer.vertical_plate_condensation_p`); Film condensation on a vertical plate, laminar to turbulent (`heat_transfer.vertical_plate_condensation`); Film condensation on a vertical tier of horizontal tubes (`heat_transfer.tube_tier_condensation`); Film pool boiling, cylinder or sphere (`heat_transfer.film_boiling`); Finned tube bank (Briggs and Young) (`heat_transfer.briggs_young`); Flat plate, turbulent, boundary layer thickness (`fluids.flat_plate_turbulent_boundary_layer`); Flow rate over a weir (`fluids.weir_flow_rate`); Flow rate under a sluice gate (`fluids.sluice_gate_flow_rate`); Free convection, Sherwood number (`mass_transfer.free_convection_sherwood`); Friction on a fully rough flat plate (`fluids.rough_plate_friction`); Friction slope (Manning) (`fluids.friction_slope_manning`); Globe–Dropkin, horizontal cavity heated from below (`heat_transfer.globe_dropkin`); Hamilton and Crosser's effective thermal conductivity (`heat_transfer.hamilton_crosser`); Hazen-Williams head loss (`fluids.hazen_williams`); Helical coil, critical Reynolds number (`fluids.helical_coil_critical_reynolds`); Helical coil, laminar friction factor (`fluids.helical_coil_friction`); Helical coil, laminar, uniform surface temperature (`heat_transfer.helical_coil_laminar`); Hilpert (`heat_transfer.hilpert`); Hollands, inclined cavity (`heat_transfer.hollands_inclined_cavity`); Horizontal plate, free convection (`heat_transfer.horizontal_plate_free_convection`); Inclined cavity, from the horizontal and vertical values (`heat_transfer.inclined_cavity`); Khan et al., drag of an elliptical cylinder (`fluids.khan_elliptical_cylinder_drag`); Khan et al., elliptical cylinder in cross flow (`heat_transfer.khan_elliptical_cylinder`); Khan et al., tube bank (`heat_transfer.khan_tube_bank`); Kozeny-Carman permeability (`fluids.kozeny_carman`); Laminar tube flow, viscosity correction (`heat_transfer.laminar_viscosity_correction`); Loss coefficient of a sudden contraction (`fluids.sudden_contraction_loss`); MacGregor–Emery, tall vertical cavity, laminar (`heat_transfer.macgregor_emery_tall_cavity`); MacGregor–Emery, vertical cavity, high Rayleigh number (`heat_transfer.macgregor_emery_cavity`); Manning's equation (`fluids.manning`); Mean asperity slope from the roughness (`heat_transfer.asperity_slope`); Minimum fluidization velocity (Wen and Yu) (`fluids.minimum_fluidization_velocity`); Mixed (combined free and forced) convection (`heat_transfer.mixed_convection`); Morgan (`heat_transfer.morgan`); Noncircular cylinder in cross flow (`heat_transfer.noncircular_cylinder`); Packed bed of spheres (`heat_transfer.packed_bed`); Packed bed of spheres, mass transfer (`mass_transfer.packed_bed_mass_transfer`); Ranz–Marshall (`heat_transfer.ranz_marshall`); Ranz–Marshall, Sherwood number (`mass_transfer.ranz_marshall_sherwood`); Rose, minimum enhancement of condensation on a finned tube (`heat_transfer.finned_tube_condensation_enhancement`); Sieder–Tate, laminar entry (`heat_transfer.sieder_tate_laminar`); Thermal gap conductance of a joint (`heat_transfer.gap_conductance`); Turbulent tube flow, short-tube correction (`heat_transfer.turbulent_entry_region`); Unheated starting length, average (`heat_transfer.unheated_starting_length_average`); Unheated starting length, local (`heat_transfer.unheated_starting_length_local`); Vertical plate, free convection, power law (`heat_transfer.vertical_plate_free_convection`); Void fraction of a two-phase flow (`fluids.void_fraction`); Vortex shedding frequency of a cylinder (`fluids.cylinder_vortex_shedding`); Whitaker, sphere (`heat_transfer.whitaker_sphere`); Wick permeability (`heat_transfer.wick_permeability`); Wick, effective pore radius (`heat_transfer.wick_pore_radius`); Wick, effective thermal conductivity (`heat_transfer.wick_effective_conductivity`).

**Zuckerman and Lior's review gives the equation and its range without one; the original paper may state one:** Chan et al., slot jet on a convex surface, average (`heat_transfer.chan_slot_convex_average`); Chan et al., slot jet on a convex surface, stagnation line (`heat_transfer.chan_slot_convex_stagnation`); Goldstein and Behbahani, single round orifice jet (`heat_transfer.goldstein_behbahani_jet`); Goldstein and Seol, row of round jets (`heat_transfer.goldstein_seol_jet_row`); Goldstein, Behbahani and Heppelmann, single round orifice jet (`heat_transfer.goldstein_heppelmann_jet`); Gori and Bossi, slot jet on a cylinder (`heat_transfer.gori_bossi_slot_cylinder`); Huang and El-Genk, single round pipe jet (`heat_transfer.huang_el_genk_jet`); Huber and Viskanta, square array of round jets (`heat_transfer.huber_viskanta_jet_array`); Lytle and Webb, close round jet, average (`heat_transfer.lytle_webb_average`); Lytle and Webb, close round jet, stagnation point (`heat_transfer.lytle_webb_stagnation`); Lytle and Webb, radius of the second peak (`heat_transfer.lytle_webb_peak_radius`); Martin, array of round nozzles (`heat_transfer.martin_round_nozzle_array`); Martin, array of slot nozzles (`heat_transfer.martin_slot_nozzle_array`); Martin, single round nozzle (`heat_transfer.martin_round_nozzle`); Martin, single slot nozzle (`heat_transfer.martin_slot_nozzle`); Mohanty and Tawfek, stagnation point of a round jet (`heat_transfer.mohanty_tawfek_stagnation`); San and Lai, stagnation point in a staggered array of jets (`heat_transfer.san_lai_jet_array`); Tawfek, single round jet (`heat_transfer.tawfek_jet`); Wen and Jang, single round pipe jet (`heat_transfer.wen_jang_jet`).

**The scatter is that of the crack growth tests the coefficient and exponent come from:** Fatigue life of a growing crack (`solids.paris_life`); Paris law (`solids.paris_law`).

**No figure was found for this form:** Flat plate, mixed boundary layer, average Sherwood number (`mass_transfer.flat_plate_mixed_average_sherwood`); Flat plate, turbulent, local Sherwood number (`mass_transfer.flat_plate_turbulent_local_sherwood`).

**None is given in the source read; the original paper may state one:** Water film on horizontal tubes, heat transfer coefficient (Mizushina) (`heat_transfer.mizushina_film_coefficient`); Wetted tube bank, mass transfer to air (Mizushina) (`mass_transfer.mizushina_evaporative_mass_transfer`).

**The paper gives none; it says only that the results of its tests correlate well:** Zukauskas (`heat_transfer.zukauskas`); Zukauskas, tube bank (`heat_transfer.zukauskas_tube_bank`).

**The scatter is that of the fatigue tests the coefficient and exponent come from, commonly a factor of several in life:** Basquin's equation (`solids.basquin_equation`).

**No figure was found; it's for low and moderate pressures only:** Compressibility factor from the second virial coefficient (Pitzer) (`thermo.pitzer_virial`).

**Only a comparison with boiling liquid hydrogen was found, a mean absolute deviation of 37 %:** Cooper, nucleate pool boiling (`heat_transfer.cooper_pool_boiling`).

**Miller's handbook wasn't read; the US Bureau of Reclamation takes such meters as within about 1 % when properly installed:** Discharge coefficient of an orifice, flow nozzle or venturi (`fluids.discharge_coefficient`).

**None is given in the text it was taken from; the original paper may state one:** Film pool boiling, small horizontal cylinder (`heat_transfer.film_boiling_small_cylinder`).

**No figure was found for this form; lienhard_flat_plate_average has one, 11 % in air:** Flat plate, mixed boundary layer, average (`heat_transfer.flat_plate_mixed_average`).

**No figure was found for this form; lienhard_flat_plate_local has one, 11 % in air and 15 % in liquids:** Flat plate, turbulent, local (`heat_transfer.flat_plate_turbulent_local`).

**A closed form in place of a series solution, whose closeness isn't stated here:** Geometry factor of a center crack in a strip (`solids.center_crack_geometry_factor`).

**None is given in the text read; the original papers may state one:** Inclined plate, free convection (`heat_transfer.inclined_plate_free_convection`).

**None is given with it; it is a blend of the sublayer's line and the logarithmic law:** Law of the wall in one formula (Spalding) (`fluids.spalding_law_of_the_wall`).

**None is given with the constants; authors' values of them differ by a few percent:** Logarithmic law of the wall (`fluids.log_law_of_the_wall`).

**The paper gives a figure only for the equation that joins it to turbulent flow (meyer_tube):** Meyer et al., laminar flow in a horizontal tube with free convection (`heat_transfer.meyer_laminar_mixed_convection`).

**Each form is a fit through scattered fatigue tests of notched bars, and no figure for the scatter is given here:** Notch sensitivity (`solids.notch_sensitivity`).

**The report gives confidence intervals of the fitted constants (5% on a), not a scatter of the data about the fit:** Nusselt number of a screen or felt matrix (`heat_transfer.matrix_nusselt_number`).

**None is given with it; it is a fit to measured profiles at each Reynolds number:** Power-law velocity profile of turbulent pipe flow (`fluids.turbulent_pipe_power_law`).

**The authors found a largest error hard to estimate, since not every combination of the shapes was measured; their friction factors are measured within 6.1 %:** Ribbed channel, friction factor (Han, Glicksman and Rohsenow) (`fluids.ribbed_channel_friction`).

**The authors give none for the equation; their Stanton numbers are measured within 5.8 %:** Ribbed channel, Stanton number (Han, Glicksman and Rohsenow) (`heat_transfer.ribbed_channel_stanton`).

**The paper gives a scatter for its friction factor, and none for this equation:** Ribbed tube, Stanton number (Webb, Eckert and Goldstein) (`heat_transfer.ribbed_tube_stanton`).

**From a turbulence model; the data for a uniform surface temperature are sparse:** Seban–Shimazaki, liquid metal, uniform surface temperature (`heat_transfer.seban_shimazaki`).

**The scatter is that of the fatigue tests the constants come from, commonly a factor of several in life:** Strain-life relation (`solids.coffin_manson`).

**A fit to Howland's elastic solution, whose closeness isn't stated here:** Stress concentration of a hole in a plate of finite width (`solids.finite_width_hole_factor`).

**The paper gives none for its charts; compared with the nine banks it shows measurements of, at Reynolds numbers of 2e4 to 1e6, they are 13 % low to 17 % high for the staggered ones and 28 % low to 47 % high for the aligned ones:** Tube bank, pressure drop (`fluids.tube_bank_pressure_drop`).

### None to add

These aren't fits to measurements, or are counted in another correlation.

**A solution of the boundary-layer equations:** Circular cylinder, forward stagnation point (`heat_transfer.cylinder_stagnation_point`); Flat plate, laminar, average (`heat_transfer.flat_plate_laminar_average`); Flat plate, laminar, average friction coefficient (`fluids.flat_plate_laminar_friction_average`); Flat plate, laminar, boundary layer thickness (`fluids.flat_plate_laminar_boundary_layer`); Flat plate, laminar, liquid metal, local (`heat_transfer.flat_plate_liquid_metal_local`); Flat plate, laminar, local (`heat_transfer.flat_plate_laminar_local`); Flat plate, laminar, local friction coefficient (`fluids.flat_plate_laminar_friction_local`); Flat plate, laminar, Sherwood number (`mass_transfer.flat_plate_laminar_sherwood`); Flat plate, laminar, thermal boundary layer thickness (`heat_transfer.flat_plate_laminar_thermal_boundary_layer`); Flat plate, uniform heat flux, average surface temperature (`heat_transfer.flat_plate_isoflux_average_temperature`); Vertical plate, uniform heat flux, surface temperature (`heat_transfer.isoflux_vertical_plate_temperature`).

**A solution for fully developed laminar flow:** Annulus, laminar, one surface isothermal (`heat_transfer.annulus_laminar_isothermal`); Annulus, laminar, uniform heat flux on both surfaces (`heat_transfer.annulus_laminar_isoflux`); Noncircular duct, laminar friction factor (`fluids.noncircular_duct_laminar_friction`); Noncircular duct, laminar, fully developed (`heat_transfer.noncircular_duct_laminar`); Rectangular duct, laminar friction factor (`fluids.rectangular_duct_laminar_friction`); Rectangular duct, laminar, fully developed (`heat_transfer.rectangular_duct_laminar`).

**Counted in the pressure gradient it's used in (two_phase_friction_gradient):** Chisholm's parameter for the Lockhart-Martinelli method (`fluids.lockhart_martinelli_parameter`); Friction of one phase flowing alone (`fluids.single_phase_friction_gradient`); Homogeneous viscosity of a two-phase mixture (McAdams) (`fluids.mcadams_viscosity`); Kim and Mudawar, two-phase friction in small channels (`fluids.kim_mudawar_chisholm_parameter`); Kim and Mudawar, two-phase friction with boiling in small channels (`fluids.kim_mudawar_boiling_chisholm`).

**A fit to the Earth's orbit:** Equation of time (`heat_transfer.equation_of_time`); Extraterrestrial solar irradiance (`heat_transfer.extraterrestrial_irradiance`); Solar declination (`heat_transfer.solar_declination`).

**A fit to the solution for developing laminar flow:** Baehr–Stephan, combined entry (`heat_transfer.baehr_stephan`); Hausen (`heat_transfer.hausen`).

**An approximation of a solution:** Effectiveness, cross flow, both fluids unmixed (`heat_transfer.cross_flow_unmixed_effectiveness`); Fin efficiency of plate and annular fins on tubes (Schmidt) (`heat_transfer.schmidt_fin_efficiency`).

**A solution for developing laminar flow, to within 5 % of fully developed:** Laminar hydrodynamic entry length (`fluids.laminar_hydrodynamic_entry_length`); Laminar thermal entry length (`heat_transfer.laminar_thermal_entry_length`).

**A solution for fully developed laminar flow, with slip at the wall:** Microscale gas flow between parallel plates, uniform heat flux (`heat_transfer.slip_flow_parallel_plates`); Microscale gas flow in a tube, uniform heat flux (`heat_transfer.slip_flow_tube`).

**A factor of tube_bank_pressure_drop, part of that correlation:** Tube bank, friction factor (`fluids.tube_bank_friction_factor`); Tube bank, pitch correction factor (`fluids.tube_bank_pitch_correction`).

**A fit to the solution of the boundary-layer equations, to about 1 %:** Churchill–Ozoe, flat plate (`heat_transfer.churchill_ozoe_flat_plate`).

**An approximation of a solution, to 1.5 %:** Fin efficiency of plate and annular fins on tubes (Schmidt) (`heat_transfer.schmidt_fin_efficiency`).

**An approximation of a solution, to 4 %:** Fin efficiency of plate and annular fins on tubes (Schmidt) (`heat_transfer.schmidt_fin_efficiency`).

**Where one of inclined_cavity's equations gives way to the other:** Inclined cavity, critical tilt angle (`heat_transfer.inclined_cavity_critical_angle`).

**A constant of kandlikar_flow_boiling, counted there:** Kandlikar surface-fluid parameter (`heat_transfer.kandlikar_surface_fluid_parameter`).

**A solution of the film's energy balance:** Modified latent heat of condensation (`heat_transfer.condensation_modified_latent_heat`).

**A fit to solutions for developing laminar flow:** Muzychka and Yovanovich, entry length of a duct of any shape (`fluids.duct_hydrodynamic_entry_length`).

**A solution for a smooth laminar film; ripples raise the coefficient above it once Re_delta passes 30:** Nusselt, laminar film condensation on a vertical plate (`heat_transfer.nusselt_film_condensation`).

**A fit to solutions:** Regenerator effectiveness (`heat_transfer.regenerator_effectiveness`).

**A constant of rohsenow_nucleate_boiling, counted there:** Rohsenow surface-fluid coefficient (`heat_transfer.rohsenow_surface_fluid_coefficient`).

**The geometry of the screen:** Screen wick, porosity (`heat_transfer.screen_wick_porosity`).

**Part of shah_flow_boiling, counted there:** Shah's flow boiling parameter N (`heat_transfer.shah_boiling_parameter`).

**A solution, or an approximation of one to within a few percent:** Transient conduction, constant surface temperature or heat flux (`heat_transfer.transient_surface_heat_flux`).

**A factor of zukauskas_tube_bank, part of that correlation:** Tube bank, row correction factor (`heat_transfer.tube_bank_row_correction`).
