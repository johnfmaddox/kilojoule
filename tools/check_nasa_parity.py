"""
    check_nasa_parity
    ~~~~~~~~~~~~~~~~~
    Compare kiloJoule's native ideal-gas backend (kilojoule._backends._nasa) with
    PYroMat, species by species. kilojoule.idealgas uses PYroMat only for
    gases whose range starts lower there; run this before changing which
    gases those are.

    Usage::

        python tools/check_nasa_parity.py [--csv FILE] [--worst N]

    For every substance in the registry with a PYroMat key, it evaluates
    h, s at 1 bar and c_p on 200 points across PYroMat's temperature range
    and reports, per species, the largest differences, and the part of
    PYroMat's range the native backend doesn't cover. Enthalpies are
    compared as differences from 1000 K (or the nearest temperature both
    cover), so a different enthalpy of formation in the two data sets
    shows separately, as dh_f.

    What it finds, for 759 species: below about 2000 K the two agree to
    a few hundred kJ/kmol (median), the gap between NASA's 1993 data, which
    PYroMat adapted, and its 2002 data. Above about 2500 K, NASA 2002's fits
    for large hydrocarbons (styrene, n-heptane, n-octane) extrapolate with
    c_p falling, where PYroMat's rise; neither is measured there. PYroMat's
    Zn is 906 kJ/mol off NASA's enthalpy of formation. 217 species start at
    298.15 K natively and at 200 K in PYroMat.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kilojoule import substances
from kilojoule._backends import _nasa  # noqa: E402


def compare(sub):
    import pyromat as pm

    ref = pm.get(sub.sources["pyromat"])
    gas = _nasa.IdealGas.of(sub)
    limits = ref.data["Tlim"] if "Tlim" in ref.data else ref.Tlim()  # a mixture: Tlim()
    lo, hi = float(limits[0]), float(limits[-1])
    T = np.linspace(max(lo, gas.T_min), min(hi, gas.T_max), 200)
    M = float(ref.mw())
    mid = float(np.clip(1000.0, T[0], T[-1]))
    h_ref = ref.h(T=T) * M
    h_ref_mid = float(ref.h(T=mid)[0]) * M
    h = gas.h_molar(T)
    dh = (h - gas.h_molar(mid)) - (h_ref - h_ref_mid)
    ds = gas.s_molar(T, 100.0) - ref.s(T=T, p=1.0) * M
    dcp = gas.cp_molar(T) - ref.cp(T=T) * M
    dhf = float(gas.h_molar(mid) - h_ref_mid)
    return {
        "substance": sub.name, "pyromat": sub.sources["pyromat"], "nasa": sub.nasa("g"),
        "pyromat_T": f"{lo:g}-{hi:g}", "native_T": f"{gas.T_min:g}-{gas.T_max:g}",
        "missing_low": max(0.0, gas.T_min - lo), "missing_high": max(0.0, hi - gas.T_max),
        "dh": float(np.max(np.abs(dh))), "dh_f": dhf, "ds": float(np.max(np.abs(ds))),
        "dcp": float(np.max(np.abs(dcp))), "dM": M - gas.M,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--csv", type=Path, help="write every species' row here")
    parser.add_argument("--worst", type=int, default=15)
    args = parser.parse_args(argv)
    rows, failures = [], []
    for sub in substances.all_substances():
        if not sub.sources.get("pyromat"):
            continue
        try:
            rows.append(compare(sub))
        except Exception as error:  # report, don't stop
            failures.append((sub.name, str(error)))
    print(f"{len(rows)} species compared; kJ/kmol and kJ/(kmol K)")
    gap = [r for r in rows if r["missing_low"] or r["missing_high"]]
    print(f"{len(gap)} where the native range is shorter than PYroMat's:")
    for r in sorted(gap, key=lambda r: -r["missing_low"])[:args.worst]:
        print(f"  {r['substance']:28s} PYroMat {r['pyromat_T']:>12s}  native {r['native_T']}")
    for key in ("dh", "ds", "dcp", "dh_f"):
        values = np.array([abs(r[key]) for r in rows])
        print(f"{key}: median {np.median(values):.3g}, 95th percentile "
              f"{np.percentile(values, 95):.3g}, largest {values.max():.3g}")
        for r in sorted(rows, key=lambda r: -abs(r[key]))[:5]:
            print(f"  {r['substance']:28s} {r[key]:+.3g}")
    for name, error in failures:
        print(f"failed: {name}: {error}")
    if args.csv:
        with open(args.csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
