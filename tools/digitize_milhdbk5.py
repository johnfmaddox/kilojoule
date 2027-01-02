# /// script
# requires-python = ">=3.10"
# ///
"""
    digitize_milhdbk5
    ~~~~~~~~~~~~~~~~~
    Read the thermal conductivity and specific heat curves of
    MIL-HDBK-5J (31 January 2003; approved for public release,
    distribution unlimited) into
    ``tools/solid_sources/milhdbk5j_curves.csv``.

    Usage::

        python tools/digitize_milhdbk5.py MIL_HDBK_5J.pdf [--out FILE]

    The handbook gives most alloys' K and C only as curves. In the PDF
    many of those figures are vector drawings, so the curves' own points
    are read, not a picture of them: ``pdftocairo -svg`` (Poppler, or TeX
    Live) converts the page, and each axis is calibrated on two of its
    grid lines or ticks, listed in ``FIGURES`` in points from the page's
    top left. Values are sampled every 100 degF (50 degF for the first
    and last steps of a curve) and at the curve's ends, in the handbook's
    units: K in Btu/(h ft degF), C in Btu/(lb degF), T in degF. Figures that are
    scanned pictures in the PDF (Inconel 600 and 625, Hastelloy X) are
    read by eye, into ``milhdbk5j_readings.csv``.
"""

import argparse
import csv
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

OUT = Path(__file__).resolve().parent / "solid_sources" / "milhdbk5j_curves.csv"
NUMBER = r"-?\d*\.?\d+(?:e-?\d+)?"


@dataclass(frozen=True)
class Axis:
    """A linear axis through two calibration points (position, value)"""

    p0: float
    v0: float
    p1: float
    v1: float

    def __call__(self, p):
        return self.v0 + (p - self.p0) * (self.v1 - self.v0) / (self.p1 - self.p0)


# PDF page, figure, T axis, and the curves: (material, property, axis, the
# curve's left end in points, and its right end's x where two start together)
FIGURES = [
    (80, "Figure 2.3.1.0", Axis(161.3, -400, 507.9, 1600), [
        ("AISI 4130", "K", Axis(530.8, 0, 377.1, 25), (161.3, 488.1, 424.0)),
        ("AISI 4340", "K", Axis(530.8, 0, 377.1, 25), (161.3, 488.1, 507.9))]),
    (255, "Figure 2.6.9.0", Axis(189.3, 0, 480.2, 1600), [
        ("17-4PH", "K", Axis(526.1, 7, 251.4, 17), (225.7, 444.5)),
        ("17-4PH", "C", Axis(526.1, 0.10, 251.4, 0.20), (190.3, 523.3))]),
    (278, "Figure 2.7.1.0", Axis(178.7, -460, 489.0, 1600), [
        ("AISI 301", "K", Axis(624.2, 0, 492.4, 20), (221.2, 585.0)),
        ("AISI 301", "C", Axis(624.2, 0, 492.4, 0.20), (202.6, 579.4))]),
    (371, "Figure 3.2.3.0", Axis(192.2, -500, 468.7, 1000), [
        ("2024-O", "K", Axis(439.1, 0, 218.7, 120), (240.5, 286.1)),
        ("2024-T3, T4", "K", Axis(439.1, 0, 218.7, 120), (202.0, 438.4)),
        ("2024", "C", Axis(438.9, 0.10, 292.1, 0.30), (228.8, 431.9))]),
    (844, "Figure 4.2.1.0", Axis(191.6, -460, 472.9, 1000), [
        ("AZ31B", "K", Axis(557.9, 20, 433.9, 80), (251.3, 533.7)),
        ("AZ31B", "C", Axis(557.9, 0.0, 268.6, 0.35), (276.7, 371.1))]),
    (952, "Figure 5.4.1.0", Axis(116.4, -500, 506.5, 1600), [
        ("Ti-6Al-4V", "K", Axis(557.9, 0, 187.1, 10), (132.1, 524.7)),
        ("Ti-6Al-4V", "C", Axis(557.9, 0.0, 446.7, 0.3), (216.6, 508.3))]),
    (1091, "Figure 6.3.5.0", Axis(180.4, -400, 488.4, 1600), [
        ("Inconel 718", "K", Axis(699.2, 6, 545.6, 16), (242.6, 692.8)),
        ("Inconel 718", "C", Axis(699.2, 0.05, 607.1, 0.20), (227.8, 672.9))]),
    (1199, "Figure 7.3.2.0", Axis(162.2, -600, 509.5, 1000), [
        ("C17200 (TF00)", "K", Axis(282.1, 0, 65.8, 100), (204.8, 255.3)),
        ("C17200 (TF00)", "C", Axis(282.1, 0.0, 195.7, 0.2), (309.0, 239.2))]),
]


def _multiply(A, B):
    a, b, c, d, e, f = A
    g, h, i, j, k, l = B  # noqa: E741
    return (a * g + c * h, b * g + d * h, a * i + c * j, b * i + d * j,
            a * k + c * l + e, b * k + d * l + f)


def _matrix(text):
    M = (1, 0, 0, 1, 0, 0)
    for m in re.finditer(r"matrix\(([^)]*)\)", text or ""):
        M = _multiply(M, [float(x) for x in re.split(r"[ ,]+", m[1].strip())])
    return M


def strokes(svg):
    """The stroked paths of a page, each a list of (x, y) in points, with
    Bezier curves cut into eight"""
    found = []

    def path(d, M):
        def at(x, y):
            return M[0] * x + M[2] * y + M[4], M[1] * x + M[3] * y + M[5]

        tokens = re.findall(r"[MLCZ]|" + NUMBER, d)
        i, current = 0, []
        while i < len(tokens):
            kind = tokens[i]
            if kind == "M":
                if len(current) > 1:
                    found.append(current)
                current = [at(float(tokens[i + 1]), float(tokens[i + 2]))]
                i += 3
            elif kind == "L":
                current.append(at(float(tokens[i + 1]), float(tokens[i + 2])))
                i += 3
            elif kind == "C":
                v = [float(t) for t in tokens[i + 1:i + 7]]
                P = [current[-1], at(*v[0:2]), at(*v[2:4]), at(*v[4:6])]
                for s in range(1, 9):
                    t = s / 8
                    w = ((1 - t)**3, 3 * (1 - t)**2 * t, 3 * (1 - t) * t**2, t**3)
                    current.append(tuple(sum(a * p[j] for a, p in zip(w, P)) for j in (0, 1)))
                i += 7
            else:
                i += 1
        if len(current) > 1:
            found.append(current)

    def walk(element, M):
        M = _multiply(M, _matrix(element.get("transform")))
        tag = element.tag.split("}")[-1]
        if tag in ("defs", "clipPath", "symbol"):
            return
        if tag == "path" and "fill:none" in (element.get("style") or "fill:none").replace(" ", ""):
            path(element.get("d", ""), M)
        for child in element:
            walk(child, M)

    walk(ET.parse(svg).getroot(), (1, 0, 0, 1, 0, 0))
    return found


def curves(paths):
    """Curves in a figure: paths of many points, joined where one ends as
    the next begins, left to right"""
    pieces = [p if p[0][0] <= p[-1][0] else p[::-1] for p in paths
              if len(p) > 8 and abs(p[-1][0] - p[0][0]) > 15]
    pieces.sort(key=lambda p: p[0][0])
    joined = []
    for p in pieces:
        for c in joined:
            if abs(c[-1][0] - p[0][0]) < 0.3 and abs(c[-1][1] - p[0][1]) < 0.3:
                c.extend(p[1:])
                break
        else:
            joined.append(list(p))
    return joined


def value_at(curve, x):
    for (x0, y0), (x1, y1) in zip(curve, curve[1:]):
        if x0 <= x <= x1 and x1 > x0:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return curve[0][1] if x <= curve[0][0] else curve[-1][1]


def page_curves(pdf, page):
    with tempfile.TemporaryDirectory() as folder:
        svg = Path(folder) / "page.svg"
        subprocess.run(["pdftocairo", "-svg", "-f", str(page), "-l", str(page), str(pdf), str(svg)],
                       check=True)
        return curves(strokes(svg))


def sample(curve, T_axis, axis):
    """(T, value) at the curve's ends and every 100 degF between, with a
    50 degF step next to an end where the curve bends most"""
    inverse = Axis(T_axis.v0, T_axis.p0, T_axis.v1, T_axis.p1)
    low, high = T_axis(curve[0][0]), T_axis(curve[-1][0])
    Ts = [T for T in range(-500, 2001, 50) if low + 15 < T < high - 15
          and (T % 100 == 0 or T < low + 120)]
    rows = [(low, axis(curve[0][1]))]
    rows += [(T, axis(value_at(curve, inverse(T)))) for T in Ts]
    if axis.v0 == 0 and rows[0][1] < 0.02 * axis.v1:
        rows = rows[1:]  # a curve drawn from the figure's corner: not a value
    return rows + [(high, axis(curve[-1][1]))]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[3].strip())
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--list", action="store_true", help="list each page's curves instead")
    args = parser.parse_args()
    rows = []
    for page, figure, T_axis, wanted in FIGURES:
        found = page_curves(args.pdf, page)
        if args.list:
            print(page, figure)
            for c in found:
                print("  ", [round(v, 1) for v in (*c[0], *c[-1])],
                      "T", round(T_axis(c[0][0])), round(T_axis(c[-1][0])))
            continue
        for material, prop, axis, start in wanted:
            def miss(c):
                """How far a curve's start (and right end, if given) is from the one wanted"""
                ends = (*c[0], c[-1][0])
                return sum(abs(a - b) for a, b in zip(ends, start))

            curve = min(found, key=miss)
            if miss(curve) > 1.5:
                raise SystemExit(f"{figure}: no curve of {material}'s {prop} starts at {start}")
            rows += [(material, prop, f"{T:.0f}", f"{v:.4g}", figure) for T, v in
                     sample(curve, T_axis, axis)]
    if args.list:
        return
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        f.write("# MIL-HDBK-5J (31 January 2003): K, Btu/(h ft F), and C, Btu/(lb F), against T, F,\n"
                "# read from the vector curves of its figures by tools/digitize_milhdbk5.py\n")
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["material", "property", "T F", "value", "figure"])
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
