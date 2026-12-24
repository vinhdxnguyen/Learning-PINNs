"""Semi-analytical peak stress for the plate with a hole.

The Airy stress function phi = sum f_n(r) cos(n theta), n = 0, 2, 4, ... satisfies equilibrium
and compatibility term by term. The coefficients follow from least squares on the tractions
of the hole and of the outer edges, so the only error is the truncation of the series.
"""
import json
import pathlib

import numpy as np

from problem import LONG, WIDE


def stresses(r, t, terms, scale):
    """Columns of (srr, stt, srt) for every basis function; growing powers are scaled by the outer size."""
    srr, stt, srt = [], [], []

    def add(rr, tt, rt):
        srr.append(rr), stt.append(tt), srt.append(rt)

    add(2 + 0 * r, 2 + 0 * r, 0 * r)                    # r^2
    add(1 / r ** 2, -1 / r ** 2, 0 * r)                 # ln r
    for n in range(2, 2 * terms + 1, 2):
        c, s = np.cos(n * t), np.sin(n * t)
        for p in (n + 2, n, 2 - n, -n):                 # phi = r^p cos(n theta)
            k = scale ** (2 - p) if p > 2 else 1.0
            q = k * r ** (p - 2.0)
            add((p - n * n) * q * c, p * (p - 1) * q * c, n * (p - 1) * q * s)
    return np.stack(srr, 1), np.stack(stt, 1), np.stack(srt, 1)


def peak(long=LONG, wide=WIDE, terms=30, points=600):
    rows, rhs = [], []
    t = np.linspace(0, np.pi / 2, points)
    rr, _, rt = stresses(np.ones(points), t, terms, long)
    rows += [rr, rt]
    rhs += [np.zeros(points), np.zeros(points)]
    y, x = np.linspace(0, wide, points), np.linspace(0, long, points)
    for px, py, normal in ((np.full(points, long), y, 0), (x, np.full(points, wide), 1)):
        r, t = np.hypot(px, py), np.arctan2(py, px)
        rr, tt, rt = stresses(r, t, terms, long)
        c, s = np.cos(t)[:, None], np.sin(t)[:, None]
        sxx = rr * c * c + tt * s * s - 2 * rt * s * c
        syy = rr * s * s + tt * c * c + 2 * rt * s * c
        sxy = (rr - tt) * s * c + rt * (c * c - s * s)
        rows += [sxx, sxy] if normal == 0 else [syy, sxy]
        rhs += [np.full(points, 1.0 if normal == 0 else 0.0), np.zeros(points)]
    A, b = np.concatenate(rows), np.concatenate(rhs)
    size = np.linalg.norm(A, axis=0)
    coef = np.linalg.lstsq(A / size, b, rcond=1e-14)[0] / size
    _, tt, _ = stresses(np.ones(1), np.full(1, np.pi / 2), terms, long)
    return float((tt @ coef)[0]), float(np.abs(A @ coef - b).max())


if __name__ == "__main__":
    rows = []
    for terms in (6, 10, 14, 18, 22, 26, 30):
        value, miss = peak(terms=terms)
        rows.append({"terms": terms, "peak": value, "largest_traction_error": miss})
        print("%2d terms  peak %.5f S  largest traction error %.1e" % (terms, value, miss))
    pathlib.Path("results").mkdir(exist_ok=True)
    pathlib.Path("results/series.json").write_text(json.dumps(rows, indent=1))
