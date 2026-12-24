"""Straight cooling fin solved the classical way: exact, finite differences, linear finite elements.

    T'' = m^2 T   on 0 < x < 1,   T(0) = 1 (base),   T'(1) = 0 (insulated tip)

T is the excess temperature over the ambient divided by its value at the base, and
m^2 = h P L^2 / (k A). The heat flow into the fin is q = -T'(0) = m tanh(m).
"""
import json
import pathlib
import time

import numpy as np
from scipy.linalg import solve_banded

M = 2.0


def exact(x, m=M):
    return np.cosh(m * (1 - x)) / np.cosh(m)


def solve(n, m=M, method="fem"):
    """Solve on n equal intervals. Both methods give one tridiagonal system."""
    h = 1.0 / n
    if method == "fdm":     # central differences, a ghost node at the tip
        off, middle, tip = -1.0, 2.0 + (m * h) ** 2, (-2.0, 2.0 + (m * h) ** 2)
    else:                   # linear elements: stiffness 1/h [1 -1; -1 1] + mass m^2 h/6 [2 1; 1 2]
        off, middle = -1.0 / h + m * m * h / 6, 2.0 / h + 2 * m * m * h / 3
        tip = (off, middle / 2)
    bands, b = np.zeros((3, n + 1)), np.zeros(n + 1)
    bands[0, 1:], bands[1], bands[2, :-1] = off, middle, off
    bands[2, n - 1], bands[1, n] = tip                  # row of the tip
    bands[1, 0], bands[0, 1], b[0] = 1.0, 0.0, 1.0      # T(0) = 1
    return np.linspace(0, 1, n + 1), solve_banded((1, 1), bands, b)


if __name__ == "__main__":
    rows = []
    for method in ("fdm", "fem"):
        for n in (5, 10, 20, 40, 80, 160, 320, 640, 1280, 2560):
            start = time.perf_counter()
            for _ in range(20):
                x, t = solve(n, method=method)
            ms = 1e3 * (time.perf_counter() - start) / 20
            rows.append({"method": method, "n": n, "max_error": float(np.abs(t - exact(x)).max()), "ms": ms})
            print(f"{method} n={n:4d}  max error {rows[-1]['max_error']:.2e}  {ms:.2f} ms")
    pathlib.Path("results").mkdir(exist_ok=True)
    pathlib.Path("results/classical.json").write_text(json.dumps(rows, indent=1))
