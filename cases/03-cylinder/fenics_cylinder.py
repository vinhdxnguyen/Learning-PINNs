"""The same flow with finite elements: FEniCS (legacy dolfin 2019.x), Taylor-Hood elements, Newton.

Weak form: find u (quadratic) and p (linear) with

    nu (grad u, grad v) + ((u . grad) u, v) - (p, div v) + (q, div u) = 0

Drag and lift follow from the residual of this form, tested with a function that is one on the
cylinder. This is more accurate than integrating stresses along the boundary.
"""
import argparse
import json
import pathlib
import time

import dolfin as df
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--levels", type=int, nargs="+", default=[4, 8, 16, 32], help="elements per quarter of the cylinder")
args = parser.parse_args()
df.set_log_level(30)
NU, H, C, R, B = 0.001, 0.41, 0.2, 0.05, 0.1        # viscosity, height, centre, radius, half size of the square


def channel_mesh(n):
    """Blocks around an O-grid, as in the OpenFOAM case, each cell cut into two triangles."""
    points, cells, index = [], [], {}

    def node(x, y):
        key = (round(x, 9), round(y, 9))
        if key not in index:
            index[key] = len(points)
            points.append((x, y))
        return index[key]

    def block(xy):
        ids = [[node(*p) for p in row] for row in xy]
        for a, b in zip(ids, ids[1:]):
            for k in range(len(a) - 1):
                cells.append((a[k], a[k + 1], b[k + 1]))
                cells.append((a[k], b[k + 1], b[k]))

    s = np.linspace(-1, 1, n + 1)
    inner = C + B * s
    left, right = np.linspace(0, C - B, n // 2 + 1), C + B + (2.2 - C - B) * np.linspace(0, 1, 3 * n + 1) ** 1.5
    low, high = np.linspace(0, C - B, n // 2 + 1), np.linspace(C + B, H, n // 2 + 1)
    for xs in (left, inner, right):
        for ys in (low, inner, high):
            if xs is not inner or ys is not inner:
                block([[(x, y) for x in xs] for y in ys])
    radial = np.linspace(0, 1, n + 1) ** 1.6
    for turn in range(4):
        angle = np.pi / 4 * s + turn * np.pi / 2
        circle = np.stack([C + R * np.cos(angle), C + R * np.sin(angle)], 1)
        side = np.stack([np.ones(n + 1), s], 1)
        c, t = [(1, 0), (0, 1), (-1, 0), (0, -1)][turn]
        square = C + B * (side @ np.array([[c, t], [-t, c]]))
        block([[tuple((1 - q) * a + q * b) for a, b in zip(circle, square)] for q in radial])
    mesh, edit = df.Mesh(), df.MeshEditor()
    edit.open(mesh, "triangle", 2, 2)
    edit.init_vertices(len(points))
    edit.init_cells(len(cells))
    for k, p in enumerate(points):
        edit.add_vertex(k, p)
    for k, c in enumerate(cells):
        edit.add_cell(k, c)
    edit.close()
    mesh.order()
    return mesh


def solve(n):
    mesh = channel_mesh(n)
    space = df.FunctionSpace(mesh, df.MixedElement(df.VectorElement("P", "triangle", 2), df.FiniteElement("P", "triangle", 1)))
    inlet = df.Expression(("4 * 0.3 * x[1] * (H - x[1]) / (H * H)", "0"), H=H, degree=2)
    on_cylinder = "on_boundary && x[0] > 0.1 && x[0] < 0.3 && x[1] > 0.1 && x[1] < 0.3"
    zero = df.Constant((0, 0))
    fixed = [df.DirichletBC(space.sub(0), inlet, "on_boundary && near(x[0], 0)"),
             df.DirichletBC(space.sub(0), zero, "on_boundary && (near(x[1], 0) || near(x[1], 0.41))"),
             df.DirichletBC(space.sub(0), zero, on_cylinder)]
    w = df.Function(space)
    u, p = df.split(w)
    v, q = df.TestFunctions(space)
    form = (NU * df.inner(df.grad(u), df.grad(v)) + df.dot(df.dot(df.grad(u), u), v) - p * df.div(v) + q * df.div(u)) * df.dx
    df.solve(form == 0, w, fixed, solver_parameters={"newton_solver": {"linear_solver": "mumps", "absolute_tolerance": 1e-11}})
    forces = []
    for direction in ((1, 0), (0, 1)):
        test = df.Function(space)
        df.DirichletBC(space.sub(0), df.Constant(direction), on_cylinder).apply(test.vector())
        forces.append(-df.assemble(df.action(form, test)) * 2 / (0.2 ** 2 * 0.1))
    pressure = w.split(True)[1]
    pressure.set_allow_extrapolation(True)
    return space.dim(), mesh.num_cells(), forces, pressure(0.15, 0.2) - pressure(0.25, 0.2), w


rows = []
solve(4)                                    # compiles the forms, not timed
for n in args.levels:
    start = time.perf_counter()
    unknowns, triangles, (drag, lift), drop, _ = solve(n)
    seconds = time.perf_counter() - start
    rows.append({"triangles": triangles, "unknowns": unknowns, "drag": drag, "lift": lift, "drop": drop, "seconds": seconds})
    print("%6d triangles %7d unknowns  Cd %.5f  Cl %.6f  dp %.6f  %.2f s" % tuple(rows[-1].values()))
print("benchmark                          Cd 5.57954  Cl 0.010619  dp 0.117520")
pathlib.Path("results").mkdir(exist_ok=True)
pathlib.Path("results/fem.json").write_text(json.dumps(rows, indent=1))
