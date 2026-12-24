"""Finite element solution with FEniCS (legacy dolfin 2019.x, package python3-dolfin).

Weak form: find (u, v) with  integral sigma(u) : eps(w) dA = integral_right w_x ds  for all w.
"""
import argparse
import json
import pathlib
import time

import dolfin as df
import numpy as np

from problem import LONG, NU, WIDE, edge_radius, heywood

parser = argparse.ArgumentParser()
parser.add_argument("--levels", type=int, nargs="+", default=[4, 8, 16, 32, 64, 128], help="elements along the hole")
parser.add_argument("--grading", type=float, default=2.0, help="1 is uniform; larger is finer at the hole")
args = parser.parse_args()
df.set_log_level(30)


def plate_mesh(n):
    """Rays from the hole to the outer edge, each quadrilateral cut in two triangles."""
    corner = np.arctan2(WIDE, LONG)
    first = max(2, round(n * corner / (np.pi / 2)))
    phi = np.concatenate([np.linspace(0, corner, first + 1), np.linspace(corner, np.pi / 2, n - first + 1)[1:]])
    s = np.linspace(0, 1, n + 1) ** args.grading
    radius = 1 + s[:, None] * (edge_radius(phi) - 1)
    xy = np.stack([radius * np.cos(phi), radius * np.sin(phi)], -1).reshape(-1, 2)
    xy[np.abs(xy) < 1e-12] = 0.0
    mesh, edit = df.Mesh(), df.MeshEditor()
    edit.open(mesh, "triangle", 2, 2)
    edit.init_vertices(len(xy))
    edit.init_cells(2 * n * n)
    for k, point in enumerate(xy):
        edit.add_vertex(k, point)
    k = 0
    for i in range(n):
        for j in range(n):
            a, b = i * (n + 1) + j, (i + 1) * (n + 1) + j
            edit.add_cell(k, [a, b, b + 1])
            edit.add_cell(k + 1, [a, b + 1, a + 1])
            k += 2
    edit.close()
    mesh.order()
    return mesh


def solve(n):
    mesh = plate_mesh(n)
    space = df.VectorFunctionSpace(mesh, "P", 2)
    u, w = df.TrialFunction(space), df.TestFunction(space)
    eps = lambda q: df.sym(df.grad(q))
    sig = lambda q: (1 / (1 - NU ** 2)) * ((1 - NU) * eps(q) + NU * df.tr(eps(q)) * df.Identity(2))
    right = df.CompiledSubDomain("on_boundary && near(x[0], L, 1e-9)", L=LONG)
    marks = df.MeshFunction("size_t", mesh, 1, 0)
    right.mark(marks, 1)
    ds = df.Measure("ds", mesh, subdomain_data=marks)
    fixed = [df.DirichletBC(space.sub(0), 0.0, "on_boundary && near(x[0], 0, 1e-9)"),
             df.DirichletBC(space.sub(1), 0.0, "on_boundary && near(x[1], 0, 1e-9)")]
    answer = df.Function(space)
    df.solve(df.inner(sig(u), eps(w)) * df.dx == w[0] * ds(1), answer, fixed,
             solver_parameters={"linear_solver": "mumps"})
    stress = df.project(sig(answer), df.TensorFunctionSpace(mesh, "DG", 1))
    return mesh, answer, stress, sig, eps


rows = []
solve(4)                                    # compiles the forms, not timed
for n in args.levels:
    start = time.perf_counter()
    mesh, u, stress, sig, eps = solve(n)
    seconds = time.perf_counter() - start
    peak = stress(1e-9, 1 + 1e-7 + (1 - np.cos(np.pi / 4 / n)))[0]
    energy = df.assemble(0.5 * df.inner(sig(u), eps(u)) * df.dx)
    rows.append({"elements": mesh.num_cells(), "unknowns": u.function_space().dim(), "peak": peak,
                 "energy": energy, "extension": u(LONG, 0.0)[0], "seconds": seconds})
    print("%6d elements  peak stress %.4f S  extension %.6f  energy %.6f  %.2f s"
          % (rows[-1]["elements"], peak, rows[-1]["extension"], energy, seconds))
print("Heywood's fit for the peak: %.4f S" % heywood())

# Values on the grid that the PINN scripts use as well.
phi, s = np.meshgrid(np.linspace(0, np.pi / 2, 91), np.linspace(0, 1, 81) ** 1.5, indexing="ij")
r = 1 + s * (edge_radius(phi) - 1)
x, y = r * np.cos(phi), r * np.sin(phi)
u.set_allow_extrapolation(True)
stress.set_allow_extrapolation(True)
values = np.array([np.r_[u(a, b), np.array(stress(a, b))[[0, 3, 1]]]
                   for a, b in zip(x.ravel(), y.ravel())])
pathlib.Path("results").mkdir(exist_ok=True)
np.savez_compressed("results/fem.npz", x=x, y=y, values=values.reshape(*x.shape, 5))
pathlib.Path("results/fem.json").write_text(json.dumps({"heywood": heywood(), "rows": rows}, indent=1))
