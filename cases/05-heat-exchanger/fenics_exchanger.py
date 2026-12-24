"""Finite element solution with FEniCS (legacy dolfin 2019.x, package python3-dolfin).

Weak form on the scaled domain, with c = 1 in the channels and c = k_wall / k in the plate:

    integral  P u T_X w + c (T_Y w_Y + beta T_X w_X)  = 0   for all w that vanish at the inlets

Where an inlet, the water and the steel meet, the temperature behaves like r^0.12 (r: distance
from that corner), so its gradient is infinite. An evenly refined mesh converges hopelessly
slowly there. The mesh lines are therefore graded: each cell is half as wide as its neighbour,
--layers times. With --layers 0 you get the evenly refined mesh for comparison.
"""
import argparse
import json
import pathlib
import time

import dolfin as df
import numpy as np

import problem as pb

parser = argparse.ArgumentParser()
parser.add_argument("--levels", type=int, nargs="+", default=[1, 2, 4], help="mesh refinement factors")
parser.add_argument("--layers", type=int, default=25, help="halvings of the cell width towards the corners; 0: ordinary mesh")
parser.add_argument("--length", type=float, default=pb.L, help="channel length in metres")
args = parser.parse_args()
PECLET, BETA = pb.groups(args.length)
df.set_log_level(30)


def graded(level):
    """Mesh lines on 0..1 with widths halved towards 0, every cell divided into `level` parts."""
    lines = np.concatenate([[0.0], 2.0 ** np.arange(-args.layers, 1)])
    return np.unique(np.concatenate([np.linspace(a, b, level + 1) for a, b in zip(lines, lines[1:])]))


def mesh_lines(level):
    """X from 0 to 1 and Y from the bottom of the cold channel to the top of the hot one."""
    if args.layers:
        channel = graded(level)
        both = np.unique(np.concatenate([channel / 2, 1 - channel / 2]))
        plate = both
    else:
        channel = np.linspace(0, 1, 10 * level + 1) ** 1.4
        both = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0, 1, 80 * level + 1))
        plate = np.linspace(0, 1, 4 * level + 1)
    return both, np.concatenate([1 - channel[::-1], pb.Y1 + (pb.Y2 - pb.Y1) * plate[1:], pb.Y2 + channel[1:]])


def solve(level):
    xs, ys = mesh_lines(level)
    nx = len(xs) - 1
    mesh = df.UnitSquareMesh(nx, len(ys) - 1)
    xy = mesh.coordinates()
    xy[:, 0] = xs[np.rint(xy[:, 0] * nx).astype(int)]
    xy[:, 1] = ys[np.rint(xy[:, 1] * (len(ys) - 1)).astype(int)]
    mesh.bounding_box_tree().build(mesh)
    space = df.FunctionSpace(mesh, "P", 2)
    dg0 = df.FunctionSpace(mesh, "DG", 0)
    mid = dg0.tabulate_dof_coordinates()[:, 1]
    c, flow = df.Function(dg0), df.Function(df.FunctionSpace(mesh, "DG", 2))
    c.vector()[:] = np.where((mid > pb.Y1) & (mid < pb.Y2), pb.RATIO, 1.0)
    y = flow.function_space().tabulate_dof_coordinates()[:, 1]
    flow.vector()[:] = np.where(y < pb.Y1, pb.cold_speed(y), np.where(y > pb.Y2, pb.hot_speed(y), 0.0))
    t, w = df.TrialFunction(space), df.TestFunction(space)
    form = (PECLET * flow * t.dx(0) * w + c * (t.dx(1) * w.dx(1) + BETA * t.dx(0) * w.dx(0))) * df.dx
    inlets = [df.DirichletBC(space, 1.0, df.CompiledSubDomain("on_boundary && near(x[0], 0, 1e-14) && x[1] >= y - 1e-14", y=pb.Y2)),
              df.DirichletBC(space, 0.0, df.CompiledSubDomain("on_boundary && near(x[0], 1, 1e-14) && x[1] <= y + 1e-14", y=pb.Y1))]
    answer = df.Function(space)
    df.solve(form == df.Constant(0) * w * df.dx, answer, inlets, solver_parameters={"linear_solver": "mumps"})
    answer.set_allow_extrapolation(True)
    return answer


NODES, WEIGHTS = np.polynomial.legendre.leggauss(20)


def bulk(t, x, hot):
    """Velocity-weighted mean temperature of one channel at X = x."""
    s = (NODES + 1) / 2
    y = (pb.Y2 if hot else 0.0) + s
    return sum(0.5 * w * 6 * a * (1 - a) * t(x, b) for w, a, b in zip(WEIGHTS, s, y))


rows = []
solve(1)                                    # compiles the forms, not timed
for level in args.levels:
    start = time.perf_counter()
    t = solve(level)
    seconds = time.perf_counter() - start
    hot_out, cold_out = bulk(t, 1 - 1e-9, True), bulk(t, 1e-9, False)
    # Local Nusselt number of the hot channel half way: q 2H / (k (T_bulk - T_wall)).
    e = 1e-5
    flux = (t(0.5, pb.Y2 + e) - t(0.5, pb.Y2)) / e
    nusselt = 2 * flux / (bulk(t, 0.5, True) - t(0.5, pb.Y2))
    rows.append({"unknowns": t.function_space().dim(), "effectiveness": 1 - hot_out, "cold_outlet": cold_out,
                 "nusselt_mid": nusselt, "seconds": seconds})
    print("%7d unknowns  effectiveness hot side %.5f  cold side %.5f  Nu(L/2) %.4f  %.2f s"
          % tuple(rows[-1].values()))
book = pb.textbook(args.length)
print("textbook: NTU %.4f  effectiveness %.5f" % (book["ntu"], book["effectiveness"]))

if args.length != pb.L:
    raise SystemExit(0)                     # a check with another length writes no result files
pathlib.Path("results").mkdir(exist_ok=True)
if not args.layers:
    pathlib.Path("results/fem_ordinary.json").write_text(json.dumps(rows, indent=1))
    raise SystemExit(0)
xs = np.linspace(0, 1, 201)
ys = np.concatenate([np.linspace(0, pb.Y1, 31), np.linspace(pb.Y1, pb.Y2, 9)[1:], np.linspace(pb.Y2, pb.Y3, 31)[1:]])
field = np.array([[t(min(max(x, 1e-9), 1 - 1e-9), y) for x in xs] for y in ys])
np.savez_compressed("results/fem.npz", x=xs, y=ys, T=field)
pathlib.Path("results/fem.json").write_text(json.dumps({"textbook": book, "rows": rows}, indent=1))
