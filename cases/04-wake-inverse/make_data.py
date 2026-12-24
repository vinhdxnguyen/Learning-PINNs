"""Turn the stored OpenFOAM fields into forces, a Strouhal number and training data for the PINN.

The data are velocities at random points and times in a window behind the cylinder,
1 <= x <= 7, -2 <= y <= 2, over the last 12 time units (two shedding periods). The pressure is
stored too, but only to check the result: the PINN never sees it.
"""
import argparse
import json
import pathlib
import re

import numpy as np

from foam_io import Mesh

parser = argparse.ArgumentParser()
parser.add_argument("--case", default="openfoam")
parser.add_argument("--window", type=float, nargs=4, default=[1.0, 7.0, -2.0, 2.0])
parser.add_argument("--duration", type=float, default=12.0)
parser.add_argument("--samples", type=int, default=5000)
parser.add_argument("--nu", type=float, default=0.01)
args = parser.parse_args()

mesh = Mesh(args.case)
times = sorted((d.name for d in pathlib.Path(args.case).iterdir() if re.fullmatch(r"\d+(\.\d+)?", d.name)), key=float)
times = [t for t in times if float(t) >= 100]
force, stored = [], {}
for name in times:
    p, U = mesh.read(name + "/p"), mesh.read(name + "/U")
    a, b = mesh.wall_force(p, U, args.nu, "cylinder")
    force.append([float(name), *(2 * (a + b))])             # coefficients: rho = U = D = 1
    if float(name) >= float(times[-1]) - args.duration - 1e-9:
        stored[float(name)] = (U[:, :2], p)
force = np.array(force)

# Strouhal number from the upward zero crossings of the lift, drag averaged over whole periods.
t, lift = force[:, 0], force[:, 2] - force[:, 2].mean()
k = np.where((lift[:-1] < 0) & (lift[1:] >= 0))[0]
cross = t[k] - lift[k] * (t[k + 1] - t[k]) / (lift[k + 1] - lift[k])
period = (cross[-1] - cross[0]) / (len(cross) - 1)
whole = (t >= cross[0]) & (t < cross[-1])
result = {"cells": int(mesh.cells), "strouhal": 1 / period, "mean_drag": force[whole, 1].mean(),
          "lift_amplitude": 0.5 * np.ptp(force[whole, 2]), "periods_used": len(cross) - 1,
          "seconds": int((pathlib.Path(args.case) / "seconds").read_text())}
print(json.dumps(result, indent=1))

x0, x1, y0, y1 = args.window
inside = np.where((mesh.centres[:, 0] > x0) & (mesh.centres[:, 0] < x1)
                  & (mesh.centres[:, 1] > y0) & (mesh.centres[:, 1] < y1))[0]
rng = np.random.default_rng(0)
stamps = np.array(sorted(stored))
pick_t = rng.choice(len(stamps), args.samples)
weight = mesh.areas[inside] / mesh.areas[inside].sum()       # uniform in space, not in cells
pick_c = inside[rng.choice(len(inside), args.samples, p=weight)]
uv = np.array([stored[stamps[i]][0][c] for i, c in zip(pick_t, pick_c)])
gx, gy = np.meshgrid(np.linspace(x0, x1, 121), np.linspace(y0, y1, 81))
frames = np.linspace(0, len(stamps) - 1, 7).round().astype(int)
truth = np.array([mesh.sampler(np.column_stack([stored[stamps[i]][0], stored[stamps[i]][1]]))(gx, gy) for i in frames])
out = pathlib.Path("data")
out.mkdir(exist_ok=True)
np.savez_compressed(out / "wake.npz", t=stamps[pick_t] - stamps[0], x=mesh.centres[pick_c, 0], y=mesh.centres[pick_c, 1],
                    u=uv[:, 0], v=uv[:, 1], frame_t=stamps[frames] - stamps[0], grid_x=gx[0], grid_y=gy[:, 0],
                    truth=truth.astype(np.float32), duration=args.duration, force=force)
(out / "openfoam.json").write_text(json.dumps(result, indent=1))
