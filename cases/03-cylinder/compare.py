"""Compare OpenFOAM, FEniCS and the PINN with the published benchmark (DFG 2D-1, Re = 20)."""
import argparse
import json
import pathlib

import matplotlib
import numpy as np

from foam_io import Mesh, last_time

matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--foam", default="openfoam")
parser.add_argument("--pinn", default="results/pinn")
parser.add_argument("--fem", default="results/fem.json")
parser.add_argument("--out", default="results")
args = parser.parse_args()
BENCHMARK = {"drag": 5.57953523384, "lift": 0.010618948146, "drop": 0.11752016697}
D, UM, NU = 0.1, 0.2, 0.001
out = pathlib.Path(args.out)
out.mkdir(exist_ok=True)

mesh = Mesh(args.foam)
time = last_time(args.foam)
U, p = mesh.read(time + "/U"), mesh.read(time + "/p")
force = sum(mesh.wall_force(p, U, NU, "cylinder")) * 2 / (UM ** 2 * D)
# Pressure at the front and rear point of the cylinder: mean of the two wall cells next to it.
centre, _, _, cell = mesh.patch("cylinder")
tap = lambda x: p[cell[np.argsort(np.hypot(centre[:, 0] - x, centre[:, 1] - 0.2))[:2]]].mean()
result = {"benchmark": BENCHMARK,
          "openfoam": {"cells": int(mesh.cells), "drag": force[0], "lift": force[1], "drop": tap(0.15) - tap(0.25)}}
if pathlib.Path(args.fem).exists():
    best = json.loads(pathlib.Path(args.fem).read_text())[-1]
    result["fenics"] = {k: best[k] for k in ("triangles", "unknowns", "drag", "lift", "drop", "seconds")}
summary = json.loads((pathlib.Path(args.pinn) / "summary.json").read_text())
_, _, drag, lift, drop = summary["coefficients"][-1]
result["pinn"] = {"parameters": summary["parameters"], "drag": drag, "lift": lift, "drop": drop * UM ** 2,
                  "seconds": summary["seconds"]}

# Fields on the grid stored by the PINN script, in units of D, U and rho U^2.
field = np.load(pathlib.Path(args.pinn) / "field.npz")
x, y = field["x"], field["y"]
gx, gy = np.meshgrid(x, y)
walls = {"cylinder": 0.0, "walls": 0.0}
foam = np.stack([mesh.sampler(U[:, k] / UM, walls)(gx * D, gy * D) for k in (0, 1)]
                + [mesh.sampler(p / UM ** 2, {"cylinder": None, "walls": None})(gx * D, gy * D)], -1)
steps = sorted((k for k in field.files if k.isdigit()), key=int)
net = field[steps[-1]].astype(float)
inside = np.hypot(gx - 2, gy - 2) < 0.5
foam[inside], net[inside] = np.nan, np.nan
ok = np.isfinite(foam).all(-1) & np.isfinite(net).all(-1)
for k, name in enumerate("uvp"):
    result["l2_" + name] = float(np.linalg.norm((net - foam)[ok][:, k]) / np.linalg.norm(foam[ok][:, k]))
print("%-10s %10s %10s %10s" % ("", "drag", "lift", "drop"))
for name in ("benchmark", "openfoam", "fenics", "pinn"):
    if name in result:
        print("%-10s %10.5f %10.6f %10.6f" % (name, *[result[name][k] for k in ("drag", "lift", "drop")]))
print("relative L2 difference PINN - OpenFOAM: u %.4f  v %.4f  p %.4f" % tuple(result["l2_" + k] for k in "uvp"))
np.savez_compressed(out / "compare.npz", x=x, y=y, foam=foam, pinn=net)
(out / "compare.json").write_text(json.dumps(result, indent=1))

figure, axes = plt.subplots(3, 1, figsize=(10, 6.4), constrained_layout=True)
speed = lambda f: np.hypot(f[..., 0], f[..., 1])
for axis, values, title, limits in ((axes[0], speed(foam), "OpenFOAM: speed / U", (0, 2.1)), (axes[1], speed(net), "PINN: speed / U", (0, 2.1)),
                                    (axes[2], speed(net) - speed(foam), "difference", (-0.02, 0.02))):
    picture = axis.pcolormesh(x, y, values, vmin=limits[0], vmax=limits[1], cmap="magma" if limits[0] == 0 else "coolwarm", shading="gouraud")
    axis.set_aspect("equal")
    axis.set_title(title)
    figure.colorbar(picture, ax=axis)
figure.savefig(out / "compare.png", dpi=130)
