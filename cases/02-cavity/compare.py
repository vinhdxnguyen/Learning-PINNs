"""Compare OpenFOAM, the PINN and published values for the cavity at Re = 100.

Smallest u on the vertical centre line: -0.2140417 on a 1024 x 1024 grid (Marchi, Suero and
Araki, 2009), -0.21090 in the well-known table of Ghia, Ghia and Shin (1982).
"""
import argparse
import json
import pathlib

import numpy as np

from foam_io import Mesh, last_time

parser = argparse.ArgumentParser()
parser.add_argument("--foam", default="openfoam")
parser.add_argument("--pinn", default="results/pinn")
parser.add_argument("--out", default="results")
args = parser.parse_args()

# u on the vertical centre line x = 0.5, Re = 100, table I of Ghia et al.
GHIA = np.array([[0.9766, 0.84123], [0.9688, 0.78871], [0.9609, 0.73722], [0.9531, 0.68717], [0.8516, 0.23151],
                 [0.7344, 0.00332], [0.6172, -0.13641], [0.5000, -0.20581], [0.4531, -0.21090], [0.2813, -0.15662],
                 [0.1719, -0.10150], [0.1016, -0.06434], [0.0703, -0.04775], [0.0625, -0.04192], [0.0547, -0.03717]])

mesh = Mesh(args.foam)
time = last_time(args.foam)
U, p = mesh.read(time + "/U")[:, :2], mesh.read(time + "/p")
pinn = np.load(pathlib.Path(args.pinn) / "field.npz")
x, y = pinn["x"], pinn["y"]
gx, gy = np.meshgrid(x, y)
foam = np.stack([mesh.sampler(U[:, k], {"lid": 1.0 - k, "walls": 0.0})(gx, gy) for k in (0, 1)]
                + [mesh.sampler(p, {"lid": None, "walls": None})(gx, gy)], -1)
net = np.stack([pinn["u"], pinn["v"], pinn["p"]], -1)
# The pressure is known up to a constant. Compare it away from the singular lid corners.
clear = np.minimum(np.hypot(gx, 1 - gy), np.hypot(1 - gx, 1 - gy)) > 0.1
clear &= np.isfinite(foam).all(-1)
foam[..., 2] -= foam[clear][:, 2].mean()
net[..., 2] -= net[clear][:, 2].mean()

middle = np.argmin(np.abs(x - 0.5))
line = {"foam": foam[:, middle, 0], "pinn": net[:, middle, 0]}
result = {"cells": int(mesh.cells), "reference_min_u": -0.2140417, "ghia_min_u": GHIA[:, 1].min()}
for name, u in line.items():
    at = np.interp(GHIA[:, 0], y, u)
    result[name] = {"min_u": float(u.min()), "largest_gap_to_ghia": float(np.abs(at - GHIA[:, 1]).max()),
                    "rms_gap_to_ghia": float(np.sqrt(np.mean((at - GHIA[:, 1]) ** 2)))}
for k, name in enumerate("uvp"):
    result["l2_" + name] = float(np.linalg.norm((net - foam)[clear][:, k]) / np.linalg.norm(foam[clear][:, k]))
out = pathlib.Path(args.out)
out.mkdir(exist_ok=True)
np.savez_compressed(out / "compare.npz", x=x, y=y, foam=foam, pinn=net, ghia=GHIA)
(out / "compare.json").write_text(json.dumps(result, indent=1))
print(json.dumps(result, indent=1))
