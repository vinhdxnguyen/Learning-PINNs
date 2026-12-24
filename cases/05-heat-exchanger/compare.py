"""Compare the finite element solution, the PINN and the textbook formula for the heat exchanger."""
import json
import pathlib

import matplotlib
import numpy as np

import problem as pb

matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = pathlib.Path("results")
fem, pinn = json.loads((out / "fem.json").read_text()), json.loads((out / "pinn" / "summary.json").read_text())
a, b = np.load(out / "fem.npz"), np.load(out / "pinn" / "field.npz")
best, last, book = fem["rows"][-1], pinn["track"][-1], pb.textbook()
gap = b["T"] - a["T"]
result = {"textbook": book, "fem": best, "pinn": {"effectiveness": last[1], "cold_outlet": last[2], "nusselt_mid": last[3],
          "parameters": pinn["parameters"], "seconds": pinn["seconds"]},
          "l2": float(np.linalg.norm(gap) / np.linalg.norm(a["T"])), "rms_kelvin_per_kelvin": float(np.sqrt(np.mean(gap ** 2))),
          "largest_gap": float(np.abs(gap).max())}
print("%-34s %12s %12s" % ("", "effectiveness", "Nu at L/2"))
print("%-34s %12.4f %12.3f" % ("textbook, fully developed flow", book["effectiveness"], 140 / 26))
print("%-34s %12.4f %12.3f" % ("FEniCS", best["effectiveness"], best["nusselt_mid"]))
print("%-34s %12.4f %12.3f" % ("PINN", last[1], last[3]))
print("root-mean-square difference PINN - FEniCS: %.4f of the inlet temperature difference" % result["rms_kelvin_per_kelvin"])
(out / "compare.json").write_text(json.dumps(result, indent=1))

figure, axes = plt.subplots(3, 1, figsize=(10, 6.4), constrained_layout=True)
for axis, values, title, limits in ((axes[0], a["T"], "FEniCS: temperature", (0, 1)), (axes[1], b["T"], "PINN: temperature", (0, 1)),
                                    (axes[2], gap, "difference", (-0.02, 0.02))):
    picture = axis.pcolormesh(a["x"] * pb.L * 1e3, a["y"] * pb.H * 1e3, values, vmin=limits[0], vmax=limits[1],
                              cmap="magma" if limits[0] == 0 else "coolwarm", shading="gouraud")
    axis.set_title(title)
    axis.set_ylabel("y [mm]")
    figure.colorbar(picture, ax=axis)
axes[2].set_xlabel("x [mm]")
figure.savefig(out / "compare.png", dpi=130)
