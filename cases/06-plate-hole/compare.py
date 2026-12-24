"""Compare FEniCS, the two PINNs and the series solution for the plate with a hole."""
import json
import pathlib

import matplotlib
import numpy as np

from problem import heywood

matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = pathlib.Path("results")
read = lambda name: json.loads((out / name).read_text())
fem, energy, strong, series = read("fem.json")["rows"][-1], read("pinn_energy/summary.json"), read("pinn_strong/summary.json"), read("series.json")[-1]
a = np.load(out / "fem.npz")
result = {"series": series["peak"], "heywood": heywood(), "fem": fem}
print("%-24s %10s %12s %12s" % ("", "peak / S", "extension", "seconds"))
print("%-24s %10.4f" % ("series solution", series["peak"]))
print("%-24s %10.4f" % ("Heywood's fit", heywood()))
print("%-24s %10.4f %12.5f %12.2f" % ("FEniCS", fem["peak"], fem["extension"], fem["seconds"]))
fields = {}
for name, summary in (("energy", energy), ("strong", strong)):
    b = np.load(out / ("pinn_" + name) / "field.npz")
    fields[name] = b["values"]
    error = [float(np.linalg.norm((b["values"] - a["values"])[..., k]) / np.linalg.norm(a["values"][..., k])) for k in range(5)]
    result[name] = {k: summary[k] for k in ("peak", "extension", "seconds", "parameters")} | {"l2": dict(zip(("u", "v", "sxx", "syy", "sxy"), error))}
    print("%-24s %10.4f %12.5f %12.0f" % ("PINN, " + name + " form", summary["peak"], summary["extension"], summary["seconds"]))
    print("    relative L2 difference to FEniCS: u %.4f  v %.4f  sxx %.4f  syy %.4f  sxy %.4f" % tuple(error))
(out / "compare.json").write_text(json.dumps(result, indent=1))

figure, axes = plt.subplots(3, 1, figsize=(8, 8), constrained_layout=True)
for axis, values, title in ((axes[0], a["values"], "FEniCS: stress xx / S"), (axes[1], fields["energy"], "PINN, energy form"), (axes[2], fields["strong"], "PINN, strong form")):
    picture = axis.pcolormesh(a["x"], a["y"], values[..., 2], vmin=-0.5, vmax=4.5, cmap="magma", shading="gouraud")
    axis.set_aspect("equal")
    axis.set_title(title)
    figure.colorbar(picture, ax=axis)
figure.savefig(out / "compare.png", dpi=130)
