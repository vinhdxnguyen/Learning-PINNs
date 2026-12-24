"""Summary and pictures of the inverse problem: viscosity found, pressure recovered."""
import json
import pathlib

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TRUE = 0.01
data = np.load("data/wake.npz")
out, result, last = pathlib.Path("results"), {}, len(data["frame_t"]) // 2
for name in ("clean", "noisy"):
    summary = json.loads((out / name / "summary.json").read_text())
    _, nu, eu, ev, ep = summary["track"][-1]
    result[name] = {"noise": summary["settings"]["noise"], "nu": nu, "nu_error": abs(nu - TRUE) / TRUE, "u": eu, "v": ev, "p": ep,
                    "seconds": summary["seconds"], "parameters": summary["parameters"]}
    print("%s data: nu %.6f (error %.2f %%), relative errors u %.4f  v %.4f  p %.4f" % (name, nu, 100 * abs(nu - TRUE) / TRUE, eu, ev, ep))
(out / "compare.json").write_text(json.dumps(result, indent=1))

pinn = np.load(out / "clean" / "field.npz")["pinn"][last]
truth = data["truth"][last]
shift = truth[..., 2].mean()
figure, axes = plt.subplots(2, 2, figsize=(10, 6.4), constrained_layout=True)
for axis, values, title, limit in ((axes[0, 0], truth[..., 2] - shift, "OpenFOAM: pressure", 0.35), (axes[0, 1], pinn[..., 2] - shift, "PINN: pressure, never measured", 0.35),
                                   (axes[1, 0], pinn[..., 1], "PINN: cross velocity v", 0.7), (axes[1, 1], pinn[..., 2] - truth[..., 2], "pressure difference", 0.05)):
    picture = axis.pcolormesh(data["grid_x"], data["grid_y"], values, vmin=-limit, vmax=limit, cmap="coolwarm", shading="gouraud")
    axis.set_aspect("equal")
    axis.set_title(title)
    figure.colorbar(picture, ax=axis)
figure.savefig(out / "compare.png", dpi=130)
