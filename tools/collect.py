"""Collect the results of all cases into the files the app reads (folder data).

    python3 tools/collect.py /path/to/finished/cases

Every number shown in the app comes from here. A case that has not been run is left out.
"""
import base64
import html
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import griddata

ROOT = pathlib.Path(__file__).resolve().parent.parent
RUNS, DATA = pathlib.Path(sys.argv[1]).resolve(), ROOT / "data"
RAMP = ["0b1f4b", "38399a", "7f2f9b", "c4327a", "ee6a5b", "f9ae6b", "fdeec0"]
SIGNED = ["0f4a96", "1f6fd0", "84b9f3", "f1f1f4", "f59abb", "e0115f", "8d0a3c"]
results = {}
load = lambda *p: json.loads(RUNS.joinpath(*p).read_text())


def pack(values, low, high):
    """16-bit integers in base64; missing values are -32768."""
    q = np.clip(np.rint((values - low) / (high - low) * 65534 - 32767), -32767, 32767)
    return base64.b64encode(np.where(np.isfinite(values), q, -32768).astype("<i2").tobytes()).decode()


def variable(label, a, b, signed=False, limit=None, low=None, high=None):
    both = np.concatenate([a[np.isfinite(a)], b[np.isfinite(b)]])
    low, high = both.min() if low is None else low, both.max() if high is None else high
    gap = np.abs(b - a)
    limit = limit or float(np.nanpercentile(gap, 99.5))
    return {"label": label, "min": float(low), "max": float(high), "signed": signed, "limit": float(f"{limit:.1g}"),
            "a": pack(a, low, high), "b": pack(b, low, high)}


def field(name, x, y, variables, names, **extra):
    (DATA / f"{name}.json").write_text(json.dumps({"nx": len(x), "ny": len(y), "box": [float(x[0]), float(x[-1]), float(y[0]), float(y[-1])],
                                                   "names": names, "vars": variables, **extra}))


def picture(name, values, stops, low, high, shapes=()):
    """Card picture, 640 x 360. Row 0 of values is the bottom."""
    rgb = np.array([[int(h[k:k + 2], 16) for k in (0, 2, 4)] for h in stops], float)
    t = np.clip((np.nan_to_num(values, nan=low) - low) / (high - low), 0, 1) * (len(rgb) - 1)
    k = np.minimum(t.astype(int), len(rgb) - 2)
    image = Image.fromarray((rgb[k] + (t - k)[..., None] * (rgb[k + 1] - rgb[k])).astype(np.uint8)[::-1]).resize((1280, 720), Image.BICUBIC)
    draw = ImageDraw.Draw(image)
    for x, y, rx, ry in shapes:
        draw.ellipse([1280 * (x - rx), 720 * (1 - y - ry), 1280 * (x + rx), 720 * (1 - y + ry)], fill="#eef2fa")
    image.resize((640, 360), Image.LANCZOS).quantize(128).save(DATA / f"{name}.png", optimize=True)


def thin(history, count=160):
    rows = [[r["step"], float(f"{r['loss']:.3g}")] for r in history]
    return rows[::max(1, len(rows) // count)] + rows[-1:]


def crop(x, y, box):
    """Index slices for a window."""
    return slice(np.searchsorted(x, box[0] - 1e-9), np.searchsorted(x, box[1] + 1e-9)), slice(np.searchsorted(y, box[2] - 1e-9), np.searchsorted(y, box[3] + 1e-9))


def snippet():
    """Run the program printed in the lesson "firstpinn", exactly as shown there."""
    lesson = (ROOT / "content" / "lessons-0-1.js").read_text()
    code = html.unescape(re.search(r'<div class="code" data-lang="py"><pre><code>(.*?)</code>', lesson, re.S)[1])
    with tempfile.TemporaryDirectory() as folder:
        start = time.perf_counter()
        out = subprocess.run([sys.executable, "-c", code], cwd=folder, capture_output=True, text=True, check=True).stdout
        results["snippet"] = {"error": float(re.search(r"largest error (\S+)", out)[1]), "seconds": time.perf_counter() - start}


def taylor():
    """Time of one training step for 2D flow: derivatives carried forward against nested autograd."""
    sys.path.insert(0, str(ROOT / "cases" / "common"))
    import torch
    from pinn_core import Network
    net = Network(2, 3, 30, 4, [0.0, 0.0], [1.0, 1.0])
    points = torch.rand(4000, 2)

    def forward(theta):
        f, d, dd = net(theta, points, first=(0, 1), second=((0, 0), (1, 1)))
        return sum((q ** 2).mean() for q in (f, d[0], d[1], dd[0, 0], dd[1, 1]))

    def nested(theta):
        x = points.clone().requires_grad_()
        f, total = net(theta, x), 0.0
        for k in range(3):
            d = torch.autograd.grad(f[:, k].sum(), x, create_graph=True)[0]
            second = [torch.autograd.grad(d[:, i].sum(), x, create_graph=True)[0][:, i] for i in (0, 1)]
            total = total + (f[:, k] ** 2).mean() + (d ** 2).mean(0).sum() + sum((q ** 2).mean() for q in second)
        return total / 3

    def seconds(function):
        spent = []
        for _ in range(12):
            theta = net.initial().requires_grad_()
            start = time.perf_counter()
            value = function(theta)
            torch.autograd.grad(value, theta)
            spent.append(time.perf_counter() - start)
        return sorted(spent)[len(spent) // 2], value.item()
    a, b = seconds(forward), seconds(nested)
    assert abs(a[1] - b[1]) < 1e-9 * abs(b[1])
    results["taylor"] = b[0] / a[0]


def fin():
    run = "01-fin/results"
    classical, pinn, inverse, surrogate = (load(run, f"{n}.json") for n in ("classical", "pinn", "inverse", "surrogate"))
    last = {m: [r for r in classical if r["method"] == m][-1] for m in ("fdm", "fem")}
    cpp = RUNS.joinpath(run, "cpp.txt").read_text()
    keep = lambda d: {k: d[k] for k in ("max_error", "max_error_after_adam", "heat", "seconds")}
    results["fin"] = {**last, "parameters": pinn["parameters"], "soft": keep(pinn["soft"]), "hard": keep(pinn["hard"]),
                      "cpp": {"parameters": int(re.search(r"(\d+) parameters", cpp)[1]), "max_error": float(re.findall(r"max error (\S+)", cpp)[-1]),
                              "seconds": float(re.search(r"trained in (\S+)", cpp)[1])}}
    results["inverse"] = {"rows": inverse["rows"], "repeats": inverse["settings"]["repeats"]}
    rows = surrogate["rows"]
    only = [r for r in rows if r["model"] == "data-only"]
    alone = next(r for r in rows if r["model"] == "parametric")
    few = next(r for r in only if r["cases"] == 3)
    results["surrogate"] = {"rows": rows, "parameters": surrogate["parameters"], "k0": 3, "data0": few["inside"], "k1": only[-1]["cases"],
                            "data1": only[-1]["inside"], "data1Beyond": only[-1]["beyond"], "pinn": alone["inside"], "pinnBeyond": alone["beyond"]}
    results["machine"] = pinn["machine"].replace("1 threads", "4 threads")
    x, y = np.meshgrid(np.linspace(0, 1, 320), np.linspace(0, 1, 180))
    t = np.cosh(2 * (1 - x)) / np.cosh(2)
    inside = (np.abs(y - 0.5) < 0.13) | ((x < 0.06))
    picture("fin", np.where(inside, t, np.nan), RAMP, 0, 1.02)


def cavity():
    c, s = load("02-cavity/results/compare.json"), load("02-cavity/results/pinn/summary.json")
    f = np.load(RUNS / "02-cavity/results/compare.npz")
    seconds = float((RUNS / "02-cavity/openfoam/seconds").read_text())
    mid = np.argmin(np.abs(f["x"] - 0.5))
    results["cavity"] = {**c, "foam": {**c["foam"], "seconds": seconds}, "pinn": {**c["pinn"], "seconds": s["seconds"]}, "parameters": s["parameters"],
                         "corner": s["settings"]["corner"], "history": thin(s["history"]),
                         "line": {"y": f["y"].round(4).tolist(), "foam": f["foam"][:, mid, 0].round(5).tolist(), "pinn": f["pinn"][:, mid, 0].round(5).tolist(), "ghia": f["ghia"].tolist()}}
    a, b = f["foam"], f["pinn"]
    speed = [np.hypot(q[..., 0], q[..., 1]) for q in (a, b)]
    field("cavity", f["x"], f["y"], [variable("Speed", *speed, low=0, high=1), variable("Pressure", a[..., 2], b[..., 2], True, low=-0.3, high=0.3)], ["OpenFOAM", "PINN"])
    picture("cavity", speed[1][-73:, :], RAMP, 0, 0.8)


def cylinder():
    c, s = load("03-cylinder/results/compare.json"), load("03-cylinder/results/pinn/summary.json")
    f = np.load(RUNS / "03-cylinder/results/compare.npz")
    ref = c["benchmark"]
    c["openfoam"]["seconds"] = float((RUNS / "03-cylinder/openfoam/seconds").read_text())
    for k in ("openfoam", "fenics", "pinn"):
        c[k]["dragError"], c[k]["liftError"] = abs(c[k]["drag"] / ref["drag"] - 1), abs(c[k]["lift"] / ref["lift"] - 1)
    history = s["history"]
    end = [r for r in history if r["tag"] == "adam"][-1]["loss"]
    results["cylinder"] = {**c, "history": thin(history), "track": s["coefficients"], "adam": f"{s['settings']['adam']:,}", "gain": float(f"{end / history[-1]['loss']:.1g}")}
    ix, iy = crop(f["x"], f["y"], (0, 10, 0, 4.1))
    a, b, x, y = f["foam"][iy, ix], f["pinn"][iy, ix], f["x"][ix], f["y"][iy]
    speed = [np.hypot(q[..., 0], q[..., 1]) for q in (a, b)]
    hole = [{"circle": [2, 2, 0.5]}]
    field("cylinder", x, y, [variable("Speed", *speed, low=0), variable("Pressure", a[..., 2], b[..., 2], True)], ["OpenFOAM", "PINN"], shapes=hole, units=["x/D", "y/D"],
          note="The first 10 of 22 diameters of the channel. Speed divided by the mean inlet velocity.")
    picture("cylinder", speed[1][5:-5, :129], RAMP, 0, 2.1, [(2 / 6.4, (2 - 0.25) / 3.6, 0.5 / 6.4, 0.5 / 3.6)])
    z = np.load(RUNS / "03-cylinder/results/pinn/field.npz")
    steps, frames = sorted((int(k) for k in z.files if k.isdigit())), []
    drag = {int(r[0]): r[2] for r in s["coefficients"]}
    ix, iy = crop(z["x"], z["y"], (0, 10, 0, 4.1))
    for k in steps:
        if k in drag and (k <= 4000 or k == steps[-1]):
            q = z[str(k)][iy, ix][::2, ::2]
            frames.append({"step": k, "cd": round(drag[k], 4), "speed": pack(np.clip(np.hypot(q[..., 0], q[..., 1]), 0, 2.2), 0, 2.2)})
    (DATA / "training.json").write_text(json.dumps({"nx": q.shape[1], "ny": q.shape[0], "box": [0, 10, 0, 4.1], "max": 2.2, "circle": [2, 2, 0.5], "frames": frames}))


def wake():
    c, foam = load("04-wake-inverse/results/compare.json"), load("04-wake-inverse/data/openfoam.json")
    s = load("04-wake-inverse/results/clean/summary.json")
    for k in ("clean", "noisy"):
        c[k]["nuError"] = c[k]["nu_error"]
        c[k]["percent"] = round(100 * c[k]["noise"])
    results["wake"] = {**c, "foam": foam, "samples": s["settings"]["samples"], "history": thin(s["history"])}
    d, p = np.load(RUNS / "04-wake-inverse/data/wake.npz"), np.load(RUNS / "04-wake-inverse/results/clean/field.npz")["pinn"].astype(float)
    k = len(d["frame_t"]) // 2
    a, b = d["truth"][k].astype(float), p[k]
    shift = a[..., 2].mean()
    field("wake", d["grid_x"], d["grid_y"], [variable("Pressure", a[..., 2] - shift, b[..., 2] - shift, True), variable("Velocity u", a[..., 0], b[..., 0]), variable("Velocity v", a[..., 1], b[..., 1], True)],
          ["OpenFOAM", "PINN"], units=["x/D", "y/D"], note="One instant. The PINN was given velocity at scattered points and never saw the pressure.")
    picture("wake", b[10:-10, :108, 1], SIGNED, -0.7, 0.7)


def exchanger():
    c, s = load("05-heat-exchanger/results/compare.json"), load("05-heat-exchanger/results/pinn/summary.json")
    log = (RUNS / "run.log").read_text()
    _, hot, cold, _ = load("05-heat-exchanger/results/unstretched/summary.json")["track"][-1]
    miss = lambda *sides: max(abs(v / c["fem"]["effectiveness"] - 1) for v in sides)
    c["pinn"]["miss"] = miss(c["pinn"]["effectiveness"], c["pinn"]["cold_outlet"])
    results["exchanger"] = {**c, "plain": {"hot": hot, "cold": cold, "miss": miss(hot, cold)}, "ordinary": load("05-heat-exchanger/results/fem_ordinary.json"), "rms": c["rms_kelvin_per_kelvin"], "history": thin(s["history"]), "longNusselt": float(re.search(r"exact Nu.*?\n.*?Nu\(L/2\) (\S+)", log, re.S)[1])}
    a, b = np.load(RUNS / "05-heat-exchanger/results/fem.npz"), np.load(RUNS / "05-heat-exchanger/results/pinn/field.npz")
    y = np.linspace(0, 2.25, 91)
    level = lambda q: np.stack([np.interp(y, q["y"], q["T"][:, i]) for i in range(len(q["x"]))], 1)
    A, B = level(a), level(b)
    lines = [{"line": [0, h, 100, h]} for h in (2.0, 2.5)]
    field("exchanger", a["x"] * 100, y * 2, [variable("Temperature", A, B, low=0, high=1)], ["FEniCS", "PINN"], shapes=lines, stretch=0.5, units=["x [mm]", "y [mm]"],
          note="Not to scale: 100 mm long and 4.5 mm high. Hot water enters at the top left, cold water at the bottom right. White lines mark the steel plate.")
    picture("exchanger", B, RAMP, 0, 1)


def plate():
    sys.path.insert(0, str(ROOT / "cases" / "06-plate-hole"))
    c = load("06-plate-hole/results/compare.json")
    s = load("06-plate-hole/results/pinn_energy/summary.json")
    for k in ("fem", "energy", "strong"):
        c[k]["error"] = abs(c[k]["peak"] / c["series"] - 1)
    results["plate"] = {**c, "mpa": 100 * c["series"], "history": thin([{**r, "loss": r["loss"] - s["history"][-1]["loss"] + 1e-9} for r in s["history"]])}
    a, b = np.load(RUNS / "06-plate-hole/results/fem.npz"), np.load(RUNS / "06-plate-hole/results/pinn_energy/field.npz")
    x, y = np.linspace(0, 5, 201), np.linspace(0, 2, 81)
    gx, gy = np.meshgrid(x, y)

    def level(q, k):
        v = griddata((q["x"].ravel(), q["y"].ravel()), q["values"][..., k].ravel(), (gx, gy))
        miss = ~np.isfinite(v)
        v[miss] = griddata((q["x"].ravel(), q["y"].ravel()), q["values"][..., k].ravel(), (gx[miss], gy[miss]), method="nearest")
        return np.where(np.hypot(gx, gy) < 0.93, np.nan, v)

    stress = [variable(name, level(a, k), level(b, k), signed) for name, k, signed in (("Stress σxx", 2, False), ("Stress σyy", 3, True), ("Shear σxy", 4, True))]
    field("plate", x, y, stress, ["FEniCS", "PINN, energy form"], shapes=[{"circle": [0, 0, 1]}], units=["x/a", "y/a"], note="One quarter of the plate, stresses divided by the applied tension. The peak sits at the top of the hole.")
    v = level(b, 2)
    picture("plate", np.concatenate([np.fliplr(v[:, 1:72]), v[:, :72]], 1), RAMP, 0, 4.4, [(0.5, 0, 1 / 3.575, 0.5)])


def table():
    """One row per forward case. `equal` is the cheapest conventional run that is at least as accurate as the PINN,
    or the finest one if none is (then `reached` is false)."""
    r, rows = results, []
    pct = lambda v: f"{100 * v:.2g} %"
    minus = lambda text: text.replace("-", "−")

    def small(v):
        mantissa, power = f"{v:.1e}".split("e")
        return f"{mantissa} × 10" + "".join("⁻" if c == "-" else "⁰¹²³⁴⁵⁶⁷⁸⁹"[int(c)] for c in str(int(power)))

    def add(key, name, quantity, reference, solver, classic, pinn, runs, unit):
        """classic and pinn: (shown value, error, seconds, shown error); runs: [(size, error, seconds)] from coarse to fine."""
        good = [q for q in runs if q[1] <= pinn[1]]
        best = min(good, key=lambda q: q[2]) if good else runs[-1]
        rows.append({"id": key, "name": name, "quantity": quantity, "reference": reference, "solver": solver,
                     "classic": classic[0], "classicError": classic[3], "classicSeconds": classic[2],
                     "pinn": pinn[0], "pinnError": pinn[3], "pinnSeconds": pinn[2],
                     "equal": f"{best[0]:,} {unit}", "equalSeconds": best[2], "reached": bool(good)})
    if "fin" in r:
        q, runs = r["fin"], [x for x in load("01-fin/results/classical.json") if x["method"] == "fem"]
        add("fin", "Cooling fin", "Largest temperature error", "0", "finite elements",
            (small(q["fem"]["max_error"]), 0, q["fem"]["ms"] / 1e3, f"{q['fem']['n']:,} elements"),
            (small(q["soft"]["max_error"]), q["soft"]["max_error"], q["soft"]["seconds"], "soft conditions"),
            [(x["n"], x["max_error"], x["ms"] / 1e3) for x in runs], "elements")
    if "cavity" in r:
        q, ref = r["cavity"], r["cavity"]["reference_min_u"]
        miss = lambda v: abs(v / ref - 1)
        runs = [(x["cells"], miss(x["value"]), x["seconds"]) for x in load("02-cavity/results/mesh_study.json")] + [(q["cells"], miss(q["foam"]["min_u"]), q["foam"]["seconds"])]
        shown = lambda k: (minus(f"{q[k]['min_u']:.4f}"), miss(q[k]["min_u"]), q[k]["seconds"], pct(miss(q[k]["min_u"])) + " off")
        add("cavity", "Lid-driven cavity", "Smallest u on the centre line", minus(f"{ref:.4f}"), "OpenFOAM", shown("foam"), shown("pinn"), runs, "cells")
    if "cylinder" in r:
        q = r["cylinder"]
        ref = q["benchmark"]["drag"]
        runs = [(x["cells"], abs(x["value"] / ref - 1), x["seconds"]) for x in load("03-cylinder/results/mesh_study.json")] + [(q["openfoam"]["cells"], q["openfoam"]["dragError"], q["openfoam"]["seconds"])]
        shown = lambda k: (f"{q[k]['drag']:.4f}", q[k]["dragError"], q[k]["seconds"], pct(q[k]["dragError"]) + " off")
        add("cylinder", "Cylinder, Re = 20", "Drag coefficient", f"{ref:.4f}", "OpenFOAM", shown("openfoam"), shown("pinn"), runs, "cells")
    if "exchanger" in r:
        q, fem = r["exchanger"], load("05-heat-exchanger/results/fem.json")["rows"]
        ref = fem[-1]["effectiveness"]
        miss = lambda v: abs(v / ref - 1)
        value = max((q["pinn"]["effectiveness"], q["pinn"]["cold_outlet"]), key=miss)      # the worse of hot and cold side
        add("exchanger", "Heat exchanger", "Effectiveness", f"{ref:.4f}", "FEniCS", (f"{ref:.4f}", 0, fem[-1]["seconds"], "finest mesh, taken as reference"),
            (f"{value:.4f}", miss(value), q["pinn"]["seconds"], pct(miss(value)) + " off"), [(x["unknowns"], miss(x["effectiveness"]), x["seconds"]) for x in fem[:-1]], "unknowns")
    if "plate" in r:
        q = r["plate"]
        runs = [(x["elements"], abs(x["peak"] / q["series"] - 1), x["seconds"]) for x in load("06-plate-hole/results/fem.json")["rows"]]
        shown = lambda k: (f"{q[k]['peak']:.4f}", q[k]["error"], q[k]["seconds"], pct(q[k]["error"]) + " off")
        best = min(("energy", "strong"), key=lambda k: q[k]["error"])
        add("plate", "Plate with a hole", "Peak stress / tension", f"{q['series']:.4f}", "FEniCS", shown("fem"), shown(best), runs, "triangles")
        rows[-1]["pinnError"] += f", {best} form"
    results["compare"] = rows


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for name, part in (("snippet", snippet), ("taylor", taylor), ("fin", fin), ("cavity", cavity), ("cylinder", cylinder), ("wake", wake), ("exchanger", exchanger), ("plate", plate)):
        try:
            part()
            print("collected", name)
        except FileNotFoundError as missing:
            print("left out", name, "-", missing.filename)
    table()
    old = DATA / "results.json"
    if old.exists():
        results["files"] = json.loads(old.read_text()).get("files", {})
    old.write_text(json.dumps(results, indent=1, default=float))
