"""Run the OpenFOAM case on coarser meshes: what does the solver need for the accuracy of the PINN?

    python3 mesh_study.py            cells per side divided by 4 and by 2

Works on copies in results/mesh_*; the numbers behind the names n... in blockMeshDict are scaled.
"""
import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import time

from foam_io import Mesh, last_time
from quantity import quantity

parser = argparse.ArgumentParser()
parser.add_argument("--divide", type=int, nargs="+", default=[4, 2])
args = parser.parse_args()
if "WM_PROJECT_DIR" not in os.environ and pathlib.Path("/usr/share/openfoam/etc").exists():
    os.environ["WM_PROJECT_DIR"] = "/usr/share/openfoam"

rows = []
for divide in args.divide:
    case = pathlib.Path("results") / f"mesh_{divide}"
    shutil.rmtree(case, ignore_errors=True)
    case.mkdir(parents=True)
    for part in ("0", "constant", "system"):
        shutil.copytree(pathlib.Path("openfoam") / part, case / part, ignore=shutil.ignore_patterns("polyMesh"))
    file = case / "system" / "blockMeshDict"
    file.write_text(re.sub(r"^(n\w*\s+)(\d+);", lambda m: f"{m[1]}{max(2, round(int(m[2]) / divide))};", file.read_text(), flags=re.M))
    with open(case / "log", "w") as log:
        subprocess.run(["blockMesh"], cwd=case, stdout=log, stderr=log, check=True)
        start = time.perf_counter()
        subprocess.run(["simpleFoam"], cwd=case, stdout=log, stderr=log, check=True)
        seconds = time.perf_counter() - start
    mesh, name = Mesh(case), last_time(case)
    rows.append({"cells": int(mesh.cells), "seconds": seconds, "value": quantity(mesh, mesh.read(name + "/U"), mesh.read(name + "/p"))})
    print("%6d cells  %6.1f s  %.5f" % tuple(rows[-1].values()), flush=True)
pathlib.Path("results/mesh_study.json").write_text(json.dumps(rows, indent=1))
