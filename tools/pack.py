"""Copy the shared files into every case, write downloads/*.zip and the file lists for the app.

    python3 tools/pack.py
"""
import json
import pathlib
import shutil
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
CASES = {"fin": "01-fin", "cavity": "02-cavity", "cylinder": "03-cylinder", "wake": "04-wake-inverse", "exchanger": "05-heat-exchanger", "plate": "06-plate-hole"}
SHARED = {"pinn_core.py": CASES.values(), "foam_io.py": ("02-cavity", "03-cylinder", "04-wake-inverse"), "foam_env.sh": ("02-cavity", "03-cylinder", "04-wake-inverse"),
          "mesh_study.py": ("02-cavity", "03-cylinder"), "fenics_env.sh": ("03-cylinder", "05-heat-exchanger", "06-plate-hole")}
FIRST = ("README.md", "run_all.sh", "problem.py")


def size(n):
    return f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{max(1, round(n / 1e3))} kB"


for name, folders in SHARED.items():
    for folder in folders:
        shutil.copyfile(ROOT / "cases" / "common" / name, ROOT / "cases" / folder / name)
(ROOT / "downloads").mkdir(exist_ok=True)
lists = {}
for key, folder in CASES.items():
    base = ROOT / "cases" / folder
    files = sorted((f for f in base.rglob("*") if f.is_file() and not {"results", "__pycache__"} & set(f.relative_to(base).parts)),
                   key=lambda f: (f.name not in FIRST, FIRST.index(f.name) if f.name in FIRST else 0, len(f.relative_to(base).parts), str(f)))
    target = ROOT / "downloads" / f"{folder}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for f in files:
            entry = zipfile.ZipInfo(f"{folder}/{f.relative_to(base).as_posix()}", (2026, 12, 24, 0, 0, 0))
            entry.external_attr = (0o755 if f.suffix == ".sh" else 0o644) << 16
            entry.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(entry, f.read_bytes())
    lists[key] = {"size": size(target.stat().st_size), "list": [[f.relative_to(base).as_posix(), size(f.stat().st_size)] for f in files if f.suffix != ".npz"]}
    print(f"{target.name}: {len(files)} files, {lists[key]['size']}")
path = ROOT / "data" / "results.json"
data = json.loads(path.read_text()) if path.exists() else {}
data["files"] = lists
path.write_text(json.dumps(data, indent=1))
