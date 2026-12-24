#!/bin/sh
# OpenFOAM, then the PINN, then the comparison. Results go to the folder results.
set -e
cd "$(dirname "$0")"
./run_openfoam.sh
python3 mesh_study.py
python3 pinn.py
python3 compare.py
