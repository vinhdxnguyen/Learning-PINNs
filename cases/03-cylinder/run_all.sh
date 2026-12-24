#!/bin/sh
# OpenFOAM, FEniCS, the PINN and the comparison. Results go to the folder results.
set -e
cd "$(dirname "$0")"
. ./fenics_env.sh
./run_openfoam.sh
python3 mesh_study.py
fenics fenics_cylinder.py
python3 pinn.py
python3 compare.py
