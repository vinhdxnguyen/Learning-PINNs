#!/bin/sh
# Series solution, FEniCS, both PINNs and the comparison. Results go to the folder results.
set -e
cd "$(dirname "$0")"
. ./fenics_env.sh
python3 series.py
fenics fenics_plate.py
python3 pinn_energy.py
python3 pinn_strong.py
python3 compare.py
