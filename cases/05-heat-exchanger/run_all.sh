#!/bin/sh
# FEniCS, a check on a long channel, the PINN and the comparison. Results go to the folder results.
set -e
cd "$(dirname "$0")"
. ./fenics_env.sh
fenics fenics_exchanger.py
echo "the same on ordinary meshes, which do not resolve the inlet corners"
fenics fenics_exchanger.py --layers 0 --levels 1 2 4 8
echo "check: channel of 1 m, developed flow half way, exact Nu = 140/26 = 5.3846"
fenics fenics_exchanger.py --length 1.0 --levels 4
python3 pinn.py
echo "the same training without the stretched coordinate, for comparison"
python3 pinn.py --stretch 1000 --out results/unstretched
python3 compare.py
