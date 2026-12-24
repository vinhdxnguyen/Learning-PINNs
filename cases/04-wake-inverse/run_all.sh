#!/bin/sh
# Trains on the stored samples in data/wake.npz, once with clean and once with noisy velocities.
# To make the samples yourself, run ./run_openfoam.sh first.
set -e
cd "$(dirname "$0")"
python3 pinn.py --out results/clean
python3 pinn.py --noise 0.05 --out results/noisy
python3 compare.py
