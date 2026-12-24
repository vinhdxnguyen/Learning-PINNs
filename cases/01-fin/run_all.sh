#!/bin/sh
# Conventional solutions, PINN, inverse problem, surrogate comparison and the C++ program.
set -e
cd "$(dirname "$0")"
python3 classical.py
python3 pinn.py
python3 inverse.py
python3 surrogate.py
g++ -O3 -march=native -std=c++17 pinn_fin.cpp -o pinn_fin
./pinn_fin | tee results/cpp.txt
