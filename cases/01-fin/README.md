# Cooling fin: classical solution, PINN, inverse PINN and surrogates

T'' = m^2 T on 0..1 with T(0) = 1 and T'(1) = 0. The exact solution is known.

## Set up

Tested on Ubuntu 24.04. All tools are free.

    sudo apt install g++ python3-venv
    python3 -m venv ~/pinn
    . ~/pinn/bin/activate
    pip install torch scipy matplotlib

## Run

    ./run_all.sh

Every script lists its options with `--help`. Results go to the folder `results`.

## Files

- `classical.py`: exact solution, finite differences, linear finite elements
- `pinn.py`: PINN with soft and with built-in boundary conditions
- `inverse.py`: finds m from noisy sensors, with least squares for comparison
- `surrogate.py`: data-only network, parametric PINN and both together
- `pinn_fin.cpp`: the same PINN in plain C++17 without libraries
- `pinn_core.py`: network with exact derivatives, Adam, self-scaled BFGS
- `run_all.sh`: runs everything, about 3 minutes on four cores
