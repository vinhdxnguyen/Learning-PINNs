# Plate with a hole in tension: FEniCS and two PINNs

Stress concentration for d/W = 0.5 in plane stress. Checked against a series solution.

## Set up

Tested on Ubuntu 24.04. All tools are free.

    sudo apt install python3-dolfin python3-venv
    python3 -m venv ~/pinn
    . ~/pinn/bin/activate
    pip install torch scipy matplotlib

The scripts use legacy FEniCS (`dolfin` 2019.x), the version in the Ubuntu packages. They do not run
on FEniCSx (`dolfinx`), which has a different interface. `run_all.sh` uses the FEniCS of the system Python and the PyTorch
of the environment above. Keep them apart: new versions of numpy and sympy break legacy FEniCS.
If yours is somewhere else: `FENICS_PYTHON=/path/to/python3 ./run_all.sh`.

## Run

    ./run_all.sh

Every script lists its options with `--help`. Results go to the folder `results`.

## Files

- `problem.py`: geometry and material
- `series.py`: semi-analytical peak stress from Airy functions
- `fenics_plate.py`: quadratic finite elements on four meshes
- `pinn_energy.py`: PINN in energy form (deep energy method)
- `pinn_strong.py`: PINN in strong form with displacements and stresses
- `compare.py`: table and picture
- `fenics_env.sh`: finds FEniCS
- `pinn_core.py`: network with exact derivatives, Adam, self-scaled BFGS
- `run_all.sh`: runs everything, about 3 minutes on four cores
