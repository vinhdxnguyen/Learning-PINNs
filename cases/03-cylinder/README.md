# Flow past a cylinder at Re = 20: OpenFOAM, FEniCS and PINN

DFG benchmark 2D-1. Reference values: drag 5.57953523384, lift 0.010618948146, pressure drop 0.11752016697.

## Set up

Tested on Ubuntu 24.04. All tools are free.

    sudo apt install openfoam python3-dolfin python3-venv
    python3 -m venv ~/pinn
    . ~/pinn/bin/activate
    pip install torch scipy matplotlib

Tested with OpenFOAM 1912 from the Ubuntu packages. The case files follow the conventions of
openfoam.com releases. Releases from openfoam.org name some files and solvers differently.

The scripts use legacy FEniCS (`dolfin` 2019.x), the version in the Ubuntu packages. They do not run
on FEniCSx (`dolfinx`), which has a different interface. `run_all.sh` uses the FEniCS of the system Python and the PyTorch
of the environment above. Keep them apart: new versions of numpy and sympy break legacy FEniCS.
If yours is somewhere else: `FENICS_PYTHON=/path/to/python3 ./run_all.sh`.

## Run

    ./run_all.sh

Every script lists its options with `--help`. Results go to the folder `results`.

## Files

- `openfoam/`: case for simpleFoam, about 32,000 cells
- `run_openfoam.sh`: mesh and solver
- `mesh_study.py`, `quantity.py`: the same case on two coarser meshes
- `fenics_cylinder.py`: Taylor-Hood finite elements and Newton iteration on three meshes
- `pinn.py`: PINN on the steady Navier-Stokes equations, no simulation data
- `compare.py`: table and picture of all results
- `foam_io.py, foam_env.sh, fenics_env.sh`: helpers for OpenFOAM and FEniCS
- `pinn_core.py`: network with exact derivatives, Adam, self-scaled BFGS
- `run_all.sh`: runs everything, about 8 minutes on four cores
