# Lid-driven cavity at Re = 100: OpenFOAM and PINN

Steady incompressible flow in a unit square, driven by the lid. Checked against Marchi, Suero and Araki (2009) and Ghia, Ghia and Shin (1982).

## Set up

Tested on Ubuntu 24.04. All tools are free.

    sudo apt install openfoam python3-venv
    python3 -m venv ~/pinn
    . ~/pinn/bin/activate
    pip install torch scipy matplotlib

Tested with OpenFOAM 1912 from the Ubuntu packages. The case files follow the conventions of
openfoam.com releases. Releases from openfoam.org name some files and solvers differently.

## Run

    ./run_all.sh

Every script lists its options with `--help`. Results go to the folder `results`.

## Files

- `openfoam/`: case for simpleFoam, 128 x 128 cells
- `run_openfoam.sh`: mesh and solver
- `mesh_study.py`, `quantity.py`: the same case on two coarser meshes
- `pinn.py`: PINN on the steady Navier-Stokes equations, no simulation data
- `compare.py`: both results against the published table, writes results/compare.json
- `foam_io.py, foam_env.sh`: read the OpenFOAM case from Python; find the installation
- `pinn_core.py`: network with exact derivatives, Adam, self-scaled BFGS
- `run_all.sh`: runs everything, about 5 minutes on four cores
