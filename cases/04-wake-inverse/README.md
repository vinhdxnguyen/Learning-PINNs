# Viscosity and pressure from a cylinder wake at Re = 100

An inverse PINN gets scattered velocities behind a cylinder and finds the viscosity and the pressure.

## Set up

Tested on Ubuntu 24.04. All tools are free.

    sudo apt install python3-venv        # and openfoam, to make the data yourself
    python3 -m venv ~/pinn
    . ~/pinn/bin/activate
    pip install torch scipy matplotlib

Tested with OpenFOAM 1912 from the Ubuntu packages. The case files follow the conventions of
openfoam.com releases. Releases from openfoam.org name some files and solvers differently.

## Run

    ./run_all.sh

Every script lists its options with `--help`. Results go to the folder `results`.

## Files

- `data/wake.npz`: 5,000 velocity samples and reference fields made with the OpenFOAM case
- `pinn.py`: inverse PINN; --noise adds noise to the velocities
- `compare.py`: summary and pictures
- `openfoam/`: case for icoFoam, 25,600 cells
- `run_openfoam.sh`: optional: runs the flow and remakes data/wake.npz, about 2 GB of disk
- `make_data.py`: forces, Strouhal number and samples from the stored fields
- `foam_io.py, foam_env.sh`: helpers for OpenFOAM
- `pinn_core.py`: network with exact derivatives, Adam, self-scaled BFGS
- `run_all.sh`: trains on clean and on noisy data, about 12 minutes on four cores
