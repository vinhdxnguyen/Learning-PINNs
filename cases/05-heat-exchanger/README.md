# Counter-flow plate heat exchanger: FEniCS and PINN

Two laminar water channels and a steel plate between them. Checked against the NTU formula and the exact Nusselt number of developed flow.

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

- `problem.py`: geometry, materials, scaled equations, textbook formula
- `fenics_exchanger.py`: quadratic finite elements on meshes graded into the inlet corners; `--layers 0` for ordinary meshes, `--length` for other channels
- `pinn.py`: three networks, one per material, joined at the interfaces; `--stretch 1000` switches the stretched coordinate off
- `compare.py`: table and picture
- `fenics_env.sh`: finds FEniCS
- `pinn_core.py`: network with exact derivatives, Adam, self-scaled BFGS
- `run_all.sh`: runs everything, about 12 minutes on four cores
