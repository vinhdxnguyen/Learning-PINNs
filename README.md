# Learning PINNs

A phone-friendly course on physics-informed neural networks (PINNs) for people who work with CFD and FEM.
It starts from zero and ends at open research questions.

**Open the app:** https://vinhdxnguyen.github.io/Learning-PINNs/

## What is inside

- **24 lessons in five levels**: foundations, building a PINN, the link with CFD, FEM and machine learning, making it work, research.
- **A training lab** that trains a real PINN in the browser, with every setting open.
- **Six solved cases**, each with a conventional solver and a PINN, checked against a published or exact value, as a download:

| Case | Conventional | Checked against |
|---|---|---|
| [Cooling fin](cases/01-fin) | finite differences, finite elements | exact solution |
| [Lid-driven cavity, Re = 100](cases/02-cavity) | OpenFOAM | Marchi and co-authors (2009), Ghia and co-authors (1982) |
| [Cylinder, Re = 20](cases/03-cylinder) | OpenFOAM, FEniCS | DFG benchmark 2D-1 |
| [Cylinder wake, Re = 100, inverse](cases/04-wake-inverse) | OpenFOAM as the experiment | known viscosity and pressure |
| [Plate heat exchanger](cases/05-heat-exchanger) | FEniCS | NTU formula, exact Nusselt number |
| [Plate with a hole](cases/06-plate-hole) | FEniCS | series solution |

- **A comparison** of accuracy and run time, a glossary and the list of sources.

## Run the app locally

There is no build step. Serve the folder and open the address in a browser:

    python3 -m http.server 8000

## Run a case

Every folder in `cases` stands alone and has its own README. In short, on Ubuntu 24.04:

    sudo apt install openfoam python3-dolfin python3-venv
    python3 -m venv ~/pinn && . ~/pinn/bin/activate
    pip install torch scipy matplotlib
    cd cases/03-cylinder && ./run_all.sh

## Update the results in the app

    python3 tools/collect.py /path/to/finished/cases   # reads the results folders, writes data/
    python3 tools/pack.py                              # copies shared files, writes downloads/

`tools/collect.py` also needs the output of the runs in one file, `run.log`, in the same folder.

## Third-party parts

- [KaTeX](https://katex.org), MIT licence, in `assets/vendor/katex`
- [Red Hat fonts](https://github.com/RedHatOfficial/RedHatFont), SIL Open Font License, in `assets/vendor/fonts`
