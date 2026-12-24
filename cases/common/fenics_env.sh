# Sourced by the run scripts. Finds a Python that has the package dolfin. FEniCS from the Ubuntu
# packages lives in the system Python, PyTorch in its own environment: do not mix the two, because
# newer versions of numpy and sympy break legacy FEniCS.
for candidate in ${FENICS_PYTHON:-/usr/bin/python3 python3}; do
    if "$candidate" -c "import dolfin" >/dev/null 2>&1; then
        FENICS_PYTHON=$candidate
        break
    fi
    candidate=
done
if [ -z "$candidate" ]; then
    echo "FEniCS (legacy dolfin) not found. Ubuntu: sudo apt install python3-dolfin." >&2
    echo "If another Python has it, run: FENICS_PYTHON=/path/to/python3 $0" >&2
    exit 1
fi

# One thread, so that the run times compare with OpenFOAM on one core.
fenics() {
    OMP_NUM_THREADS=1 "$FENICS_PYTHON" "$@"
}
