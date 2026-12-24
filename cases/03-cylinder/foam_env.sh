# Sourced by the run scripts. The OpenFOAM package of Ubuntu and Debian puts the solvers on
# the PATH but does not set WM_PROJECT_DIR, which they need to find their settings.
if ! command -v blockMesh >/dev/null 2>&1; then
    echo "OpenFOAM is not on the PATH. Install it (Ubuntu: sudo apt install openfoam) or source its bashrc." >&2
    exit 1
fi
if [ -z "$WM_PROJECT_DIR" ] && [ -d /usr/share/openfoam/etc ]; then
    export WM_PROJECT_DIR=/usr/share/openfoam
fi

# Runs a solver or utility with its output in log.<name>; stops the script if it fails.
run() {
    echo "running $1"
    "$@" > "log.$1" 2>&1 || { echo "$1 failed, see $(pwd)/log.$1" >&2; exit 1; }
}
