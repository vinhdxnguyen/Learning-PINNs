#!/bin/sh
set -e
cd "$(dirname "$0")"
. ./foam_env.sh
cd openfoam
run blockMesh
start=$(date +%s.%N)
run simpleFoam
echo "$(date +%s.%N) $start" | awk '{printf "%.1f\n", $1 - $2}' > seconds
echo "simpleFoam: $(grep converged log.simpleFoam), $(cat seconds) s"
