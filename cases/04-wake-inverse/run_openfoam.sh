#!/bin/sh
# Vortex shedding at Re = 100 with icoFoam: develop to t = 100, then store t = 100..130 every 0.1.
# Needs about 2 GB of free disk space. Uses 4 processes; ./run_openfoam.sh serial uses one.
set -e
cd "$(dirname "$0")"
. ./foam_env.sh
mode=${1:-parallel}
cd openfoam
run blockMesh
start=$(date +%s)
solve() {
    if [ "$mode" = parallel ]; then
        run decomposePar -force -latestTime
        run mpirun -np 4 icoFoam -parallel
        run reconstructPar -newTimes
    else
        run icoFoam
    fi
}
solve
echo "developed after $(($(date +%s) - start)) s"
foamDictionary system/controlDict -entry endTime -set 130 > /dev/null
foamDictionary system/controlDict -entry writeInterval -set 0.1 > /dev/null
solve
echo "$(($(date +%s) - start))" > seconds
echo "finished after $(cat seconds) s"
cd ..
python3 make_data.py
