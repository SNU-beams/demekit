#!/bin/bash
# p_y sweep of the cond2 bed against the LPSC compaction curve (2026-12-11, user: "스윕을 서버 gpu로"; rules.md §11).
#   bash tests/py_sweep/run.sh [fill] [py0p1GPa] [py0p2GPa] [py0p5GPa] [py2GPa]
# No names = all five, one after the other: the fill first (fill + approach with the library material, p_y 2 GPa),
# then the pressing runs, each in a copy of the fill folder (--restart approach; 15, 30, 45, 75, 100 MPa).
#   PY         python of the DEME environment   (default ~/deme-env/bin/python)
#   W          folder that gets the run folders (default ~/deme-work/assb)
#   PARALLEL=1 the pressing runs at the same time. Only with MPS on: without it two runs on one GPU were each
#              3.4-4 times slower than alone (H100, 2026-12-11)
# Server:
#   PY=/workspace/deme-env/bin/python W=/workspace/deme-work bash tests/py_sweep/run.sh
# Writes $W/py_sweep_c2_{fill,py0p1GPa,py0p2GPa,py0p5GPa,py2GPa} and a .console.log next to each. Then:
#   PYTHONPATH=src $PY tests/py_sweep/summary.py --work $W
# A pressing run that was cut off continues after its last finished hold, for example
#   PYTHONPATH=src $PY -m demekit.run tests/py_sweep/run/c2_py0p2GPa.yaml --out $W/py_sweep_c2_py0p2GPa --restart hold_030
# and a cut-off fill from its last frame (frames/spheres_<N>.csv, one per ms):  ... c2_fill.yaml --out ... --resume <N>
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-$HOME/deme-env/bin/python}
W=${W:-$HOME/deme-work/assb}
export PYTHONPATH=src
mkdir -p "$W"
FILL=$W/py_sweep_c2_fill

press() {
    "$PY" -m demekit.run "tests/py_sweep/run/c2_$1.yaml" --out "$W/py_sweep_c2_$1" --restart approach \
        > "$W/py_sweep_c2_$1.console.log" 2>&1
    echo "$1 exit $? $(date '+%F %T')"
}

for t in ${*:-fill py0p1GPa py0p2GPa py0p5GPa py2GPa}; do
    if [ "$t" = fill ]; then
        "$PY" -m demekit.run tests/py_sweep/run/c2_fill.yaml --out "$FILL" > "$FILL.console.log" 2>&1
        echo "fill exit $? $(date '+%F %T')"
        continue
    fi
    out=$W/py_sweep_c2_$t
    if [ ! -f "tests/py_sweep/run/c2_$t.yaml" ]; then echo "$t: no run file tests/py_sweep/run/c2_$t.yaml"; continue; fi
    if [ ! -f "$FILL/stages/approach_walls.yaml" ]; then echo "$t: $FILL has no approach state (run fill first)"; continue; fi
    if [ -e "$out" ]; then echo "$t: $out exists (continue it with --restart, or remove it)"; continue; fi
    cp -r "$FILL" "$out"
    if [ -n "$PARALLEL" ]; then press "$t" & else press "$t"; fi
done
wait
