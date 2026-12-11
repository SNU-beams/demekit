#!/bin/bash
# Three size distributions (cond2, cond3, half way between) pressed to 110, 220, 330, 440 MPa with Thornton p_y 0.5 GPa
# (2026-12-11, user: "테스트부터 할래. 0.5GPa로 110MPa, 220MPa, 330MPa, 440MPa 누르고 싶다. cond2, cond3, 그 중간 gsd").
#   bash tests/gsd_press/run.sh [c2] [mid] [c3]
# No names = all three, one after the other. Per powder: fill + approach with the library material (p_y 2 GPa) unless
# that state is there already, then the pressing in a copy of the fill folder (--restart approach).
# cond2 takes the fill of the p_y sweep, $W/py_sweep_c2_fill, when it is there: the same bed (tests/py_sweep/run/c2_fill.yaml).
#   PY         python of the DEME environment   (default ~/deme-env/bin/python)
#   W          folder that gets the run folders (default ~/deme-work/assb)
#   PARALLEL=1 the powders at the same time. Only with MPS on: without it two runs on one GPU were each 3.4-4 times
#              slower than alone (H100, 2026-12-11)
#   R          folder with the run files        (default tests/gsd_press/run; another one for a trial with a small die)
# Server:
#   PARALLEL=1 PY=/workspace/deme-env/bin/python W=/workspace/deme-work bash tests/gsd_press/run.sh
# Writes $W/gsd_press_{c2,mid,c3}, the fills $W/gsd_press_{mid,c3}_fill (cond2: $W/py_sweep_c2_fill, or
# $W/gsd_press_c2_fill when that one is missing) and a .console.log next to each. Then:
#   PYTHONPATH=src $PY tests/py_sweep/summary.py $W/gsd_press_c2 $W/gsd_press_mid $W/gsd_press_c3
# A pressing run that was cut off continues after its last finished hold, for example
#   PYTHONPATH=src $PY -m demekit.run tests/gsd_press/run/c3_press.yaml --out $W/gsd_press_c3 --restart hold_220
# and a cut-off fill from its last frame (frames/spheres_<N>.csv, one per ms):  ... c3_fill.yaml --out ... --resume <N>
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-$HOME/deme-env/bin/python}
W=${W:-$HOME/deme-work/assb}
R=${R:-tests/gsd_press/run}
export PYTHONPATH=src
mkdir -p "$W"

chain() {   # <powder>: the fill if its approach state is not there yet, then the pressing
    local t=$1 fill=$W/gsd_press_$1_fill fillrun=$R/$1_fill.yaml out=$W/gsd_press_$1
    if [ "$t" = c2 ]; then
        [ -f "$fillrun" ] || fillrun=tests/py_sweep/run/c2_fill.yaml
        [ -f "$W/py_sweep_c2_fill/stages/approach_walls.yaml" ] && fill=$W/py_sweep_c2_fill
    fi
    if [ ! -f "$fill/stages/approach_walls.yaml" ]; then
        if [ -e "$fill" ]; then
            echo "$t: $fill exists without an approach state (continue it with --resume, or remove it)"; return
        fi
        "$PY" -m demekit.run "$fillrun" --out "$fill" > "$fill.console.log" 2>&1
        echo "$t fill exit $? $(date '+%F %T')"
        if [ ! -f "$fill/stages/approach_walls.yaml" ]; then echo "$t: the fill left no approach state"; return; fi
    fi
    cp -r "$fill" "$out"
    "$PY" -m demekit.run "$R/${t}_press.yaml" --out "$out" --restart approach > "$out.console.log" 2>&1
    echo "$t press exit $? $(date '+%F %T')"
}

for t in ${*:-c2 mid c3}; do
    if [ ! -f "$R/${t}_press.yaml" ]; then echo "$t: no run file $R/${t}_press.yaml"; continue; fi
    if [ -e "$W/gsd_press_$t" ]; then echo "$t: $W/gsd_press_$t exists (continue it with --restart, or remove it)"; continue; fi
    if [ -n "$PARALLEL" ]; then chain "$t" & else chain "$t"; fi
done
wait
