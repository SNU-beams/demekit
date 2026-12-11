#!/bin/bash
# How fast one run steps on the CUDA devices given (2026-12-12, user: "mig 테스트해보고싶네"; rules.md §9 device).
#   bash tests/py_sweep/device_bench.sh "0" "[0, 1]"
# Every argument is a value of solver.device: one number = DEME's two threads on that device, [a, b] = dynamics on a,
# contact detection on b (two GPUs, or two MIG slices). For each, the saved STAGE of the run SRC is held CHUNKS more
# chunks of 50 us with nothing saved, in $W/device_bench_<digits of the argument>, and the seconds per chunk printed.
#   PY     python of the DEME environment   (default ~/deme-env/bin/python)
#   W      folder with the runs             (default ~/deme-work/assb)
#   SRC    run folder to start from         (default $W/py_sweep_c2_py2GPa: 136 k spheres, run.sh py2GPa)
#   RUN    its run file                     (default tests/py_sweep/run/c2_py2GPa.yaml)
#   STAGE  saved stage to start from        (default hold_015)      P  its pressure in MPa (default 15)
#   CHUNKS (default 10)
# Server:
#   PY=/workspace/deme-env/bin/python W=/workspace/deme-work bash tests/py_sweep/device_bench.sh "0" "[0, 1]"
# A device the process cannot see stops the run at once ("CUDA device ID 1 is out of range"): see the console log.
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-$HOME/deme-env/bin/python}
W=${W:-$HOME/deme-work/assb}
SRC=${SRC:-$W/py_sweep_c2_py2GPa}
RUN=${RUN:-tests/py_sweep/run/c2_py2GPa.yaml}
STAGE=${STAGE:-hold_015}
P=${P:-15}
CHUNKS=${CHUNKS:-10}
export PYTHONPATH=src

for dev in "$@"; do
    out=$W/device_bench_$(echo "$dev" | tr -cd '0-9')
    if [ -e "$out" ]; then echo "$dev: $out exists (remove it to measure again)"; continue; fi
    mkdir -p "$out/stages"
    if ! cp "$SRC/timeseries.csv" "$SRC/templates.yaml" "$out/" ||
       ! cp "$SRC/stages/${STAGE}_clumps.csv" "$SRC/stages/${STAGE}_contacts.csv" "$SRC/stages/${STAGE}_walls.yaml" "$out/stages/"; then
        echo "$dev: $SRC has no saved $STAGE"; continue
    fi
    # the run file up to STAGE, then one stage that only holds; next to RUN, whose library paths are relative
    yaml=$(dirname "$RUN")/$(basename "$out").tmp.yaml
    sed -e "/name: $STAGE,/q" "$RUN" | sed -e "s/^\( *\)device: .*/\1device: $dev/" > "$yaml"
    echo "    - {name: bench, wall: top, motion: {hold: \"$P MPa\"}, until: {time: \"$((CHUNKS * 50)) us\"}}" >> "$yaml"
    "$PY" -m demekit.run "$yaml" --out "$out" --restart "$STAGE" > "$out.console.log" 2>&1
    code=$?
    rm -f "$yaml"
    if [ $code -ne 0 ] || ! grep -q "stage bench: ended" "$out/run_log.txt" 2>/dev/null; then
        echo "device $dev: run exit $code"; tail -n 3 "$out.console.log"; continue
    fi
    # run_log.txt: the line before 'stage bench: ended' is written when the stepping starts
    grep "GPU device" "$out/run_log.txt" | tail -n 1
    grep -B 1 "stage bench: ended" "$out/run_log.txt" | cut -c1-110
    "$PY" - "$out/run_log.txt" "$CHUNKS" "$dev" <<'EOF'
import sys
from datetime import datetime
lines = open(sys.argv[1], encoding="utf-8").read().splitlines()
i = max(k for k, l in enumerate(lines) if "stage bench: ended" in l)
t = [datetime.strptime(lines[k][:19], "%Y-%m-%d %H:%M:%S") for k in (i - 1, i)]
s = (t[1] - t[0]).total_seconds()
print(f"device {sys.argv[3]}: {s:.0f} s for {sys.argv[2]} chunks = {s / int(sys.argv[2]):.1f} s per chunk")
EOF
done
