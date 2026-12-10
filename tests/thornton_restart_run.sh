#!/bin/bash
# Thornton restart check on a pressed bed (2026-12-10; see tests/um_lib/run/um_thornton_restart.yaml and rules.md §11).
# Needs the finished run ~/deme-work/assb/um_thornton_thick_py1GPa (tests/um_lib/run/um_thornton_thick_py1GPa.yaml).
#   bash tests/thornton_restart_run.sh [T0] [T2] [T3]     (from the demekit folder, in WSL; no names = all three,
#                                                          about 50 minutes; T2 and T3 start from T0's folder)
#   TAG=_x bash tests/thornton_restart_run.sh ...          folders um_thornton_restart_x_T0 ... instead
# Writes ~/deme-work/assb/um_thornton_restart<TAG>_{T0,T2,T3} and their .console.log; compare with
#   PYTHONPATH=src ~/deme-env/bin/python tests/thornton_restart_compare.py [--tag _x]
cd "$(dirname "$0")/.." || exit 1
W=~/deme-work/assb
SRC=$W/um_thornton_thick_py1GPa
OUT=$W/um_thornton_restart$TAG
RUN=tests/um_lib/run/um_thornton_restart.yaml
PY=~/deme-env/bin/python
export PYTHONPATH=src
runs="${*:-T0 T2 T3}"
echo $$ > "$OUT.pid"

[ -d "$SRC/stages" ] || { echo "$SRC not found"; exit 1; }
for t in $runs; do
    rm -rf "${OUT}_$t"
    case $t in
        T0) cp -r "$SRC" "${OUT}_T0"; after=hold ;;
        T2) cp -r "${OUT}_T0" "${OUT}_T2"; after=unload ;;
        T3) cp -r "${OUT}_T0" "${OUT}_T3"; after=unload
            mv "${OUT}_T3/stages/unload_contacts.csv" "${OUT}_T3/stages/unload_contacts.csv.off" ;;
        *)  echo "unknown run $t"; continue ;;
    esac
    $PY -m demekit.run $RUN --out "${OUT}_$t" --restart $after > "${OUT}_$t.console.log" 2>&1
    echo "$t exit $?"
done
rm -f "$OUT.pid"
