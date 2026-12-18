#!/bin/bash
# p_y sweep in an 80x80 um die: LPSCl cond1, cond2, cond3 alone, then NCM 85 wt% + cond2 15 wt%; each at p_y 0.1 ... 2.0 GPa
# in steps of 0.1, pressed to 110, 220, 330, 440 MPa; side walls without friction. For the server GPU.
#   (2026-12-18, user: "SE만 cond1, 2, 3으로 p_y = 0.1부터 2.0까지 0.1 단위로 110/220/330/440 누르는거랑 (구형) SE(cond2) + NCM
#    p_y = 0.1부터 2.0까지 0.1 단위로 누르는거 (구형) 테스트를 병렬로 올릴 수 있나? SE만 올리는거 끝나면 SE + NCM 같이 올리는거 하기
#    근데 이제 도메인 사이즈를 80 * 80으로 키우는거임~ 전부 다 옆벽 0으로. 이거 다 서버 gpu에 올릴거야",
#    "아 대신 이거 1ms마다 저장하게 해줘 서버가 꺼질 수 있어서")
#   bash tests/sweep80/run.sh            the whole sweep: 4 fills + 80 pressing runs
#   bash tests/sweep80/run.sh --list     only write the run files and print the job list
# Run files: tests/sweep80/<set>.yaml.in with the name and p_y filled in, written to tests/sweep80/run/ (see c2.yaml.in).
# One fill per set, with p_y 2 GPa. Every p_y is pressed from that bed: its folder starts with the fill's approach state
# (--restart approach).
# Order of the list: the fills of the SE sets; their pressing runs, p_y by p_y in the order of PYS, within one p_y the sets
# in the order of SETS; then the fill of the mix and its pressing runs. A pressing run whose fill is still running waits.
#
# Started again, it goes on where it was:
#   a run that has its last hold state is left alone;
#   a pressing run that was cut off goes on inside its stage from its last checkpoint (written every 1 ms of simulated
#     time, so at most ~2 ms are run again), or after its last saved hold when there is no checkpoint;
#   a fill that was cut off goes on from its last complete frame (one per ms), or starts over when there is none;
#   a pressing run that demekit itself stopped ("stopped: ..." in its run_log.txt) leaves <run folder>.stopped and is
#     skipped from then on; remove that file to try it again.
# To stop:  touch $W/sweep80.stop   (no new run starts; the running ones go on until they are killed or finish)
#           remove that file before the next start.
#
#   PY     python of the DEME environment          (default ~/deme-env/bin/python)
#   W      folder that gets the run folders        (default ~/deme-work/assb)
#   JOBS   runs at the same time                   (default 1). More than 1 only with MPS on: without it two runs on one
#          GPU were each 3.4-4 times slower than alone (H100, 2026-12-11)
#   SETS   the SE sets                             (default "c1 c3 c2")
#   MIX    the sets that come after them           (default "mix")
#   PYS    p_y in GPa, in the order they are run   (default 2.0 1.0 0.5, then the rest from high to low)
# Server:
#   JOBS=3 PY=/workspace/deme-env/bin/python W=/workspace/deme-work bash tests/sweep80/run.sh
# A small trial of the whole chain (10x10 um die, 3777 particles, to 220 MPa). Not timed on a free GPU; a small bed
# still takes its 50 us chunks one by one, so count on an hour rather than minutes:
#   SETS=trial MIX= PYS="2.0 0.5" JOBS=2 PY=... W=... bash tests/sweep80/run.sh
# Writes $W/sweep80_<set>_fill, $W/sweep80_<set>_py0p1 ... _py2p0, a .console.log next to each, and $W/sweep80.queue.log.
# Then, for example:
#   PYTHONPATH=src $PY tests/py_sweep/summary.py $W/sweep80_c2_py*
cd "$(dirname "$0")/../.." || exit 1
export PY=${PY:-$HOME/deme-env/bin/python}
export W=${W:-$HOME/deme-work/assb}
export T=tests/sweep80
export R=$T/run
export PYTHONPATH=src
JOBS=${JOBS:-1}
SETS=${SETS-c1 c3 c2}
MIX=${MIX-mix}
PYS=${PYS:-2.0 1.0 0.5 1.9 1.8 1.7 1.6 1.5 1.4 1.3 1.2 1.1 0.9 0.8 0.7 0.6 0.4 0.3 0.2 0.1}

say() { echo "$(date '+%F %T')  $*" | tee -a "$W/sweep80.queue.log"; }

runfile() {   # <set> <p_y in GPa> [fill]: write the run file from the set's template and print its path
    local name=sweep80_$1_py${2/./p} cut=()
    # a fill run: no pressing stages, and no checkpoints (a fill goes on from its frames)
    [ "$3" = fill ] && { name=sweep80_$1_fill; cut=(-e '/^ *- {name: \(load\|hold\)_/d' -e '/^ *checkpoint:/d'); }
    sed -e "1i # tests/sweep80/run.sh 가 $1.yaml.in 에서 만든 파일 (@NAME@ = $name, @PY@ = $2${3:+, 충전 런}). 고칠 때는 틀을 고칠 것." \
        -e "/^#/!s/@NAME@/$name/" -e "/^#/!s/@PY@/$2/g" "${cut[@]}" "$T/$1.yaml.in" > "$R/$name.yaml"
    echo "$R/$name.yaml"
}

holds() { sed -n 's/^ *- {name: \(hold_[0-9]*\),.*/\1/p' "$T/$1.yaml.in"; }   # <set>: its saved stages, in order

last_frame() {   # <run folder>: the number of its newest complete frame after the first; nothing when there is none
    # complete: as many lines as the first frame, and the material column, which is added last (demekit.labels)
    local frames=("$1"/frames/spheres_[0-9][0-9][0-9][0-9].csv) n want
    [ -s "${frames[0]}" ] || return
    want=$(wc -l < "${frames[0]}")
    for ((n = ${#frames[@]} - 1; n > 0; n--)); do
        if [ "$(wc -l < "${frames[n]}")" = "$want" ] && head -n 1 "${frames[n]}" | grep -q ',material$'; then
            echo "$n"; return
        fi
    done
}

fill() {   # <set>: the fill and the approach of the top wall, or the rest of them
    local set=$1 fill=$W/sweep80_$1_fill run n how code
    [ -s "$fill/stages/approach_walls.yaml" ] && { say "fill $set: done already"; return; }
    run=$(runfile "$set" 2.0 fill)
    n=$(last_frame "$fill")
    while :; do
        how=${n:+--resume $n}
        how=${how:---overwrite}
        say "fill $set: start ($how)"
        "$PY" -m demekit.run "$run" --out "$fill" $how >> "$fill.console.log" 2>&1
        code=$?
        # a frame --resume cannot go on from (the one written when the fill stage ended; one whose rows are not in
        # timeseries.csv): the frame before it, and from the start when none is left
        [ -n "$n" ] && tail -n 1 "$fill/run_log.txt" | grep -q 'stopped: --resume' || break
        n=$((n - 1))
        [ "$n" -ge 1 ] || n=
    done
    if [ -s "$fill/stages/approach_walls.yaml" ]; then
        say "fill $set: finished"
    else
        touch "$fill.failed"
        say "fill $set: ended without the approach state (exit $code); see $fill.console.log"
    fi
}

press() {   # <set> <p_y in GPa>: the pressing from the fill's approach state, or the rest of it
    local set=$1 name=sweep80_$1_py${2/./p} fill=$W/sweep80_$1_fill out last stage=approach from s run code
    out=$W/$name
    last=$(holds "$set" | tail -n 1)
    [ -s "$out/stages/${last}_walls.yaml" ] && { say "$name: done already"; return; }
    [ -e "$out.stopped" ] && { say "$name: skipped, demekit stopped it before ($out.stopped)"; return; }
    until [ -s "$fill/stages/approach_walls.yaml" ]; do   # the fill of this set is earlier in the list
        [ -e "$fill.failed" ] && { say "$name: skipped, its fill has no approach state"; return; }
        [ -e "$W/sweep80.stop" ] && return
        sleep 60
    done
    if [ ! -e "$out" ]; then   # the approach state and the record up to it; not the frames and the fill-end state
        rm -rf "$out.copying"   # a copy that was cut off
        if ! { mkdir -p "$out.copying/stages" && cp "$fill/timeseries.csv" "$fill/run_log.txt" "$out.copying/" &&
               cp "$fill"/stages/approach_* "$out.copying/stages/" && mv "$out.copying" "$out"; }; then
            say "$name: could not copy from $fill"; return
        fi
    fi
    for s in $(holds "$set"); do   # <stage>_walls.yaml is the last of the files --restart reads
        [ -s "$out/stages/${s}_walls.yaml" ] && stage=$s
    done
    from=$stage   # a checkpoint that is there is newer than any saved stage: a stage that saves removes them
    ls "$out"/stages/checkpoint_?_walls.yaml > /dev/null 2>&1 && from=checkpoint
    run=$(runfile "$set" "$2")
    while :; do
        say "$name: start (--restart $from)"
        "$PY" -m demekit.run "$run" --out "$out" --restart "$from" >> "$out.console.log" 2>&1
        code=$?
        # a checkpoint --restart cannot read: after the last saved stage instead
        [ "$from" = checkpoint ] && tail -n 1 "$out/run_log.txt" | grep -q 'stopped: --restart' || break
        from=$stage
    done
    if [ -s "$out/stages/${last}_walls.yaml" ]; then
        say "$name: finished"
    else
        [ $code = 1 ] && tail -n 1 "$out/run_log.txt" | grep 'stopped:' > "$out.stopped" || rm -f "$out.stopped"
        say "$name: ended without $last (exit $code); see $out.console.log"
    fi
}

job() {   # one line of the list: fill <set> | press <set> <p_y>
    if [ -e "$W/sweep80.stop" ]; then say "$*: not started, $W/sweep80.stop is there"; else "$@"; fi
    return 0   # xargs gives up on the whole list at exit code 255
}

main() {
    local jobs=() s py j
    for s in $SETS $MIX; do
        [ -f "$T/$s.yaml.in" ] || { echo "no template $T/$s.yaml.in"; return 1; }
    done
    for s in $SETS; do jobs+=("fill $s"); done
    for py in $PYS; do for s in $SETS; do jobs+=("press $s $py"); done; done
    for s in $MIX; do jobs+=("fill $s"); done
    for py in $PYS; do for s in $MIX; do jobs+=("press $s $py"); done; done
    mkdir -p "$W" "$R"
    if [ "$1" = --list ]; then
        for j in "${jobs[@]}"; do
            set -- $j
            if [ "$1" = fill ]; then runfile "$2" 2.0 fill > /dev/null; else runfile "$2" "$3" > /dev/null; fi
            echo "$j"
        done
        return
    fi
    # one queue per results folder: a second one would run the same folders
    exec 9> "/tmp/sweep80$(echo "$W" | tr -c 'A-Za-z0-9\n' _).lock"
    flock -n 9 || { echo "a sweep80 queue (or a run it started) is still going for $W"; return 1; }
    rm -f "$W"/sweep80_*_fill.failed   # from an earlier start; every fill is looked at again
    say "sweep80: ${#jobs[@]} jobs, $JOBS at a time, results in $W"
    export -f say runfile holds last_frame fill press job
    printf '%s\n' "${jobs[@]}" | xargs -P "$JOBS" -L 1 bash -c 'job "$@"' _
    say "sweep80: through the list"
}

main "$@"; exit
