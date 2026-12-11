"""Compare the runs of tests/thornton_restart_run.sh (2026-12-10; rules.md §11).

    PYTHONPATH=src ~/deme-env/bin/python tests/thornton_restart_compare.py [--work DIR] [--tag TAG] [--out PNG]

  REF  um_thornton_thick_py1GPa     the run that was never interrupted (fill ... hold, unload)
  T0   --restart hold               unload again (compare with REF), then reload and hold2
  T2   T0, --restart unload         reload and hold2 again, contact history given back (compare with T0)
  T3   T0, --restart unload         the same without the contact file: every contact starts on its plastic envelope
Prints the state at the end of each stage and right after each restart, and draws top-wall pressure against bed
height for the unload - reload loop. Then checks (exit 1 on a fail), for the runs that are there:
  T0  the top-wall pressure right after the restart is the saved one (RESTART_TOL)
  T2  the same after its restart, and its bed at the end of hold2 is as tall as T0's (BED_TOL)
  T3  the control must differ: without the history its pressure right after the restart is far above the saved one
"""

import argparse
import csv
import sys
from pathlib import Path

import yaml

COLS = ("bed_height", "solid_fraction", "solid_fraction_net", "top_pressure", "bottom_pressure", "sides_pressure",
        "vrms")
# limits of the checks; measured 2026-12-10 (TAG=_servo): restart pressure off by 0.2 % (T0) and 0.1 % (T2), bed
# heights 6e-5 apart. Before the servo state was saved the beds were 2 % apart
RESTART_TOL = 0.02      # |top pressure after the restart - saved| / saved
BED_TOL = 5e-4          # |bed height T2 - T0| / T0 at the end of hold2
CONTROL_RATIO = 2.0     # T3: top pressure after the restart / saved must be above this


def read(folder):
    with open(folder / "timeseries.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [{"time": float(r["time"]), "stage": r["stage"], **{c: float(r[c]) for c in COLS}} for r in rows]


def last(rows, stage):
    picked = [r for r in rows if r["stage"] == stage]
    return picked[-1] if picked else None


def line(label, r, t0=None):
    if r is None:
        return f"  {label:<26s} (no rows)"
    took = f"{(r['time'] - t0) * 1e6:7.0f} us" if t0 is not None else " " * 10
    return (f"  {label:<26s} bed {r['bed_height'] * 1e6:7.4f} um  phi {r['solid_fraction']:.4f} (net "
            f"{r['solid_fraction_net']:.4f})  top {r['top_pressure'] / 1e6:8.4f}  bottom {r['bottom_pressure'] / 1e6:8.4f}"
            f"  sides {r['sides_pressure'] / 1e6:8.4f} MPa  vrms {r['vrms']:.1e} {took}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", type=Path, default=Path("~/deme-work/assb").expanduser())
    ap.add_argument("--tag", default="", help="the TAG the runs were made with (thornton_restart_run.sh)")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    runs = {"REF": args.work / "um_thornton_thick_py1GPa", **{
        k: args.work / f"um_thornton_restart{args.tag}_{k}" for k in ("T0", "T2", "T3")}}
    data = {k: read(p) for k, p in runs.items() if (p / "timeseries.csv").exists()}

    def saved(run, stage):
        w = yaml.safe_load((runs[run] / "stages" / f"{stage}_walls.yaml").read_text(encoding="utf-8"))
        return {"time": w["time"], "stage": stage, "bed_height": w["bed_height"],
                "solid_fraction": w["solid_fraction"], "solid_fraction_net": w["solid_fraction_net"],
                "top_pressure": w["walls"]["top"]["pressure"], "bottom_pressure": w["walls"]["bottom"]["pressure"],
                "sides_pressure": w["walls"]["sides"]["pressure"], "vrms": float("nan")}

    ok, checks = True, []

    def check(label, value, limit, above=False):
        nonlocal ok
        passed = value > limit if above else value < limit
        ok &= passed
        checks.append(f"  {label:<62s} {value:9.2e}  (limit {'>' if above else '<'} {limit:g})  "
                      f"{'PASS' if passed else 'FAIL'}")

    def after_restart(run, stage, since=0.0):
        """Top-wall pressure of ``run`` right after its restart, over the one ``stage`` saved."""
        r = last([row for row in data[run] if row["time"] > since], "restart_settle")
        return r["top_pressure"] / saved("REF" if run == "T0" else "T0", stage)["top_pressure"] if r else float("nan")

    print("restart after hold (history given back): the first 50 us with the walls held, then unload")
    print(line("saved at the end of hold", saved("REF", "hold")))
    print(line("T0 after restart", last(data["T0"], "restart_settle")))
    check("T0: |top pressure after the restart - saved| / saved", abs(after_restart("T0", "hold") - 1), RESTART_TOL)
    t_hold = saved("REF", "hold")["time"]
    print(line("REF end of unload", last(data["REF"], "unload"), t_hold))
    print(line("T0  end of unload", last(data["T0"], "unload"), t_hold))

    print("restart after unload: the first 50 us with the walls held, then reload to 50 MPa and hold2")
    print(line("saved at the end of unload", saved("T0", "unload")))
    t_unload = saved("T0", "unload")["time"]
    for k, label in (("T2", "T2 history given back"), ("T3", "T3 no history")):
        if k in data:
            print(line(f"{label}: restart", last([r for r in data[k] if r["time"] > t_unload], "restart_settle")))
    for stage in ("reload", "hold2"):
        for k, label in (("T0", "T0 not interrupted"), ("T2", "T2 history given back"), ("T3", "T3 no history")):
            if k in data:
                print(line(f"{label}: {stage}", last(data[k], stage), t_unload))
    if "T2" in data:
        check("T2: |top pressure after the restart - saved| / saved",
              abs(after_restart("T2", "unload", t_unload) - 1), RESTART_TOL)
        ends = [last(data[k], "hold2") for k in ("T0", "T2")]
        check("T2 against T0: |bed height difference| / bed height, end of hold2",
              abs(ends[1]["bed_height"] / ends[0]["bed_height"] - 1) if all(ends) else float("nan"), BED_TOL)
    if "T3" in data:
        check("T3 (no history): top pressure after the restart / saved", after_restart("T3", "unload", t_unload),
              CONTROL_RATIO, above=True)
    print("checks")
    print("\n".join(checks))

    if args.out:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        style = {"T0": ("0.55", 3.0, "T0: not interrupted"), "T2": ("tab:red", 1.3, "T2: restart, history given back"),
                 "T3": ("tab:green", 1.3, "T3: restart, no history")}
        for k, (color, lw, label) in style.items():
            if k not in data:
                continue
            rows = [r for r in data[k] if r["time"] >= t_unload and r["stage"] in ("restart_settle", "reload", "hold2")]
            if k == "T0":
                rows = [r for r in data[k] if r["stage"] in ("unload", "reload", "hold2")]
            axes[0].plot([r["bed_height"] * 1e6 for r in rows], [r["top_pressure"] / 1e6 for r in rows], color=color,
                         lw=lw, label=label)
            axes[1].plot([(r["time"] - t_unload) * 1e6 for r in rows], [r["top_pressure"] / 1e6 for r in rows],
                         color=color, lw=lw, label=label)
        axes[0].set_xlabel("bed height (um)")
        axes[1].set_xlabel("time after the end of unload (us)")
        axes[1].set_xlim(-50, None)
        for ax in axes:
            ax.set_ylabel("top wall pressure (MPa)")
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.out, dpi=140)
        print(f"figure: {args.out}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
