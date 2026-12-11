"""Checks that need no GPU, for two pieces of the Thornton work that the bed runs only show by eye (2026-12-10,
after the review of stages 2-3).

    cd "<demekit folder>" && PYTHONPATH=src ~/deme-env/bin/python tests/thornton_nogpu_test.py

  servo     Run.servo_direction drops a wall's servo stiffness estimate when the wall turns between loading and
            unloading, and only then: not in a hold, not in a further step the same way, not on the first stage.
            (Carried through a turn, the estimate sent the top wall to 64.6 MPa for a 50 MPa target.)
  centres   plastic.sphere_centres takes the sphere centres from the clump CSV, not from the 6-digit sphere VTK:
            a contact on its plastic envelope 35 um up must read as plastic (from the VTK its overlap is 0.09 nm
            short, more than plastic.DELTA_TOL, and it reads as unloaded). With a clump CSV that does not list the
            same spheres the VTK is used.
  first load  Run.servo_velocity pressing a loose bed for the first time must not pass its target (2026-12-11). The
            bed is a formula here: next to nothing over a loose top layer, then a pressure that rises with a power of
            the compression, fitted to the 136e3-particle cond2 bed. Aimed at the whole pressure error the servo went
            to 28.6 MPa for a 10 MPa target in that run (22.7 MPa on this formula, which has no inertia); with
            run.SERVO_RISE it must stay at the target, still reach it, and leave a later step (10 -> 20 MPa) as it was.
Prints the checks, exits 1 on a fail.
"""

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import demekit.run as run_module
from demekit.plastic import DELTA_TOL, STATES, contact_table, sphere_centres
from demekit.run import Run
from demekit.stress import read_spheres_vtk


def servo_checks():
    logs = []
    run = SimpleNamespace(k_hat={}, servo_dir={}, log=logs.append)
    # (stage, target, pressure at its start, estimate dropped?, direction after)
    stages = [("unload_first", 1e6, 5e6, False, -1),       # the first servo stage: nothing to drop yet
              ("load_010", 10e6, 1.0e6, True, 1),          # turns to loading
              ("hold_010", 10e6, 9.95e6, False, 1),        # within 5 % of its target: a hold, keeps the direction
              ("load_020", 20e6, 10.0e6, False, 1),        # a further step the same way
              ("load_021", 21e6, 20.3e6, False, 1),        # a small step (< 5 %) counts as a hold
              ("unload", 0.1e6, 21.0e6, True, -1),         # turns to unloading
              ("hold_unload", 0.1e6, 0.144e6, False, -1),  # parked in the dead band above its target: still unloading
              ("reload", 50e6, 0.144e6, True, 1),          # turns to loading
              ("hold2", 50e6, 49.9e6, False, 1)]
    ok, lines = True, []
    for name, target, start, expect_drop, expect_dir in stages:
        had = "top" in run.k_hat
        Run.servo_direction(run, {"name": name}, "top", target, start)
        dropped = had and "top" not in run.k_hat
        passed = dropped == expect_drop and run.servo_dir.get("top") == expect_dir
        ok &= passed
        lines.append(f"  servo   {name:<13s} estimate {'dropped' if dropped else 'kept   '} direction "
                     f"{run.servo_dir.get('top'):+d}  {'PASS' if passed else 'FAIL'}")
        run.k_hat["top"] = 1e13   # the stage's servo leaves an estimate behind
    passed = len(logs) == 3
    ok &= passed
    lines.append(f"  servo   one log line per drop ({len(logs)} lines for 3 drops)  {'PASS' if passed else 'FAIL'}")
    run.k_hat["sides"] = 2e13
    Run.servo_direction(run, {"name": "unload2"}, "top", 0.1e6, 50e6)
    passed = run.k_hat.get("sides") == 2e13 and "top" not in run.k_hat
    ok &= passed
    lines.append(f"  servo   a turn of one wall leaves the other wall's estimate  {'PASS' if passed else 'FAIL'}")
    return ok, lines


def first_load(rise, target, start=0.0, n=3.0, gain="auto", chunks=150):
    """The top servo pressing a formula bed to ``target`` with run.SERVO_RISE = ``rise`` (inf: as it was before).
    The bed: 39.93 um tall, a loose layer of 1.2 um that gives 20 Pa at most, then 15.8 MPa x (s / 1.36 um)^n at a
    compression s beyond it (n = 3: the cond2 bed of test_c2_5mg_30um_step10). No inertia: the pressure follows the
    wall at once. Returns (pressure after every chunk, wall move of every chunk)."""
    gap, s_ref, p_bed, h0, chunk = 1.2e-6, 1.36e-6, 15.8e6, 39.93e-6, 50e-6

    def pressure(x):
        s = x - gap
        return p_bed * (s / s_ref) ** n if s > 0 else 20.0 * max(x, 0.0) / gap

    x = gap + s_ref * (start / p_bed) ** (1 / n) if start > 0 else 0.0
    run = SimpleNamespace(k_hat={}, e_max=33.13e9, rho_worst=1.9e7, d_worst=3.75e-6,
                          axis_length=lambda group, m: h0 - x, travel=lambda group: x)
    group, motion = SimpleNamespace(name="top"), {"pressure": target, "ramp": 1e-4, "gain": gain}
    kept, run_module.SERVO_RISE = run_module.SERVO_RISE, rise
    try:
        p0, prev, pressures, moves = pressure(x), None, [], []
        for i in range(chunks):
            p = pressure(x)
            v, _ = Run.servo_velocity(run, group, motion, {"top_pressure": p}, i * chunk, chunk, p0, 1.0, 1e-3, prev)
            prev = (x, p)
            x += v * chunk
            pressures.append(pressure(x))
            moves.append(v * chunk)
    finally:
        run_module.SERVO_RISE = kept
    return np.array(pressures), np.array(moves)


def first_load_checks():
    ok, lines = True, []
    rise = run_module.SERVO_RISE
    old, _ = first_load(float("inf"), 10e6)
    checks = [(f"aimed at the whole error the formula bed goes to {old.max() / 1e6:.1f} MPa for 10 MPa (so the case "
               "is a real one)", old.max() > 2 * 10e6)]
    for label, target, n in (("10 MPa", 10e6, 3.0), ("1 MPa", 1e6, 3.0), ("10 MPa, a bed stiffening faster (n 5)", 10e6, 5.0),
                             ("10 MPa, a Hertz-like bed (n 1.5)", 10e6, 1.5)):
        p, _ = first_load(rise, target, n=n)
        reached = int(np.argmax(p >= 0.99 * target)) + 1 if (p >= 0.99 * target).any() else None
        checks.append((f"{label}: peak {p.max() / target:.3f} x the target, reached in chunk {reached}",
                       p.max() <= 1.02 * target and reached is not None and reached <= 100))
    a, b = first_load(float("inf"), 20e6, start=10e6)[1], first_load(rise, 20e6, start=10e6)[1]
    checks.append(("a later step (10 -> 20 MPa) moves the wall exactly as before", bool(np.array_equal(a, b))))
    p, _ = first_load(rise, 10e6, gain=0.05)
    checks.append((f"with a gain of 0.05 the wall still finds the bed ({p[-1] / 1e6:.2f} MPa after 150 chunks)",
                   p[-1] > 0.5 * 10e6))
    for label, passed in checks:
        ok &= bool(passed)
        lines.append(f"  first load {label}  {'PASS' if passed else 'FAIL'}")
    return ok, lines


def write_stage(base, xyz, r, clump_rows=None):
    """<base>_spheres.vtk as DEME writes it (6 digits) and <base>_clumps.csv (10 digits; ``clump_rows``: other
    positions than the spheres')."""
    n = len(r)
    vtk = ["# vtk DataFile Version 2.0", "spheres", "ASCII", "DATASET UNSTRUCTURED_GRID", f"POINTS {n} float"]
    vtk += [" ".join(f"{v:.6g}" for v in p) for p in xyz]
    vtk += ["", f"POINT_DATA {n}", "SCALARS r float 1", "LOOKUP_TABLE default"] + [f"{v:.6g}" for v in r]
    Path(str(base) + "_spheres.vtk").write_text("\n".join(vtk) + "\n", encoding="utf-8")
    Path(str(base) + "_clumps.csv").write_text(
        "X,Y,Z,Qw,Qx,Qy,Qz,clump_type,absv\n"
        + "".join(f"{p[0]:.10g},{p[1]:.10g},{p[2]:.10g},1,0,0,0,0000,0\n"
                  for p in (xyz if clump_rows is None else clump_rows)), encoding="utf-8")


def centre_checks():
    ok, lines = True, []
    lps = {"E": 33.13e9, "nu": 0.37, "py": 2.0e9}   # LPSCl_C8: delta_y of this pair is about 10 nm
    r = np.array([1.0e-6, 0.6e-6])
    # one sphere on top of the other, 35 um up, pressed 20.39 nm and never unloaded. In 6 digits the lower centre
    # rounds down and the upper one up by 0.045 nm each
    xyz = np.array([[13.8804437e-6, -13.6463883e-6, 35.300145e-6], [13.8804437e-6, -13.6463883e-6, 36.879755e-6]])
    d_max = r.sum() - (xyz[1, 2] - xyz[0, 2])
    contact = np.array([("SS", 0, 1, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, d_max)],
                       dtype=[("contact_type", "U2"), ("geoA", int), ("geoB", int), ("n_x", float), ("n_y", float),
                              ("n_z", float), ("f_x", float), ("f_y", float), ("f_z", float), ("delta_max", float)])

    def state(centres):
        t = contact_table(contact, centres, r, np.array([0, 0]), [lps], [])
        return STATES[t["state"][0]], float(t["delta"][0])

    with tempfile.TemporaryDirectory() as folder:
        base = Path(folder) / "hold"
        write_stage(base, xyz, r)
        coarse, _ = read_spheres_vtk(str(base) + "_spheres.vtk")
        fine, radii = sphere_centres(base)
        (s_coarse, d_coarse), (s_fine, d_fine) = state(coarse), state(fine)
        lines.append(f"  centres overlap {d_max * 1e9:.4f} nm: from the VTK {d_coarse * 1e9:.4f} nm ({s_coarse}), from "
                     f"sphere_centres {d_fine * 1e9:.4f} nm ({s_fine}); DELTA_TOL {DELTA_TOL * 1e9:g} nm")
        checks = [("the 6-digit VTK alone is off by more than DELTA_TOL (so the case is a real one)",
                   abs(d_coarse - d_max) > DELTA_TOL and s_coarse == "unloaded"),
                  ("sphere_centres gives the overlap within DELTA_TOL / 4", abs(d_fine - d_max) < DELTA_TOL / 4),
                  ("the contact on its envelope reads as plastic", s_fine == "plastic"),
                  ("the radii are the VTK's", bool(np.allclose(radii, r)))]
        # a clump CSV that does not list the same spheres: the VTK centres are used
        for label, rows in (("fewer rows than spheres", xyz[:1]), ("another order", xyz[::-1])):
            write_stage(base, xyz, r, rows)
            checks.append((f"clump CSV with {label}: the VTK centres are used",
                           bool(np.array_equal(sphere_centres(base)[0], coarse))))
        Path(str(base) + "_clumps.csv").unlink()
        checks.append(("no clump CSV: the VTK centres are used", bool(np.array_equal(sphere_centres(base)[0], coarse))))
    for label, passed in checks:
        ok &= passed
        lines.append(f"  centres {label}  {'PASS' if passed else 'FAIL'}")
    return ok, lines


def main():
    ok = True
    for check in (servo_checks, first_load_checks, centre_checks):
        passed, lines = check()
        ok &= passed
        print("\n".join(lines))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
