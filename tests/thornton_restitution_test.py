"""Thornton restitution check (2026-11-20): spheres hit an elastic plane at several speeds; DEME's rebound speed with
force_models/thornton.cu is compared with the same law integrated in Python and with Thornton's (1997) closed form.

    cd "/mnt/d/JJM/1. DEM/1. DEME" && PYTHONPATH=src ~/deme-env/bin/python tests/thornton_restitution_test.py [--out DIR]

LPSCl sphere (r 2 um, py a test value) on SUS304, CoR 1 (no viscous damping) and mu 0, so all dissipation is plastic:
e = 1 below the yield velocity v_y and falls as ~(v_y/v)^(1/4) above it. One DEME run holds all speeds (spheres side by
side). Writes restitution.csv and thornton_restitution_test.png into --out, exits 1 when DEME and Python differ by
more than TOL.
"""

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

import DEME as deme
from demekit.run import RESTART_KEYS, THORNTON_MODEL
from demekit.scaling import DemeUnits
from demekit.templates import ELASTIC_PY

sys.path.insert(0, str(Path(__file__).parent))
from thornton_contact_test import LPS, PY, R, RHO, SUS, e_star, law, yield_overlap  # noqa: E402

RATIOS = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0)   # impact speed / v_y
STEPS_PER_CONTACT = 2000                            # time steps in the shortest (fastest) contact
TOL = 0.01                                          # |e_deme - e_python|


def thornton_e(ratio):
    """Thornton (1997) closed-form restitution for impact speed / yield speed = ratio (elastic below 1)."""
    if ratio <= 1:
        return 1.0
    q = 1.0 / ratio
    return math.sqrt(6 * math.sqrt(3) / 5) * math.sqrt(1 - q * q / 6) * \
        (q / (q + 2 * math.sqrt(6 / 5 - q * q / 5))) ** 0.25


def python_e(v, m, Es, Rs, py, dt):
    """Velocity-Verlet integration of m x'' = -F(delta) with the law of thornton_contact_test.law."""
    d, vel, dmax = 0.0, v, 0.0

    def force(d, dmax):
        return law([dmax, d], Es, Rs, py)[1] if dmax > 0 else law([d], Es, Rs, py)[0]

    f = 0.0
    while True:
        vel_half = vel - 0.5 * dt * f / m
        d += dt * vel_half
        if d <= 0 and vel_half < 0:
            return -vel_half / v
        dmax = max(dmax, d)
        f = force(d, dmax) if d < dmax else force(d, 0.0)
        vel = vel_half - 0.5 * dt * f / m


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=Path("~/deme-work/assb/thornton_restitution_test").expanduser())
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    u = DemeUnits.for_particles(2 * R)
    Es, Rs = e_star(LPS, SUS), R
    m = RHO * 4.0 / 3.0 * math.pi * R ** 3
    dy = yield_overlap(Es, Rs, PY)
    v_y = math.sqrt(2 * (8.0 / 15.0) * Es * math.sqrt(Rs) * dy ** 2.5 / m)
    speeds = [r * v_y for r in RATIOS]
    t_fast = 2.87 * (m * m / (Rs * Es * Es * max(speeds))) ** 0.2   # Hertz contact time, an upper bound here
    dt = t_fast / STEPS_PER_CONTACT
    gap = 0.02 * R
    t_end = gap / min(speeds) + 20 * t_fast

    s = deme.DEMSolver([args.device])
    s.SetVerbosity("ERROR")
    model = s.DefineContactForceModel(THORNTON_MODEL.read_text(encoding="utf-8"))
    model.SetMustHaveMatProp({"E", "nu", "CoR", "mu", "Crr", "plastic_py"})
    model.SetMustPairwiseMatProp({"CoR", "mu", "Crr"})
    model.SetPerContactWildcards({"delta_time", "delta_tan_x", "delta_tan_y", "delta_tan_z", "delta_max"})
    model.SetPerOwnerWildcards(set(RESTART_KEYS))   # used by --restart only; zero here (set on every batch below)
    mat_lps = s.LoadMaterial({"E": u.to_deme(LPS["E"], "pressure"), "nu": LPS["nu"], "CoR": 1.0, "mu": 0.0,
                              "Crr": 0.0, "plastic_py": u.to_deme(PY, "pressure")})
    mat_sus = s.LoadMaterial({"E": u.to_deme(SUS["E"], "pressure"), "nu": SUS["nu"], "CoR": 1.0, "mu": 0.0,
                              "Crr": 0.0, "plastic_py": ELASTIC_PY})
    sphere = s.LoadSphereType(u.to_deme(m, "mass"), u.to_deme(R, "length"), mat_lps)
    n = len(speeds)
    xs = [(i - (n - 1) / 2) * 3 * R for i in range(n)]
    s.InstructBoxDomainDimension(*u.to_deme([(xs[0] - 3 * R, xs[-1] + 3 * R), (-3 * R, 3 * R), (-2 * R, 40 * R)],
                                            "length"))
    plane = s.AddExternalObject()
    plane.AddPlane([0, 0, 0], [0, 0, 1], mat_sus)
    plane.SetMass(u.to_deme(1e6 * m, "mass"))
    plane.SetMOI([u.to_deme(1e6 * m, "mass")] * 3)
    plane.SetFamily(2)
    s.SetFamilyFixed(2)
    trackers = []
    for x, v in zip(xs, speeds):
        b = s.AddClumps(sphere, [u.to_deme([x, 0, R + gap], "length")])
        b.SetVel(u.to_deme([0, 0, -v], "velocity"))
        # declared owner wildcards must be given to every batch: left out, this test diverged at the start
        # ("max velocity 1e14 - 1e26") in 7 of 16 runs, against 0 of 9 with them set or not declared (2026-12-10)
        b.SetOwnerWildcards({name: [0.0] for name in RESTART_KEYS})
        trackers.append(s.Track(b))
    s.SetTimeStepSize(u.to_deme(dt, "time"))
    s.SetIntegrator("CENTERED_DIFFERENCE")
    s.SetExpandSafetyType("auto")
    s.Initialize()
    s.DoDynamicsThenSync(u.to_deme(t_end, "time"))

    rows, ok = [], True
    for ratio, v, tr in zip(RATIOS, speeds, trackers):
        e_deme = u.to_si(tr.Vel()[2], "velocity") / v
        e_py = python_e(v, m, Es, Rs, PY, t_fast / 20000)
        e_th = thornton_e(ratio)
        passed = abs(e_deme - e_py) < TOL
        ok &= passed
        rows.append((ratio, v, e_deme, e_py, e_th))
        print(f"v/v_y {ratio:5.1f}  v {v:7.3f} m/s  e DEME {e_deme:.4f}  Python {e_py:.4f}  Thornton 1997 {e_th:.4f}  "
              f"{'PASS' if passed else 'FAIL'}")
    print(f"v_y {v_y:.4f} m/s, delta_y {dy * 1e9:.3f} nm, step {dt:.3e} s")
    with open(args.out / "restitution.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["v_over_vy", "v_m_s", "e_deme", "e_python", "e_thornton1997"])
        w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = np.array(rows)
    fine = np.logspace(-0.5, 2, 200)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(fine, [thornton_e(x) for x in fine], color="0.6", lw=2, label="Thornton 1997 closed form")
    ax.plot(r[:, 0], r[:, 3], "s", mfc="none", color="k", ms=9, label="same law, Python")
    ax.plot(r[:, 0], r[:, 2], "o", color="tab:red", label="DEME thornton.cu")
    ax.set_xscale("log")
    ax.set_xlabel("impact speed / yield speed")
    ax.set_ylabel("coefficient of restitution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out / "thornton_restitution_test.png", dpi=130)
    print(f"results in {args.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
