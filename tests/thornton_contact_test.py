"""Thornton contact law check (2026-11-20): one contact is pressed, partly unloaded, pressed further and released under
prescribed motion (no dynamics), and DEME's force from force_models/thornton.cu is compared with the closed-form law.

    cd "/mnt/d/JJM/1. DEM/1. DEME" && PYTHONPATH=src ~/deme-env/bin/python tests/thornton_contact_test.py [--out DIR]

Cases
  sphere_sphere   LPSCl-LPSCl, both with py: Thornton, R* = r/2
  sphere_wall     LPSCl sphere on an elastic SUS304 plane: the pair takes the sphere's py, R* = r
  elastic         LPSCl-LPSCl without py (plastic_py = ELASTIC_PY): must be plain Hertz
CoR 1 (no damping) and mu 0 (no friction), so the measured force is the normal spring force alone. The overlap path is
in multiples of the yield overlap delta_y of each case. py is a test value (no measured LPSCl value yet).
Writes <case>.csv (delta, F_deme, F_law) and thornton_contact_test.png into --out, prints the errors, exits 1 on a fail.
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

R = 2.0e-6                        # sphere radius (m)
RHO = 1.9e3                       # kg/m^3 (motion is prescribed, so mass only scales ContactAcc back to force)
LPS = {"E": 33.13e9, "nu": 0.37}  # LPSCl_C8
SUS = {"E": 200e9, "nu": 0.265}   # SUS304
PY = 1.0e9                        # test value
PATH = (20.0, 12.0, 40.0)         # press to 20 delta_y, back to 12, press to 40, then release (x delta_y)
SPEED = 0.02                      # m/s
STEPS_PER_DY = 300                # time steps per delta_y of travel
SAMPLE_EVERY = 10                 # steps between samples
TOL = 2e-3                        # max |F_deme - F_law| / F_peak


def e_star(a, b):
    return 1.0 / ((1 - a["nu"] ** 2) / a["E"] + (1 - b["nu"] ** 2) / b["E"])


def law(deltas, Es, Rs, py):
    """Closed-form force along an overlap path (same equations as thornton.cu, float64). py=None: Hertz."""
    out, dmax = [], 0.0
    for d in deltas:
        if d <= 0:
            out.append(0.0)
            dmax = 0.0
            continue
        hertz = 4.0 / 3.0 * Es * math.sqrt(Rs) * d ** 1.5
        if py is None:
            out.append(hertz)
            continue
        a_y = math.pi * py * Rs / (2 * Es)
        dy = a_y ** 2 / Rs
        new_max = max(dmax, d)
        if new_max <= dy:
            f = hertz
        else:
            fy = 4.0 / 3.0 * Es * a_y ** 3 / Rs
            fmax = fy + math.pi * py * Rs * (new_max - dy)
            if d >= dmax:
                f = fmax
            else:
                a_p = math.sqrt(Rs * new_max)
                Rp = 4 * Es * a_p ** 3 / (3 * fmax)
                dp = new_max - 3 * fmax / (4 * Es * a_p)
                f = 4.0 / 3.0 * Es * math.sqrt(Rp) * (d - dp) ** 1.5 if d > dp else 0.0
        dmax = new_max
        out.append(f)
    return np.array(out)


def yield_overlap(Es, Rs, py):
    return (math.pi * py / (2 * Es)) ** 2 * Rs


def run_case(name, wall, plastic, device):
    u = DemeUnits.for_particles(2 * R)
    partner = SUS if wall else LPS
    Es = e_star(LPS, partner)
    Rs = R if wall else R / 2
    dy = yield_overlap(Es, Rs, PY)    # the elastic case uses the same path length for comparison
    dt = dy / STEPS_PER_DY / SPEED
    gap = 2 * dy

    s = deme.DEMSolver([device])
    s.SetVerbosity("ERROR")
    model = s.DefineContactForceModel(THORNTON_MODEL.read_text(encoding="utf-8"))
    model.SetMustHaveMatProp({"E", "nu", "CoR", "mu", "Crr", "plastic_py"})
    model.SetMustPairwiseMatProp({"CoR", "mu", "Crr"})
    model.SetPerContactWildcards({"delta_time", "delta_tan_x", "delta_tan_y", "delta_tan_z", "delta_max"})
    model.SetPerOwnerWildcards(set(RESTART_KEYS))   # used by --restart only; zero here (set on every batch below,
    #                                                 see tests/thornton_restitution_test.py)

    def material(m, py):
        return s.LoadMaterial({"E": u.to_deme(m["E"], "pressure"), "nu": m["nu"], "CoR": 1.0, "mu": 0.0, "Crr": 0.0,
                               "plastic_py": u.to_deme(py, "pressure") if py else ELASTIC_PY})

    m_lps = material(LPS, PY if plastic else None)
    mass = RHO * 4.0 / 3.0 * math.pi * R ** 3
    sphere = s.LoadSphereType(u.to_deme(mass, "mass"), u.to_deme(R, "length"), m_lps)
    s.InstructBoxDomainDimension(*u.to_deme([(-4 * R, 4 * R), (-4 * R, 4 * R), (-4 * R, 6 * R)], "length"))

    z0 = (R if wall else 2 * R) + gap   # center of the moving sphere at start
    mover = s.AddClumps(sphere, [u.to_deme([0, 0, z0], "length")])
    mover.SetFamily(1)
    mover.SetOwnerWildcards({name: [0.0] for name in RESTART_KEYS})
    s.SetFamilyPrescribedLinVel(1)
    s.SetFamilyPrescribedAngVel(1)
    if wall:
        plane = s.AddExternalObject()
        plane.AddPlane([0, 0, 0], [0, 0, 1], material(SUS, None))
        plane.SetMass(u.to_deme(1e3 * mass, "mass"))
        plane.SetMOI([u.to_deme(1e3 * mass, "mass")] * 3)
        plane.SetFamily(2)
    else:
        fixed = s.AddClumps(sphere, [[0.0, 0.0, 0.0]])
        fixed.SetFamily(2)
        fixed.SetOwnerWildcards({name: [0.0] for name in RESTART_KEYS})
    s.SetFamilyFixed(2)
    tracker = s.Track(mover)
    s.SetTimeStepSize(u.to_deme(dt, "time"))
    s.SetExpandSafetyType("auto")
    s.Initialize()

    contact_len = R if wall else 2 * R
    chunk = u.to_deme(SAMPLE_EVERY * dt, "time")
    deltas, forces = [], []

    def overlap():
        return contact_len - u.to_si(tracker.Pos()[2], "length")

    for target in [t * dy for t in PATH] + [-gap]:
        sign = 1.0 if target > overlap() else -1.0          # +1: pressing (moving down)
        tracker.SetVel(u.to_deme([0, 0, -sign * SPEED], "velocity"))
        while sign * (target - overlap()) > 0:
            s.DoDynamicsThenSync(chunk)
            deltas.append(overlap())
            forces.append(u.to_si(tracker.ContactAcc()[2] * u.to_deme(mass, "mass"), "force"))
    deltas, forces = np.array(deltas), np.array(forces)
    expected = law(deltas, Es, Rs, PY if plastic else None)
    return deltas, forces, expected, dy


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=Path("~/deme-work/assb/thornton_contact_test").expanduser())
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cases = {"sphere_sphere": (False, True), "sphere_wall": (True, True), "elastic": (False, False)}
    results, ok = {}, True
    for name, (wall, plastic) in cases.items():
        d, f, g, dy = run_case(name, wall, plastic, args.device)
        results[name] = (d, f, g, dy)
        with open(args.out / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["delta_m", "F_deme_N", "F_law_N"])
            w.writerows(zip(d, f, g))
        err = np.max(np.abs(f - g)) / np.max(g)
        last = np.where(f > 1e-6 * np.max(f))[0]
        zero_at = d[last[-1] + 1] if len(last) and last[-1] + 1 < len(d) else float("nan")
        lz = np.where(g > 0)[0]
        zero_law = d[lz[-1] + 1] if len(lz) and lz[-1] + 1 < len(d) else float("nan")
        passed = err < TOL
        ok &= passed
        print(f"{name:14s} samples {len(d):5d}  delta_y {dy * 1e9:.3f} nm  peak {np.max(g) * 1e6:.3f} uN  "
              f"max error {err:.2e} of peak  force reaches 0 at {zero_at / dy:.3f} delta_y "
              f"(law {zero_law / dy:.3f})  {'PASS' if passed else 'FAIL'}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (name, (d, f, g, dy)) in zip(axes, results.items()):
        ax.plot(d / dy, g * 1e6, color="0.6", lw=3, label="law")
        ax.plot(d / dy, f * 1e6, color="tab:red", lw=1, label="DEME thornton.cu")
        ax.set_title(name)
        ax.set_xlabel("overlap / delta_y")
        ax.set_ylabel("normal force (uN)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.out / "thornton_contact_test.png", dpi=130)
    print(f"results in {args.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
