"""Restart check for the Thornton contact history (2026-12-10, stages 2 and 3 of the Thornton work).

    cd "<demekit folder>" && PYTHONPATH=src ~/deme-env/bin/python tests/thornton_restart_test.py [--out DIR]

One contact is pressed past yield and released in two steps under prescribed motion: first part of the way down the
unloading curve (save A, force > 0), then into the dent the plastic flow left (save B, overlap > 0 but no force). Each
save writes the contact file the way demekit.run does (every pair, then drop_idle_pairs). Then

  output   demekit.plastic.contact_table on each saved file must give the state (unloaded / open), the overlap, the
           residual overlap delta_p and the force that DEME measured
  restart  a new solver gets the saved position and the history the way demekit.run --restart does it
           (read_contact_history, give_back_history: thornton.cu takes the history over from owner wildcards).
           The contact must give the saved force at once and follow the law when pressed to 40 delta_y
  control  the same restart without the history: the contact starts on the plastic envelope (the behaviour before
           2026-12-10), far above the saved force

Cases
  sphere_sphere   LPSCl spheres of 2.0 and 1.2 um radius in two batches (the pair crosses batches)
  sphere_wall     LPSCl sphere on an elastic SUS304 plane
CoR 1 and mu 0, so the measured force is the normal spring force alone. py = the library value (2 GPa).
Writes <case>.csv and thornton_restart_test.png into --out, prints the errors, exits 1 on a fail.
"""

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

import DEME as deme
from demekit.plastic import STATES, contact_table, effective_modulus, read_contact_rows, thornton
from demekit.run import (HISTORY, RESTART_KEYS, THORNTON_MODEL, drop_idle_pairs, give_back_history,
                         read_contact_history)
from demekit.scaling import DemeUnits
from demekit.templates import ELASTIC_PY

R1, R2 = 2.0e-6, 1.2e-6           # moving sphere, fixed sphere (m)
RHO = 1.9e3                       # kg/m^3 (motion is prescribed, so mass only scales ContactAcc back to force)
LPS = {"E": 33.13e9, "nu": 0.37, "py": 2.0e9}   # LPSCl_C8, lib/mat
SUS = {"E": 200e9, "nu": 0.265, "py": None}     # SUS304
PEAK, FURTHER = 30.0, 40.0        # press to PEAK delta_y, save A and B on the way back, after restart press to FURTHER
SPEED = 0.02                      # m/s
STEPS_PER_DY = 300                # time steps per delta_y of travel
SAMPLE_EVERY = 10                 # steps between samples
TOL = 2e-3                        # max |F_deme - F_law| / F_peak
NAMES = HISTORY + ("delta_max",)


class Contact:
    """One sphere pressed on a fixed sphere or on a plane at z = 0, in a new solver."""

    def __init__(self, wall, delta0, device, history=None):
        self.wall = wall
        self.u = u = DemeUnits.for_particles(2 * R2)
        partner = SUS if wall else LPS
        self.e_star = effective_modulus(LPS["E"], LPS["nu"], partner["E"], partner["nu"])
        self.r_star = R1 if wall else R1 * R2 / (R1 + R2)
        self.dy = (math.pi * LPS["py"] / (2 * self.e_star)) ** 2 * self.r_star
        self.dt = self.dy / STEPS_PER_DY / SPEED
        self.length = R1 if wall else R1 + R2      # centre height of the moving sphere at first touch
        self.mass = RHO * 4.0 / 3.0 * math.pi * R1 ** 3

        s = deme.DEMSolver([device])
        s.SetVerbosity("ERROR")
        model = s.DefineContactForceModel(THORNTON_MODEL.read_text(encoding="utf-8"))
        model.SetMustHaveMatProp({"E", "nu", "CoR", "mu", "Crr", "plastic_py"})
        model.SetMustPairwiseMatProp({"CoR", "mu", "Crr"})
        model.SetPerContactWildcards(set(NAMES))
        model.SetPerOwnerWildcards(set(RESTART_KEYS))

        def material(m):
            return s.LoadMaterial({"E": u.to_deme(m["E"], "pressure"), "nu": m["nu"], "CoR": 1.0, "mu": 0.0,
                                   "Crr": 0.0,
                                   "plastic_py": u.to_deme(m["py"], "pressure") if m["py"] else ELASTIC_PY})

        m_lps = material(LPS)
        big = s.LoadSphereType(u.to_deme(self.mass, "mass"), u.to_deme(R1, "length"), m_lps)
        s.InstructBoxDomainDimension(*u.to_deme([(-4 * R1, 4 * R1), (-4 * R1, 4 * R1), (-4 * R1, 6 * R1)], "length"))
        mover = s.AddClumps(big, [u.to_deme([0, 0, self.length - delta0], "length")])
        mover.SetFamily(1)
        mover.SetOwnerWildcards({name: [0.0] for name in RESTART_KEYS})
        s.SetFamilyPrescribedLinVel(1)
        s.SetFamilyPrescribedAngVel(1)
        if wall:
            plane = s.AddExternalObject()
            plane.AddPlane([0, 0, 0], [0, 0, 1], material(SUS))
            plane.SetMass(u.to_deme(1e3 * self.mass, "mass"))
            plane.SetMOI([u.to_deme(1e3 * self.mass, "mass")] * 3)
            plane.SetFamily(2)
        else:
            small = s.LoadSphereType(u.to_deme(RHO * 4.0 / 3.0 * math.pi * R2 ** 3, "mass"), u.to_deme(R2, "length"),
                                     m_lps)
            fixed = s.AddClumps(small, [[0.0, 0.0, 0.0]])
            fixed.SetFamily(2)
            fixed.SetOwnerWildcards({name: [0.0] for name in RESTART_KEYS})
        s.SetFamilyFixed(2)
        self.tracker = s.Track(mover)
        s.SetTimeStepSize(u.to_deme(self.dt, "time"))
        s.SetExpandSafetyType("auto")
        s.Initialize()
        self.s = s
        self.chunk = u.to_deme(SAMPLE_EVERY * self.dt, "time")
        self.steps = give_back_history(s, history, 1 if wall else 2, u.to_deme(self.dt, "time")) if history else 0
        self.path = []   # (overlap, force) samples

    def overlap(self):
        return self.length - self.u.to_si(self.tracker.Pos()[2], "length")

    def force(self):
        return self.u.to_si(self.tracker.ContactAcc()[2] * self.u.to_deme(self.mass, "mass"), "force")

    def hold(self):
        """One chunk at rest; returns (overlap, force)."""
        self.tracker.SetVel([0.0, 0.0, 0.0])
        self.s.DoDynamicsThenSync(self.chunk)
        self.path.append((self.overlap(), self.force()))
        return self.path[-1]

    def move_to(self, target):
        sign = 1.0 if target > self.overlap() else -1.0          # +1: pressing (moving down)
        self.tracker.SetVel(self.u.to_deme([0, 0, -sign * SPEED], "velocity"))
        while sign * (target - self.overlap()) > 0:
            self.s.DoDynamicsThenSync(self.chunk)
            self.path.append((self.overlap(), self.force()))
        return self.hold()

    def save(self, path):
        """The contact file as demekit.run writes it (SI, pairs without force or history dropped)."""
        self.s.WriteContactFile(str(path), -1.0)
        self.s.WaitForPendingOutput()
        self.u.csv_to_si(path)
        return drop_idle_pairs(path, NAMES)

    def law(self, d_max0=0.0):
        """The law's force along the sampled path, the history starting at ``d_max0``."""
        out, d_max = [], d_max0
        for d, _ in self.path:
            res = thornton(d, d_max, self.e_star, self.r_star, LPS["py"])
            out.append(float(res["force"]))
            d_max = float(res["delta_max"])
        return np.array(out)

    def table(self, path):
        """demekit.plastic on a saved file, with the sphere centres from the tracker."""
        xyz = np.array([[0.0, 0.0, self.length - self.overlap()], [0.0, 0.0, 0.0]])
        planes = [{"normal": (0, 0, 1), "coordinate": 0.0, "material": 1}]
        return contact_table(read_contact_rows(path), xyz, np.array([R1, R2]), np.array([0, 0]), [LPS, SUS], planes)


def run_case(name, wall, out, device):
    ok, lines = True, []

    def check(label, value, limit):
        nonlocal ok
        passed = value < limit
        ok &= passed
        lines.append(f"  {label:<58s} {value:9.2e}  (limit {limit:.0e})  {'PASS' if passed else 'FAIL'}")

    first = Contact(wall, -2.0e-9, device)     # starts 2 nm apart
    dy = first.dy
    d_peak, _ = first.move_to(PEAK * dy)      # the first sample at or past PEAK delta_y
    at_peak = thornton(d_peak, 0.0, first.e_star, first.r_star, LPS["py"])
    peak, d_p = float(at_peak["force"]), float(at_peak["delta_p"])
    saves = {}
    for label, target, state in (("A", d_p + 0.5 * (d_peak - d_p), "unloaded"), ("B", 0.5 * d_p, "open")):
        d, f = first.move_to(target)
        path = out / f"{name}_{label}_contacts.csv"
        kept, idle = first.save(path)
        t = first.table(path)
        saves[label] = (d, f, path)
        check(f"save {label}: one contact in the file ({kept} rows)", abs(kept - 1), 0.5)
        check(f"save {label}: state {STATES[t['state'][0]]} (expected {state})", float(STATES[t["state"][0]] != state),
              0.5)
        check(f"save {label}: |delta - tracker overlap| / delta_y", abs(t["delta"][0] - d) / dy, 1e-2)
        check(f"save {label}: |delta_max - peak overlap| / peak overlap", abs(t["delta_max"][0] - d_peak) / d_peak,
              1e-5)
        check(f"save {label}: |delta_p - law| / delta_y", abs(t["delta_p"][0] - d_p) / dy, 1e-3)
        check(f"save {label}: |f_law - DEME force| / peak", abs(t["f_law"][0] - f) / peak, TOL)
    check("first run: max |F_deme - F_law| / peak", np.max(np.abs(np.array(first.path)[:, 1] - first.law())) / peak,
          TOL)
    lines.append(f"  delta_y {dy * 1e9:.3f} nm, peak force {peak * 1e6:.3f} uN, delta_p {d_p / dy:.2f} delta_y; "
                 f"saved force A {saves['A'][1] * 1e6:.3f} uN, B {saves['B'][1] * 1e6:.3f} uN")

    runs = {"first": first}
    for label, (d, f, path) in saves.items():
        history = read_contact_history(path, NAMES, first.u)
        again = Contact(wall, d, device, history)
        _, f0 = again.hold()
        left = sum(np.count_nonzero(again.s.GetAllOwnerWildcardValue(n)) for n in RESTART_KEYS)
        again.move_to(FURTHER * dy)
        check(f"restart {label}: |first force - saved force| / peak ({again.steps} hand-over step)",
              abs(f0 - f) / peak, TOL)
        check(f"restart {label}: hand-over values left in the owner wildcards", float(left), 0.5)
        check(f"restart {label}: max |F_deme - F_law| / peak to {FURTHER:g} delta_y",
              np.max(np.abs(np.array(again.path)[:, 1] - again.law(d_peak))) / peak, TOL)
        runs[f"restart {label}"] = again
    d, f, _ = saves["A"]
    control = Contact(wall, d, device)
    _, f0 = control.hold()
    control.move_to(FURTHER * dy)
    lines.append(f"  control (A without history): first force {f0 * 1e6:.3f} uN = {f0 / f:.2f} x the saved force")
    check("control: saved force / first force (must differ)", f / f0, 0.67)
    runs["control"] = control

    print(f"{name}")
    print("\n".join(lines))
    with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "delta_m", "F_deme_N", "F_law_N"])
        for label, c in runs.items():
            law = c.law(0.0 if label in ("first", "control") else d_peak)
            w.writerows((label, d, f, g) for (d, f), g in zip(c.path, law))
    return ok, runs, dy


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=Path("~/deme-work/assb/thornton_restart_test").expanduser())
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ok, results = True, {}
    for name, wall in (("sphere_sphere", False), ("sphere_wall", True)):
        passed, runs, dy = run_case(name, wall, args.out, args.device)
        ok &= passed
        results[name] = (runs, dy)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    style = {"first": ("0.6", 3), "restart A": ("tab:red", 1.2), "restart B": ("tab:blue", 1.2),
             "control": ("tab:green", 1.2)}
    for ax, (name, (runs, dy)) in zip(axes, results.items()):
        for label, c in runs.items():
            p = np.array(c.path)
            ax.plot(p[:, 0] / dy, p[:, 1] * 1e6, color=style[label][0], lw=style[label][1],
                    label={"first": "first run (press, release)", "control": "restart at A, no history"}.get(
                        label, f"{label}, history restored"))
        ax.set_title(name)
        ax.set_xlabel("overlap / delta_y")
        ax.set_ylabel("normal force (uN)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out / "thornton_restart_test.png", dpi=130)
    print(f"{'PASS' if ok else 'FAIL'}; results in {args.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
