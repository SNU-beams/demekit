"""Porosity against pressure of the p_y sweep runs, next to the LPSC compaction curve (2026-12-11).

    PYTHONPATH=src python tests/py_sweep/summary.py [--work ~/deme-work/assb] [<run folder> ...]

No folders = <work>/py_sweep_c2_py* (tests/py_sweep/run.sh). Per run, every stage that saved walls, clumps and the
sphere VTK, in time order. Porosity in %, four ways:

  whole die   1 - solid volume / (die area x bed height)
  interior    the same inside the box MARGIN (5 um) in from all six walls. The die is 30 um wide and the layers of
              particles at the walls are looser than the bulk of a mm-size pellet (2.4 %-points at 10 MPa), so this
              is the one to hold against a measured pellet
  mass        every sphere counted whole: mass-conserving, the volume pressed out of a contact fills pores elsewhere
  net         the overlaps removed (sphere-sphere lenses; in the whole die the wall caps too = solid_fraction_net)

mass and net differ by the overlap volume: next to nothing at p_y 2 GPa (0.08 %-points at 50 MPa), several %-points
once the bed is dense. Above a relative density of about 0.85 contacts are no longer independent and both are too
dense (Harthong et al. 2009); 'mass' below zero means the contact model is past its range.

EXPERIMENT: the user's LPSC curve (void % read off the plot, +-0.5; measurement conditions not known).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import cKDTree

from demekit.plastic import sphere_centres

EXPERIMENT = {15: 29.4, 30: 23.6, 45: 15.0, 75: 10.0, 100: 8.5}   # pressure MPa: void %
MARGIN = 5e-6


def quadrant(x, y, rho):
    """Area of the disc of radius rho (centre at the origin) where X > x and Y > y."""
    x = np.clip(x, -rho, rho)
    y = np.clip(y, -rho, rho)

    def seg(t):                                   # disc beyond X > t
        return rho ** 2 * np.arccos(np.clip(t / rho, -1, 1)) - t * np.sqrt(np.maximum(rho ** 2 - t ** 2, 0))

    def prim(t):                                  # integral of sqrt(rho^2 - t^2)
        return t / 2 * np.sqrt(np.maximum(rho ** 2 - t ** 2, 0)) + rho ** 2 / 2 * np.arcsin(np.clip(t / rho, -1, 1))

    xm = np.sqrt(np.maximum(rho ** 2 - y ** 2, 0))
    q_in = prim(xm) - prim(x) - y * (xm - x)
    q_out = np.where((x >= 0) & (y >= 0), 0.0,
                     np.where((x < 0) & (y >= 0), seg(y),
                              np.where((x >= 0) & (y < 0), seg(x), seg(x) + seg(y) - np.pi * rho ** 2)))
    return np.where(x ** 2 + y ** 2 < rho ** 2, q_in, q_out)


def sphere_in_box(xyz, r, lo, hi, n=64):
    """Volume of every sphere inside the box [lo, hi]: the disc-rectangle area exactly, Gauss-Legendre along z."""
    out = np.zeros(len(r))
    inside = np.all((xyz - r[:, None] >= lo) & (xyz + r[:, None] <= hi), axis=1)
    outside = np.any((xyz + r[:, None] <= lo) | (xyz - r[:, None] >= hi), axis=1)
    out[inside] = 4 / 3 * np.pi * r[inside] ** 3
    cut = ~inside & ~outside
    c, rr = xyz[cut], r[cut]
    g, w = np.polynomial.legendre.leggauss(n)
    za, zb = np.maximum(c[:, 2] - rr, lo[2]), np.minimum(c[:, 2] + rr, hi[2])
    z = (za + zb)[:, None] / 2 + (zb - za)[:, None] / 2 * g
    rho = np.sqrt(np.maximum(rr[:, None] ** 2 - (z - c[:, 2:3]) ** 2, 1e-40))
    x0, x1 = (lo[0] - c[:, 0])[:, None], (hi[0] - c[:, 0])[:, None]
    y0, y1 = (lo[1] - c[:, 1])[:, None], (hi[1] - c[:, 1])[:, None]
    area = quadrant(x0, y0, rho) - quadrant(x1, y0, rho) - quadrant(x0, y1, rho) + quadrant(x1, y1, rho)
    out[cut] = (area * w).sum(axis=1) * (zb - za) / 2
    return out


def interior(xyz, r, lx, ly, h):
    """Porosity (mass, net) inside the box MARGIN in from the six die walls (die centred on x = y = 0, floor z = 0),
    or None when the bed is too thin for it."""
    lo = np.array([-lx / 2 + MARGIN, -ly / 2 + MARGIN, MARGIN])
    hi = np.array([lx / 2 - MARGIN, ly / 2 - MARGIN, h - MARGIN])
    if np.any(hi - lo <= 0):
        return None
    solid = sphere_in_box(xyz, r, lo, hi).sum()
    pairs = cKDTree(xyz).query_pairs(2 * r.max(), output_type="ndarray")
    r1, r2 = r[pairs[:, 0]], r[pairs[:, 1]]
    step = xyz[pairs[:, 1]] - xyz[pairs[:, 0]]
    d = np.linalg.norm(step, axis=1)
    hit = (d < r1 + r2) & (d > abs(r1 - r2))    # a sphere wholly inside another has no lens
    pairs, r1, r2, step, d = pairs[hit], r1[hit], r2[hit], step[hit], d[hit]
    lens = np.pi * (r1 + r2 - d) ** 2 * (d ** 2 + 2 * d * (r1 + r2) - 3 * (r1 - r2) ** 2) / (12 * d)
    mid = xyz[pairs[:, 0]] + step * ((d ** 2 + r1 ** 2 - r2 ** 2) / (2 * d * d))[:, None]   # centre of the lens
    lens_in = lens[np.all((mid >= lo) & (mid <= hi), axis=1)].sum()
    volume = np.prod(hi - lo)
    return 1 - solid / volume, 1 - (solid - lens_in) / volume


def stages(folder):
    """(stage, walls.yaml) of every stage of the run that saved walls, clumps and spheres, in time order."""
    out = []
    for path in (folder / "stages").glob("*_walls.yaml"):
        stage = path.name[:-len("_walls.yaml")]
        if all((folder / "stages" / f"{stage}_{f}").exists() for f in ("clumps.csv", "spheres.vtk")):
            out.append((stage, yaml.safe_load(path.read_text(encoding="utf-8"))))
    return sorted(out, key=lambda s: s[1]["time"])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Porosity against pressure of the p_y sweep runs.")
    parser.add_argument("folders", nargs="*", type=Path)
    parser.add_argument("--work", type=Path, default=Path("~/deme-work/assb"))
    args = parser.parse_args(argv)
    folders = args.folders or sorted(args.work.expanduser().glob("py_sweep_c2_py*"))
    folders = [f for f in folders if f.is_dir()]
    if not folders:
        print(f"no run folders (looked for {args.work.expanduser()}/py_sweep_c2_py*)")
        return 1
    table = {}   # pressure MPa -> run -> interior mass porosity %
    for folder in folders:
        print(f"== {folder.name}")
        print("  stage      top MPa   bed um   whole mass   whole net   interior mass   interior net   experiment")
        for stage, w in stages(folder):
            xyz, r = sphere_centres(folder / "stages" / stage)
            inner = interior(xyz, r, w["length_x"], w["length_y"], w["bed_height"])
            p = w["walls"]["top"]["pressure"] / 1e6
            level = next((k for k in EXPERIMENT if abs(p - k) < 0.02 * k), None)
            mass, net = (f"{100 * v:13.2f}" for v in inner) if inner else ("            -",) * 2
            print(f"  {stage:9s} {p:8.2f} {w['bed_height'] * 1e6:8.2f} {100 * (1 - w['solid_fraction']):12.2f} "
                  f"{100 * (1 - w['solid_fraction_net']):11.2f}   {mass}  {net}   "
                  + (f"{EXPERIMENT[level]:10.1f}" if level else "         -"))
            if level and inner:
                table.setdefault(level, {})[folder.name] = 100 * inner[0]
    if table:
        names = [f.name for f in folders]
        print("== interior porosity %, mass-conserving, against the experiment")
        print("  MPa   experiment   " + "   ".join(names))
        for level in sorted(table):
            cells = "   ".join(f"{table[level][n]:{len(n)}.2f}" if n in table[level] else " " * (len(n) - 1) + "-"
                               for n in names)
            print(f"  {level:3d} {EXPERIMENT[level]:12.1f}   {cells}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
