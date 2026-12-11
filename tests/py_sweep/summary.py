"""Porosity against pressure of the p_y sweep runs, next to the LPSC compaction curve (2026-12-11).

    PYTHONPATH=src python tests/py_sweep/summary.py [--work ~/deme-work/assb] [<run folder> ...]

No folders = <work>/py_sweep_c2_py* (tests/py_sweep/run.sh). Per run, every stage that saved walls, clumps and the
sphere VTK, in time order. Porosity in %, four ways:

  whole die   1 - solid volume / (die area x bed height)
  interior    the same inside the box MARGIN (5 um) in from all six walls. The die is 30 um wide and the layers of
              particles at the walls are looser than the bulk of a mm-size pellet (2.4 %-points at 10 MPa), so this
              is the one to hold against a measured pellet
  mass        every sphere counted whole: mass-conserving, the volume pressed out of a contact fills pores elsewhere
  net         every point of the box counted once, however many spheres hold it (the union of the spheres cut by
              the box; net_porosity.py, inclusion-exclusion): the overlapped material is thrown away

mass and net differ by the overlap volume: next to nothing at p_y 2 GPa (0.08 %-points at 50 MPa), several %-points
once the bed is dense. Above a relative density of about 0.85 contacts are no longer independent and both are too
dense (Harthong et al. 2009); 'mass' below zero means the contact model is past its range.

Until 2026-12-12 'net' took the sphere-sphere lenses off and nothing else, as the run itself still does
(solid_fraction_net of the run log and of walls.yaml: run.py overlap_volume). That is the same number until three
spheres share a point, and too porous after: 0.11 / 0.92 / 3.11 %-points at 45 / 75 / 100 MPa with p_y 0.1 GPa
(4.60 % at 100 MPa, above the 4.28 % at 75 MPa: the user's question), 0.17 at 100 MPa with p_y 0.2 GPa.

EXPERIMENT: the user's LPSC curve (void % read off the plot, +-0.5; measurement conditions not known).
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from demekit.plastic import sphere_centres
from net_porosity import boxes, saved_stages, solid_in_box

EXPERIMENT = {15: 29.4, 30: 23.6, 45: 15.0, 75: 10.0, 100: 8.5}   # pressure MPa: void %


def measure(job):
    """Porosity of one saved stage (``job``: stages/<stage>, its walls.yaml): whole die mass, whole die net,
    interior mass, interior net; the interior pair None when the bed is too thin for the box."""
    base, w = job
    xyz, r = sphere_centres(base)
    die, inner = boxes(w)
    out = [1 - w["solid_fraction"], 1 - solid_in_box(xyz, r, *die)[1] / np.prod(die[1] - die[0])]
    if inner is None:
        return out + [None, None]
    return out + [1 - v / np.prod(inner[1] - inner[0]) for v in solid_in_box(xyz, r, *inner)]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Porosity against pressure of the p_y sweep runs.")
    parser.add_argument("folders", nargs="*", type=Path)
    parser.add_argument("--work", type=Path, default=Path("~/deme-work/assb"))
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1), help="stages measured at once")
    args = parser.parse_args(argv)
    folders = args.folders or sorted(args.work.expanduser().glob("py_sweep_c2_py*"))
    folders = [f for f in folders if f.is_dir()]
    if not folders:
        print(f"no run folders (looked for {args.work.expanduser()}/py_sweep_c2_py*)")
        return 1
    runs = [(folder, saved_stages(folder)) for folder in folders]
    jobs = [(folder / "stages" / stage, w) for folder, stages in runs for stage, w in stages]
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(jobs)))) as pool:
        measured = iter(list(pool.map(measure, jobs)))
    table = {}   # pressure MPa -> run -> interior mass porosity %
    for folder, stages in runs:
        print(f"== {folder.name}")
        print("  stage      top MPa   bed um   whole mass   whole net   interior mass   interior net   experiment")
        for stage, w in stages:
            whole_mass, whole_net, mass, net = next(measured)
            p = w["walls"]["top"]["pressure"] / 1e6
            level = next((k for k in EXPERIMENT if abs(p - k) < 0.02 * k), None)
            inner = (f"{100 * mass:13.2f}  {100 * net:13.2f}" if mass is not None
                     else "            -              -")
            print(f"  {stage:9s} {p:8.2f} {w['bed_height'] * 1e6:8.2f} {100 * whole_mass:12.2f} "
                  f"{100 * whole_net:11.2f}   {inner}   "
                  + (f"{EXPERIMENT[level]:10.1f}" if level else "         -"))
            if level and mass is not None:
                table.setdefault(level, {})[folder.name] = 100 * mass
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
