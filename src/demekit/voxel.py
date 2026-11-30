"""Solid fraction with overlaps removed, for any sphere-based run (spheres or clumps), by voxelizing the union of
all spheres inside the die; also for a centre box and as a profile over height.

    python -m demekit.voxel <run dir> [--voxel 20e-9] [--stages fill hold_020 ...]
                            [--width 0.5] [--height 0.5] [--profile 2e-6]

Reads stages/<stage>_spheres.vtk (every sphere, clump components included, with its radius r) and the die box of
that stage: <stage>_walls.yaml when the stage saved one, else the last timeseries.csv row of the stage (bed from
z = 0 to bed_height, x/y = +-length/2, as run.py measures it). A voxel is solid when its centre lies in any sphere, so
overlaps between particles (and between the spheres of one clump) count once and the parts of spheres outside the
box count not at all; a particle cut by a box face counts with the part inside.

Per stage (<run>/solid_fraction_voxel.csv):
  solid_fraction        particle volume (templates.yaml: count x mass / density) / die volume, as run.py logs it
  solid_fraction_net    voxelized union inside the die / die volume
  solid_fraction_centre voxelized union inside the centre box / its volume: --width x the die width in x and y,
                        --height x the bed height in z, centred on the die axis and mid bed (default 0.5, 0.5: the
                        15 x 15 um box of the 30 um sphere runs, away from the side walls, bottom and top)
Per stage and height slice (<run>/solid_fraction_profile.csv, with --profile DZ): the union inside slices DZ thick
(the top one may be thinner), over the centre box's x-y extent (--width; 1 = the whole die section).

The run's own solid_fraction_net (run.py overlap_volume: analytic lenses + wall caps, triple overlaps ignored) is
spheres only; this one also covers clumps. Large dies are done in z slabs, so memory stays ~max_voxels bytes.
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import yaml


def read_spheres_vtk(path):
    """(xyz (n, 3), r (n,)) in m from a DEME component-sphere VTK (legacy ASCII, POINTS + SCALARS r)."""
    lines = Path(path).read_text().split("\n")
    i = next(k for k, s in enumerate(lines) if s.startswith("POINTS"))
    n = int(lines[i].split()[1])
    xyz = np.loadtxt(lines[i + 1:i + 1 + n], dtype=float).reshape(n, 3)
    j = next(k for k, s in enumerate(lines) if s.startswith("SCALARS r"))
    r = np.loadtxt(lines[j + 2:j + 2 + n], dtype=float).reshape(n)
    return xyz, r


def union_layers(xyz, r, lo, hi, dx, max_voxels=4e8):
    """Union of spheres (xyz, r) inside the box lo..hi by voxel-centre sampling at spacing ~dx (fitted to the box).
    Returns (z of each voxel layer's centre, solid voxels per layer, voxel volume m^3)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    nx, ny, nz = (max(1, int(round(v))) for v in (hi - lo) / dx)
    dxyz = (hi - lo) / [nx, ny, nz]
    slab = max(1, int(max_voxels // (nx * ny)))
    centre = [lo[a] + (np.arange(n) + 0.5) * dxyz[a] for a, n in enumerate((nx, ny, nz))]
    order = np.argsort(xyz[:, 2])
    zlo_s, zhi_s = xyz[order, 2] - r[order], xyz[order, 2] + r[order]
    counts = np.zeros(nz, dtype=np.int64)
    for k0 in range(0, nz, slab):
        k1 = min(nz, k0 + slab)
        base = (lo[0], lo[1], lo[2] + k0 * dxyz[2])
        z0, z1 = base[2], lo[2] + k1 * dxyz[2]
        grid = np.zeros((nx, ny, k1 - k0), dtype=bool)
        cen = (centre[0], centre[1], centre[2][k0:k1])
        sel = order[(zhi_s >= z0) & (zlo_s <= z1)]
        for c, rr in zip(xyz[sel], r[sel]):
            idx = []
            for a, n in enumerate((nx, ny, k1 - k0)):
                i0 = max(0, math.ceil((c[a] - rr - base[a]) / dxyz[a] - 0.5))
                i1 = min(n - 1, math.floor((c[a] + rr - base[a]) / dxyz[a] - 0.5))
                if i1 < i0:
                    break
                idx.append(slice(i0, i1 + 1))
            else:
                d2 = ((cen[0][idx[0]] - c[0]) ** 2)[:, None, None] + ((cen[1][idx[1]] - c[1]) ** 2)[None, :, None] \
                    + ((cen[2][idx[2]] - c[2]) ** 2)[None, None, :]
                grid[idx[0], idx[1], idx[2]] |= d2 <= rr * rr
        counts[k0:k1] = np.count_nonzero(grid, axis=(0, 1))
    return centre[2], counts, float(np.prod(dxyz))


def union_volume(xyz, r, lo, hi, dx, max_voxels=4e8):
    """Volume (m^3) of the union of spheres inside the box lo..hi."""
    _, counts, dv = union_layers(xyz, r, lo, hi, dx, max_voxels)
    return int(counts.sum()) * dv


def stage_box(run, stage):
    """(lo, hi) of the die (m) at the end of ``stage``: bed from z = 0 to bed_height, as run.py measure() takes it."""
    walls = run / "stages" / f"{stage}_walls.yaml"
    if walls.exists():
        w = yaml.safe_load(walls.read_text())
        lx, ly, top = w["length_x"], w["length_y"], w["bed_height"]
    else:
        rows = [row for row in csv.DictReader((run / "timeseries.csv").open()) if row["stage"] == stage]
        if not rows:
            raise ValueError(f"{stage}: no walls.yaml and no timeseries rows")
        lx, ly, top = (float(rows[-1][k]) for k in ("length_x", "length_y", "bed_height"))
    return np.array([-lx / 2, -ly / 2, 0.0]), np.array([lx / 2, ly / 2, top])


def particle_volume(run):
    t = yaml.safe_load((run / "templates.yaml").read_text())["templates"]
    return sum(x["count"] * x["mass"] / x["density"] for x in t)


def write_csv(path, rows):
    with Path(path).open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run", type=Path)
    p.add_argument("--voxel", type=float, default=20e-9, help="voxel size, m (default 20 nm)")
    p.add_argument("--stages", nargs="*", help="default: every stages/*_spheres.vtk")
    p.add_argument("--width", type=float, default=0.5, help="centre box / profile x-y extent, fraction of the die "
                                                             "width (default 0.5)")
    p.add_argument("--height", type=float, default=0.5, help="centre box height, fraction of the bed (default 0.5)")
    p.add_argument("--profile", type=float, help="also a profile over height in slices this thick, m")
    p.add_argument("--out", type=Path, help="CSV (default <run>/solid_fraction_voxel.csv; the profile goes next to "
                                            "it as solid_fraction_profile.csv)")
    a = p.parse_args(argv)
    if not (0 < a.width <= 1 and 0 < a.height <= 1):
        p.error("--width and --height are fractions in (0, 1]")
    run = a.run.expanduser()
    stages = a.stages or sorted(f.name[:-len("_spheres.vtk")] for f in (run / "stages").glob("*_spheres.vtk"))
    vp = particle_volume(run)
    rows, prof = [], []
    print(f"{'stage':<12} {'top um':>8} {'gross':>7} {'net':>7} {'logged':>7} {'centre':>7}   voxel "
          f"{a.voxel * 1e9:g} nm, centre {a.width:g} x width, {a.height:g} x bed")
    for st in stages:
        xyz, r = read_spheres_vtk(run / "stages" / f"{st}_spheres.vtk")
        lo, hi = stage_box(run, st)
        vol = float(np.prod(hi - lo))
        net = union_volume(xyz, r, lo, hi, a.voxel) / vol
        # centre column (x-y: width fraction, z: whole bed), one pass for the centre box and the profile
        clo = np.array([lo[0] * a.width, lo[1] * a.width, lo[2]])
        chi = np.array([hi[0] * a.width, hi[1] * a.width, hi[2]])
        zc, counts, dv = union_layers(xyz, r, clo, chi, a.voxel)
        area = float(np.prod(chi[:2] - clo[:2]))
        dz = (chi[2] - clo[2]) / counts.size
        mid, half = hi[2] / 2, a.height * hi[2] / 2
        k = (zc >= mid - half) & (zc < mid + half)
        centre = counts[k].sum() * dv / (k.sum() * dz * area)
        w = run / "stages" / f"{st}_walls.yaml"
        logged = yaml.safe_load(w.read_text()).get("solid_fraction_net") if w.exists() else None
        rows.append({"stage": st, "top_m": hi[2], "length_x_m": hi[0] * 2, "length_y_m": hi[1] * 2,
                     "n_spheres": len(r), "voxel_m": a.voxel, "solid_fraction": vp / vol,
                     "solid_fraction_net": net, "solid_fraction_net_logged": logged,
                     "centre_width_fraction": a.width, "centre_height_fraction": a.height,
                     "centre_z_from_m": mid - half, "centre_z_to_m": mid + half,
                     "solid_fraction_centre": centre})
        print(f"{st:<12} {hi[2] * 1e6:8.3f} {vp / vol:7.4f} {net:7.4f} "
              f"{'' if logged is None else f'{logged:.4f}':>7} {centre:7.4f}")
        if a.profile:
            edges = np.arange(0.0, hi[2], a.profile)
            for z0 in edges:
                z1 = min(z0 + a.profile, hi[2])
                s = (zc >= z0) & (zc < z1)
                if s.any():
                    prof.append({"stage": st, "z_from_m": z0, "z_to_m": z1, "z_mid_m": (z0 + z1) / 2,
                                 "width_fraction": a.width,
                                 "solid_fraction": counts[s].sum() * dv / (s.sum() * dz * area)})
    out = a.out or run / "solid_fraction_voxel.csv"
    write_csv(out, rows)
    print(f"-> {out}")
    if prof:
        pout = out.with_name("solid_fraction_profile.csv")
        write_csv(pout, prof)
        print(f"-> {pout} ({len(prof)} slices)")
        for st in stages:
            ph = [x for x in prof if x["stage"] == st]
            print(f"  {st}: " + " ".join(f"{x['solid_fraction']:.3f}" for x in ph) + "  (bottom -> top)")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
