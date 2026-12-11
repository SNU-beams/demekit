"""Per-particle stress from a contact snapshot (spheres only), the Love-Weber average over the particle volume

    sigma = (1/V) sum_c r_c (x) f_c      r_c: centre -> contact point, f_c: force the particle gets there

symmetrised; hydrostatic pressure p = -tr(sigma)/3 (compression positive) and von Mises sqrt(3/2 s:s) with s the
deviator. It is the mean stress inside a particle, far below the peak Hertz pressure under each contact, and the
contact law is elastic, so von Mises is not capped by a yield stress. Particles without contacts get 0.

    python -m demekit.stress <run output folder> [stage ...]

reads stages/<stage>_contacts.csv and <stage>_spheres.vtk (SI), writes stages/<stage>_stress.csv and adds the
point arrays pressure and von_mises to the VTK (ParaView: colour the glyphs by them). The run writes the same at
the end of every stage whose save has both contacts and clumps (user request 2026-11-05).

DEME contact file: f is the force on A, X the contact point; particles are owners 0..n-1 in the order of the
sphere file and the walls come after them. That order is checked: every contact point must lie within its
particle (else ValueError).
"""

import csv
import sys
from pathlib import Path

import numpy as np

COMPONENTS = [("xx", 0, 0), ("yy", 1, 1), ("zz", 2, 2), ("xy", 0, 1), ("xz", 0, 2), ("yz", 1, 2)]


def read_contacts(path):
    rows = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    rows = np.atleast_1d(rows)
    f = np.stack([rows["f_x"], rows["f_y"], rows["f_z"]], axis=1).astype(float)
    x = np.stack([rows["X"], rows["Y"], rows["Z"]], axis=1).astype(float)
    return rows["A"].astype(np.int64), rows["B"].astype(np.int64), f, x


def read_spheres_vtk(path):
    """Centres (n, 3) and radii (n,) from a DEME sphere VTK."""
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    i = next(k for k, l in enumerate(lines) if l.startswith("POINTS"))
    n = int(lines[i].split()[1])
    xyz = np.array(" ".join(lines[i + 1:i + 1 + n]).split(), float).reshape(n, 3)
    k = lines.index("SCALARS r float 1") + 2
    return xyz, np.array(lines[k:k + n], float)


def read_vtk_scalars(path, name):
    """One point array (n,) of a legacy ASCII VTK, or None if the file has none of that name."""
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    if f"SCALARS {name} float 1" not in lines:
        return None
    n = int(next(l for l in lines if l.startswith("POINT_DATA")).split()[1])
    k = lines.index(f"SCALARS {name} float 1") + 2
    return np.array(lines[k:k + n], float)


def particle_stress(xyz, r, a, b, f, x):
    """Stress tensor of every sphere (n, 3, 3) in Pa and its contact count."""
    n = len(r)
    sigma, count = np.zeros((n, 3, 3)), np.zeros(n, int)
    for owner, force in ((a, f), (b, -f)):
        k = owner < n                       # the other owners are walls
        i, branch = owner[k], x[k] - xyz[owner[k]]
        if np.any(np.linalg.norm(branch, axis=1) > 1.01 * r[i]):
            raise ValueError("contact points outside their particles: the owner ids do not follow the sphere order "
                             "(clumps or meshes?)")
        np.add.at(sigma, i, np.einsum("ci,cj->cij", branch, force[k]))
        # a contact resting in its plastic dent is in the file for its history (run.drop_idle_pairs) but carries no force
        np.add.at(count, i, np.any(force[k] != 0, axis=1).astype(int))
    sigma /= (4 / 3 * np.pi * r ** 3)[:, None, None]
    return 0.5 * (sigma + sigma.transpose(0, 2, 1)), count


def invariants(sigma):
    """Hydrostatic pressure (compression positive) and von Mises stress, Pa."""
    p = -np.trace(sigma, axis1=1, axis2=2) / 3
    s = sigma + p[:, None, None] * np.eye(3)
    return p, np.sqrt(1.5 * np.einsum("nij,nij->n", s, s))


def add_vtk_arrays(path, arrays):
    """Append point arrays {name: values} to a legacy ASCII VTK, replacing ones of the same name."""
    lines = Path(path).read_text(encoding="utf-8").rstrip("\n").split("\n")
    out, skip = [], 0
    for line in lines:
        parts = line.split()
        if skip:
            skip -= len(parts) if parts and parts[0] != "LOOKUP_TABLE" else 0
            continue
        if parts[:1] == ["SCALARS"] and parts[1] in arrays:
            skip = len(next(iter(arrays.values())))
            continue
        out.append(line)
    for name, values in arrays.items():
        out += [f"SCALARS {name} float 1", "LOOKUP_TABLE default"] + [f"{v:.6g}" for v in values]
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")


def write_stress_csv(path, xyz, r, sigma, count, material=None):
    """``material``: the material number of every particle (demekit.labels), written as the last column if given."""
    p, vm = invariants(sigma)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "X", "Y", "Z", "r", "contacts", "pressure", "von_mises"] + [f"s_{c}" for c, _, _ in COMPONENTS]
                   + ([] if material is None else ["material"]))
        for i in range(len(r)):
            w.writerow([i, *(f"{v:.8g}" for v in xyz[i]), f"{r[i]:.6g}", count[i], f"{p[i]:.6g}", f"{vm[i]:.6g}",
                        *(f"{sigma[i, j, k]:.6g}" for _, j, k in COMPONENTS)]
                       + ([] if material is None else [int(material[i])]))
    return p, vm


def summary(xyz, r, sigma):
    """Volume-weighted means: pressure, von Mises and the vertical stress (all Pa)."""
    p, vm = invariants(sigma)
    v = 4 / 3 * np.pi * r ** 3
    return {"pressure": float(np.sum(v * p) / v.sum()), "von_mises": float(np.sum(v * vm) / v.sum()),
            "von_mises_median": float(np.median(vm)), "sigma_zz": float(np.sum(v * sigma[:, 2, 2]) / v.sum())}


def stage_stress(base, xyz=None, r=None, material=None):
    """Stress of one saved stage (``base`` = stages/<stage>): <base>_stress.csv, pressure and von_mises in
    <base>_spheres.vtk when it exists. Centres and radii from the VTK unless given; the material numbers too, when
    the VTK has them (it does not in runs before 2026-12-09: no material column then). Returns summary()."""
    base = str(base)
    vtk = Path(base + "_spheres.vtk")
    if xyz is None:
        xyz, r = read_spheres_vtk(vtk)
    if material is None and vtk.exists():
        material = read_vtk_scalars(vtk, "material")
    sigma, count = particle_stress(xyz, r, *read_contacts(base + "_contacts.csv"))
    p, vm = write_stress_csv(base + "_stress.csv", xyz, r, sigma, count, material)
    if vtk.exists():
        add_vtk_arrays(vtk, {"pressure": p, "von_mises": vm})
    return summary(xyz, r, sigma)


def main(folder, stages=()):
    folder = Path(folder).expanduser() / "stages"
    if not stages:
        stages = sorted(p.name[:-len("_contacts.csv")] for p in folder.glob("*_contacts.csv")
                        if (folder / (p.name[:-len("_contacts.csv")] + "_spheres.vtk")).exists())
    for s in stages:
        m = stage_stress(folder / s)
        print(f"{s}: mean pressure {m['pressure'] / 1e6:.4g} MPa, mean von Mises {m['von_mises'] / 1e6:.4g} MPa "
              f"(median {m['von_mises_median'] / 1e6:.4g}), mean sigma_zz {m['sigma_zz'] / 1e6:.4g} MPa "
              f"(volume-weighted over the particles)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
