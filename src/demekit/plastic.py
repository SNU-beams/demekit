"""Plastic state of every contact of a saved stage (solver.contact_model thornton), from the contact file.

    python -m demekit.plastic <run output folder> [stage ...]

reads stages/<stage>_contacts.csv, <stage>_spheres.vtk, <stage>_clumps.csv and <stage>_walls.yaml plus the run's
resolved_config.yaml and templates.yaml, and writes stages/<stage>_plastic.csv (SI), one row per sphere-sphere (SS) and
sphere-wall (SA) contact:

    geoA, geoB    sphere numbers as in the contact file; geoB of an SA row is the wall plane
    state         elastic    never pressed past the yield overlap delta_y
                  plastic    yielded and at its largest overlap: on the plastic envelope
                  unloaded   yielded and now below its largest overlap: elastic, on the unloading curve
                  open       yielded and now inside the dent it left (overlap <= delta_p): no force
    delta         overlap now, from the sphere centres and the wall positions
    delta_max     largest overlap this contact has seen (the contact history of thornton.cu)
    delta_y       yield overlap of the pair (inf for a pair without plastic.py)
    delta_p       residual overlap: where the force of this contact falls to zero on unloading (0 if not yielded)
    radius, area  contact radius a and pi a^2 now, as thornton.cu uses them (0 when open)
    f_n           normal force in the contact file, f . n (it includes the damping force)
    f_law         spring force of the law at (delta, delta_max)

The run writes the same file at every stage whose save has contacts (user request 2026-12-10: stage 2 of the Thornton
work). The equations are those of force_models/thornton.cu (Thornton 1997) in double precision: thornton() below;
tests/thornton_restart_test.py compares the two.

Precision: a contact counts as on the envelope when delta is within DELTA_TOL of delta_max, so delta must be good
to well below that. DEME holds positions in single precision: about 4e-12 m in a bed 40 um tall, and the clump CSV
keeps all of it. The sphere VTK has only 6 digits, 1e-10 m for a coordinate above 10 um: read from it, 19% of the
contacts of a 30x30 um bed came out more than DELTA_TOL too small and counted as unloaded (found 2026-12-10). So the
centres come from the clump CSV (sphere_centres); with multi-sphere clumps only the VTK has them and the split
between plastic and unloaded is that uncertain.
"""

import csv
import sys
from pathlib import Path

import numpy as np
import yaml

from .stress import read_spheres_vtk
from .walls import face_geometry

STATES = ("elastic", "plastic", "unloaded", "open")
DELTA_TOL = 2e-11   # m: delta within this of delta_max counts as on the envelope (see Precision above)
COLUMNS = ("delta", "delta_max", "delta_y", "delta_p", "radius", "area", "f_n", "f_law")


def thornton(delta, delta_max, e_star, r_star, py):
    """Thornton's elastic - perfectly plastic normal law, as force_models/thornton.cu, for arrays of contacts.

    ``delta`` overlap now, ``delta_max`` the largest overlap before now (the stored history), ``e_star``, ``r_star``
    the pair's effective modulus and radius, ``py`` its limiting contact pressure (inf: elastic). Returns a dict of
    arrays: force (normal spring force), radius (contact radius), delta_y, delta_p (0 until yielded), yielded,
    loading (pressing at or past the old maximum) and delta_max (the history after this evaluation)."""
    delta = np.maximum(np.asarray(delta, float), 0.0)
    old_max = np.broadcast_to(np.asarray(delta_max, float), delta.shape)
    e_star, r_star, py = (np.broadcast_to(np.asarray(x, float), delta.shape) for x in (e_star, r_star, py))
    d_max = np.maximum(old_max, delta)
    plastic = np.isfinite(py)
    p = np.where(plastic, py, 0.0)
    a_y = np.pi * p * r_star / (2 * e_star)
    d_y = a_y ** 2 / r_star
    yielded = plastic & (d_max > d_y)
    f_max = 4 / 3 * e_star * a_y ** 3 / r_star + np.pi * p * r_star * (d_max - d_y)
    a_p = np.sqrt(r_star * d_max)
    with np.errstate(divide="ignore", invalid="ignore"):
        r_p = np.where(yielded, 4 * e_star * a_p ** 3 / (3 * f_max), 1.0)
        d_p = np.where(yielded, d_max - 3 * f_max / (4 * e_star * a_p), 0.0)
    loading = delta >= old_max
    a_hertz = np.sqrt(r_star * delta)
    a_unload = np.sqrt(r_p * np.maximum(delta - d_p, 0.0))
    on_hertz = ~yielded | loading                       # the contact radius stays sqrt(R* delta) on the envelope
    radius = np.where(on_hertz, a_hertz, a_unload)
    force = np.where(~yielded, 4 / 3 * e_star * a_hertz ** 3 / r_star,
                     np.where(loading, f_max, 4 / 3 * e_star * a_unload ** 3 / r_p))
    return {"force": force, "radius": radius, "delta_y": np.where(plastic, d_y, np.inf), "delta_p": d_p,
            "yielded": yielded, "loading": loading, "delta_max": d_max}


def effective_modulus(e_a, nu_a, e_b, nu_b):
    return 1.0 / ((1 - nu_a ** 2) / e_a + (1 - nu_b ** 2) / e_b)


def sphere_centres(base):
    """Centre and radius of every sphere of a saved stage (``base`` = stages/<stage>). Radii and order from
    <base>_spheres.vtk; the centres from <base>_clumps.csv when it lists the same spheres (every particle a single
    sphere), because the VTK positions are too coarse for the overlap (Precision, at the top)."""
    xyz, r = read_spheres_vtk(str(base) + "_spheres.vtk")
    clumps = Path(str(base) + "_clumps.csv")
    if clumps.exists():
        with open(clumps, newline="", encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        if len(rows) - 1 == len(r):
            columns = [rows[0].index(c) for c in ("X", "Y", "Z")]
            fine = np.array([[float(row[i]) for i in columns] for row in rows[1:]])
            if np.abs(fine - xyz).max() <= 1e-5 * np.abs(xyz).max():   # the same spheres in the same order
                return fine, r
    return xyz, r


def read_contact_rows(path):
    """The contact file as a structured array (empty file: no rows)."""
    with open(path, encoding="utf-8") as fh:
        if sum(1 for _ in fh) < 2:
            return None
    return np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8"))


def contact_table(rows, xyz, r, sphere_material, materials, planes):
    """Plastic state of the SS and SA contacts in ``rows`` (read_contact_rows).

    ``xyz``, ``r``: centre and radius of every sphere, in the order of the sphere file (= geoA / geoB).
    ``sphere_material``: material number of every sphere; ``materials``: [{"E", "nu", "py" (None: elastic)}].
    ``planes``: the wall planes in DEME's order (geoB of SA rows): [{"normal" inward, "coordinate" along its axis,
    "material" number}]. Returns {"contact_type", "geoA", "geoB", "state", + COLUMNS} (arrays; other contact types
    are left out)."""
    empty = {"contact_type": np.array([], str), "geoA": np.array([], int), "geoB": np.array([], int),
             "state": np.array([], int), **{c: np.array([], float) for c in COLUMNS}}
    if rows is None:
        return empty
    if "delta_max" not in rows.dtype.names:
        raise ValueError("the contact file has no delta_max: not a contact_model thornton run")
    if "geoA" not in rows.dtype.names:
        raise ValueError("the contact file has no geoA / geoB columns")
    kind = rows["contact_type"]
    used = (kind == "SS") | (kind == "SA")
    rows, kind = rows[used], kind[used]
    if not len(rows):
        return empty
    ss = kind == "SS"
    a, b = rows["geoA"].astype(np.int64), rows["geoB"].astype(np.int64)
    n = np.stack([rows["n_x"], rows["n_y"], rows["n_z"]], axis=1).astype(float)     # from B to A
    f = np.stack([rows["f_x"], rows["f_y"], rows["f_z"]], axis=1).astype(float)     # on A
    e = np.array([m["E"] for m in materials], float)
    nu = np.array([m["nu"] for m in materials], float)
    py = np.array([np.inf if m.get("py") is None else m["py"] for m in materials], float)
    mat_a = np.asarray(sphere_material)[a]
    # B: a sphere (SS) or a wall plane (SA)
    mat_b = np.empty(len(rows), int)
    mat_b[ss] = np.asarray(sphere_material)[b[ss]]
    r_star = np.empty(len(rows))
    delta = np.empty(len(rows))
    r_star[ss] = r[a[ss]] * r[b[ss]] / (r[a[ss]] + r[b[ss]])
    delta[ss] = r[a[ss]] + r[b[ss]] - np.linalg.norm(xyz[a[ss]] - xyz[b[ss]], axis=1)
    if np.any(~ss):
        if np.any(b[~ss] >= len(planes)):
            raise ValueError(f"the contact file names wall plane {b[~ss].max()} but the run has {len(planes)}")
        normal = np.array([p["normal"] for p in planes], float)[b[~ss]]
        if np.any(np.sum(normal * n[~ss], axis=1) < 0.99):
            raise ValueError("wall contact normals do not match the wall planes: the plane order is not the run's")
        point = np.abs(normal) * np.array([p["coordinate"] for p in planes], float)[b[~ss], None]  # on the plane
        mat_b[~ss] = np.array([p["material"] for p in planes], int)[b[~ss]]
        r_star[~ss] = r[a[~ss]]
        delta[~ss] = r[a[~ss]] - np.sum((xyz[a[~ss]] - point) * normal, axis=1)
    e_star = effective_modulus(e[mat_a], nu[mat_a], e[mat_b], nu[mat_b])
    d_max = rows["delta_max"].astype(float)
    law = thornton(delta, d_max, e_star, r_star, np.minimum(py[mat_a], py[mat_b]))
    d_max = np.maximum(d_max, delta)
    state = np.zeros(len(rows), int)                                             # elastic
    y = law["yielded"]
    state[y & (delta >= d_max - DELTA_TOL)] = 1                                  # plastic
    state[y & (delta < d_max - DELTA_TOL)] = 2                                   # unloaded
    state[y & (delta <= law["delta_p"])] = 3                                     # open
    return {"contact_type": kind, "geoA": a, "geoB": b, "state": state, "delta": delta, "delta_max": d_max,
            "delta_y": law["delta_y"], "delta_p": law["delta_p"], "radius": law["radius"],
            "area": np.pi * law["radius"] ** 2, "f_n": np.sum(f * n, axis=1), "f_law": law["force"]}


def write_plastic_csv(path, table):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["contact_type", "geoA", "geoB", "state", *COLUMNS])
        for i in range(len(table["state"])):
            w.writerow([table["contact_type"][i], table["geoA"][i], table["geoB"][i], STATES[table["state"][i]],
                        *(f"{table[c][i]:.6g}" for c in COLUMNS)])


def summary(table):
    """Counts per state and a few medians, for the run log."""
    n = len(table["state"])
    out = {"contacts": n, **{s: int(np.sum(table["state"] == k)) for k, s in enumerate(STATES)}}
    yielded = table["state"] > 0
    loaded = table["f_law"] > 0
    out["delta_p_median"] = float(np.median(table["delta_p"][yielded])) if yielded.any() else 0.0
    out["area_total"] = float(table["area"].sum())
    # file force / law force over the loaded contacts: 1 in a bed at rest (the file force includes damping)
    out["force_ratio_median"] = float(np.median(table["f_n"][loaded] / table["f_law"][loaded])) if loaded.any() \
        else float("nan")
    return out


def describe(s):
    """One line for the log from summary()."""
    if not s["contacts"]:
        return "no sphere contacts"
    share = ", ".join(f"{name} {100 * s[name] / s['contacts']:.1f}%" for name in STATES)
    return (f"{s['contacts']} contacts: {share}; residual overlap delta_p median "
            f"{s['delta_p_median'] * 1e9:.3g} nm (yielded), contact area {s['area_total'] * 1e12:.4g} um^2 in total, "
            f"file / law normal force median {s['force_ratio_median']:.3f}")


def stage_plastic(base, xyz, r, sphere_material, materials, planes):
    """<base>_plastic.csv from <base>_contacts.csv (``base`` = stages/<stage>). Returns summary()."""
    table = contact_table(read_contact_rows(str(base) + "_contacts.csv"), xyz, r, sphere_material, materials, planes)
    write_plastic_csv(str(base) + "_plastic.csv", table)
    return summary(table)


# ------------------------------------------------------------------------------------------ from a run folder

def material_key(m):
    """Name of a resolved material dict; one written inline in the run file has none and is told apart by identity."""
    return m["name"] or f"inline_{id(m)}"


def material_numbers(powder_materials, wall_materials):
    """({material_key: number}, [{"E", "nu", "py"}]) over the resolved material dicts of the powders and walls."""
    index, out = {}, []
    for m in list(powder_materials) + list(wall_materials):
        key = material_key(m)
        if key not in index:
            index[key] = len(out)
            out.append({"E": m["E"], "nu": m["nu"], "py": m.get("plastic", {}).get("py")})
    return index, out


def run_inputs(folder, stage):
    """sphere_material, materials and planes of a finished run, from resolved_config.yaml, templates.yaml and
    stages/<stage>_walls.yaml (the wall positions; the stage must have saved walls)."""
    folder = Path(folder)
    resolved = yaml.safe_load((folder / "resolved_config.yaml").read_text(encoding="utf-8"))
    templates = yaml.safe_load((folder / "templates.yaml").read_text(encoding="utf-8"))["templates"]
    powders = {name: p["material"] for name, p in resolved["composition"]["powders"].items()}
    index, materials = material_numbers(powders.values(), [w["material"] for w in resolved["walls"].values()])
    sphere_material = []
    for t in templates:
        if t["type"] == "mesh":
            raise ValueError("mesh particles: the plastic law covers sphere contacts only")
        m = powders[t["powder"]]
        spheres = len(t["spheres_xyzr"]) if t["type"] == "clump" else 1
        sphere_material += [index[material_key(m)]] * (t["count"] * spheres)
    walls_file = folder / "stages" / f"{stage}_walls.yaml"
    if not walls_file.exists():
        raise ValueError(f"{walls_file.name} not found: the stage must save walls (their positions give the overlap "
                         "of the wall contacts)")
    saved = yaml.safe_load(walls_file.read_text(encoding="utf-8"))
    half = {"x_minus": -saved["length_x"] / 2, "x_plus": saved["length_x"] / 2,
            "y_minus": -saved["length_y"] / 2, "y_plus": saved["length_y"] / 2}
    planes = []
    for name, w in resolved["walls"].items():
        faces = ("x_minus", "x_plus", "y_minus", "y_plus") if w["at"] == "sides" else (w["at"],)
        for face in faces:
            normal = face_geometry(face, resolved["domain"]["size"])[1]
            planes.append({"normal": normal, "coordinate": saved["walls"][name]["z"] if len(faces) == 1 else half[face],
                           "material": index[material_key(w["material"])]})
    return np.array(sphere_material, int), materials, planes


def main(folder, stages=()):
    folder = Path(folder).expanduser()
    if not stages:
        stages = sorted(p.name[:-len("_contacts.csv")] for p in (folder / "stages").glob("*_contacts.csv"))
    for stage in stages:
        base = folder / "stages" / stage
        try:
            s = stage_plastic(base, *sphere_centres(base), *run_inputs(folder, stage))
        except (ValueError, FileNotFoundError) as e:
            print(f"{stage}: skipped: {e}")
            continue
        print(f"{stage}: {describe(s)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
