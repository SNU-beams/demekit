"""Particle templates: one per (powder, size bin, shape variant), with real size, mass and inertia.

    build_templates(resolved, binned)  -> list of Template      (no DEME needed)
    save_templates(templates, out_dir)    templates.yaml + mesh OBJ files + shapes_preview.png
    material_names(templates)          -> material names; the index is the material number in the output files
    load_materials(solver, resolved, units)   -> {material name: DEME material}
    load_into_solver(solver, templates, materials, units) -> {template name: DEME template}
    (units: demekit.scaling.DemeUnits, the unit system DEME runs in; default SI)

Saving the definitions next to the results keeps a run reproducible: the shape, scale, mass and inertia of every
template are on disk, not just a template name.
"""

import math
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from . import shapes as S
from .scaling import DemeUnits

SI = DemeUnits()


@dataclass
class Template:
    name: str
    powder: str
    bin: int
    variant: int
    shape: S.UnitShape
    diameter: float     # volume-equivalent diameter, m
    count: int
    density: float
    material: str
    mesh_file: str = None

    @property
    def mass(self):
        return self.density * S.UNIT_VOLUME * self.diameter ** 3

    @property
    def moi(self):
        return self.density * self.shape.J * self.diameter ** 5

    @property
    def bounding_radius(self):
        return self.shape.bounding_radius * self.diameter


def _split(count, n):
    base = np.full(n, count // n)
    base[: count - base.sum()] += 1
    return base


def build_templates(resolved, binned, warnings=None):
    """``binned`` is the first result of demekit.psa.allocate (counts already set)."""
    warnings = warnings if warnings is not None else []
    seed = resolved["meta"].get("seed", 0)
    out = []
    for name, powder in resolved["composition"]["powders"].items():
        bp = binned[name]
        shape_cfg = powder.get("shape", {"type": "sphere"})
        rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
        variants = S.make_shapes(shape_cfg, rng)
        n = len(variants)
        pick = shape_cfg.get("pick", "random")
        used = set()
        for k, (d, count) in enumerate(zip(bp.diameters, bp.counts)):
            if pick == "all":
                shares = list(enumerate(_split(int(count), n)))
            else:
                v = k % n if pick == "cycle" else int(rng.integers(n))
                shares = [(v, int(count))]
            for v, c in shares:
                if c == 0:
                    continue
                used.add(v)
                label = f"{name}_b{k}" + (f"_s{v}" if n > 1 else "")
                out.append(Template(label, name, k, v, variants[v], float(d), int(c),
                                    powder["material"]["density"], powder["material"]["name"] or f"{name}_material"))
        if len(used) < n:
            warnings.append(f"{name}: only {len(used)} of {n} shape variants are used (one per size bin with "
                            f"pick: {pick}); pick: all spreads every bin over all variants")
    return out


def material_names(templates):
    """Material names in order of first use. A particle's ``material`` number in the output files (demekit.labels)
    is its index in this list, saved as ``materials:`` in templates.yaml."""
    return list(dict.fromkeys(t.material for t in templates))


def save_templates(templates, out_dir):
    out_dir = Path(out_dir).expanduser()
    mesh_dir = out_dir / "templates"
    rows = []
    for t in templates:
        row = {"name": t.name, "powder": t.powder, "bin": t.bin, "variant": t.variant, "type": t.shape.kind,
               "shape": t.shape.label, "diameter": t.diameter, "count": t.count, "material": t.material,
               "density": t.density, "mass": float(t.mass), "moi": [float(x) for x in t.moi],
               "bounding_radius": float(t.bounding_radius),
               "aspect": [round(float(x), 4) for x in t.shape.aspect]}
        if t.shape.kind == "clump":
            row["spheres_xyzr"] = (t.shape.spheres * t.diameter).tolist()
            if "polyhedron" in t.shape.info:  # the polyhedron the clump was filled from, same frame (for analysis/VTK)
                mesh_dir.mkdir(parents=True, exist_ok=True)
                poly_file = str(mesh_dir / f"{t.name}_polyhedron.obj")
                S.write_obj(poly_file, t.shape.info["polyhedron"] * t.diameter, t.shape.info["polyhedron_faces"],
                            f"{t.name}: polyhedron of the clump, clump frame, d_v(clump) = {t.diameter:.6g} m")
                row["polyhedron_file"] = poly_file
                row["polyhedron_volume_covered"] = round(t.shape.info["polyhedron_volume_covered"], 4)
                row["n_spheres"] = t.shape.info["n_spheres"]
        if t.shape.kind == "mesh":
            mesh_dir.mkdir(parents=True, exist_ok=True)
            t.mesh_file = str(mesh_dir / f"{t.name}.obj")
            S.write_obj(t.mesh_file, t.shape.vertices * t.diameter, t.shape.faces,
                        f"{t.name}: {t.shape.label}, d_v = {t.diameter:.6g} m, centroid at origin, principal axes")
            row["mesh_file"] = t.mesh_file
        rows.append(row)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "templates.yaml"
    header = ("# Particle templates (SI). Geometry is in the template frame: centre of mass at the origin, "
              "principal axes = x, y, z.\n"
              "# materials: the 'material' number in the sphere, clump and stress files is the index in this list "
              "(from 0).\n")
    path.write_text(header + yaml.safe_dump({"materials": material_names(templates), "templates": rows},
                                            sort_keys=False), encoding="utf-8")
    try:
        _preview(templates, out_dir / "shapes_preview.png")
    except ImportError:
        pass
    return path


def _preview(templates, path):
    """One panel per distinct unit shape (diameter 1)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

    unique = {}
    for t in templates:
        unique.setdefault(id(t.shape), (t.powder, t.shape))
    n = len(unique)
    cols = min(n, 4)
    rows = math.ceil(n / cols)
    fig = plt.figure(figsize=(3.2 * cols, 3.2 * rows))
    u, v = np.mgrid[0:2 * np.pi:24j, 0:np.pi:12j]
    for i, (powder, shp) in enumerate(unique.values()):
        ax = fig.add_subplot(rows, cols, i + 1, projection="3d")
        if shp.kind == "mesh":
            ax.add_collection3d(Poly3DCollection(shp.vertices[shp.faces], facecolor="tab:blue", edgecolor="k",
                                                 linewidths=0.4, alpha=0.8))
        else:
            if "polyhedron" in shp.info:  # outline of the polyhedron the clump approximates
                tri = shp.info["polyhedron"][shp.info["polyhedron_faces"]]
                ax.add_collection3d(Line3DCollection(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]),
                                                     colors="k", linewidths=0.4))
            spheres = shp.spheres if shp.kind == "clump" else np.array([[0, 0, 0, 0.5]])
            for x, y, z, r in spheres:
                ax.plot_surface(x + r * np.cos(u) * np.sin(v), y + r * np.sin(u) * np.sin(v), z + r * np.cos(v),
                                color="tab:orange", alpha=0.6, linewidth=0)
        lim = shp.bounding_radius
        if "polyhedron" in shp.info:
            lim = max(lim, float(np.linalg.norm(shp.info["polyhedron"], axis=1).max()))
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)
        ax.set_box_aspect((1, 1, 1))
        ax.set_title(f"{powder}\n{shp.label}", fontsize=8)
        ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def load_materials(solver, resolved, units=SI):
    """DEME materials for every powder and wall material, plus the library pair values. ``units``: DemeUnits."""
    mats = {}

    def add(m, fallback):
        key = m["name"] or fallback
        if key not in mats:
            props = {k: m[k] for k in ("E", "nu", "CoR", "mu", "Crr")}
            props["E"] = units.to_deme(props["E"], "pressure")
            mats[key] = solver.LoadMaterial(props)
        return key

    for name, p in resolved["composition"]["powders"].items():
        add(p["material"], f"{name}_material")
    for name, w in resolved["walls"].items():
        add(w["material"], f"wall_{name}_material")
    for pair, values in resolved["pairs"].items():
        split = [(x, pair[len(x) + 1:]) for x in mats if pair.startswith(x + "-") and pair[len(x) + 1:] in mats]
        if not split:
            continue  # one of the two materials is not in this solver
        a, b = split[0]
        for prop, value in values.items():
            if prop == "E":
                value = units.to_deme(value, "pressure")
            solver.SetMaterialPropertyPair(prop, mats[a], mats[b], value)
    return mats


def load_into_solver(solver, templates, materials, units=SI):
    """Register every template with DEME (in ``units``, a DemeUnits). Clumps/spheres come back as clump templates,
    meshes as mesh templates (instantiate those with solver.AddMeshFromTemplate). Call save_templates first for mesh
    files; DEME reads a copy scaled to its units (<name>_deme.obj)."""
    out = {}
    for t in templates:
        mat = materials[t.material]
        mass = units.to_deme(t.mass, "mass")
        moi = units.to_deme([float(x) for x in t.moi], "moment_of_inertia")
        if t.shape.kind == "sphere":
            out[t.name] = solver.LoadSphereType(mass, units.to_deme(t.diameter / 2, "length"), mat)
        elif t.shape.kind == "clump":
            sph = t.shape.spheres * t.diameter
            out[t.name] = solver.LoadClumpType(mass, moi, units.to_deme(sph[:, 3].tolist(), "length"),
                                               units.to_deme(sph[:, :3].tolist(), "length"), mat)
        else:
            if t.mesh_file is None:
                raise ValueError(f"{t.name}: save_templates() writes the mesh file; call it first")
            deme_file = t.mesh_file
            if units.length != 1.0:
                deme_file = str(Path(t.mesh_file).with_name(Path(t.mesh_file).stem + "_deme.obj"))
                S.write_obj(deme_file, t.shape.vertices * units.to_deme(t.diameter, "length"), t.shape.faces,
                            f"{t.name} in DEME units (length {units.length:.0e} m)")
            m = solver.LoadMeshType(deme_file, mat)
            m.SetMass(mass)
            m.SetMOI(moi)
            out[t.name] = m
    return out


def main(argv=None):
    import argparse

    from .config import ConfigError, load_run
    from .psa import PSAError, allocate

    parser = argparse.ArgumentParser(description="Build the particle templates of a run (sizes x shapes) and "
                                                 "write templates.yaml, mesh OBJ files and shapes_preview.png.")
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        resolved = load_run(args.run)
        binned, warnings = allocate(resolved)
        templates = build_templates(resolved, binned, warnings)
    except (ConfigError, PSAError, S.ShapeError) as e:
        print(e)
        return 1
    path = save_templates(templates, args.out)
    print(f"{'template':<24} {'type':<6} {'d_v um':>8} {'count':>7} {'mass kg':>10} {'aspect':>16}")
    for t in templates:
        print(f"{t.name:<24} {t.shape.kind:<6} {t.diameter * 1e6:8.3f} {t.count:7d} {t.mass:10.3e} "
              f"{' x '.join(f'{a:.2f}' for a in t.shape.aspect):>16}")
    print(f"{len(templates)} templates, {sum(t.count for t in templates)} particles -> {path}")
    for w in resolved["warnings"] + warnings:
        print(f"warning: {w}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
