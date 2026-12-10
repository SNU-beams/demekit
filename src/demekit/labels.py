"""Material number of every particle in the output files.

DEME's sphere and clump files do not say which material a particle is made of. The material is fixed by the particle's
template, and DEME writes particles in the order they were loaded (template by template, the order of templates.yaml),
so the run adds it itself right after a file is written (user request 2026-12-09):

  frames/spheres_NNNN.csv, stages/<stage>_clumps.csv, stages/<stage>_stress.csv    last column ``material``
  stages/<stage>_spheres.vtk                                                        point array ``material``

The number is the index into ``materials:`` at the top of templates.yaml (templates.material_names). Numbers, not
names: the files stay all-numeric (--resume and most scripts read them with numpy.loadtxt).

The order is checked, not assumed: a sphere file is labelled only if its radii match the templates block by block, a
clump file only if every clump_type has the count of its template. Otherwise the file is left as DEME wrote it and the
reason is returned. Two powders with the same sizes cannot be told apart by this check; there the load order alone
decides. Mesh particles are not in these files and get no label.
"""

from pathlib import Path

import numpy as np

from .stress import add_vtk_arrays, read_spheres_vtk
from .templates import material_names

RTOL = 1e-4   # radius match (a sphere CSV has 6 significant digits)


def sphere_labels(templates):
    """Radius (m), material number and template block of every sphere in a DEME sphere file, in file order."""
    names = material_names(templates)
    r, m, block = [np.zeros(0)], [np.zeros(0, int)], [np.zeros(0, int)]
    for i, t in enumerate(templates):
        if t.shape.kind == "mesh":
            continue
        radii = t.shape.spheres[:, 3] * t.diameter if t.shape.kind == "clump" else np.array([t.diameter / 2])
        r.append(np.tile(radii, t.count))
        m.append(np.full(t.count * len(radii), names.index(t.material)))
        block.append(np.full(t.count * len(radii), i))
    return np.concatenate(r), np.concatenate(m), np.concatenate(block)


def _sphere_materials(radii, templates):
    """(material numbers, None) for the spheres of a file with these radii, or (None, why not)."""
    r, m, block = sphere_labels(templates)
    if len(radii) != len(r):
        return None, f"{len(radii)} spheres, the templates have {len(r)}"
    # within a template block the component spheres of a clump may come in any order
    if not np.allclose(radii[np.lexsort((radii, block))], r[np.lexsort((r, block))], rtol=RTOL, atol=0):
        return None, "the sphere radii do not follow the template order"
    return m, None


def _append_column(path, lines, values):
    out = [lines[0] + ",material"] + [f"{line},{v}" for line, v in zip(lines[1:], values)]
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")


def _read(path, column):
    """Lines of a CSV (blank ones dropped) and one column as text, or (lines, None) if it has no such column."""
    lines = [line for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    header = lines[0].split(",") if lines else []
    if "material" in header or column not in header:
        return lines, None
    k = header.index(column)
    return lines, [line.split(",")[k] for line in lines[1:]]


def label_sphere_csv(path, templates):
    lines, r = _read(path, "r")
    if r is None:
        return None if lines and "material" in lines[0].split(",") else "no r column"
    m, why = _sphere_materials(np.array(r, float), templates)
    if why is None:
        _append_column(path, lines, m)
    return why


def label_clump_csv(path, templates):
    lines, kind = _read(path, "clump_type")
    if kind is None:
        return None if lines and "material" in lines[0].split(",") else "no clump_type column"
    names = material_names(templates)
    clumps = [t for t in templates if t.shape.kind != "mesh"]   # clump_type = index in load order
    kind = np.array(kind, int)
    counts = np.bincount(kind, minlength=len(clumps)) if len(kind) else np.zeros(len(clumps), int)
    if len(counts) != len(clumps) or any(c != t.count for c, t in zip(counts, clumps)):
        return "the clump_type counts do not match the templates"
    of_type = np.array([names.index(t.material) for t in clumps], int)
    _append_column(path, lines, of_type[kind] if len(kind) else [])
    return None


def label_sphere_vtk(path, templates):
    xyz, r = read_spheres_vtk(path)
    m, why = _sphere_materials(r, templates)
    if why is None:
        add_vtk_arrays(path, {"material": m})
    return why


def label_file(path, templates):
    """Add the material to a DEME sphere or clump file just written (SI). Returns None, or why it was not added.
    Other files (contacts, meshes) are left alone."""
    name = Path(path).name
    if name.endswith("_clumps.csv"):
        return label_clump_csv(path, templates)
    if name.endswith("_spheres.vtk"):
        return label_sphere_vtk(path, templates)
    if name.startswith("spheres_") and name.endswith(".csv"):
        return label_sphere_csv(path, templates)
    return None
