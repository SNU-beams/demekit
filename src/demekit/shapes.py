"""Particle shapes as unit templates: geometry and mass properties, independent of size and material.

Every UnitShape is normalized so that
  * its volume-equivalent diameter is 1 (volume = pi/6), so a particle of diameter d is the shape scaled by d,
  * its centre of mass is at the origin and its principal axes are x, y, z (what DEME expects of a template).
Mass and inertia then follow from density rho and diameter d:  m = rho V d^3,  I = rho J d^5.

Kinds and sources (``shape`` in a powder definition, see ASSB_yaml_schema.md section 4):
  sphere
  clump  file: CSV of x, y, z, r          | ellipsoid: {aspect: [a, b, c]}, n_spheres: N
                                           | random_convex: {n_vertices: N, aspect: [a, b, c]}, n_spheres: N,
                                             min_radius: 0.25   (polyhedron filled with inscribed spheres)
  mesh   file: OBJ or STL (closed surface), or a list of them (one variant per file)
                                           | random_convex: {n_vertices: N, aspect: [a, b, c]}

Clump mass properties count overlapping spheres once (voxel integration of the union); mesh properties are
exact (divergence theorem over the triangles).
"""

import math
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

UNIT_VOLUME = math.pi / 6


class ShapeError(ValueError):
    pass


@dataclass
class UnitShape:
    kind: str                       # sphere | clump | mesh
    label: str                      # where it came from, for reports
    J: np.ndarray                   # principal inertia per unit density, diameter 1 (ascending)
    bounding_radius: float          # farthest surface point from the centre of mass, diameter 1
    spheres: np.ndarray = None      # clump: (n, 4) x, y, z, r
    vertices: np.ndarray = None     # mesh: (n, 3)
    faces: np.ndarray = None        # mesh: (m, 3) outward, counter-clockwise
    info: dict = field(default_factory=dict)

    @property
    def aspect(self):
        """Extent along the principal axes divided by the smallest extent."""
        if self.kind == "sphere":
            return np.ones(3)
        if self.kind == "clump":
            ext = np.max(np.abs(self.spheres[:, :3]) + self.spheres[:, 3:4], axis=0)
        else:
            ext = np.max(self.vertices, axis=0) - np.min(self.vertices, axis=0)
        return ext / ext.min()


# ------------------------------------------------------------------------------------------ mass properties

def _principal(volume, com, cov):
    """Second moments ``cov`` (integral of x x^T dV, origin frame) -> rotation to principal axes and J."""
    c = cov - volume * np.outer(com, com)
    inertia = np.trace(c) * np.eye(3) - c
    J, R = np.linalg.eigh(inertia)
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1
    return J, R


def _normalize(volume, com, cov, transform):
    """Shift to the centre of mass, rotate to principal axes and scale to unit volume-equivalent diameter."""
    J, R = _principal(volume, com, cov)
    s = (UNIT_VOLUME / volume) ** (1 / 3)
    return transform(R, s), J * s ** 5


def mesh_mass_properties(vertices, faces):
    """Volume, centre of mass and integral of x x^T over a closed, outward-oriented triangle mesh."""
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    det = np.einsum("ij,ij->i", a, np.cross(b, c))  # 6 x signed volume of tetrahedron (0, a, b, c)
    volume = det.sum() / 6
    com = (det[:, None] * (a + b + c)).sum(axis=0) / 24 / volume
    s = a + b + c
    cov = sum(np.einsum("i,ij,ik->jk", det, x, x) for x in (a, b, c)) + np.einsum("i,ij,ik->jk", det, s, s)
    return volume, com, cov / 120


def clump_mass_properties(spheres, resolution=160):
    """Volume, centre of mass and second moments of the union of spheres (voxel midpoints)."""
    lo = (spheres[:, :3] - spheres[:, 3:4]).min(axis=0)
    hi = (spheres[:, :3] + spheres[:, 3:4]).max(axis=0)
    h = (hi - lo).max() / resolution
    axes = [np.arange(l + h / 2, u, h) for l, u in zip(lo, hi)]
    total, first, second = 0, np.zeros(3), np.zeros((3, 3))
    gx, gy = np.meshgrid(axes[0], axes[1], indexing="ij")
    for z in axes[2]:  # slice by slice to keep memory small
        pts = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)], axis=1)
        inside = np.zeros(len(pts), bool)
        for x, y, zc, r in spheres:
            inside |= (pts[:, 0] - x) ** 2 + (pts[:, 1] - y) ** 2 + (pts[:, 2] - zc) ** 2 <= r * r
        p = pts[inside]
        total += len(p)
        first += p.sum(axis=0)
        second += p.T @ p
    dv = h ** 3
    volume = total * dv
    if volume <= 0:
        raise ShapeError("clump has no volume")
    # each voxel's own second moment adds h^2/12 per axis
    cov = second * dv + np.eye(3) * volume * h * h / 12
    return volume, first * dv / volume, cov


# ------------------------------------------------------------------------------------------ constructors

def sphere():
    J = np.full(3, 2 / 5 * UNIT_VOLUME * 0.25)  # (2/5) m r^2 with m = pi/6, r = 1/2
    return UnitShape("sphere", "sphere", J, 0.5)


def clump(spheres, label, carry=None):
    """``carry``: optional (n, 3) points (e.g. the polyhedron a clump was filled from) moved with the clump into its
    unit frame; stored as ``info["carried"]``."""
    spheres = np.asarray(spheres, float)
    if spheres.ndim != 2 or spheres.shape[1] != 4 or len(spheres) == 0:
        raise ShapeError(f"{label}: clump needs rows of x, y, z, r")
    if np.any(spheres[:, 3] <= 0):
        raise ShapeError(f"{label}: sphere radii must be positive")
    volume, com, cov = clump_mass_properties(spheres)
    moved = {}

    def transform(R, s):
        out = spheres.copy()
        out[:, :3] = (spheres[:, :3] - com) @ R * s
        out[:, 3] *= s
        if carry is not None:
            moved["points"] = (np.asarray(carry, float) - com) @ R * s
        return out

    unit, J = _normalize(volume, com, cov, transform)
    bound = float(np.max(np.linalg.norm(unit[:, :3], axis=1) + unit[:, 3]))
    shape = UnitShape("clump", label, J, bound, spheres=unit)
    if carry is not None:
        shape.info["carried"] = moved["points"]
    shape.info["sum_of_sphere_volumes_over_union"] = float(
        np.sum(4 / 3 * math.pi * spheres[:, 3] ** 3) / volume)
    return shape


def mesh(vertices, faces, label):
    vertices, faces = np.asarray(vertices, float), np.asarray(faces, int)
    _check_closed(faces, label)
    volume, com, cov = mesh_mass_properties(vertices, faces)
    if volume < 0:  # inward-oriented file
        faces = faces[:, ::-1]
        volume, com, cov = mesh_mass_properties(vertices, faces)
    if volume <= 0:
        raise ShapeError(f"{label}: mesh encloses no volume")
    unit, J = _normalize(volume, com, cov, lambda R, s: (vertices - com) @ R * s)
    bound = float(np.max(np.linalg.norm(unit, axis=1)))
    return UnitShape("mesh", label, J, bound, vertices=unit, faces=faces,
                     info={"n_vertices": len(unit), "n_faces": len(faces)})


def _check_closed(faces, label):
    """Every edge must be shared by exactly two triangles, once in each direction."""
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    undirected = np.sort(edges, axis=1)
    _, counts = np.unique(undirected, axis=0, return_counts=True)
    if np.any(counts != 2):
        raise ShapeError(f"{label}: mesh is not a closed surface ({int(np.sum(counts != 2))} open or "
                         "non-manifold edges)")
    _, dcounts = np.unique(edges, axis=0, return_counts=True)
    if np.any(dcounts != 1):
        raise ShapeError(f"{label}: triangle orientation is inconsistent")


def ellipsoid_clump(aspect, n_spheres, label):
    """Chain of n spheres along the longest axis; the cross-section is taken as a circle of radius sqrt(B C).
    An approximation: good for elongated grains, a flat (oblate) grain becomes a rounded rod."""
    A, B, C = sorted((float(x) for x in aspect), reverse=True)
    if n_spheres == 1 or A == C:
        return clump([[0, 0, 0, (A * B * C) ** (1 / 3)]], label)
    r_end = math.sqrt(B * C)
    span = max(A - r_end, 0.0)
    xs = np.linspace(-span, span, n_spheres)
    radii = r_end * np.sqrt(np.clip(1 - (xs / A) ** 2, 0.05, 1))
    radii[0] = radii[-1] = r_end * math.sqrt(max(1 - (span / A) ** 2, 0.05))
    return clump(np.column_stack([xs, np.zeros(n_spheres), np.zeros(n_spheres), radii]), label)


def random_convex(n_vertices, aspect, rng, label):
    """Convex hull of n points drawn uniformly on an ellipsoid with the given axis ratios."""
    from scipy.spatial import ConvexHull

    if n_vertices < 4:
        raise ShapeError(f"{label}: a convex polyhedron needs at least 4 vertices")
    for _ in range(20):
        p = rng.normal(size=(n_vertices, 3))
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        p *= np.asarray(aspect, float)
        hull = ConvexHull(p)
        if hull.volume > 1e-3 * np.prod(aspect):  # reject nearly flat draws
            break
    pts = p[hull.vertices]
    index = {old: new for new, old in enumerate(hull.vertices)}
    faces = np.array([[index[i] for i in tri] for tri in hull.simplices])
    centre = pts.mean(axis=0)
    for f in faces:  # scipy does not orient simplices; make every normal point away from the centre
        a, b, c = pts[f]
        if np.dot(np.cross(b - a, c - a), a - centre) < 0:
            f[[1, 2]] = f[[2, 1]]
    return mesh(pts, faces, label)


def polyhedron_clump(poly, n_spheres, label, min_radius=0.25, grid=40, n_candidates=4000, seed=0):
    """Fill a convex polyhedron (a unit mesh UnitShape) with at most ``n_spheres`` inscribed spheres.

    Why: DEME's mesh-mesh contact creates energy (2026-11-30 tests: 3-9 of 32 polyhedron pairs gained kinetic energy
    in one head-on collision, at every patch option and in DEME 3.2.0), so a polyhedral grain is run as a clump.
    How: interior grid points of the polyhedron; a sphere centred at c has the largest inscribed radius
    min over faces (d_f - n_f . c) (exact for a convex body). Greedy cover: each step adds the candidate sphere that
    covers the most still-uncovered grid points. Spheres never leave the polyhedron, so corners and edges come out
    rounded; ``min_radius`` (fraction of the volume-equivalent radius 0.5) keeps tiny corner spheres out (they would
    set a small time step and add little volume). The clump is then normalized like any clump (union volume =
    pi/6), and the polyhedron vertices are carried into the clump frame (info["polyhedron"]).
    info: covered fraction of the polyhedron volume (before normalization), number of spheres."""
    if poly.kind != "mesh":
        raise ShapeError(f"{label}: polyhedron_clump needs a mesh shape")
    v, f = poly.vertices, poly.faces
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    d = np.einsum("ij,ij->i", n, a)

    def depth(p):  # distance to the nearest face plane, positive inside
        return (d[None, :] - p @ n.T).min(axis=1)

    lo, hi = v.min(axis=0), v.max(axis=0)
    h = (hi - lo).max() / grid
    axes = [np.arange(l + h / 2, u, h) for l, u in zip(lo, hi)]
    pts = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    dep = depth(pts)
    inside = dep > 0
    pts, dep = pts[inside], dep[inside]
    r_min = min_radius * 0.5
    ok = dep >= r_min
    if not ok.any():
        raise ShapeError(f"{label}: no inscribed sphere reaches min_radius {min_radius}")
    cand = np.flatnonzero(ok)
    rng = np.random.default_rng(seed)
    if len(cand) > n_candidates:
        cand = rng.choice(cand, n_candidates, replace=False)
    centres, radii = pts[cand], dep[cand]
    uncovered = np.ones(len(pts), bool)
    chosen = []
    for _ in range(n_spheres):
        idx = np.flatnonzero(uncovered)
        if len(idx) == 0:
            break
        best, best_gain = -1, 0
        for start in range(0, len(centres), 256):  # chunks keep the distance matrix small
            cc, rr = centres[start:start + 256], radii[start:start + 256]
            d2 = ((pts[idx][None, :, :] - cc[:, None, :]) ** 2).sum(axis=2)
            gain = (d2 <= rr[:, None] ** 2).sum(axis=1)
            k = int(gain.argmax())
            if gain[k] > best_gain:
                best, best_gain = start + k, int(gain[k])
        if best_gain == 0:
            break
        chosen.append(best)
        uncovered[idx[((pts[idx] - centres[best]) ** 2).sum(axis=1) <= radii[best] ** 2]] = False
    spheres = np.column_stack([centres[chosen], radii[chosen]])
    covered = 1 - uncovered.mean()
    shape = clump(spheres, label, carry=v)
    shape.info.update({"polyhedron": shape.info.pop("carried"), "polyhedron_faces": f,
                       "polyhedron_volume_covered": float(covered), "n_spheres": len(spheres)})
    return shape


# ------------------------------------------------------------------------------------------ file readers

def read_clump_csv(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        parts = [x for x in line.replace(",", " ").split() if x]
        if not parts or line.lstrip().startswith("#"):
            continue
        try:
            rows.append([float(x) for x in parts[:4]])
        except ValueError:
            if rows:
                raise ShapeError(f"{path}: cannot read line {line!r}")  # only a header may be non-numeric
    return np.array(rows)


def read_obj(path):
    vertices, faces = [], []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            vertices.append([float(x) for x in parts[1:4]])
        elif parts[0] == "f":
            idx = [int(tok.split("/")[0]) for tok in parts[1:]]
            idx = [i - 1 if i > 0 else len(vertices) + i for i in idx]
            faces.extend([idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1))  # fan
    return np.array(vertices), np.array(faces)


def read_stl(path):
    data = Path(path).read_bytes()
    n = struct.unpack("<I", data[80:84])[0] if len(data) >= 84 else -1
    if len(data) == 84 + 50 * n:
        tris = np.frombuffer(data[84:], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
        corners = tris["v"].reshape(-1, 3).astype(float)
    else:
        corners = np.array([[float(x) for x in line.split()[1:4]]
                            for line in data.decode("ascii", "replace").splitlines()
                            if line.strip().startswith("vertex")])
    # STL repeats shared corners; merge them so the closed-surface check can see shared edges
    key = np.round(corners / (np.ptp(corners, axis=0).max() * 1e-9 + 1e-300)).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return corners[first], inverse.reshape(-1, 3)


def write_obj(path, vertices, faces, comment=""):
    with open(path, "w", encoding="utf-8") as fh:
        if comment:
            fh.write(f"# {comment}\n")
        for v in vertices:
            fh.write(f"v {v[0]:.9g} {v[1]:.9g} {v[2]:.9g}\n")
        for f in faces:
            fh.write(f"f {f[0] + 1} {f[1] + 1} {f[2] + 1}\n")


# ------------------------------------------------------------------------------------------ from config

def make_shapes(shape_cfg, rng):
    """All distinct unit shapes (variants) for one powder's resolved ``shape`` mapping."""
    kind = shape_cfg["type"]
    src = shape_cfg.get("source", {})
    n = shape_cfg.get("max_shapes", 1)
    if kind == "sphere":
        return [sphere()]
    if kind == "clump":
        if "file" in src:
            return [clump(read_clump_csv(src["file"]), Path(src["file"]).name)]
        if "random_convex" in src:  # the same polyhedra a mesh powder would draw, each filled with spheres
            rc = src["random_convex"]
            ns, rmin = src["n_spheres"], src.get("min_radius", 0.25)
            return [polyhedron_clump(random_convex(rc["n_vertices"], rc.get("aspect", [1, 1, 1]), rng, "poly"), ns,
                                     f"random convex {rc['n_vertices']} vertices #{i}, {ns} spheres", rmin)
                    for i in range(n)]
        e = src["ellipsoid"]
        return [ellipsoid_clump(e["aspect"], src["n_spheres"],
                                f"ellipsoid {e['aspect']} x{src['n_spheres']} spheres")]
    if "file" in src:
        shapes = []
        for name in ([src["file"]] if isinstance(src["file"], str) else src["file"]):
            path = Path(name)
            v, f = read_stl(path) if path.suffix.lower() == ".stl" else read_obj(path)
            shapes.append(mesh(v, f, path.name))
        return shapes
    rc = src["random_convex"]
    return [random_convex(rc["n_vertices"], rc.get("aspect", [1, 1, 1]), rng,
                          f"random convex {rc['n_vertices']} vertices #{i}") for i in range(n)]
