"""Solid volume of overlapping spheres inside a box with every point counted once, two independent ways (2026-12-12).

    python tests/py_sweep/net_porosity.py --selftest
    PYTHONPATH=src python tests/py_sweep/net_porosity.py <run folder> [stage ...] [--die] [--grid 0.04 0.02]

summary.py takes its 'net' porosity from here (solid_in_box). The command prints, for every saved stage of a run, the
terms of both ways side by side for the interior box (--die: the whole die).

Why (user, 2026-12-12: "0.1 GPa, 100 MPa: it goes up?"): taking every sphere-sphere lens off the sphere volume takes
a spot inside three spheres off three times, so it counts as empty (inside four: as -2). p_y 0.1 GPa on the 136 k
particle bed: 4.28 % at 75 MPa and 4.60 % at 100 MPa that way, 3.36 % and 1.49 % with every point counted once.

  inclusion-exclusion   union = S1 - S2 + S3 - S4 ..., S_k = the common volume of every k spheres that share one,
                        summed. S1 is exact (sphere cut by the box), S2 the lens formula; a pair cut by the box and
                        S3 and up by quadrature: exact along z, a randomly shifted nq x nq midpoint grid in x and y
                        over the bounding box of the common volume. That estimate has no bias, so the errors of the
                        many cliques average out. The cliques of order k + 1 come from joining those of order k.
  grid points           points on a regular grid in the box; the share inside at least one sphere. The number of
                        spheres around every point also gives S_k, to hold against the other way.

Check (2026-12-12, the 22 saved stages of the p_y sweep on the server's H100, interior box): the two ways agree to
0.01 %-points in every stage and every S_k to 5 digits; at most 6 spheres share a point (p_y 0.1 GPa, 100 MPa:
S1 ... S4 = 1.3521, 0.3980, 0.0318, 0.0007 of the box). Grid 0.04 and 0.02 um give the same.

Counting every point once throws the overlapped material away, so it is the porosity of the drawn spheres, not of a
bed that keeps its mass: next to nothing apart from 'mass' while the overlaps are small, above it once they are not.
"""

import argparse
import sys
import time
from math import comb
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import cKDTree

MARGIN = 5e-6   # the interior box: this far in from the six die walls


# ---- order 1: a sphere cut by the box, exactly ----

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
    # y < 0: beyond xm the whole chord lies above y. Left out until 2026-12-12: a sphere on a vertical edge of the
    # box came out wrong, the interior porosity of the sweep by 0.004 - 0.02 %-points
    q_in = q_in + np.where(y < 0, 2 * (np.pi * rho ** 2 / 4 - prim(xm)), 0.0)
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


# ---- inclusion-exclusion ----

def lens_volume(d, r1, r2):
    """Common volume of two spheres a distance d apart (the smaller sphere when it lies inside the other)."""
    lens = np.pi * (r1 + r2 - d) ** 2 * (d ** 2 + 2 * d * (r1 + r2) - 3 * (r1 - r2) ** 2) / (12 * d)
    return np.where(d <= np.abs(r1 - r2), 4 / 3 * np.pi * np.minimum(r1, r2) ** 3, lens)


def pair_boxes(xyz, r, pairs, lo, hi):
    """Bounding box of the common volume of every pair, cut to the box [lo, hi], and the centre distances.

    The lens lies in both spheres, and in the ball of the rim radius about the rim centre when the rim plane passes
    between the two centres (then both caps are less than half a sphere)."""
    c1, c2, r1, r2 = xyz[pairs[:, 0]], xyz[pairs[:, 1]], r[pairs[:, 0]], r[pairs[:, 1]]
    step = c2 - c1
    d = np.linalg.norm(step, axis=1)
    t = (d ** 2 + r1 ** 2 - r2 ** 2) / (2 * d)            # centre 1 to the rim plane
    between = ((t >= 0) & (t <= d))[:, None]
    rim = np.sqrt(np.maximum(r1 ** 2 - t ** 2, 0))[:, None]
    mid = c1 + step * (t / d)[:, None]
    blo = np.maximum(c1 - r1[:, None], c2 - r2[:, None])
    bhi = np.minimum(c1 + r1[:, None], c2 + r2[:, None])
    blo = np.where(between, np.maximum(blo, mid - rim), blo)
    bhi = np.where(between, np.minimum(bhi, mid + rim), bhi)
    return np.maximum(blo, lo), np.minimum(bhi, hi), d


def clique_volume(xyz, r, members, blo, bhi, lo, hi, rng, nq):
    """Common volume inside the box [lo, hi] of the spheres of every row of ``members``; ``blo``, ``bhi`` bound it.

    Along z the common chord is exact; in x and y a midpoint grid of nq x nq points, one cell wider than the bounding
    box and shifted by a random share of a cell, so the estimate has no bias."""
    out = np.zeros(len(members))
    chunk = max(1, 5_000_000 // (nq * nq))
    g = np.arange(nq) + 0.5
    for s in range(0, len(members), chunk):
        mem, a, b = members[s:s + chunk], blo[s:s + chunk], bhi[s:s + chunk]
        cell = (b[:, :2] - a[:, :2]) / (nq - 1)
        start = a[:, :2] - rng.random((len(mem), 2)) * cell
        x = start[:, 0:1] + g * cell[:, 0:1]
        y = start[:, 1:2] + g * cell[:, 1:2]
        valid = ((x > lo[0]) & (x < hi[0]))[:, :, None] & ((y > lo[1]) & (y < hi[1]))[:, None, :]
        top = np.repeat(b[:, 2], nq * nq).reshape(-1, nq, nq)
        bot = np.repeat(a[:, 2], nq * nq).reshape(-1, nq, nq)
        for j in range(mem.shape[1]):
            c, rad = xyz[mem[:, j]], r[mem[:, j]]
            s2 = ((rad ** 2)[:, None] - (x - c[:, 0:1]) ** 2)[:, :, None] - ((y - c[:, 1:2]) ** 2)[:, None, :]
            valid &= s2 > 0
            np.sqrt(np.maximum(s2, 0, out=s2), out=s2)
            cz = c[:, 2][:, None, None]
            np.minimum(top, cz + s2, out=top)
            np.maximum(bot, cz - s2, out=bot)
        top -= bot
        out[s:s + chunk] = np.where(valid & (top > 0), top, 0).sum(axis=(1, 2)) * cell[:, 0] * cell[:, 1]
    return out


def group_pairs(group):
    """Every pair (p < q) of positions inside each run of equal values of ``group`` (non-decreasing)."""
    n = len(group)
    if n < 2:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    change = np.flatnonzero(np.diff(group)) + 1
    starts, ends = np.concatenate(([0], change)), np.concatenate((change, [n]))
    count = np.repeat(ends, ends - starts) - np.arange(n) - 1
    p = np.repeat(np.arange(n), count)
    q = p + 1 + np.arange(len(p)) - np.repeat(np.cumsum(count) - count, count)
    return p, q


def overlapping_pairs(xyz, r, ratio=2.0):
    """Every pair (i < j) of spheres that overlap, (n, 2).

    Searched by size class (radii within a factor ``ratio``), class against class, with the sum of the two largest
    radii. One search of the whole bed with twice its largest radius (until 2026-12-16) finds the same pairs, but
    with 12 um NCM among 0.4 um SE it first lists billions that do not touch (gsd_press mix73: the worker was
    killed at 12 GB)."""
    cls = np.floor(np.log(r / r.min()) / np.log(ratio) + 1e-9).astype(int)
    ids = [np.flatnonzero(cls == c) for c in np.unique(cls)]
    trees = [cKDTree(xyz[i]) for i in ids]
    found = []
    for a, (ia, ta) in enumerate(zip(ids, trees)):
        ra = r[ia].max()
        found.append(ia[ta.query_pairs(2 * ra, output_type="ndarray")])
        for ib, tb in zip(ids[a + 1:], trees[a + 1:]):
            near = ta.sparse_distance_matrix(tb, ra + r[ib].max(), output_type="ndarray")
            found.append(np.column_stack((ia[near["i"]], ib[near["j"]])))
    pairs = np.concatenate(found).astype(np.int64)
    pairs.sort(axis=1)
    apart = np.linalg.norm(xyz[pairs[:, 1]] - xyz[pairs[:, 0]], axis=1)
    return pairs[apart < r[pairs[:, 0]] + r[pairs[:, 1]]]


def inclusion_exclusion(xyz, r, lo, hi, nq=24, seed=0, max_order=24):
    """S_k in m^3 (k = 1, 2, ...) of the spheres inside the box [lo, hi], and the number of cliques of every order."""
    rng = np.random.default_rng(seed)
    keep = np.all((xyz + r[:, None] > lo) & (xyz - r[:, None] < hi), axis=1)
    xyz, r = xyz[keep], r[keep]
    n = len(r)
    terms, counts = [sphere_in_box(xyz, r, lo, hi).sum()], [n]
    if n < 2:
        return terms, counts

    pairs = overlapping_pairs(xyz, r)
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    blo, bhi, d = pair_boxes(xyz, r, pairs, lo, hi)
    ok = np.all(bhi > blo, axis=1)
    pairs, blo, bhi, d = pairs[ok], blo[ok], bhi[ok], d[ok]
    whole = np.all((xyz - r[:, None] >= lo) & (xyz + r[:, None] <= hi), axis=1)
    vol = lens_volume(d, r[pairs[:, 0]], r[pairs[:, 1]])
    cut = ~(whole[pairs[:, 0]] | whole[pairs[:, 1]])       # a lens inside a sphere that is inside the box is whole
    vol[cut] = clique_volume(xyz, r, pairs[cut], blo[cut], bhi[cut], lo, hi, rng, nq)
    ok = vol > 0
    pairs, blo, bhi, vol = pairs[ok], blo[ok], bhi[ok], vol[ok]
    if not len(pairs):
        return terms, counts
    terms.append(vol.sum())
    counts.append(len(pairs))
    pair_key, pair_lo, pair_hi = pairs[:, 0] * n + pairs[:, 1], blo, bhi     # ascending

    members, group, last = pairs, pairs[:, 0], pairs[:, 1]
    while members.shape[1] < max_order:
        p, q = group_pairs(group)                          # same first k - 1 spheres, last[p] < last[q]
        key = last[p] * n + last[q]
        at = np.minimum(np.searchsorted(pair_key, key), len(pair_key) - 1)
        hit = pair_key[at] == key                          # the two last spheres overlap too
        p, q, at = p[hit], q[hit], at[hit]
        nlo = np.maximum(np.maximum(blo[p], blo[q]), pair_lo[at])
        nhi = np.minimum(np.minimum(bhi[p], bhi[q]), pair_hi[at])
        ok = np.all(nhi > nlo, axis=1)
        p, q, nlo, nhi = p[ok], q[ok], nlo[ok], nhi[ok]
        new = np.column_stack((members[p], last[q]))
        vol = clique_volume(xyz, r, new, nlo, nhi, lo, hi, rng, nq)
        ok = vol > 0
        if not ok.any():
            break
        members, blo, bhi, group, last = new[ok], nlo[ok], nhi[ok], p[ok], last[q][ok]
        terms.append(vol[ok].sum())
        counts.append(len(members))
    return terms, counts


def alternating(terms, upto=None):
    """S1 - S2 + S3 ... of the first ``upto`` terms (None: all = the union)."""
    return sum((-1) ** k * t for k, t in enumerate(terms[:upto]))


def solid_in_box(xyz, r, lo, hi):
    """Solid volume of the spheres inside the box [lo, hi]: (every sphere whole, every point once)."""
    terms, _ = inclusion_exclusion(xyz, r, lo, hi)
    return terms[0], alternating(terms)


# ---- grid points ----

def grid_count(xyz, r, lo, hi, spacing):
    """How many grid points of the box [lo, hi] lie inside exactly m spheres (index m), points at the cell centres."""
    keep = np.all((xyz + r[:, None] > lo) & (xyz - r[:, None] < hi), axis=1)
    xyz, r = xyz[keep], r[keep]
    n = np.maximum(np.round((hi - lo) / spacing).astype(int), 1)
    step = (hi - lo) / n
    axes = [lo[a] + (np.arange(n[a]) + 0.5) * step[a] for a in range(3)]
    count = np.zeros(n, np.uint8)
    first = np.maximum(np.ceil((xyz - r[:, None] - lo) / step - 0.5).astype(int), 0)
    stop = np.minimum(np.floor((xyz + r[:, None] - lo) / step - 0.5).astype(int) + 1, n)
    for c, rad, i0, i1 in zip(xyz, r, first, stop):
        if np.any(i1 <= i0):
            continue
        dx = (axes[0][i0[0]:i1[0]] - c[0]) ** 2
        dy = (axes[1][i0[1]:i1[1]] - c[1]) ** 2
        dz = (axes[2][i0[2]:i1[2]] - c[2]) ** 2
        count[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]] += (dx[:, None, None] + dy[None, :, None]
                                                         + dz[None, None, :]) < rad * rad
    hist = np.zeros(256, np.int64)
    for slab in count:                                     # bincount copies to int64: one slab at a time
        hist += np.bincount(slab.ravel(), minlength=256)
    return hist[:np.flatnonzero(hist)[-1] + 1]


def grid_terms(hist):
    """S_k as a share of the box, k = 1 ..., from the multiplicity histogram, and the share inside any sphere."""
    total = int(hist.sum())
    return ([sum(int(h) * comb(m, k) for m, h in enumerate(hist)) / total for k in range(1, len(hist))],
            1 - int(hist[0]) / total)


# ---- saved stages of a run ----

def saved_stages(folder):
    """(stage, walls.yaml) of every stage of the run that saved walls, clumps and spheres, in time order."""
    out = []
    for path in (folder / "stages").glob("*_walls.yaml"):
        stage = path.name[:-len("_walls.yaml")]
        if all((folder / "stages" / f"{stage}_{f}").exists() for f in ("clumps.csv", "spheres.vtk")):
            out.append((stage, yaml.safe_load(path.read_text(encoding="utf-8"))))
    return sorted(out, key=lambda s: s[1]["time"])


def boxes(w):
    """(lo, hi) of the die and of the interior box MARGIN in from its six walls (None when the bed is too thin for
    one), from a stage's walls.yaml. The die is centred on x = y = 0 with its floor at z = 0."""
    lx, ly, h = w["length_x"], w["length_y"], w["bed_height"]
    die = np.array([-lx / 2, -ly / 2, 0.0]), np.array([lx / 2, ly / 2, h])
    inner = die[0] + MARGIN, die[1] - MARGIN
    return die, (inner if np.all(inner[1] > inner[0]) else None)


def selftest():
    rng = np.random.default_rng(1)
    far_lo, far_hi = np.full(3, -100.0), np.full(3, 100.0)
    lo, hi = np.zeros(3), np.full(3, 4.0)
    ok = True

    # 0. one sphere cut by the box: centre on a face, an edge, a corner; then against the quadrature
    for c, share in (((0, 2, 2), 2), ((2, 4, 2), 2), ((0, 0, 2), 4), ((4, 0, 2), 4), ((0, 4, 2), 4), ((4, 4, 2), 4),
                     ((0, 0, 0), 8), ((4, 4, 4), 8)):
        got = sphere_in_box(np.array([c], float), np.array([1.0]), lo, hi)[0] / (4 / 3 * np.pi)
        ok &= abs(got - 1 / share) < 1e-6
        print(f"one sphere, centre {c}: {got:.6f} of it in the box, expected {1 / share:.6f}")
    n = 6000
    r = rng.uniform(0.3, 0.7, n)
    xyz = rng.uniform(-0.6, 4.6, (n, 3))
    xyz[:n // 2, 2] = 2.0                                  # half of them cut by the side faces and edges only
    exact = sphere_in_box(xyz, r, lo, hi)
    blo, bhi = np.maximum(xyz - r[:, None], lo), np.minimum(xyz + r[:, None], hi)
    some = np.all(bhi > blo, axis=1)
    num = np.zeros(n)
    num[some] = clique_volume(xyz, r, np.arange(n)[some, None], blo[some], bhi[some], lo, hi, rng, 64)
    faces = ((xyz - r[:, None] < lo) | (xyz + r[:, None] > hi))[:, :2].sum(axis=1)
    for f in range(3):
        k = faces == f
        print(f"one sphere, {f} side faces cut: {k.sum()} spheres, exact / quadrature {exact[k].sum() / num[k].sum():.6f}")
        ok &= abs(exact[k].sum() / num[k].sum() - 1) < 2e-3   # the quadrature of a cut sphere is that noisy

    # 1. pairs: the quadrature against the lens formula
    n = 4000
    r1, r2 = rng.uniform(0.2, 1.0, n), rng.uniform(0.2, 1.0, n)
    d = np.abs(r1 - r2) + rng.uniform(0.02, 0.98, n) * (r1 + r2 - np.abs(r1 - r2))
    way = rng.normal(size=(n, 3))
    way /= np.linalg.norm(way, axis=1)[:, None]
    xyz = np.concatenate((np.zeros((n, 3)), way * d[:, None])) + np.tile(rng.uniform(-5, 5, (n, 3)), (2, 1))
    r = np.concatenate((r1, r2))
    pairs = np.column_stack((np.arange(n), np.arange(n) + n))
    blo, bhi, dd = pair_boxes(xyz, r, pairs, far_lo, far_hi)
    exact = lens_volume(dd, r1, r2)
    for nq in (16, 24, 48):
        num = clique_volume(xyz, r, pairs, blo, bhi, far_lo, far_hi, rng, nq)
        rel = (num - exact) / exact
        print(f"pairs, nq {nq}: sum quadrature / formula {num.sum() / exact.sum():.6f}, one pair rms {np.sqrt((rel ** 2).mean()):.5f}")
        ok &= abs(num.sum() / exact.sum() - 1) < 2e-3

    # 2. a cloud of spheres overlapping at random, cut by the box: the two ways, term by term. The last cloud has
    #    a few large spheres among many small ones (the size classes of overlapping_pairs)
    for name, groups in (("loose cloud", [(150, 0.3, 0.6)]), ("dense cloud", [(320, 0.3, 0.7)]),
                         ("large among small", [(3000, 0.08, 0.16), (5, 1.0, 1.5)])):
        count = sum(g[0] for g in groups)
        xyz = rng.uniform(-0.6, 4.6, (count, 3))
        r = np.concatenate([rng.uniform(rlo, rhi, c) for c, rlo, rhi in groups])
        terms, counts = inclusion_exclusion(xyz, r, lo, hi)
        terms = [t / 64 for t in terms]
        s, union = grid_terms(grid_count(xyz, r, lo, hi, 0.01))
        print(f"{name}: {count} spheres")
        for k in range(max(len(terms), len(s))):
            print(f"   k {k + 1:2d}  cliques {counts[k] if k < len(counts) else 0:6d}   inclusion-exclusion "
                  f"{terms[k] if k < len(terms) else 0.0:.6f}   grid {s[k] if k < len(s) else 0.0:.6f}")
        print(f"   solid share: lenses taken off {alternating(terms, 2):.5f}, inclusion-exclusion "
              f"{alternating(terms):.5f}, grid {union:.5f}")
        ok &= abs(alternating(terms) - union) < 5e-4 and abs(terms[0] - s[0]) < 1e-4
    print("selftest", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="Solid volume with every point counted once, two ways.")
    parser.add_argument("folder", nargs="?", type=Path, help="run output folder")
    parser.add_argument("stages", nargs="*", help="default: every saved stage")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--die", action="store_true", help="the whole die instead of the interior box")
    parser.add_argument("--grid", nargs="+", type=float, default=[0.04, 0.02], help="grid spacings, um")
    args = parser.parse_args(argv)
    if args.selftest:
        return selftest()
    if args.folder is None:
        parser.error("a run folder or --selftest")
    from demekit.plastic import sphere_centres   # needs PYTHONPATH=src; the self-test does not

    for stage, w in saved_stages(args.folder):
        if args.stages and stage not in args.stages:
            continue
        die, inner = boxes(w)
        box = die if args.die else inner
        if box is None:
            print(f"== {stage}: bed {w['bed_height'] * 1e6:.2f} um, too thin for the interior box (--die)")
            continue
        lo, hi = box
        volume = np.prod(hi - lo)
        xyz, r = sphere_centres(args.folder / "stages" / stage)
        t0 = time.time()
        terms, counts = inclusion_exclusion(xyz, r, lo, hi)
        terms = [t / volume for t in terms]
        t1 = time.time()
        grids = [grid_terms(grid_count(xyz, r, lo, hi, g * 1e-6)) for g in args.grid]
        print(f"== {stage}: {w['walls']['top']['pressure'] / 1e6:.2f} MPa, bed {w['bed_height'] * 1e6:.2f} um, "
              f"{'die' if args.die else 'interior box'}; {t1 - t0:.0f} s + {time.time() - t1:.0f} s")
        print("   order k    cliques   S_k incl-excl   " + "   ".join(f"grid {g:g} um" for g in args.grid))
        for k in range(max([len(terms)] + [len(s) for s, _ in grids])):
            print(f"   {k + 1:7d} {counts[k] if k < len(counts) else 0:10d} {terms[k] if k < len(terms) else 0.0:15.6f}   "
                  + "   ".join(f"{s[k] if k < len(s) else 0.0:12.6f}" for s, _ in grids))
        print(f"   porosity %: spheres whole {100 * (1 - terms[0]):.2f}, lenses taken off "
              f"{100 * (1 - alternating(terms, 2)):.2f}, inclusion-exclusion {100 * (1 - alternating(terms)):.2f}, "
              + ", ".join(f"grid {g:g} um {100 * (1 - u):.2f}" for g, (_, u) in zip(args.grid, grids)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
