"""GPU smoke test of the template pipeline: sphere + clump + mesh particles dropped into a box.

Sizes are scaled x1000 (um -> mm) and E is softened so a drop takes ~1e5 steps; the point is to check that
templates load, that DEME gets the intended mass/inertia, and that sphere/clump/mesh contacts stay stable.

    PYTHONPATH=src python tests/smoke_shapes.py <run.yaml> [--n 600] [--time 1.0]
"""

import argparse
import math
import time
from pathlib import Path

import deme
import numpy as np
from tqdm import tqdm

from demekit.config import load_run
from demekit.psa import allocate
from demekit.templates import build_templates, load_into_solver, load_materials, save_templates


def random_quats(n, rng):
    q = rng.normal(size=(n, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--n", type=int, default=600, help="Total particles")
    parser.add_argument("--time", type=float, default=1.0, help="Simulated time, s")
    parser.add_argument("--scale", type=float, default=1000.0)
    parser.add_argument("--E", type=float, default=1e7, help="Softened Young's modulus for the test, Pa")
    parser.add_argument("--out", type=Path, default=Path.home() / "deme-work" / "shape_smoke")
    parser.add_argument("--only", nargs="+", help="Keep only these powders of the run")
    parser.add_argument("--dt", type=float, default=1e-5)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    resolved = load_run(args.run)
    if args.only:
        comp = resolved["composition"]["powders"]
        resolved["composition"]["powders"] = {k: v for k, v in comp.items() if k in args.only}
    resolved["composition"]["amount"] = {"n_particles": args.n}
    for p in resolved["composition"]["powders"].values():
        p["material"]["E"] = args.E
    for w in resolved["walls"].values():
        w["material"]["E"] = args.E
    binned, warnings = allocate(resolved)
    templates = build_templates(resolved, binned, warnings)
    for t in templates:
        t.diameter *= args.scale
    save_templates(templates, args.out)

    rng = np.random.default_rng(1)
    cell = 2.2 * max(t.bounding_radius for t in templates)
    n_total = sum(t.count for t in templates)
    side = math.ceil(math.sqrt(n_total / 6))  # aim for a column ~6 layers... grows upward as needed
    width = side * cell
    layers = math.ceil(n_total / side ** 2)
    height = layers * cell + cell
    print(f"{n_total} particles, {len(templates)} templates, box {width * 1e3:.1f} x {width * 1e3:.1f} mm, "
          f"{layers} layers", flush=True)

    solver = deme.DEMSolver()
    solver.SetVerbosity("ERROR")
    solver.SetOutputFormat("CSV")
    solver.SetMeshUniversalContact(True)
    mats = load_materials(solver, resolved)
    wall_mat = mats[next(iter(resolved["walls"].values()))["material"]["name"]]
    solver.InstructBoxDomainDimension((-width, width), (-width, width), (-cell, 2 * height))
    solver.AddBCPlane([0, 0, 0], [0, 0, 1], wall_mat)
    for axis, sign in ((0, 1), (0, -1), (1, 1), (1, -1)):
        pos, normal = [0, 0, 0], [0, 0, 0]
        pos[axis], normal[axis] = -sign * width / 2, sign
        solver.AddBCPlane(pos, normal, wall_mat)

    deme_t = load_into_solver(solver, templates, mats)
    slots = [(i, j, k) for k in range(layers) for i in range(side) for j in range(side)]
    order = rng.permutation(n_total)
    expected_mass = 0.0
    mesh_trackers, clump_batches = [], []
    s = 0
    for t in templates:
        idx = [slots[order[s + c]] for c in range(t.count)]
        s += t.count
        xyz = [[(i + 0.5) * cell - width / 2, (j + 0.5) * cell - width / 2, (k + 0.6) * cell] for i, j, k in idx]
        expected_mass += t.mass * t.count
        if t.shape.kind == "mesh":
            for p, q in zip(xyz, random_quats(len(xyz), rng)):
                m = solver.AddMeshFromTemplate(deme_t[t.name], p)
                m.SetInitQuat(q.tolist())
                mesh_trackers.append((t, solver.Track(m), m))
        else:
            # Python clump batches take no orientation; set it through a tracker after Initialize
            batch = solver.AddClumps(deme_t[t.name], xyz)
            clump_batches.append((solver.Track(batch), random_quats(len(xyz), rng).tolist()))

    solver.SetTimeStepSize(args.dt)
    solver.SetGravitationalAcceleration([0, 0, -9.81])
    solver.SetMaxVelocity(5.0)
    solver.SetErrorOutVelocity(50.0)
    solver.SetExpandSafetyType("auto")
    clump_mass = solver.CreateInspector("clump_mass")
    clump_maxz = solver.CreateInspector("clump_max_z")
    clump_ke = solver.CreateInspector("clump_kinetic_energy")
    print("Initializing (first run JIT-compiles CUDA kernels, may take a few minutes)...", flush=True)
    start = time.time()
    solver.Initialize()
    print(f"initialized in {time.time() - start:.0f} s", flush=True)
    for tracker, quats in clump_batches:
        # One at a time: a list of exactly 4 quaternions is mistaken for a single float4 by the binding
        for i, q in enumerate(quats):
            tracker.SetOriQ(q, i)

    mesh_mass = sum(m.Mass() for _, _, m in mesh_trackers)
    mesh_expected = sum(t.mass for t, _, _ in mesh_trackers)
    print(f"mass: clumps/spheres {clump_mass.GetValue():.6e} kg, meshes {mesh_mass:.6e} kg (expected meshes "
          f"{mesh_expected:.6e}), total expected {expected_mass:.6e}", flush=True)
    if mesh_trackers:
        t, _, m = mesh_trackers[0]
        print(f"mesh instance MOI {list(m.MOI())} vs template {[float(x) for x in t.moi]}", flush=True)

    chunk = 0.01
    n_chunks = round(args.time / chunk)
    bar = tqdm(range(n_chunks), unit="chunk", ascii=" #", dynamic_ncols=True)
    for c in bar:
        solver.DoDynamicsThenSync(chunk)
        mesh_z = [tr.Pos()[2] for _, tr, _ in mesh_trackers]
        bar.set_postfix(ke=f"{clump_ke.GetValue():.2e}", zmax=f"{clump_maxz.GetValue() * 1e3:.1f}mm",
                        mesh_z=f"{max(mesh_z) * 1e3:.1f}mm" if mesh_z else "-")
    total_mass = clump_mass.GetValue() + sum(m.Mass() for _, _, m in mesh_trackers)
    pos = np.array([tr.Pos() for _, tr, _ in mesh_trackers]) if mesh_trackers else np.zeros((0, 3))
    inside = np.all((np.abs(pos[:, :2]) <= width / 2) & (pos[:, 2:] >= 0), axis=1) if len(pos) else []
    print(f"after {args.time} s: clump KE {clump_ke.GetValue():.3e} J, clump max z {clump_maxz.GetValue() * 1e3:.2f} mm, "
          f"meshes inside box {int(np.sum(inside))}/{len(pos)}, mesh z range "
          f"{pos[:, 2].min() * 1e3 if len(pos) else 0:.2f}..{pos[:, 2].max() * 1e3 if len(pos) else 0:.2f} mm, "
          f"mass {total_mass:.6e} kg", flush=True)
    solver.WriteSphereFile(str(args.out / "spheres_final.csv"))
    solver.WriteMeshFile(str(args.out / "meshes_final.vtk"))
    solver.WaitForPendingOutput()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
