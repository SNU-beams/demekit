"""Run a die compaction from a run YAML: fill the die, then execute the wall stages in order.

    PYTHONPATH=src python -m demekit.run lib/run/<run>.yaml [--out DIR] [--overwrite] [--resume FRAME]
                                                            [--restart STAGE]

Per stage the solver advances in ``chunk_time`` pieces (DoDynamicsThenSync). After each piece it measures the
walls, writes a time-series row, steers servo walls and checks the stage's ``until`` conditions.

Output folder:
  resolved_config.yaml, psa_*, templates.yaml (+ templates/, shapes_preview.png)   inputs as used
  timeseries.csv      one row per chunk: time, stage, wall z / force / pressure, solid fraction (also with overlaps
                      removed: solid_fraction_net), v_rms, ...
  frames/             sphere CSV (and mesh VTK) every frames.every
  stages/             snapshots requested by a stage's save: clumps, contacts, walls; with contacts also
                      <stage>_stress.csv (per-particle pressure and von Mises, demekit.stress), also in the VTK, and
                      with contact_model thornton <stage>_plastic.csv (per-contact plastic state, demekit.plastic).
                      checkpoint_0_*, checkpoint_1_*: the state inside a wall stage every checkpoint.every, to go on
                      from with --restart checkpoint; gone once a later stage has saved clumps and walls
  run_log.txt         stage summaries and warnings
The sphere, clump and stress files carry a ``material`` number per particle: the index into ``materials:`` of
templates.yaml (demekit.labels).

Contact law: DEME's Hertz-Mindlin with the material E, nu, CoR, mu, Crr and, with solver.contact_model hertz (default),
the Hertz contact radius sqrt(R* delta) instead of DEME's geometric one (force_models/hertz_rstar.cu). With
contact_model thornton the same plus Thornton's elastic-perfectly plastic normal law, limiting contact pressure from the
materials' plastic.py (force_models/thornton.cu; contact history delta_max).
With contact_model thornton --restart gives the contacts their saved history back when the stage saved contacts as
well as clumps and walls (give_back_history; other contact models restart with zero history).
Units: everything here and in the output is SI; DEME itself runs in units sized to the particles (demekit.scaling).
"""

import argparse
import csv
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import cKDTree

from .config import ConfigError, load_run, save_resolved
from .labels import label_file
from .plastic import describe, material_key, material_numbers, read_contact_rows, sphere_centres, stage_plastic
from .psa import PSAError, allocate, report
from .scaling import CSV_COLUMNS, DemeUnits
from .shapes import UNIT_VOLUME, ShapeError
from .stress import stage_stress
from .templates import build_templates, load_into_solver, load_materials, material_names, save_templates
from .units import compare
from .walls import WALL_FAMILY_BASE, WallGroup, face_area

HERTZ_MODEL = Path(__file__).parent / "force_models" / "hertz_rstar.cu"
THORNTON_MODEL = Path(__file__).parent / "force_models" / "thornton.cu"
PLASTIC_HISTORY_NOTE = ("; contact model thornton: the plastic history delta_max starts from zero too, so each contact "
                        "restarts on the plastic envelope at its current overlap (stiffer than before if it had been "
                        "unloaded)")
HISTORY = ("delta_time", "delta_tan_x", "delta_tan_y", "delta_tan_z")   # contact wildcards of every model
# thornton.cu owner wildcards through which --restart gives saved contacts their history back (give_back_history):
# the partner's owner number + 1, then the contact wildcard each of the others stands for
RESTART_KEYS = ("restart_partner", "restart_dmax", "restart_time", "restart_tan_x", "restart_tan_y", "restart_tan_z")
RESTART_COLUMNS = ("delta_max", "delta_time", "delta_tan_x", "delta_tan_y", "delta_tan_z")   # for RESTART_KEYS[1:]
RESTART_STEP = 1e-6     # give_back_history steps at this x the time step: nothing moves while forces are still wrong
CHECKPOINT = "checkpoint"   # stages/checkpoint_<0|1>_*: written by Run.checkpoint, read by --restart checkpoint
SMOOTHING = 5           # chunks in the moving average used by pressure conditions
WALL_CLEARANCE = 0.05   # top wall starts this fraction of the largest particle diameter above the bed
MAX_TRIES = 200         # random placement attempts per particle
# servo (see Run.servo_velocity)
SERVO_GAIN = 0.5        # gain: auto = share of the pressure error closed per chunk
SERVO_DP_TOL = 1e-3     # pressure changes below this x the reference pressure are too small to measure stiffness
SERVO_K_RELAX = 0.3     # a lower stiffness reading moves the estimate this far (in log) per chunk; higher is taken at once
SERVO_K_DECAY = 0.8     # stiffness estimate x this when the wall barely changed the pressure but an error remains
STIFFNESS_CEILING = 3.0 # bed stiffness dP/dx <= this x E_max / bed height (confined modulus of the solid, nu <= 0.4)
SERVO_REVERSAL = 0.05   # a servo stage loads or unloads when its target is further than this x the reference pressure
#                         from the pressure it starts at; nearer, it is a hold and has no direction of its own
DECEL_BAND = 0.1        # after the ramp the speed limit shrinks once the error is below this x the reference ...
DECEL_MIN = 0.1         # ... down to this x the limit
UNLOADED = 0.01         # below this x the reference pressure the bed counts as unloaded: max_speed, no inertial cap
SERVO_RISE = 1.0        # loading: one chunk aims at most this x the current pressure higher (while unloaded: x the
#                         unloaded level), because a bed pressed for the first time stiffens ahead of the wall
GRAVITY = 9.81          # m/s^2, along -z
# stable (see Run.vrms_limit and run_stage)
SUPPORT_MIN = 0.95      # a fill stage counts as stable only once the walls carry this share of the bed's weight
                        # (mean over the stable window)
VRMS_FREE = 1e-2        # vrms auto, unloaded: this x sqrt(g d50) (the speed of a d50 fall over d50 is ~1.4 sqrt(g d50))
VRMS_LOADED = 1e-4      # vrms auto, loaded: this x sqrt(P / rho), i.e. kinetic pressure rho v^2 < 1e-8 P
# contact margin (see margin_velocity)
MARGIN_FRACTION = 0.04  # margin_velocity auto: this x smallest radius / Rayleigh time
DEME_MARGIN = 3.0       # DEME's own base velocity for the contact margin, in DEME velocity units


class RunStopped(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------ set-up helpers

def material_table(resolved):
    out = {}
    for name, p in resolved["composition"]["powders"].items():
        out[p["material"]["name"] or f"{name}_material"] = p["material"]
    return out


def smallest_radius(t):
    if t.shape.kind == "clump":
        return float(t.shape.spheres[:, 3].min() * t.diameter)
    return t.diameter / 2 / (float(t.shape.aspect.max()) if t.shape.kind == "mesh" else 1.0)


def rayleigh_step(templates, mats, fraction):
    """``fraction`` x the smallest Rayleigh wave time pi r sqrt(rho/G) / (0.1631 nu + 0.8766)."""
    best = math.inf
    for t in templates:
        m = mats[t.material]
        G = m["E"] / (2 * (1 + m["nu"]))
        best = min(best, math.pi * smallest_radius(t) * math.sqrt(m["density"] / G) / (0.1631 * m["nu"] + 0.8766))
    return fraction * best


def margin_velocity(templates, mats, units):
    """Base velocity of DEME's contact margin for ``margin_velocity: auto`` (m/s): MARGIN_FRACTION x smallest radius /
    Rayleigh time, never above DEME's own. DEME lists as potential contacts all pairs within (particle speed + this)
    x step x ~45 steps of each sphere. Its fixed 3 m/s suits real densities; with density x1e4 the step is 100x
    longer, and in the c2 LPSCl run the margin was 183 nm on spheres of radius 208 nm: 1.05e6 pairs in the force
    kernel for 3.3e5 contacts. This rule gives 0.3 m/s there: 4.6e5 pairs, 17.9 instead of 26.9 s a chunk, same solid
    fraction, wall pressures and stress at 20 MPa; so did 0.05 m/s (2026-12-11)."""
    r_min = min(smallest_radius(t) for t in templates)
    return min(MARGIN_FRACTION * r_min / rayleigh_step(templates, mats, 1.0), units.to_si(DEME_MARGIN, "velocity"))


def random_loose(templates, size, loose_fraction, rng):
    """Non-overlapping random positions (bounding spheres) inside the die, largest particles first.
    The fill height is chosen so the bounding spheres occupy ``loose_fraction`` of it.
    Returns ({template name: [[x, y, z], ...]}, fill height)."""
    x, y, h_die = size
    items = [(t.bounding_radius, t.name) for t in templates for _ in range(t.count)]
    items.sort(reverse=True)
    r_max = items[0][0]
    if 2 * r_max >= min(x, y):
        raise RunStopped(f"the die ({x:.3g} x {y:.3g} m) is narrower than the largest particle ({2 * r_max:.3g} m)")
    height = sum(4 / 3 * math.pi * r ** 3 for r, _ in items) / (x * y * loose_fraction)
    if height > h_die:
        raise RunStopped(f"loose fill needs {height:.3g} m but the die is {h_die:.3g} m high; "
                         "raise domain height, loose_fraction or lower the particle count")
    cell = 2 * r_max
    # cell -> [rows (x, y, z, r), rows used]; checked a cell at a time with numpy. A wide size range puts thousands
    # of small particles in one cell and a per-pair Python loop never finished (req c2, 0.3-11 um, 2026-11-05)
    grid = {}
    out = {t.name: [] for t in templates}

    def clash(p, r, slot):
        if slot is None:
            return False
        q = slot[0][:slot[1]]
        return bool(np.any(np.sum((q[:, :3] - p) ** 2, axis=1) < (r + q[:, 3]) ** 2))

    for r, name in items:
        for _ in range(MAX_TRIES):
            p = np.array([rng.uniform(-x / 2 + r, x / 2 - r), rng.uniform(-y / 2 + r, y / 2 - r),
                          rng.uniform(r, max(height - r, r))])
            key = tuple((p // cell).astype(int))
            if not any(clash(p, r, grid.get((key[0] + dx, key[1] + dy, key[2] + dz)))
                       for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)):
                slot = grid.setdefault(key, [np.empty((16, 4)), 0])
                if slot[1] == len(slot[0]):
                    slot[0] = np.concatenate([slot[0], np.empty_like(slot[0])])
                slot[0][slot[1]] = (*p, r)
                slot[1] += 1
                out[name].append(p.tolist())
                break
        else:
            raise RunStopped(f"could not place all particles at loose_fraction {loose_fraction}; lower it")
    return out, height


def lens_volume(xyz, r):
    """Total volume of the sphere-sphere overlap lenses (m^3) for centres ``xyz`` and radii ``r``.
    The neighbour search runs per pair of size classes (radii within a factor 1.26) with that pair's own reach. One
    search at the largest diameter listed 5.2e7 pairs to find the 3.3e5 overlapping ones among 135,713 spheres with a
    9x size range: 4.4 s of every chunk against 0.13 s, same value to 2e-16 (2026-12-11)."""
    cls = np.floor(np.log(r / r.min()) / np.log(1.26) + 1e-9).astype(int)
    groups = [np.flatnonzero(cls == c) for c in np.unique(cls)]
    trees = [cKDTree(xyz[g]) for g in groups]
    total = 0.0
    for a, (ga, ta) in enumerate(zip(groups, trees)):
        for gb, tb in zip(groups[a:], trees[a:]):
            if ga is gb:
                pairs = ta.query_pairs(2 * r[ga].max(), output_type="ndarray")
                i, j = ga[pairs[:, 0]], ga[pairs[:, 1]]
                d = np.linalg.norm(xyz[i] - xyz[j], axis=1)
            else:
                near = ta.sparse_distance_matrix(tb, r[ga].max() + r[gb].max(), output_type="ndarray")
                i, j, d = ga[near["i"]], gb[near["j"]], near["v"]
            r1, r2 = r[i], r[j]
            hit = d < r1 + r2
            d, r1, r2 = d[hit], r1[hit], r2[hit]
            total += float(np.sum(np.pi * (r1 + r2 - d) ** 2 * (d ** 2 + 2 * d * (r1 + r2) - 3 * (r1 - r2) ** 2)
                                  / (12 * d)))
    return total


def random_quats(n, rng):
    q = rng.normal(size=(n, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def drop_idle_pairs(path, names):
    """Rewrite a contact file that lists every pair DEME tracks (WriteContactFile with threshold -1), keeping the
    rows with a force or a contact history (wildcards ``names``). Pairs that are only close have neither and go; a
    contact resting in the dent its plastic flow left (thornton: no force, delta_max kept) stays, so that
    --restart can give it back its history. Returns (rows kept, rows without force among them).
    Row by row: the file of a 1e6-particle bed has millions of rows (a list of them all took ~1 kB of memory each)."""
    part, kept, idle = f"{path}.part", 0, 0
    with open(path, newline="", encoding="utf-8") as f, open(part, "w", newline="", encoding="utf-8") as g:
        reader, writer = csv.reader(f), csv.writer(g)
        header = next(reader, None)
        if header:
            force = [header.index(c) for c in ("f_x", "f_y", "f_z")]
            history = [header.index(c) for c in names if c in header]
            writer.writerow(header)
            for row in reader:
                loaded = any(float(row[i]) != 0.0 for i in force)
                if loaded or any(float(row[i]) != 0.0 for i in history):
                    writer.writerow(row)
                    kept += 1
                    idle += not loaded
    os.replace(part, path)
    return kept, idle


def read_contact_history(path, names, units):
    """The contact history a stage saved (<stage>_contacts.csv, SI) in DEME units, for --restart: {"A", "B": owner
    numbers of every sphere-sphere and sphere-wall contact (a wall's number comes after the particles'), name:
    values for every contact wildcard in ``names``}. ValueError if the file lacks a needed column."""
    rows = read_contact_rows(path)
    if rows is None:
        return {"A": np.array([], int), "B": np.array([], int), **{n: np.array([]) for n in names}}
    missing = [c for c in ("A", "B", *names) if c not in rows.dtype.names]
    if missing:
        raise ValueError(f"{Path(path).name} has no column {', '.join(missing)}")
    rows = rows[(rows["contact_type"] == "SS") | (rows["contact_type"] == "SA")]
    return {"A": rows["A"].astype(np.int64), "B": rows["B"].astype(np.int64),
            **{n: rows[n].astype(float) / units.units[CSV_COLUMNS[n]] for n in names}}


def carry_plan(a, b, n_particles):
    """Who carries each saved contact back, and in which step: (carrier, partner, step) arrays. A particle hands one
    contact per step to thornton.cu, so every contact goes to the end with fewer so far (a wall cannot carry: its
    owner number is >= n_particles) and takes that particle's next free step."""
    load = np.zeros(n_particles, int)
    carrier, step = np.empty(len(a), np.int64), np.empty(len(a), int)
    for i, (x, y) in enumerate(zip(a.tolist(), b.tolist())):
        c = x if y >= n_particles or (x < n_particles and load[x] <= load[y]) else y
        carrier[i], step[i] = c, load[c]
        load[c] += 1
    return carrier, np.where(carrier == a, b, a), step


def give_back_history(solver, history, n_particles, time_step):
    """Give the saved contacts of ``history`` (read_contact_history) their history back in a solver that has just
    been initialised with the saved positions. ``time_step``: the solver's step, in DEME units. Returns the steps
    taken.

    DEME 3.0.19 cannot load contact wildcards: the values given to DEMClumpBatch.SetExistingContacts /
    SetExistingContactWildcards are in the contact array after Initialize but gone after the first step (two-sphere
    probe, 2026-12-10; from reading the source, the loaded pairs keep the island label NULL_BODYID while detected
    sphere contacts get label 0, so the first contact detection finds no partner for them - not confirmed by a
    patch). So thornton.cu takes the history over from owner wildcards (RESTART_KEYS): each step every particle
    names one of its contacts by the partner's owner number + 1 and offers that contact's values. The steps here
    are RESTART_STEP of a time step long, so the particles stay where they are while part of the contacts still
    lack their history."""
    carrier, partner, step = carry_plan(history["A"], history["B"], n_particles)
    steps = int(step.max()) + 1 if len(step) else 0
    solver.UpdateStepSize(RESTART_STEP * time_step)
    for k in range(steps):
        pick = step == k
        values = np.zeros((len(RESTART_KEYS), n_particles))
        values[0, carrier[pick]] = partner[pick] + 1
        for row, column in zip(values[1:], RESTART_COLUMNS):
            row[carrier[pick]] = history[column][pick]
        for name, row in zip(RESTART_KEYS, values):
            solver.SetOwnerWildcardValue(0, name, row.tolist())
        solver.DoDynamicsThenSync(RESTART_STEP * time_step)
    for name in RESTART_KEYS:
        solver.SetOwnerWildcardValue(0, name, [0.0] * n_particles)
    solver.UpdateStepSize(time_step)
    return steps


# ------------------------------------------------------------------------------------------ the run

class Run:
    def __init__(self, resolved, out_dir, log):
        self.r, self.out, self.log = resolved, out_dir, log
        self.size = resolved["domain"]["size"]
        self.area = self.size[0] * self.size[1]
        self.time = 0.0
        self.resume = None  # frame number to continue from (main --resume)
        self.restart = None  # saved stage to continue after (main --restart)
        self.restart_history = None  # its contact history (read_contact_history), when the stage saved contacts
        self.restart_start = None  # --restart checkpoint: the start of the stage it was written in (Run.checkpoint)
        self.checkpoints = 0  # written so far; the next one goes to set checkpoints % 2
        self.chunks = 0
        self.history = {}
        self.k_hat = {}  # servo stiffness estimate per wall, kept across stages (and --restart: <stage>_walls.yaml)
        self.servo_dir = {}  # +1 / -1 per wall: its last servo stage that loaded / unloaded (servo_direction)
        self.label_warned = set()  # reasons a file got no material column, already logged

    # ---- set-up
    def build(self):
        import deme

        r = self.r
        if r["domain"].get("shape", "box") != "box":
            raise RunStopped("only box dies are supported for now")
        binned, warnings = allocate(r)
        report(binned, self.out)
        self.templates = build_templates(r, binned, warnings)
        save_templates(self.templates, self.out)
        for w in warnings:
            self.log(f"warning: {w}")
        kinds = {t.shape.kind for t in self.templates}
        if "mesh" in kinds and kinds & {"sphere", "clump"}:
            self.log("warning: meshes mixed with spheres/clumps diverged in the shape smoke test (2026-10-30); "
                     "watch the velocities")
        self.mats_cfg = material_table(r)
        self.solid_volume = sum(t.count * UNIT_VOLUME * t.diameter ** 3 for t in self.templates)
        # worst case for the inertial number: largest d sqrt(rho)
        worst = max(self.templates, key=lambda t: t.diameter * math.sqrt(t.density))
        self.d_worst, self.rho_worst = worst.diameter, worst.density
        self.e_max = max(m["E"] for m in self.mats_cfg.values())
        self.weight = GRAVITY * sum(t.count * t.mass for t in self.templates)
        loading = self.weight / GRAVITY / self.area
        asked = r["composition"]["amount"].get("loading")
        self.log(f"loading {loading * 100:.4g} mg/cm^2" + (f" (asked {asked * 100:.4g}; whole particles)" if asked else ""))
        by_size = sorted(self.templates, key=lambda t: t.diameter)
        volume = np.cumsum([t.count * t.diameter ** 3 for t in by_size])
        self.d50 = by_size[int(np.searchsorted(volume, 0.5 * volume[-1]))].diameter  # volume median
        self.u = u = DemeUnits.for_particles(min(2 * smallest_radius(t) for t in self.templates))
        self.log(u.describe())

        s = r["solver"]
        solver = deme.DEMSolver(s["device"] if isinstance(s["device"], list) else [s["device"]])
        dyn, kin = solver.GetGPUDeviceIDs()
        self.log(f"GPU device {dyn}" + (f" for the dynamics (dT), {kin} for the contact detection (kT)" if kin != dyn else ""))
        solver.SetVerbosity("ERROR")
        solver.SetOutputFormat("CSV")
        if "mesh" in kinds:
            solver.SetMeshUniversalContact(True)
        self.thornton = thornton = s["contact_model"] == "thornton"
        self.history_names = HISTORY + (("delta_max",) if thornton else ())
        if s["contact_model"] in ("hertz", "thornton"):
            model = solver.DefineContactForceModel((THORNTON_MODEL if thornton else HERTZ_MODEL)
                                                   .read_text(encoding="utf-8"))
            model.SetMustHaveMatProp({"E", "nu", "CoR", "mu", "Crr"} | ({"plastic_py"} if thornton else set()))
            model.SetMustPairwiseMatProp({"CoR", "mu", "Crr"})
            model.SetPerContactWildcards(set(self.history_names))
            if thornton:
                model.SetPerOwnerWildcards(set(RESTART_KEYS))
        self.log(f"contact model {s['contact_model']}")
        if thornton:
            used = [p["material"] for p in r["composition"]["powders"].values()] + \
                   [w["material"] for w in r["walls"].values()]
            seen = {}
            for m in used:
                seen.setdefault(m["name"] or "inline", f"py {m['plastic']['py'] / 1e6:g} MPa" if "plastic" in m
                                else "elastic")
            self.log("  plastic: " + ", ".join(f"{k} {v}" for k, v in seen.items()))
        mats = load_materials(solver, r, u, plastic=thornton)

        x, y, h = self.size
        margin = 2 * max(t.bounding_radius for t in self.templates)
        solver.InstructBoxDomainDimension(*u.to_deme([(-x / 2 - margin, x / 2 + margin),
                                                      (-y / 2 - margin, y / 2 + margin), (-margin, h + margin)],
                                                     "length"))
        self.walls, family = {}, WALL_FAMILY_BASE
        for name, w in r["walls"].items():
            key = w["material"]["name"] or f"wall_{name}_material"
            group = WallGroup(solver, name, w, self.size, mats[key], family, u, max(t.mass for t in self.templates))
            family += group.n_families
            self.walls[name] = group
        self.faces = {p.face: p for g in self.walls.values() for p in g.planes}

        dt = s["step_size"]
        if dt == "auto":
            dt = rayleigh_step(self.templates, self.mats_cfg, s["step_fraction"])
            self.log(f"step size {dt:.3e} s ({s['step_fraction']} x Rayleigh time)")
        self.dt = dt

        deme_t = load_into_solver(solver, self.templates, mats, u)
        fill = r["stages"][0]["fill"]
        rng = np.random.default_rng(r["meta"].get("seed", 0))
        if self.restart is not None:
            positions = self.restart_state()
            v0 = 0.0
        elif self.resume is not None:
            positions = self.resume_state()
            v0 = 0.0
        else:
            positions, fill_height = random_loose(self.templates, self.size, fill["loose_fraction"], rng)
            self.log(f"placed {sum(t.count for t in self.templates)} particles at random in the lowest "
                     f"{fill_height * 1e6:.1f} um of the die (loose fraction {fill['loose_fraction']})")
            v0 = fill["inject_velocity"]
        self.batches, self.meshes = [], []
        for t in self.templates:
            xyz = positions[t.name]
            orient = r["composition"]["powders"][t.powder]["shape"].get("orientation", "random") == "random"
            quats = random_quats(len(xyz), rng).tolist() if orient and t.shape.kind != "sphere" else None
            xyz = u.to_deme(xyz, "length")
            if t.shape.kind == "mesh":
                for i, p in enumerate(xyz):
                    m = solver.AddMeshFromTemplate(deme_t[t.name], p)
                    if quats:
                        m.SetInitQuat(quats[i])
                    self.meshes.append((t, solver.Track(m)))
            else:
                batch = solver.AddClumps(deme_t[t.name], xyz)
                if v0:
                    batch.SetVel(u.to_deme([0, 0, -v0], "velocity"))
                if thornton:   # used by --restart only (give_back_history); zero otherwise
                    batch.SetOwnerWildcards({name: [0.0] * len(xyz) for name in RESTART_KEYS})
                self.batches.append((t, solver.Track(batch), quats))

        solver.SetTimeStepSize(u.to_deme(dt, "time"))
        solver.SetIntegrator(s["integrator"].upper())
        self.log(f"integrator {s['integrator']}")
        solver.SetGravitationalAcceleration(u.to_deme([0, 0, -GRAVITY], "acceleration"))
        if s.get("max_velocity") is not None:
            solver.SetMaxVelocity(u.to_deme(s["max_velocity"], "velocity"))
        if s.get("error_out_velocity") is not None:
            solver.SetErrorOutVelocity(u.to_deme(s["error_out_velocity"], "velocity"))
        solver.SetExpandSafetyType("auto")
        # both only change the speed (see config.py); the second is checked for spheres only
        collect = s.get("collect_forces_in_kernel")
        if collect is None:
            collect = kinds == {"sphere"}
        solver.SetGPUTimersEnabled(s["gpu_timers"])
        solver.SetCollectAccRightAfterForceCalc(collect)
        self.log(f"contact forces collected in the force kernel: {'yes' if collect else 'no'}; "
                 f"GPU timers {'on' if s['gpu_timers'] else 'off'}")
        margin = s["margin_velocity"]
        if margin == "auto":   # checked for spheres only
            margin = margin_velocity(self.templates, self.mats_cfg, u) if kinds == {"sphere"} else None
        if margin is not None:
            solver.SetExpandSafetyAdder(u.to_deme(margin, "velocity"))
        if s.get("bin_size") is not None:
            solver.SetInitBinSizeAsMultipleOfSmallestSphere(s["bin_size"])
            solver.DisableAdaptiveBinSize()
        self.log("contact margin velocity " + ("DEME's own" if margin is None else f"{margin:.3g} m/s")
                 + ("; contact bins adaptive" if s.get("bin_size") is None
                    else f"; contact bins {s['bin_size']:g} x the smallest radius"))
        self.ke = solver.CreateInspector("clump_kinetic_energy")
        self.mass = solver.CreateInspector("clump_mass")
        self.vmax = solver.CreateInspector("clump_max_absv")
        self.solver = solver

        self.log("initializing (a new configuration JIT-compiles CUDA kernels for a few minutes)...")
        start = time.time()
        solver.Initialize()
        self.log(f"initialized in {time.time() - start:.0f} s")
        for t, tracker, quats in self.batches:
            if quats:
                for i, q in enumerate(quats):  # one by one: a list of 4 quaternions is misread as one float4
                    tracker.SetOriQ(q, i)
        if v0:
            for _, tracker in self.meshes:
                tracker.SetVel(u.to_deme([0, 0, -v0], "velocity"))
        self.top_wall = next((g for g in self.walls.values() if g.cfg["at"] == "top"), None)
        self.top_placed = False
        if self.restart is not None:
            self.restore_walls()

    def resume_state(self):
        """Positions from frame self.resume, and the time, stage and stage start it was written at.

        A sphere frame holds positions, radii and |v| only, so velocities, spins and the tangential contact history
        restart at zero; this is fine for a nearly settled fill. The frame time is not in the file: it is found by
        replaying the frame rule of run_stage over timeseries.csv, so the stage frame settings must be unchanged.
        """
        if any(t.shape.kind != "sphere" for t in self.templates):
            raise RunStopped("--resume needs sphere-only powders: a sphere frame has no clump orientations")
        path = self.out / "frames" / f"spheres_{self.resume:04d}.csv"
        if not path.exists():
            raise RunStopped(f"--resume: {path} not found")
        header = path.read_text(encoding="utf-8").split("\n", 1)[0].split(",")
        rows = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)[:, [header.index(c) for c in ("X", "Y", "Z", "r")]]
        positions = {}
        for t in self.templates:
            pick = np.isclose(rows[:, 3], t.diameter / 2, rtol=1e-4)
            if pick.sum() != t.count:
                raise RunStopped(f"--resume: {path.name} has {pick.sum()} spheres of radius {t.diameter / 2:.4g} m, "
                                 f"template {t.name} needs {t.count}")
            positions[t.name] = rows[pick, :3].tolist()

        stages = {st["name"]: st for st in self.r["stages"]}
        lines = (self.out / "timeseries.csv").read_text(encoding="utf-8").splitlines()
        start, frame, next_frame, last_frame, prev = {}, 0, 0.0, None, None   # as open_outputs
        for k, line in enumerate(lines[1:], 1):
            t, name = float(line.split(",", 1)[0]), line.split(",", 2)[1]
            if prev is None or name != prev[1]:
                if prev is not None and "fill" in stages[prev[1]] and last_frame != prev[0]:
                    frame, last_frame = frame + 1, prev[0]   # the fill-end frame
                start[name] = prev[0] if prev else 0.0
            every = stages[name]["frames"].get("every", 0.0)
            if every > 0 and t >= next_frame - 0.5 * self.dt:
                if frame == self.resume:
                    break
                frame, next_frame, last_frame = frame + 1, t + every, t
            prev = (t, name)
        else:
            raise RunStopped(f"--resume: frame {self.resume} is not an interval frame in timeseries.csv "
                             "(a fill-end frame cannot be resumed; use the one before it)")
        if "fill" not in stages[name]:
            raise RunStopped(f"--resume works inside fill stages only; frame {self.resume} is in stage {name} "
                             "(wall positions and servo state are not saved)")
        self.time, self.resume_stage, self.resume_t0 = t, list(stages).index(name), start[name]
        self.resume_rows = lines[:k + 1]   # rows after the frame are dropped; the run writes them again
        self.next_frame, self.frame = t + every, self.resume + 1
        self.log(f"resumed from frame {self.resume:04d} at {t * 1e6:.2f} us in stage {name}; velocities, spins and "
                 "contact history start from zero"
                 + (PLASTIC_HISTORY_NOTE if self.r["solver"]["contact_model"] == "thornton" else ""))
        return positions

    def restart_state(self):
        """Positions from stages/<restart>_clumps.csv, and the time and wall state from <restart>_walls.yaml, to run
        the stages after <restart> (user request 2026-11-10: WSL was restarted by Windows Update in hold_150 of
        test_ncm70_c2_10mg_40um_step). The stage must have saved clumps and walls. Velocities and spins start from
        zero. With contact_model thornton the contact history (delta_max, tangential springs, contact time) is
        restored when the stage saved contacts as well: read here, given back in restart_settle (restore_history).
        Without that file, and with the other contact models, it starts from zero, as with --resume.
        execute() holds the walls still for one chunk first so the contact forces build up again before a servo
        reads its starting pressure.
        --restart checkpoint: the same from the newer set of checkpoint files (Run.checkpoint), and the run goes on
        inside the stage that wrote it, with the start that stage had (its ramp and time conditions carry on)."""
        if any(t.shape.kind != "sphere" for t in self.templates):
            raise RunStopped("--restart needs sphere-only powders (orientations are not restored)")
        names = [st["name"] for st in self.r["stages"]]
        base = self.out / "stages" / self.restart
        inside = self.restart == CHECKPOINT
        if inside:   # a set without its walls file was cut off while it was written
            sets = {yaml.safe_load(p.read_text(encoding="utf-8"))["time"]: p
                    for p in base.parent.glob(CHECKPOINT + "_?_walls.yaml")}
            if not sets:
                raise RunStopped("--restart checkpoint: no stages/checkpoint_?_walls.yaml (none written since the "
                                 "last stage that saved clumps and walls; restart after that stage)")
            base = Path(str(sets[max(sets)])[:-len("_walls.yaml")])
            self.checkpoints = int(base.name[-1]) + 1   # the next one overwrites the older set
        csv, walls = Path(f"{base}_clumps.csv"), Path(f"{base}_walls.yaml")
        for p in (csv, walls):
            if not p.exists():
                raise RunStopped(f"--restart: {p} not found (the stage must save clumps and walls)")
        self.restart_walls = yaml.safe_load(walls.read_text(encoding="utf-8"))
        stage = self.restart_walls["stage"] if inside else self.restart
        if stage not in names:
            raise RunStopped(f"--restart: no stage {stage} in the run file")
        idx = names.index(stage) - inside   # the last stage that is over
        if idx == len(names) - 1:
            raise RunStopped(f"--restart: {self.restart} is the last stage; nothing to continue")
        header = csv.read_text(encoding="utf-8").split("\n", 1)[0].split(",")
        rows = np.loadtxt(csv, delimiter=",", skiprows=1, ndmin=2,
                          usecols=[header.index(c) for c in ("X", "Y", "Z", "clump_type")])
        kind = rows[:, 3].astype(int)     # template index in load order (= templates.yaml order)
        positions = {}
        for i, t in enumerate(self.templates):
            pick = kind == i
            if pick.sum() != t.count:
                raise RunStopped(f"--restart: {csv.name} has {pick.sum()} of clump_type {i}, template {t.name} "
                                 f"needs {t.count}")
            positions[t.name] = rows[pick, :3].tolist()
        self.time = float(self.restart_walls["time"])
        self.restart_stage = idx
        self.restart_start = self.restart_walls["stage_start"] if inside else None

        lines = (self.out / "timeseries.csv").read_text(encoding="utf-8").splitlines()
        last = max((k for k, line in enumerate(lines[1:], 1)
                    if (float(line.split(",", 1)[0]) <= self.time + 0.5 * self.dt if inside
                        else line.split(",", 2)[1] == self.restart)), default=None)
        if last is None:
            raise RunStopped(f"--restart: stage {self.restart} has no rows in timeseries.csv")
        self.restart_rows = lines[:last + 1]   # rows after the saved stage are dropped; the run writes them again
        self.frame = len(list((self.out / "frames").glob("spheres_*.csv")))
        self.next_frame = self.time
        # contact history, when the stage saved contacts too (2026-12-10, stage 3 of the Thornton work); it goes
        # back in restart_settle. thornton only: the hand-over is part of thornton.cu
        self.restart_history, contacts = None, Path(f"{base}_contacts.csv")
        self.restart_contacts = contacts.name
        if self.thornton and contacts.exists():
            try:
                self.restart_history = read_contact_history(contacts, self.history_names, self.u)
            except ValueError as e:
                self.log(f"warning: --restart: contact history not restored: {e}")
        if self.restart_history:
            note = (f"velocities and spins start from zero; the history of the {len(self.restart_history['A'])} "
                    f"contacts in {contacts.name} is given back")
        elif self.thornton:
            note = ("velocities, spins and contact history start from zero (to restore the history the stage must "
                    "save contacts too)" + PLASTIC_HISTORY_NOTE)
        else:
            note = ("velocities, spins and contact history start from zero (contact_model thornton restores the "
                    "history of a stage that saved contacts)")
        self.log(f"restarting {'inside' if inside else 'after'} stage {stage} at {self.time * 1e6:.2f} us from "
                 f"{csv.name} and {walls.name}; " + note)
        return positions

    def restore_walls(self):
        """Put the moving walls where <restart>_walls.yaml left them. A one-plane wall goes to its saved coordinate;
        'sides' (saved: its first plane only) to +-length/2, as its planes move together about the die centre.
        Each servo wall also gets back its stiffness estimate and loading direction (2026-12-10; a file saved before
        that has neither: the estimate then starts from the ceiling and the direction is unknown, as it was)."""
        w = self.restart_walls
        half = {"x_minus": -w["length_x"] / 2, "x_plus": w["length_x"] / 2,
                "y_minus": -w["length_y"] / 2, "y_plus": w["length_y"] / 2}
        notes = []
        for name, g in self.walls.items():
            if g.cfg["type"] != "servo":
                continue
            for p in g.planes:
                p.teleport(w["walls"][name]["z"] if len(g.planes) == 1 else half[p.face])
            saved = w["walls"][name]
            if saved.get("servo_stiffness") is not None:
                self.k_hat[name] = float(saved["servo_stiffness"])
            if saved.get("servo_direction"):
                self.servo_dir[name] = int(saved["servo_direction"])
            notes.append(f"{name} " + (f"{self.k_hat[name]:.3g} Pa/m" if name in self.k_hat else "not saved (ceiling)")
                         + {1: ", loading", -1: ", unloading"}.get(self.servo_dir.get(name), ""))
        if notes:
            self.log("restart: servo stiffness estimate " + "; ".join(notes))
        self.top_placed = True

    # ---- measurements
    def bed_top(self, in_contact=True):
        """Top of the particles in contact with a particle or a wall (nonzero contact acceleration; DEME's excludes
        gravity). A particle in flight is left out: with the topmost particle a bounced one ended a polydisperse
        fill at solid fraction 0.048 (user choice 2026-11-05). Before the first contact, the top of all particles.
        ``in_contact=False``: the top of all particles, for placing the top wall above any still in flight."""
        tops = self.heights()
        used = [(z[k], r) for z, k, r in tops if k.any()] if in_contact else []
        used = used or [(z, r) for z, _, r in tops]
        return float(max(z.max() + r for z, r in used))

    def heights(self):
        """[(centre heights in m, in contact, bounding radius)] per batch and mesh."""
        tops = []
        for t, tr, _ in self.batches:
            z = np.asarray(tr.Positions(), float)[:, 2] * self.u.units["length"]
            touching = np.any(np.asarray(tr.ContactAccelerations(), float) != 0, axis=1)
            tops.append((z, touching, t.bounding_radius))
        for t, tr in self.meshes:
            touching = np.array([np.any(np.array(tr.ContactAcc()) != 0)])
            tops.append((np.array([tr.Pos()[2]]) * self.u.units["length"], touching, t.bounding_radius))
        return tops

    def airborne(self):
        """Particles with no contact whose centre is above the bed top: still falling or bounced off the bed. With
        the bed top alone a fill ended with 5 of 300 in the air, the top rising slowly as they landed (user
        choice 2026-11-05: settled also needs none)."""
        top = self.bed_top()
        return int(sum(np.count_nonzero(~k & (z > top)) for z, k, _ in self.heights()))

    def bed_height(self):
        if self.top_wall is not None and self.top_placed:
            return self.top_wall.plane.position()
        return self.bed_top()

    def vrms(self):
        """Translational v_rms = sqrt(sum m v^2 / sum m) and the rotational share of the clump kinetic energy.
        (DEME's clump_kinetic_energy includes rotation, so sqrt(2 KE / M) is not a speed.)"""
        mv2, mass = 0.0, 0.0
        uv = self.u.units["velocity"]
        for t, tr, _ in self.batches:
            v = np.asarray(tr.Velocities(), float) * uv
            mv2 += t.mass * float(np.sum(v * v))
            mass += t.mass * len(v)
        clump_trans = 0.5 * mv2
        for t, tr in self.meshes:
            v = np.array(tr.Vel()) * uv
            mv2 += t.mass * float(v @ v)
            mass += t.mass
        ke_total = self.u.to_si(self.ke.GetValue(), "energy")
        self.rot_share = (ke_total - clump_trans) / ke_total if ke_total > 0 else 0.0
        return math.sqrt(mv2 / mass) if mass > 0 else 0.0

    def overlap_volume(self):
        """Solid volume counted twice or outside the die: sphere-sphere lenses plus the caps of spheres cut by the
        wall planes (m^3). Spheres only (nan with clumps or meshes); triple overlaps are ignored. Pressed 1.1 um
        LPSCl at 200 MPa: lens depth median 28 nm, lenses 0.43% and wall caps 0.11% of the solid, solid fraction
        0.6004 -> 0.5972 (user: always record it, 2026-11-04)."""
        if self.meshes or any(t.shape.kind != "sphere" for t, _, _ in self.batches):
            return float("nan")
        pos = [np.asarray(tr.Positions(), float) * self.u.units["length"] for _, tr, _ in self.batches]
        xyz = np.concatenate(pos)
        r = np.concatenate([np.full(len(x), t.diameter / 2) for (t, _, _), x in zip(self.batches, pos)])
        lens = lens_volume(xyz, r)
        caps = 0.0
        for g in self.walls.values():
            for p in g.planes:
                axis = int(np.argmax(np.abs(p.normal)))
                cut = np.minimum(r - (xyz[:, axis] - p.position()) * p.normal[axis], 2 * r)   # cap height beyond it
                k = cut > 0
                caps += float(np.sum(np.pi * cut[k] ** 2 * (3 * r[k] - cut[k]) / 3))
        return lens + caps

    def die_widths(self):
        """Current (Lx, Ly): between the x / y side planes where both exist (they may move), else the domain size."""
        out = []
        for axis, (lo, hi) in enumerate((("x_minus", "x_plus"), ("y_minus", "y_plus"))):
            if lo in self.faces and hi in self.faces:
                out.append(self.faces[hi].position() - self.faces[lo].position())
            else:
                out.append(self.size[axis])
        return tuple(out)

    @staticmethod
    def axis_length(group, m):
        """Die length along a wall's axis, for its servo stiffness ceiling and inertial cap ('sides': the shorter)."""
        axes = {int(np.argmax(np.abs(p.normal))) for p in group.planes}
        return min((m["length_x"], m["length_y"], m["bed_height"])[a] for a in axes)

    def mean_pressure(self, lengths):
        """(sigma_x + sigma_y + sigma_z) / 3 from the wall planes, each axis the mean of its faces; nan if an axis
        has no wall."""
        sig = {0: [], 1: [], 2: []}
        for g in self.walls.values():
            for p in g.planes:
                sig[int(np.argmax(np.abs(p.normal)))].append(p.outward_force() / face_area(p.face, lengths))
        if not all(sig.values()):
            return float("nan")
        return float(np.mean([np.mean(v) for v in sig.values()]))

    def measure(self):
        h = self.bed_height()
        lx, ly = self.die_widths()
        volume = lx * ly * h
        m = {"time": self.time, "bed_height": h, "solid_fraction": self.solid_volume / volume,
             "solid_fraction_net": (self.solid_volume - self.overlap_volume()) / volume,
             "vrms": self.vrms(), "rotational_ke_share": self.rot_share,
             "vmax": self.u.to_si(self.vmax.GetValue(), "velocity") if self.batches else float("nan"),
             "length_x": lx, "length_y": ly, "volume": volume}
        for name, g in self.walls.items():
            m[f"{name}_z"] = g.plane.position()
            m[f"{name}_force"] = g.force()
            m[f"{name}_pressure"] = g.pressure((lx, ly, h))
        m["pressure_mean"] = self.mean_pressure((lx, ly, h))
        # share of the bed's weight carried by the walls: 1 at rest (any load from a wall cancels in the sum), 0 in
        # free fall
        m["support_ratio"] = -sum(g.vertical_force() for g in self.walls.values()) / self.weight
        m["vrms_auto"] = self.vrms_limit("auto", m)
        return m

    def vrms_limit(self, spec, m):
        """The vrms limit of a stable condition: ``spec`` m/s, or 'auto' = the larger of VRMS_FREE sqrt(g d50) (a
        settled bed with no load) and VRMS_LOADED sqrt(P / rho) at the highest wall pressure (quasi-static under
        load; rho as for the inertial number). mm test powder (d50 ~1.7 mm) at 20 kPa: 1.3 and 0.2 mm/s; 1.1 um
        LPSCl: 0.03 mm/s unloaded, 32 mm/s at 200 MPa (0.3 mm/s with density x1e4). VRMS_LOADED is fixed rather than
        inertial_number_max: at the mm test's 1e-2 it would have passed the 12 mm/s time-step oscillation."""
        if spec != "auto":
            return spec
        p = max([m[f"{n}_pressure"] for n in self.walls] + [0.0])
        return max(VRMS_FREE * math.sqrt(GRAVITY * self.d50), VRMS_LOADED * math.sqrt(p / self.rho_worst))

    def bed_drift(self, track, window):
        """Bed-top speed over the last ``window`` (m/s, positive = sinking) and the mean wall support over it, from
        ``track`` = [(time, bed height, support ratio)] one per chunk; (None, None) before a full window. Over a
        window much longer than the contact period the contact rattle cancels and only the creep is left: at 3 ms
        the 1.1 um fill rattled at v_rms 0.12 mm/s but its top sank 0.13 mm/s, 0.13% of the 0.1 m/s approach
        (user choice 2026-11-04: settled at 1% of the press speed)."""
        old = [x for x in track if x[0] <= self.time - window + 0.5 * self.dt]
        if not old:
            return None, None
        t, h, _ = old[-1]
        return (h - track[-1][1]) / (self.time - t), float(np.mean([x[2] for x in track if x[0] > t]))

    def smoothed(self, wall):
        hist = self.history.setdefault(wall, [])
        return float(np.mean(hist[-SMOOTHING:])) if hist else 0.0

    def inertial_number(self, v_wall, h, pressure):
        if pressure <= 0 or h <= 0:
            return float("nan")
        return abs(v_wall) / h * self.d_worst * math.sqrt(self.rho_worst / pressure)

    @staticmethod
    def travel(group):
        """Wall coordinate along its inward normal (grows as the wall presses in)."""
        return group.plane.position() * float(np.sum(group.plane.normal))

    # ---- servo
    def servo_direction(self, stage, name, target, p_start):
        """At the start of a servo stage: when the wall turns from loading to unloading or back, drop its stiffness
        estimate, so that servo_velocity starts again from the ceiling.

        The estimate follows the bed slowly downwards, so after an unloading it is far below the stiffness the bed
        shows when pressed again: carried into the reload it sent the top wall in at 9 mm/s and to 64.6 MPa for a
        50 MPa target in the first chunk (1.35e13 Pa/m against 4e14, um_thornton_restart, 2026-12-10; user choice
        the same day). A stage that starts within SERVO_REVERSAL of its target (a hold) keeps the direction of the
        stage before it."""
        change = target - p_start
        if abs(change) <= SERVO_REVERSAL * max(abs(target), abs(p_start), 1.0):
            return
        direction = 1 if change > 0 else -1
        if self.servo_dir.get(name, direction) != direction and name in self.k_hat:
            self.log(f"stage {stage['name']}: wall {name} turns to {'loading' if direction > 0 else 'unloading'}; "
                     f"its servo stiffness estimate ({self.k_hat.pop(name):.3g} Pa/m) starts again from the ceiling")
        self.servo_dir[name] = direction

    def servo_velocity(self, group, motion, m, elapsed, step_time, p0, max_speed, i_max, prev):
        """Inward wall speed for the next chunk, and the stiffness estimate used.

        The wall moves gain x (P_set - P) / k in one chunk, k = dP/dx the bed stiffness seen by the wall, so the
        error shrinks by ``gain`` per chunk at any stiffness. (A fixed gain on the pressure error oscillated once the
        bed stiffened: loop gain 2.0 at 20 kPa, 2026-11-02.) k comes from the last chunk's secant; rises are taken at
        once, falls slowly, so the estimate errs stiff (and servo_direction drops it when the wall turns between
        loading and unloading). P_set is taken at the end of the chunk so the wall keeps up
        with a ramp. Like Aspherix's servo 'auto' mode, the wall may move at max_speed while the bed is unloaded and
        the speed limit shrinks near the target after the ramp.

        While loading, a chunk aims no further than SERVO_RISE x the current pressure above it (x the unloaded level
        while the bed is below that). A bed pressed for the first time stiffens by orders of magnitude within a
        percent of strain, and the secant is the stiffness behind the wall, not ahead of it: aimed at the whole
        error, the chunk after first contact moved the top wall 1.6 um into the 136e3-particle cond2 bed and took it
        to 28.6 MPa for a 10 MPa target (test_c2_5mg_30um_step10_py2GPa, 2026-12-10; hertz run 15.8 MPa), which a
        plastic contact law keeps as history. A step whose target is within (1 + SERVO_RISE) x the pressure is not
        changed by this.
        ``prev`` is (travel, pressure) when the last command was given, or None."""
        h, p = self.axis_length(group, m), m[f"{group.name}_pressure"]   # h: the die length along this wall
        target, ramp = motion["pressure"], motion.get("ramp", 0.0)
        p_ref = max(abs(target), abs(p0), 1.0)
        p_next = p0 + (target - p0) * (min(1.0, (elapsed + step_time) / ramp) if ramp > 0 else 1.0)
        error = p_next - p
        tol = SERVO_DP_TOL * p_ref
        k_max = STIFFNESS_CEILING * self.e_max / h
        k = self.k_hat.get(group.name, k_max)
        if prev is not None:
            dx, dp = self.travel(group) - prev[0], p - prev[1]
            # read the stiffness only after a move that should have shown at the current estimate: nm moves near the
            # target read pressure noise (+-30 Pa at 20 kPa) and pinned k at the ceiling
            if abs(dx) * k > tol:
                if abs(dp) > tol and dx * dp > 0:
                    k_new = min(dp / dx, k_max)
                    k = k_new if k_new > k else k * (k_new / k) ** SERVO_K_RELAX
                elif abs(dp) <= tol:
                    k *= SERVO_K_DECAY
        self.k_hat[group.name] = k
        if elapsed >= ramp and abs(error) <= tol:
            return 0.0, k  # dead band: errors this small cannot be measured, and chasing them kept a +-3 Pa cycle
        gain = SERVO_GAIN if motion["gain"] == "auto" else motion["gain"]
        aim = error
        if error > 0:   # never below 2 tol / gain: a smaller move would not count as one that should have shown (above)
            aim = min(error, max(SERVO_RISE * max(p, UNLOADED * p_ref), 2 * tol / gain))
        v = gain * aim / k / step_time
        # quasi-static cap: inertial number at the current pressure, once the bed carries load (below that the cap
        # fell to ~2 mm/s and the wall lagged a 0.3 s ramp by 0.3 s, 2026-11-02)
        cap = max_speed
        if p >= UNLOADED * p_ref:
            cap = min(cap, i_max * h * math.sqrt(p / self.rho_worst) / self.d_worst)
        if elapsed >= ramp:
            cap *= min(1.0, max(DECEL_MIN, abs(error) / (DECEL_BAND * p_ref)))
        return float(np.clip(v, -cap, cap)), k

    # ---- output
    def open_outputs(self):
        if self.resume is not None:
            shutil.copyfile(self.out / "timeseries.csv", self.out / f"timeseries_before_resume_{self.resume:04d}.csv")
        if self.restart is not None:
            shutil.copyfile(self.out / "timeseries.csv", self.out / f"timeseries_before_restart_{self.restart}.csv")
        self.ts_cols = None
        if self.restart is not None or self.resume is not None:   # frame, next_frame and time set by restart_state
            # or resume_state. The kept rows go in by renaming a finished file: the first new row comes a chunk later
            # (minutes with 1e6 particles), and a run cut off before it must leave a file the next start can read
            rows = self.restart_rows if self.restart is not None else self.resume_rows
            part = self.out / "timeseries.csv.part"
            part.write_text("\n".join(rows) + "\n", encoding="utf-8")
            part.replace(self.out / "timeseries.csv")
            self.ts = open(self.out / "timeseries.csv", "a", encoding="utf-8")
            self.ts_cols = rows[0].split(",")
            self.last_frame_time = self.time
            if self.restart not in (None, CHECKPOINT):   # checkpoints of the part that is run again
                for p in (self.out / "stages").glob(CHECKPOINT + "_?_*"):
                    p.unlink()
        else:
            self.ts = open(self.out / "timeseries.csv", "w", encoding="utf-8")
            self.frame = 0
            self.next_frame = 0.0
            self.last_frame_time = None
        self.last_saved = self.time   # time of the last state a restart can use: a stage save or a checkpoint
        (self.out / "frames").mkdir(exist_ok=True)
        (self.out / "stages").mkdir(exist_ok=True)

    def write_row(self, stage, m, extra):
        row = {"time": m["time"], "stage": stage, **{k: v for k, v in m.items() if k != "time"}, **extra}
        if self.ts_cols is None:
            self.ts_cols = list(row)
            self.ts.write(",".join(self.ts_cols) + "\n")
        self.ts.write(",".join(f"{row.get(c, ''):.9g}" if isinstance(row.get(c), float) else str(row.get(c, ''))
                               for c in self.ts_cols) + "\n")
        # every row at once: a run that was killed lost the rows still in the buffer (9 rows of hold_220,
        # gsd_press_mid, 2026-12-14), and --restart and --resume read this file
        self.ts.flush()

    def write_files(self, files):
        """Write DEME output files ({path: DEME writer}), convert them to SI and add the material number of every
        particle to the sphere and clump files (demekit.labels)."""
        for path, writer in files.items():
            writer(str(path))
        self.solver.WaitForPendingOutput()  # DEME may write in the background
        for path in files:
            if self.u.length != 1.0:
                if path.suffix == ".vtk":
                    self.u.vtk_to_si(path)
                else:
                    self.u.csv_to_si(path)
            why = label_file(path, self.templates)
            if why and why not in self.label_warned:   # once per reason, not once per frame
                self.label_warned.add(why)
                self.log(f"warning: {path.name}: material not added: {why}")

    def write_frame(self):
        files = {self.out / "frames" / f"spheres_{self.frame:04d}.csv": self.solver.WriteSphereFile}
        if self.meshes:
            files[self.out / "frames" / f"meshes_{self.frame:04d}.vtk"] = self.solver.WriteMeshFile
        self.write_files(files)
        self.frame += 1
        self.last_frame_time = self.time

    def save(self, stage, what, m):
        base = str(self.out / "stages" / stage["name"])
        files = {}
        if "clumps" in what:
            # every sphere (clump components too) with its radius r, for ParaView (Glyph or Point Gaussian scaled
            # by r): the clump CSV has no size (user request 2026-11-04)
            self.solver.SetOutputFormat("VTK")
            self.write_files({Path(base + "_spheres.vtk"): self.solver.WriteSphereFile})
            self.solver.SetOutputFormat("CSV")
            files[Path(base + "_clumps.csv")] = self.solver.WriteClumpFile
            if self.meshes:
                files[Path(base + "_meshes.vtk")] = self.solver.WriteMeshFile
        if "contacts" in what:
            # every pair DEME tracks, then drop_idle_pairs: DEME's own writer leaves out a contact without force, but
            # one resting in its plastic dent still carries delta_max and --restart needs it
            files[Path(base + "_contacts.csv")] = lambda path: self.solver.WriteContactFile(path, -1.0)
        self.write_files(files)
        if "contacts" in what:
            self.solver.WaitForPendingOutput()
            kept, idle = drop_idle_pairs(base + "_contacts.csv", self.history_names)
            if idle:
                self.log(f"stage {stage['name']}: {idle} of {kept} saved contacts carry no force (history only)")
            self.save_stress(stage, base)
            if self.thornton:
                self.save_plastic(stage, base)
        if "walls" in what:
            os.fsync(self.ts.fileno())   # --restart needs this stage's rows of timeseries.csv as well
            Path(str(base) + "_walls.yaml").write_text(yaml.safe_dump(self.wall_state(m), sort_keys=False))

    def wall_state(self, m):
        """What a walls file holds: the time, the die and every wall."""
        walls = {n: {"z": m[f"{n}_z"], "force": m[f"{n}_force"], "pressure": m[f"{n}_pressure"]} for n in self.walls}
        for n in self.walls:   # the servo's state, so that --restart continues as the run would have
            if n in self.k_hat:
                walls[n]["servo_stiffness"] = float(self.k_hat[n])
            if n in self.servo_dir:
                walls[n]["servo_direction"] = int(self.servo_dir[n])
        return {"time": self.time, "bed_height": m["bed_height"], "length_x": m["length_x"],
                "length_y": m["length_y"], "pressure_mean": m["pressure_mean"], "solid_fraction": m["solid_fraction"],
                "solid_fraction_net": m["solid_fraction_net"], "walls": walls}

    def checkpoint(self, stage, m, start):
        """stages/checkpoint_<0|1>_{clumps,contacts}.csv and _walls.yaml: the state inside a wall stage, written
        every checkpoint.every, for --restart checkpoint (user request 2026-12-18: "1ms마다 저장하게 해줘 서버가
        꺼질 수 있어서"; a stage of a 1e6-particle bed takes hours, and only the holds saved, at their end).
        Two sets, written in turn, so that one is whole while the other is written. The walls file is removed first
        and written last: a set without it does not count. Both go once a stage saves clumps and walls (run_stage).
        ``start``: what run_stage noted when the stage began (its time, and the pressures, wall positions and die its
        ramp and strains are measured from); it goes into the walls file with the stage name."""
        began = time.time()
        base = str(self.out / "stages" / f"{CHECKPOINT}_{self.checkpoints % 2}")
        self.checkpoints += 1
        walls = Path(base + "_walls.yaml")
        walls.unlink(missing_ok=True)
        files = {Path(base + "_clumps.csv"): self.solver.WriteClumpFile}
        if self.thornton:   # the other contact models restart without history anyway
            files[Path(base + "_contacts.csv")] = lambda path: self.solver.WriteContactFile(path, -1.0)
        self.write_files(files)
        if self.thornton:
            drop_idle_pairs(base + "_contacts.csv", self.history_names)
        os.fsync(self.ts.fileno())   # the rows up to here, and the files, on the disk before the walls file says so
        for path in files:
            with open(path, "rb") as f:
                os.fsync(f.fileno())
        part = Path(base + "_walls.yaml.part")
        with open(part, "w", encoding="utf-8") as f:
            yaml.safe_dump({**self.wall_state(m), "stage": stage["name"], "stage_start": start}, f, sort_keys=False)
            f.flush()
            os.fsync(f.fileno())
        part.replace(walls)
        self.last_saved = self.time
        self.log(f"checkpoint at {self.time * 1e6:.2f} us in stage {stage['name']} ({time.time() - began:.0f} s)")

    def save_stress(self, stage, base):
        """Per-particle pressure and von Mises from the contacts just saved (demekit.stress; spheres only). Centres
        from the sphere VTK when this stage wrote one (its arrays get the values), else from the trackers."""
        if self.meshes or any(t.shape.kind != "sphere" for t, _, _ in self.batches):
            self.log(f"stage {stage['name']}: particle stress skipped (spheres only)")
            return
        self.solver.WaitForPendingOutput()
        xyz = r = material = None
        if not Path(base + "_spheres.vtk").exists():
            pos = [np.asarray(tr.Positions(), float) * self.u.units["length"] for _, tr, _ in self.batches]
            xyz = np.concatenate(pos)
            r = np.concatenate([np.full(len(x), t.diameter / 2) for (t, _, _), x in zip(self.batches, pos)])
            names = material_names(self.templates)
            material = np.concatenate([np.full(len(x), names.index(t.material))
                                       for (t, _, _), x in zip(self.batches, pos)])
        try:
            s = stage_stress(base, xyz, r, material)
        except ValueError as e:
            self.log(f"warning: stage {stage['name']}: particle stress not saved: {e}")
            return
        self.log(f"stage {stage['name']}: particle stress (volume-weighted mean) pressure {s['pressure'] / 1e6:.4g} "
                 f"MPa, von Mises {s['von_mises'] / 1e6:.4g} MPa (median {s['von_mises_median'] / 1e6:.4g}), "
                 f"sigma_zz {s['sigma_zz'] / 1e6:.4g} MPa")

    def save_plastic(self, stage, base):
        """<stage>_plastic.csv: the Thornton state of every sphere contact just saved (demekit.plastic): overlap,
        delta_max, residual overlap delta_p, contact radius and area. Sphere centres from the files this stage wrote
        with save: clumps (plastic.sphere_centres: the clump CSV, as the sphere VTK is too coarse for the overlap),
        else from the trackers (single spheres only)."""
        clumps = any(t.shape.kind != "sphere" for t, _, _ in self.batches)
        if self.meshes or (clumps and not Path(base + "_spheres.vtk").exists()):
            self.log(f"stage {stage['name']}: plastic contact state skipped (no meshes; clumps need save: clumps)")
            return
        self.solver.WaitForPendingOutput()
        if Path(base + "_spheres.vtk").exists():
            xyz, r = sphere_centres(base)
        else:
            pos = [np.asarray(tr.Positions(), float) * self.u.units["length"] for _, tr, _ in self.batches]
            xyz = np.concatenate(pos)
            r = np.concatenate([np.full(len(x), t.diameter / 2) for (t, _, _), x in zip(self.batches, pos)])
        powders = self.r["composition"]["powders"]
        index, materials = material_numbers([powders[t.powder]["material"] for t, _, _ in self.batches],
                                            [g.cfg["material"] for g in self.walls.values()])
        sphere_material = np.concatenate([
            np.full(t.count * (len(t.shape.spheres) if t.shape.kind == "clump" else 1),
                    index[material_key(powders[t.powder]["material"])]) for t, _, _ in self.batches])
        planes = [{"normal": p.normal, "coordinate": p.position(), "material": index[material_key(g.cfg["material"])]}
                  for g in self.walls.values() for p in g.planes]
        try:
            s = stage_plastic(base, xyz, r, sphere_material, materials, planes)
        except ValueError as e:
            self.log(f"warning: stage {stage['name']}: plastic contact state not saved: {e}")
            return
        self.log(f"stage {stage['name']}: plastic state of {describe(s)}")

    # ---- conditions
    def check(self, cond, ctx):
        if "all" in cond:
            return all([self.check(c, ctx) for c in cond["all"]])
        if "any" in cond:
            return any([self.check(c, ctx) for c in cond["any"]])
        t = cond["type"]
        if t == "time":
            return ctx["elapsed"] >= cond["value"] - 0.5 * self.dt
        if t == "contact":
            return ctx["m"][f"{cond['wall']}_force"] > 0
        if t == "stable":
            key = (cond["vrms"], cond["checks"])
            return ctx["streaks"].get(key, 0) >= cond["checks"]
        if t == "settled":
            # the support check as in stable: a fill starts at rest and its top falls slowly at first
            speed, support = self.bed_drift(ctx["track"], cond["window"])
            return speed is not None and abs(speed) < cond["speed"] and support >= SUPPORT_MIN \
                and self.airborne() == 0
        if t == "pressure":
            return compare(cond["op"], self.smoothed(cond["wall"]), cond["value"])
        if t == "height":
            return compare(cond["op"], ctx["m"][f"{cond['wall']}_z"], cond["value"])
        if t == "strain":
            return compare(cond["op"], ctx["strain"].get(cond["wall"], 0.0), cond["value"])
        raise ValueError(t)

    @staticmethod
    def conditions(cond):
        """The leaf conditions of an until tree."""
        if not cond:
            return []
        if "all" in cond or "any" in cond:
            return [c for sub in cond.get("all", cond.get("any")) for c in Run.conditions(sub)]
        return [cond]

    @staticmethod
    def stable_keys(cond, keys):
        for group in ("all", "any"):
            for c in cond.get(group, ()):
                Run.stable_keys(c, keys)
        if cond.get("type") == "stable":
            keys.add((cond["vrms"], cond["checks"]))
        return keys

    # ---- one stage
    def run_stage(self, stage, t0=None, start=None):
        """``t0``: the stage start time when it continues from a resumed frame. ``start``: the stage's start as its
        checkpoint noted it, when it continues from one (Run.checkpoint)."""
        from tqdm import tqdm

        solver, dt = self.solver, self.dt
        chunk = stage["chunk_time"]
        motions = stage.get("motions", {})
        groups = {name: self.walls[name] for name in motions}   # the walls this stage moves, in run-file order
        first = next(iter(groups.values()), None)                # its first wall: the old one-wall columns
        if self.top_wall in groups.values() and not self.top_placed:
            if self.top_wall.cfg.get("start", "above_bed") == "above_bed":
                gap = WALL_CLEARANCE * 2 * max(t.bounding_radius for t in self.templates)
                self.top_wall.plane.teleport(self.bed_top(in_contact=False) + gap)
            else:
                self.top_wall.plane.teleport(self.top_wall.cfg["start"])
            self.top_placed = True
        m = self.measure()
        if start is None:
            start = {"t0": float(self.time if t0 is None else t0), "vol0": float(m["volume"]),
                     "p0": {n: float(m[f"{n}_pressure"]) for n in groups},
                     "x0": {n: float(self.travel(g)) for n, g in groups.items()},
                     "l0": {n: float(self.axis_length(g, m)) for n, g in groups.items()}}
        t0, vol0, p0, x0, l0 = (start[k] for k in ("t0", "vol0", "p0", "x0", "l0"))
        for name, motion in motions.items():
            if motion["kind"] in ("servo", "hold"):
                self.servo_direction(stage, name, motion["pressure"], p0[name])
        gap_min = 2 * max(t.bounding_radius for t in self.templates)
        keys = self.stable_keys(stage["until"], set())
        streaks = dict.fromkeys(keys, 0)
        i_max = self.r["defaults"].get("inertial_number_max", 1e-3)
        n_steps = round(stage["max_time"] / dt)
        reason = "max_time"
        bar = tqdm(total=n_steps, initial=round((self.time - t0) / dt), desc=stage["name"][:12], unit="step",
                   unit_scale=True, ascii=" #",
                   dynamic_ncols=True, bar_format="{desc} {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} "
                                                  "[{elapsed}<{remaining}]{postfix}")
        v_cmd = dict.fromkeys(groups, 0.0)
        k_used = dict.fromkeys(groups, float("nan"))
        prev = dict.fromkeys(groups)
        support, track = [], []
        settled = [c for c in self.conditions(stage["until"]) if c["type"] == "settled"]
        while True:
            elapsed = self.time - t0
            step_time = min(chunk, stage["max_time"] - elapsed)
            if step_time < 0.5 * dt:
                break
            for name, group in groups.items():
                motion = motions[name]
                kind = motion["kind"]
                if kind == "velocity":
                    # config sign is along the global axis of the wall (z for top/bottom); walls move inward
                    axis = int(np.argmax(np.abs(group.plane.normal)))
                    v_cmd[name] = motion["velocity"] * group.plane.normal[axis]
                elif kind == "fixed":
                    v_cmd[name] = 0.0
                else:
                    max_speed = motion.get("max_speed") or stage.get("max_speed")
                    if max_speed is None:
                        raise RunStopped(f"stage {stage['name']}: servo needs max_speed (stage or defaults)")
                    v_cmd[name], k_used[name] = self.servo_velocity(group, motion, m, elapsed, step_time, p0[name],
                                                                    max_speed, i_max, prev[name])
                    prev[name] = (self.travel(group), m[f"{name}_pressure"])
                for plane in group.planes:
                    plane.set_velocity(v_cmd[name])
            solver.DoDynamicsThenSync(self.u.to_deme(step_time, "time"))
            self.time += step_time
            m = self.measure()
            if groups and min(m["length_x"], m["length_y"], m["bed_height"]) < gap_min:
                raise RunStopped(f"stage {stage['name']}: the die is now {m['length_x'] * 1e6:.3g} x "
                                 f"{m['length_y'] * 1e6:.3g} x {m['bed_height'] * 1e6:.3g} um, narrower than the "
                                 f"largest particle ({gap_min * 1e6:.3g} um); a servo wall ran away")
            for name in self.walls:
                self.history.setdefault(name, []).append(m[f"{name}_pressure"])
            v = m["vrms"]
            support.append(m["support_ratio"])
            track.append((self.time, m["bed_height"], m["support_ratio"]))
            for key in keys:
                n = key[1]
                streaks[key] = streaks[key] + 1 if v < self.vrms_limit(key[0], m) else 0
                # a fill starts at rest: without the support check short chunks counted it stable before the
                # particles had fallen (0.5 us chunks, 1.1 um LPSCl, 2026-11-02). The check uses the mean over the
                # stable window: the per-chunk value is one step's contact force and a settled bed's contact
                # vibration swings it 0.7-1.4 (x1e4 density test, 2026-11-03)
                if "fill" in stage and streaks[key] >= n and np.mean(support[-n:]) < SUPPORT_MIN:
                    streaks[key] = n - 1
            # strain: wall travel / die length along it at the stage start; negative = compression (as before)
            strain = {n: -(self.travel(g) - x0[n]) / l0[n] if l0[n] > 0 else 0.0 for n, g in groups.items()}
            inertial = max((self.inertial_number(v_cmd[n], self.axis_length(g, m), m[f"{n}_pressure"])
                            for n, g in groups.items()), default=float("nan"))
            fn = first.name if first else None
            extra = {"wall_velocity": v_cmd.get(fn, 0.0), "strain": strain.get(fn, 0.0),
                     "inertial_number": inertial, "servo_stiffness": k_used.get(fn, float("nan")),
                     "volumetric_strain": 1.0 - m["volume"] / vol0}
            for n in self.walls:   # every wall, so the columns are the same in every stage
                extra[f"{n}_velocity"] = v_cmd.get(n, 0.0)
                extra[f"{n}_strain"] = strain.get(n, 0.0)
            self.write_row(stage["name"], m, extra)
            every = stage["frames"].get("every", 0.0)
            if every > 0 and self.time >= self.next_frame - 0.5 * dt:
                self.write_frame()
                self.next_frame = self.time + every
            bar.update(round(step_time / dt))
            post = {"phi": f"{m['solid_fraction']:.3f}", "vrms": f"{v:.1e}"}
            for n, g in groups.items():
                post[n] = f"{self.smoothed(n) / 1e6:.3g}MPa@{g.plane.position() * 1e6:.1f}um"
            bar.set_postfix(post, refresh=False)
            ctx = {"elapsed": self.time - t0, "m": m, "streaks": streaks, "strain": strain, "track": track}
            if stage["until"] and self.check(stage["until"], ctx):
                reason = "until"
                break
            every = stage["checkpoint"]["every"]
            if every > 0 and self.time >= self.last_saved + every - 0.5 * dt:
                self.checkpoint(stage, m, start)
        bar.close()
        for group in groups.values():
            for plane in group.planes:
                plane.set_velocity(0.0)
        k_hat = k_used.get(first.name, float("nan")) if first else float("nan")
        msg = (f"stage {stage['name']}: ended by {reason} after {(self.time - t0) * 1e6:.2f} us; "
               f"solid fraction {m['solid_fraction']:.4f} (overlaps removed {m['solid_fraction_net']:.4f}), bed {m['bed_height'] * 1e6:.2f} um, vrms {m['vrms']:.2e} "
               f"(auto limit {m['vrms_auto']:.2e}), support {m['support_ratio']:.3f}"
               + (f" (mean of last {max(k[1] for k in keys)} {np.mean(support[-max(k[1] for k in keys):]):.3f})"
                  if "fill" in stage and keys and support else "")
               + "".join(f", bed top sinking {s * 1e3:.3g} mm/s over the last {c['window'] * 1e6:g} us "
                         f"(limit {c['speed'] * 1e3:g}), support {w:.3f}"
                         for c in settled for s, w in [self.bed_drift(track, c["window"])] if s is not None)
               + (f", {self.airborne()} in the air above it" if settled else "")
               + "".join(f", {n} {self.smoothed(n) / 1e6:.4g} MPa" for n in self.walls)
               + (f", servo stiffness {k_hat:.3g} Pa/m" if k_hat == k_hat else ""))
        self.log(msg)
        if "fill" in stage and self.last_frame_time != self.time:
            # the settled fill is always kept, whatever the frame interval (user request 2026-11-03)
            self.log(f"fill end saved as frame {self.frame:04d}")
            self.write_frame()
        if stage["save"]:
            self.save(stage, stage["save"], m)
            if {"clumps", "walls"} <= set(stage["save"]):   # a newer state to restart from than any checkpoint
                for p in (self.out / "stages").glob(CHECKPOINT + "_?_*"):
                    p.unlink()
                self.last_saved = self.time
        if reason == "max_time" and stage["until"]:
            if stage["on_timeout"] == "stop":
                raise RunStopped(f"stage {stage['name']} hit max_time without meeting its conditions")
            self.log(f"warning: stage {stage['name']} hit max_time without meeting its conditions")

    def restore_history(self):
        """Give the saved contacts their history back (give_back_history), then count how many have it: a contact
        file written now must show the saved delta_max (or more, where the overlap is now larger)."""
        h, n = self.restart_history, sum(t.count for t in self.templates)
        steps = give_back_history(self.solver, h, n, self.u.to_deme(self.dt, "time"))
        check = self.out / "stages" / f"{self.restart}_restart_check.csv"
        self.write_files({check: lambda path: self.solver.WriteContactFile(path, -1.0)})
        self.solver.WaitForPendingOutput()
        now = read_contact_history(check, self.history_names, self.u)
        check.unlink()
        width = int(max(h["B"].max(initial=0), now["B"].max(initial=0))) + 1
        order = np.argsort(now["A"] * width + now["B"])
        keys = (now["A"] * width + now["B"])[order]
        at = np.searchsorted(keys, h["A"] * width + h["B"])
        found = (at < len(keys)) & (keys[np.minimum(at, len(keys) - 1)] == h["A"] * width + h["B"]) \
            if len(keys) else np.zeros(len(h["A"]), bool)
        got = now["delta_max"][order][np.minimum(at, max(len(keys) - 1, 0))] if len(keys) else np.zeros(len(h["A"]))
        back = found & (got >= h["delta_max"] * (1 - 1e-5))
        self.log(f"restart: contact history given back to {int(back.sum())} of {len(back)} saved contacts in {steps} "
                 f"steps of {RESTART_STEP:g} x the time step ({int((~found).sum())} of them are no longer in contact)")
        if back.sum() < 0.99 * len(back):
            self.log(f"warning: --restart: {len(back) - int(back.sum())} saved contacts did not get their history "
                     f"back; {self.restart_contacts} may not belong to the saved clumps")

    def restart_settle(self):
        """One chunk with every wall held still, so the contact forces of the restored bed build up again (the
        contact accelerations read zero before the first step) before the next stage reads its starting pressures."""
        chunk = self.r["stages"][self.restart_stage + 1]["chunk_time"]
        for g in self.walls.values():
            for p in g.planes:
                if g.cfg["type"] == "servo":
                    p.set_velocity(0.0)
        if self.restart_history:
            self.restore_history()
        self.solver.DoDynamicsThenSync(self.u.to_deme(chunk, "time"))
        self.time += chunk
        m = self.measure()
        for name in self.walls:
            self.history.setdefault(name, []).append(m[f"{name}_pressure"])
        self.write_row("restart_settle", m, {})
        saved = self.restart_walls["walls"]
        self.log(f"restart: walls held for {chunk * 1e6:g} us; solid fraction {m['solid_fraction']:.4f} "
                 f"(saved {self.restart_walls['solid_fraction']:.4f}), vrms {m['vrms']:.2e}"
                 + "".join(f", {n} {m[f'{n}_pressure'] / 1e6:.4g} MPa (saved {saved[n]['pressure'] / 1e6:.4g})"
                           for n in self.walls))

    def execute(self):
        self.open_outputs()
        try:
            if self.restart is not None:
                self.restart_settle()
            for i, stage in enumerate(self.r["stages"]):
                if self.restart is not None:
                    if i > self.restart_stage:   # the first of them from its checkpoint, with --restart checkpoint
                        self.run_stage(stage, start=self.restart_start if i == self.restart_stage + 1 else None)
                elif self.resume is None or i > self.resume_stage:
                    self.run_stage(stage)
                elif i == self.resume_stage:
                    self.run_stage(stage, self.resume_t0)
        finally:
            self.ts.close()
            self.solver.WaitForPendingOutput()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a die compaction from a run YAML.")
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, help="Output folder (default: output.dir of the run file)")
    parser.add_argument("--overwrite", action="store_true", help="Allow writing into a non-empty folder")
    parser.add_argument("--check", action="store_true", help="Only read, place and report; no simulation")
    parser.add_argument("--resume", type=int, metavar="FRAME",
                        help="Continue an interrupted run in its own folder from frames/spheres_FRAME.csv "
                             "(fill stages, sphere powders; velocities and contact history restart at zero)")
    parser.add_argument("--restart", metavar="STAGE",
                        help="Continue a run in its own folder with the stages after STAGE, from the clumps and walls "
                             "that STAGE saved (sphere powders; velocities restart at zero; with contact_model "
                             "thornton the contact history is restored if STAGE saved contacts too, else it "
                             "restarts at zero). STAGE 'checkpoint': go on inside the stage that wrote the last "
                             "checkpoint (checkpoint.every)")
    args = parser.parse_args(argv)
    if args.resume is not None and args.restart is not None:
        print("use --resume or --restart, not both")
        return 1
    try:
        resolved = load_run(args.run)
    except ConfigError as e:
        print(e)
        return 1
    out = (args.out or Path(resolved["output"]["dir"])).expanduser()
    if out.exists() and any(out.iterdir()) and not (args.overwrite or args.resume is not None
                                                    or args.restart is not None or resolved["output"]["overwrite"]):
        print(f"{out} is not empty; use --overwrite or output.overwrite: true")
        return 1
    out.mkdir(parents=True, exist_ok=True)
    log_file = open(out / "run_log.txt", "a", encoding="utf-8")

    def log(text):
        print(text, flush=True)
        log_file.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}\n")
        log_file.flush()

    if not resolved["sources"]["code"]["official"]:
        log("modified demekit")
    for w in resolved["warnings"]:
        log(f"warning: {w}")
    save_resolved(resolved, out)
    run = Run(resolved, out, log)
    run.resume = args.resume
    run.restart = args.restart
    try:
        if args.check:
            binned, warnings = allocate(resolved)
            report(binned, out)
            templates = build_templates(resolved, binned, warnings)
            save_templates(templates, out)
            mats = material_table(resolved)
            positions, height = random_loose(templates, resolved["domain"]["size"],
                                             resolved["stages"][0]["fill"]["loose_fraction"],
                                             np.random.default_rng(resolved["meta"].get("seed", 0)))
            step = rayleigh_step(templates, mats, resolved["solver"]["step_fraction"])
            log(f"check: {sum(t.count for t in templates)} particles in {len(templates)} templates, loose fill "
                f"{height * 1e6:.1f} um high, auto step {step:.3e} s")
            return 0
        run.build()
        run.execute()
        log(f"done; results in {out}")
    except (PSAError, ShapeError, RunStopped) as e:
        log(f"stopped: {e}")
        return 1
    finally:
        log_file.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
