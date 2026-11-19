"""Die walls as DEME external objects (one plane each) whose contact force is measured.

Every wall is its own family so it can be measured and moved independently:
  fixed wall  -> family fixed in place
  servo wall  -> family with prescribed velocity kept "as is"; Python only changes the velocity between chunks,
                 the GPU moves the wall (no per-step Python calls)
Contact force on a wall = wall mass x ContactAcc. The motion is prescribed, but the mass still matters: DEME's
contact damping uses the pair's effective mass m1 m2 / (m1 + m2), so the wall must be far heavier than any particle
(a wall of 1 DEME mass unit, 1e-9 kg in 0.1 mm units, against 1e-6 kg particles left the wall contacts undamped and
the held bed at v_rms 0.7 mm/s instead of 0.05, 2026-11-02).
Pressure = force pushing the wall outward / area.
DEME runs in its own units (demekit.scaling); every value crossing this module's DEME calls is converted, and the
methods here take and return SI.
"""

import numpy as np

from .scaling import DemeUnits

WALL_FAMILY_BASE = 10      # walls use families 10, 11, ...; particles stay in family 0
WALL_MASS_RATIO = 1e6      # wall mass = this x the heaviest particle (effective mass of a wall contact ~ particle mass)

# Inward normal and initial position of each die face (origin = bottom centre of the die)
def face_geometry(at, size):
    x, y, h = size
    return {
        "bottom": ((0, 0, 0), (0, 0, 1)),
        "top": ((0, 0, h), (0, 0, -1)),
        "x_minus": ((-x / 2, 0, 0), (1, 0, 0)),
        "x_plus": ((x / 2, 0, 0), (-1, 0, 0)),
        "y_minus": ((0, -y / 2, 0), (0, 1, 0)),
        "y_plus": ((0, y / 2, 0), (0, -1, 0)),
    }[at]


class Wall:
    """One plane. ``name`` is the wall name from the run file; a 'sides' wall becomes four planes measured
    together (see WallGroup)."""

    def __init__(self, solver, name, face, size, material, family, servo, units, mass):
        self.name, self.face, self.servo, self.family, self.units = name, face, servo, family, units
        pos, normal = face_geometry(face, size)
        self.normal = np.array(normal, float)
        self.mass = units.to_deme(mass, "mass")
        obj = solver.AddExternalObject()
        obj.AddPlane([0, 0, 0], list(normal), material)
        obj.SetInitPos(units.to_deme(list(pos), "length"))
        obj.SetMass(self.mass)
        obj.SetMOI([self.mass] * 3)
        obj.SetFamily(family)
        if servo:
            solver.SetFamilyPrescribedLinVel(family)   # keep the velocity set through the tracker
            solver.SetFamilyPrescribedAngVel(family)
        else:
            solver.SetFamilyFixed(family)
        self.tracker = solver.Track(obj)
        self.velocity = 0.0

    def position(self):
        """Coordinate along the wall's axis (m)."""
        return self.units.to_si(float(np.dot(self.tracker.Pos(), np.abs(self.normal))), "length")

    def force_vector(self):
        """Force the particles exert on this wall (N, global frame), friction included."""
        return np.array(self.units.to_si(list(np.array(self.tracker.ContactAcc(), float) * self.mass), "force"))

    def outward_force(self):
        """Force the particles push on this wall, along the wall's outward direction (N, >= 0 when loaded)."""
        return float(-np.dot(self.force_vector(), self.normal))

    def set_velocity(self, v_inward):
        """Move along the inward normal at ``v_inward`` (m/s, negative = backs off)."""
        self.velocity = v_inward
        self.tracker.SetVel(self.units.to_deme(list(self.normal * v_inward), "velocity"))

    def teleport(self, coordinate):
        """Move the wall to ``coordinate`` (m) along its axis."""
        pos = np.array(self.tracker.Pos(), float)
        axis = int(np.argmax(np.abs(self.normal)))
        pos[axis] = self.units.to_deme(coordinate, "length")
        self.tracker.SetPos(list(pos))


class WallGroup:
    """A run-file wall: one plane, or four planes for ``at: sides``. Reports the summed force and pressure."""

    def __init__(self, solver, name, cfg, size, material, next_family, units=DemeUnits(), particle_mass=1e-6):
        """``particle_mass``: the heaviest particle (kg); the wall weighs WALL_MASS_RATIO times that."""
        self.name, self.cfg = name, cfg
        faces = ("x_minus", "x_plus", "y_minus", "y_plus") if cfg["at"] == "sides" else (cfg["at"],)
        servo = cfg["type"] == "servo"
        mass = WALL_MASS_RATIO * particle_mass
        self.planes = [Wall(solver, name, f, size, material, next_family + i, servo, units, mass)
                       for i, f in enumerate(faces)]
        self.size = size

    @property
    def n_families(self):
        return len(self.planes)

    @property
    def plane(self):
        return self.planes[0]

    def force(self):
        return sum(p.outward_force() for p in self.planes)

    def vertical_force(self):
        """z component of the force the particles exert on these planes (N; negative = pushed down)."""
        return float(sum(p.force_vector()[2] for p in self.planes))

    def area(self, lengths):
        """Area the pressure is taken over; ``lengths`` = the die's current (Lx, Ly, H), as walls may move."""
        if self.cfg["area"] != "auto":
            return self.cfg["area"]
        return sum(face_area(p.face, lengths) for p in self.planes)

    def pressure(self, lengths):
        return self.force() / self.area(lengths)


def face_area(face, lengths):
    lx, ly, h = lengths
    h = max(h, 1e-30)
    return {"bottom": lx * ly, "top": lx * ly, "x_minus": ly * h, "x_plus": ly * h,
            "y_minus": lx * h, "y_plus": lx * h}[face]
