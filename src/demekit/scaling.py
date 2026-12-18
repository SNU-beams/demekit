"""Unit system inside DEME. demekit works in SI; DEME gets every number in units sized to the particles.

DEME is unit-agnostic but computes mostly in single precision. With um particles in SI (mass 1e-15 kg, moment of
inertia 1e-28 kg m^2, 1e-14 m moved per step) the first contact gave NaN angular velocities and an "unspecified
launch failure"; the same system in um, pg, us ran correctly (minimal 1.1 um sphere-plane and sphere-sphere tests,
2026-11-02). So the base units follow the particle size:

    length L = the power of ten at or below the smallest sphere diameter     (1.1 um -> 1 um)
    time   T = L x (1 s/m)                                                    (1 um   -> 1 us)
    mass   M = 1 g/cm^3 x L^3                                                 (1 um   -> 1 pg)

which keeps velocity in m/s, density in g/cm^3 and pressure / modulus in kPa at every scale. Only numbers change,
not the physics: contact stiffness, contact time and steps per contact are the same as in SI.

Values going into DEME are divided by their unit (``to_deme``), values coming back are multiplied (``to_si``);
DEME's CSV files are rewritten in SI right after they are written (``csv_to_si``).
"""

import csv
import math
from pathlib import Path

DENSITY_UNIT = 1000.0  # kg/m^3 (1 g/cm^3)

# DEME CSV columns and the quantity each one holds (columns not listed are dimensionless or labels)
CSV_COLUMNS = {
    "X": "length", "Y": "length", "Z": "length", "r": "length",
    "absv": "velocity",
    "f_x": "force", "f_y": "force", "f_z": "force",
    "delta_tan_x": "length", "delta_tan_y": "length", "delta_tan_z": "length", "delta_max": "length",
    "delta_time": "time",
}
# point arrays of DEME's sphere VTK (DEMDynamicThread::writeSpheresAsVtkFromHost); angular ones are not output
VTK_ARRAYS = {"r": "length", "absv": "velocity", "velocity": "velocity", "abs_acc": "acceleration",
              "acceleration": "acceleration"}


class DemeUnits:
    def __init__(self, length=1.0, time=1.0, mass=1.0):
        """Base units in SI; the defaults are SI itself."""
        self.length, self.time, self.mass = length, time, mass
        self.units = {
            "length": self.length,
            "time": self.time,
            "mass": self.mass,
            "velocity": self.length / self.time,
            "acceleration": self.length / self.time ** 2,
            "force": self.mass * self.length / self.time ** 2,
            "pressure": self.mass / (self.length * self.time ** 2),
            "energy": self.mass * self.length ** 2 / self.time ** 2,
            "moment_of_inertia": self.mass * self.length ** 2,
        }

    @classmethod
    def for_particles(cls, smallest_diameter):
        length = 10.0 ** math.floor(math.log10(smallest_diameter))
        return cls(length, length, DENSITY_UNIT * length ** 3)  # time in s = length in m: velocity unit 1 m/s

    def to_deme(self, value, quantity):
        """SI -> DEME units. ``value`` may be a number or a (nested) list."""
        return _scale(value, 1.0 / self.units[quantity])

    def to_si(self, value, quantity):
        return _scale(value, self.units[quantity])

    def describe(self):
        return (f"DEME internal units: length {self.length:.0e} m, time {self.time:.0e} s, mass {self.mass:.0e} kg "
                f"(velocity {self.units['velocity']:g} m/s, pressure {self.units['pressure']:g} Pa)")

    def csv_to_si(self, path):
        """Rewrite a DEME CSV file in SI, in place. Row by row: the contact file of a 1e6-particle bed has millions
        of rows."""
        path = Path(path)
        part = path.with_name(path.name + ".part")
        with open(path, newline="", encoding="utf-8") as f, open(part, "w", newline="", encoding="utf-8") as g:
            reader, writer = csv.reader(f), csv.writer(g)
            header = next(reader, None) or []
            scale = [(i, self.units[CSV_COLUMNS[c]]) for i, c in enumerate(header)
                     if c in CSV_COLUMNS and self.units[CSV_COLUMNS[c]] != 1.0]
            if scale:
                writer.writerow(header)
                for row in reader:
                    for i, k in scale:
                        if i < len(row) and row[i]:
                            row[i] = f"{float(row[i]) * k:.10g}"
                    writer.writerow(row)
        if scale:
            part.replace(path)
        else:
            part.unlink()

    def vtk_to_si(self, path):
        """Scale the POINTS block and the known point arrays (VTK_ARRAYS) of a legacy ASCII VTK file (DEME mesh and
        sphere output) to SI, in place."""
        path = Path(path)
        lines = path.read_text(encoding="utf-8").splitlines()
        out, left, k, n, scalar = [], 0, 1.0, 0, None
        for line in lines:
            parts = line.split()
            key = parts[0].upper() if parts else ""
            if left > 0 and parts:
                nums = [float(x) * k for x in parts]
                left -= len(nums)
                line = " ".join(f"{x:.10g}" for x in nums)
            elif key == "POINTS":
                left, k = 3 * int(parts[1]), self.length
            elif key == "POINT_DATA":
                n = int(parts[1])
            elif key in ("SCALARS", "VECTORS") and parts[1] in VTK_ARRAYS:
                factor = self.units[VTK_ARRAYS[parts[1]]]
                if key == "VECTORS":
                    left, k = 3 * n, factor
                else:
                    scalar = factor   # values start after the LOOKUP_TABLE line
            elif key == "LOOKUP_TABLE" and scalar is not None:
                left, k, scalar = n, scalar, None
            out.append(line)
        path.write_text("\n".join(out) + "\n", encoding="utf-8")


def _scale(value, k):
    if isinstance(value, (list, tuple)):
        return [_scale(v, k) for v in value]
    return float(value) * k
