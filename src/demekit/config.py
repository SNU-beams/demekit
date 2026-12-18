"""Read the three-layer YAML input, merge it, check it and convert every quantity to SI.

Layers (see ASSB_yaml_schema.md):
  lib/mat/*.yaml     material library  (``materials:`` and/or ``pairs:``)
  lib/powder/*.yaml  powder library    (``powders:``; PSA paths relative to the powder file)
  lib/run/*.yaml     one run           (composition, die, walls, stages, output)

A run refers to library entries by name, can override some keys, or define them inline.
Precedence: inline > override > library. All problems are collected and raised together as ConfigError;
suspicious-but-legal values become warnings in ``resolved["warnings"]``.

    python -m demekit.config lib/run/example.yaml [--save DIR]
"""

import argparse
import copy
import difflib
import hashlib
import re
import sys
from pathlib import Path

import yaml

from .integrity import status as code_status
from .units import UNITS, UnitError, parse_condition, to_si

NAME = re.compile(r"^[A-Za-z0-9_-]+$")
_MISSING = object()


class ConfigError(Exception):
    def __init__(self, errors, warnings=()):
        self.errors, self.warnings = list(errors), list(warnings)
        lines = [f"{len(self.errors)} error(s) in the input:"] + [f"  - {e}" for e in self.errors]
        super().__init__("\n".join(lines))


class _Check:
    def __init__(self):
        self.errors, self.warnings = [], []

    def error(self, where, msg):
        self.errors.append(f"{where}: {msg}")

    def warn(self, where, msg):
        self.warnings.append(f"{where}: {msg}")


class F:
    """One key of a section: ``kind`` is a dimension name from units.UNITS, 'int', 'bool', 'str', 'any',
    'choice' (with ``choices``) or a function (check, where, value) -> converted value or _MISSING."""

    def __init__(self, kind, required=False, default=_MISSING, choices=None):
        self.kind, self.required, self.default, self.choices = kind, required, default, choices


def _convert(check, where, value, f):
    kind = f.kind
    if callable(kind):
        return kind(check, where, value)
    if kind in UNITS:
        try:
            return to_si(value, kind)
        except UnitError as e:
            check.error(where, str(e))
            return _MISSING
    if kind == "int":
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        check.error(where, f"expected an integer, got {value!r}")
    elif kind == "bool":
        if isinstance(value, bool):
            return value
        check.error(where, f"expected true/false, got {value!r}")
    elif kind == "str":
        if isinstance(value, str):
            return value
        check.error(where, f"expected text, got {value!r}")
    elif kind == "choice":
        if value in f.choices:
            return value
        check.error(where, f"{value!r} is not one of {', '.join(map(str, f.choices))}")
    elif kind == "any":
        return value
    else:
        raise ValueError(f"unknown field kind {kind!r}")
    return _MISSING


def _fields(check, where, data, spec):
    """Check a mapping against ``spec``: unknown keys, missing required keys, conversion. Returns a new dict."""
    if data is None:
        data = {}
    if not isinstance(data, dict):
        check.error(where, f"expected a mapping, got {data!r}")
        return {}
    for key in data:
        if key not in spec:
            hint = difflib.get_close_matches(str(key), spec, n=1)
            check.error(f"{where}.{key}", "unknown key" + (f" (did you mean '{hint[0]}'?)" if hint else ""))
    out = {}
    for key, f in spec.items():
        if key in data:
            value = _convert(check, f"{where}.{key}", data[key], f)
        elif f.required:
            check.error(where, f"missing required key '{key}'")
            continue
        elif f.default is not _MISSING:
            value = _convert(check, f"{where}.{key}", copy.deepcopy(f.default), f)
        else:
            continue
        if value is not _MISSING:
            out[key] = value
    return out


def _sub(spec):
    return lambda check, where, value: _fields(check, where, value, spec)


def _choice(*choices, **kw):
    return F("choice", choices=choices, **kw)


def _either(word, dim):
    """A fixed keyword (e.g. 'auto') or a quantity."""
    def convert(check, where, value):
        if value == word:
            return value
        try:
            return to_si(value, dim)
        except UnitError as e:
            check.error(where, f"expected '{word}' or a {dim}: {e}")
            return _MISSING
    return convert


def _devices(check, where, value):
    """solver.device: one CUDA device number, or two [dynamics, contact detection]. Kept as written."""
    ids = value if isinstance(value, list) else [value]
    if len(ids) in (1, 2) and all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in ids):
        return value
    check.error(where, f"expected a device number or two of them [dynamics, contact detection], got {value!r}")
    return _MISSING


def _version(check, where, value):
    """Run file format version: only 1 exists, so a file written for a later format is not read by old rules."""
    if value == 1 and not isinstance(value, bool):
        return 1
    check.error(where, f"version {value!r} is not supported (expected 1)")
    return _MISSING


def _name_ok(check, where, name):
    if not isinstance(name, str) or not NAME.match(name):
        check.error(where, f"name {name!r} may only use letters, digits, '_' and '-'")
        return False
    return True


def _suggest(name, names):
    hint = difflib.get_close_matches(str(name), names, n=1)
    return f" (did you mean '{hint[0]}'?)" if hint else ""


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_yaml(check, path, allow_empty=False):
    try:
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except (OSError, yaml.YAMLError, UnicodeDecodeError) as e:
        check.error(str(path), f"cannot read: {e}")
        return None
    if data is None and allow_empty:
        check.warn(str(path), "empty file; skipped")
        return None
    if not isinstance(data, dict):
        check.error(str(path), "top level must be a mapping")
        return None
    return data


# --------------------------------------------------------------------------------------------- library

MATERIAL = {
    "density": F("density", True),
    "E": F("pressure", True),
    "nu": F("dimensionless", True),
    "CoR": F("dimensionless", True),
    "mu": F("dimensionless", True),
    "Crr": F("dimensionless", default=0.0),
    # contact plasticity, used by solver.contact_model thornton (2026-11-20): py = limiting contact pressure (Thornton
    # 1997); a material without plastic stays elastic, and a pair yields at the smaller py of its two materials
    "plastic": F(_sub({"py": F("pressure", True)})),
    "source": F("str"),
    "notes": F("str"),
}
PAIR = {"mu": F("dimensionless"), "CoR": F("dimensionless"), "Crr": F("dimensionless")}


class Library:
    """Entries of one or more YAML files: ``entries[section][name] = (raw dict, file path)``."""

    def __init__(self, check, path, sections, where):
        self.entries = {s: {} for s in sections}
        self.files = {}
        path = Path(path)
        if path.is_dir():
            files = sorted(p for p in path.iterdir() if p.suffix in (".yaml", ".yml"))
            if not files:
                check.warn(where, f"no .yaml files in {path}")
        elif path.is_file():
            files = [path]
        else:
            check.error(where, f"{path} does not exist")
            files = []
        for file in files:
            self._load(check, file, sections)

    def _load(self, check, file, sections):
        data = _read_yaml(check, file, allow_empty=True)
        if data is None:
            return
        self.files[str(file)] = sha256(file)
        if data.get("version", 1) != 1:
            check.error(file.name, f"version {data['version']!r} is not supported (expected 1)")
        for key, block in data.items():
            if key == "version":
                continue
            if key not in sections:
                check.error(f"{file.name}.{key}", f"unknown section; this folder holds {', '.join(sections)}")
                continue
            if not isinstance(block, dict):
                check.error(f"{file.name}.{key}", "expected a mapping of name: entry")
                continue
            for name, entry in block.items():
                where = f"{file.name}.{key}.{name}"
                if key != "pairs" and not _name_ok(check, where, name):
                    continue
                if name in self.entries[key]:
                    check.error(where, f"already defined in {Path(self.entries[key][name][1]).name}")
                    continue
                if not isinstance(entry, dict):
                    check.error(where, "expected a mapping")
                    continue
                self.entries[key][name] = (entry, file)


def _material(check, where, ref, override, lib):
    """Resolve ``material: <name> | {inline}`` plus optional ``override``."""
    mats = lib.entries["materials"]
    if isinstance(ref, str):
        if ref not in mats:
            check.error(where, f"material '{ref}' is not in the library{_suggest(ref, mats)}")
            return None
        raw, file = mats[ref]
        name, origin = ref, str(file)
        where = f"{where} ({ref} from {Path(file).name})"
    elif isinstance(ref, dict):
        if override:
            check.error(where, "'override' only goes with a library name; edit the inline values instead")
        raw, name, origin = ref, None, "inline"
    else:
        check.error(where, f"expected a material name or an inline mapping, got {ref!r}")
        return None
    raw = dict(raw)
    if override is not None:
        if not isinstance(override, dict):
            check.error(f"{where}.override", "expected a mapping")
        else:
            for key in override:
                if key not in MATERIAL:
                    check.error(f"{where}.override.{key}", "not a material key" + _suggest(key, MATERIAL))
            raw.update({k: v for k, v in override.items() if k in MATERIAL})
    out = _fields(check, where, raw, MATERIAL)
    if out.get("E", 1e9) < 1e6:
        check.warn(where, f"E = {out['E']:g} Pa is below 1 MPa")
    if out.get("density", 1e3) < 100:
        check.warn(where, f"density = {out['density']:g} kg/m^3 is below 100")
    if not 0 <= out.get("nu", 0.3) < 0.5:
        check.warn(where, f"nu = {out['nu']:g} is outside [0, 0.5)")
    if not 0 <= out.get("CoR", 0.5) <= 1:
        check.warn(where, f"CoR = {out['CoR']:g} is outside [0, 1]")
    if out.get("mu", 0) < 0 or out.get("Crr", 0) < 0:
        check.warn(where, "negative friction coefficient")
    out["name"], out["from"] = name, origin
    if override:
        out["overridden"] = sorted(k for k in override if k in MATERIAL)
    return out


def _pairs(check, lib, used):
    """Library pairs whose two materials are both used. Names may contain '-', so try every split."""
    names = set(lib.entries["materials"])
    out = {}
    seen = {}
    for key, (raw, file) in lib.entries["pairs"].items():
        where = f"{Path(file).name}.pairs.{key}"
        splits = [(key[:i], key[i + 1:]) for i, ch in enumerate(key) if ch == "-"
                  and key[:i] in names and key[i + 1:] in names]
        if len(splits) != 1:
            check.error(where, "cannot split into two library material names as 'A-B'"
                        if not splits else f"ambiguous material split: {splits}")
            continue
        a, b = splits[0]
        pair = frozenset((a, b))
        if pair in seen:
            check.error(where, f"same pair as '{seen[pair]}'")
            continue
        seen[pair] = key
        values = _fields(check, where, raw, PAIR)
        if a in used and b in used:
            out[f"{a}-{b}"] = values
    return out


# --------------------------------------------------------------------------------------------- powders

def _runs(check, where, value):
    if value == "all":
        return value
    if isinstance(value, list) and value and all(isinstance(v, int) and not isinstance(v, bool) and v >= 1
                                                   for v in value):
        return value
    check.error(where, f"expected 'all' or a list of measurement numbers (1, 2, ...), got {value!r}")
    return _MISSING


PSA = {
    "file": F("str", True),
    "format": _choice("auto", "malvern_volume_in", default="auto"),
    "basis": _choice("volume", "number", default="volume"),
    "runs": F(_runs, default="all"),
    "average": F("bool", default=True),
    "encoding": _choice("auto", "cp949", "utf-8", "latin-1", default="auto"),
}
# Analytic size distribution instead of a PSA table, in the chosen basis. Either d50 + gsd (geometric standard
# deviation = exp of the std of ln d), or two or three of d10/d50/d90, fitted by least squares in ln d.
LOGNORMAL = {
    "d10": F("length"),
    "d50": F("length"),
    "d90": F("length"),
    "gsd": F("dimensionless"),
    "basis": _choice("volume", "number", default="volume"),
}
QUANTILE_KEYS = ("d10", "d50", "d90")
SHAPE = {
    "type": _choice("sphere", "clump", "mesh", required=True),
    "source": F("any", default={}),
    "max_shapes": F("int", default=1),
    "pick": _choice("random", "cycle", "all", default="all"),
    "orientation": _choice("random", "fixed", default="random"),
}


def _aspect(check, where, value):
    if (isinstance(value, list) and len(value) == 3
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 for v in value)):
        return [float(v) for v in value]
    check.error(where, f"expected three positive axis ratios [a, b, c], got {value!r}")
    return _MISSING


def _mesh_files(check, where, value):
    """One mesh file or a list of them (one shape variant per file). Always returned as a list."""
    if isinstance(value, str) and value:
        return [value]
    if isinstance(value, list) and value and all(isinstance(v, str) and v for v in value):
        return list(value)
    check.error(where, f"expected a file path or a list of file paths, got {value!r}")
    return _MISSING


# Allowed ``shape.source`` keys per type; the first group lists mutually exclusive origins
SHAPE_SOURCES = {
    "clump": {
        "file": F("str"),
        "ellipsoid": F(_sub({"aspect": F(_aspect, True)})),
        "n_spheres": F("int"),
        "from_mesh": F("any"),
    },
    "mesh": {
        "file": F(_mesh_files),
        "random_convex": F(_sub({"n_vertices": F("int", True), "aspect": F(_aspect, default=[1, 1, 1])})),
        "from_sem": F("any"),
    },
}
NOT_YET = {"from_mesh": "clump from a mesh", "from_sem": "mesh from SEM labels"}


def _shape(check, where, shape, base_dir, sources):
    """Check ``shape.source`` for its type and resolve file paths (relative to the powder file)."""
    kind = shape.get("type")
    src = shape.get("source", {})
    if not isinstance(src, dict):
        check.error(f"{where}.source", "expected a mapping")
        return
    if kind == "sphere":
        if src:
            check.error(f"{where}.source", "a sphere takes no source")
    elif kind in SHAPE_SOURCES:
        conv = _fields(check, f"{where}.source", src, SHAPE_SOURCES[kind])
        origins = [k for k in ("file", "ellipsoid", "from_mesh", "random_convex", "from_sem") if k in src]
        if len(origins) != 1:
            options = [k for k in SHAPE_SOURCES[kind] if k != "n_spheres"]
            check.error(f"{where}.source", f"give exactly one of {', '.join(options)}")
        for key, what in NOT_YET.items():
            if key in src:
                check.error(f"{where}.source.{key}", f"{what} is not implemented yet")
        if "ellipsoid" in src:
            if "n_spheres" not in src:
                check.error(f"{where}.source", "ellipsoid needs n_spheres")
            elif conv.get("n_spheres", 1) < 1:
                check.error(f"{where}.source.n_spheres", "must be at least 1")
        elif "n_spheres" in src:
            check.error(f"{where}.source.n_spheres", "only used with ellipsoid")
        rc = conv.get("random_convex")
        if rc and rc.get("n_vertices", 4) < 4:
            check.error(f"{where}.source.random_convex.n_vertices", "a polyhedron needs at least 4 vertices")
        if "file" in conv:
            files = conv["file"] if isinstance(conv["file"], list) else [conv["file"]]
            suffixes = (".csv", ".txt") if kind == "clump" else (".obj", ".stl")
            resolved = []
            for i, name in enumerate(files):
                at = f"{where}.source.file" + (f"[{i}]" if kind == "mesh" else "")
                path = Path(name).expanduser()
                if not path.is_absolute():
                    path = base_dir / path
                if not path.is_file():
                    check.error(at, f"{path} does not exist")
                elif path.suffix.lower() not in suffixes:
                    check.error(at, f"expected a {' or '.join(suffixes)} file for a {kind}")
                else:
                    resolved.append(str(path.resolve()))
                    sources["shapes"][resolved[-1]] = sha256(path)
            if len(resolved) == len(files):
                conv["file"] = resolved if kind == "mesh" else resolved[0]
        shape["source"] = conv
    if shape.get("max_shapes", 1) < 1:
        check.error(f"{where}.max_shapes", "must be at least 1")
    elif shape.get("max_shapes", 1) > 1 and "random_convex" not in src:
        hint = "; a mesh file list gives one shape per file" if kind == "mesh" else ""
        check.warn(f"{where}.max_shapes", f"only random_convex uses max_shapes{hint}; using 1")
        shape["max_shapes"] = 1
POWDER = {
    "material": F("any", True),
    "override": F("any"),
    "psa": F(_sub(PSA)),
    "lognormal": F(_sub(LOGNORMAL)),
    "diameter": F("length"),  # monodisperse: one size, one bin
    "d_min": F("length"),
    "d_max": F("length"),
    "cut_warn": F("dimensionless"),
    "n_bins": F("int"),
    "bin_mode": _choice("equal_volume", "log"),
    "shape": F(_sub(SHAPE), default={"type": "sphere"}),
    "notes": F("str"),
}


def _merge(base, over):
    """Run-level override of a powder: nested mappings (psa, shape, override) merge, other keys replace,
    null removes a key (e.g. ``{psa: null, diameter: "5 um"}`` swaps the size distribution)."""
    out = dict(base)
    for key, value in over.items():
        if value is None:
            out.pop(key, None)
        elif isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _powder(check, where, name, override, plib, mlib, sources):
    entry = plib.entries["powders"].get(name)
    if entry is None:
        check.error(where, f"powder '{name}' is not in the library{_suggest(name, plib.entries['powders'])}")
        return None
    raw, file = entry
    where = f"{where} ({Path(file).name})"
    if override is not None:
        if not isinstance(override, dict):
            check.error(f"{where}.override", "expected a mapping")
        else:
            raw = _merge(raw, override)
    out = _fields(check, where, raw, POWDER)
    out["material"] = _material(check, f"{where}.material", raw.get("material"), raw.get("override"), mlib)
    out.pop("override", None)
    out["from"] = str(file)
    if override:
        out["overridden"] = sorted(override)

    kinds = [k for k in ("psa", "lognormal", "diameter") if k in raw]
    if len(kinds) != 1:
        check.error(where, "give exactly one size distribution: 'psa' (measured table), 'lognormal' or "
                           "'diameter' (single size)")
    if "diameter" in raw:
        for key in ("n_bins", "bin_mode", "d_min", "d_max", "cut_warn"):
            if key in raw:
                check.error(f"{where}.{key}", "not used with 'diameter' (one size, one bin); remove it")
        out["n_bins"] = 1
        d = out.get("diameter")
        if d is not None and d <= 0:
            check.error(f"{where}.diameter", "must be positive")
        elif d is not None and not 1e-9 <= d <= 1e-2:
            check.warn(f"{where}.diameter", f"{d:g} m looks wrong for a powder (unit missing?)")
    else:
        if "n_bins" not in out:
            check.error(where, "missing required key 'n_bins'")
        out.setdefault("bin_mode", "equal_volume")
        out.setdefault("cut_warn", 0.05)
    logn = out.get("lognormal")
    if logn:
        given = [k for k in QUANTILE_KEYS if k in logn]
        if "gsd" in logn:
            if given != ["d50"]:
                check.error(f"{where}.lognormal", "with 'gsd' give only 'd50' (or drop gsd and give d10/d50/d90)")
            if logn["gsd"] <= 1:
                check.error(f"{where}.lognormal.gsd", "geometric standard deviation must be above 1")
            elif logn["gsd"] > 5:
                check.warn(f"{where}.lognormal.gsd", f"{logn['gsd']:g} is a very wide distribution")
        elif len(given) < 2:
            check.error(f"{where}.lognormal", "give d50 + gsd, or at least two of d10, d50, d90")
        values = [logn[k] for k in given]
        if any(v <= 0 for v in values):
            check.error(f"{where}.lognormal", "diameters must be positive")
        elif values != sorted(values) or len(set(values)) != len(values):
            check.error(f"{where}.lognormal", "need d10 < d50 < d90")
        elif not all(1e-9 <= v <= 1e-2 for v in values):
            check.warn(f"{where}.lognormal", "a diameter is outside 1 nm .. 1 cm (unit missing?)")
    psa = out.get("psa")
    if psa:
        path = Path(psa["file"]).expanduser()
        if not path.is_absolute():
            path = Path(file).parent / path
        if path.is_file():
            psa["file"] = str(path.resolve())
            sources["psa"][psa["file"]] = sha256(path)
        else:
            check.error(f"{where}.psa.file", f"{path} does not exist")
    if "n_bins" in out and out["n_bins"] < 1:
        check.error(f"{where}.n_bins", "must be at least 1")
    d_min, d_max = out.get("d_min"), out.get("d_max")
    if d_min is not None and d_max is not None and d_min >= d_max:
        check.error(where, f"d_min ({d_min:g} m) must be below d_max ({d_max:g} m)")
    for key in ("d_min", "d_max"):
        if out.get(key) is not None and not 1e-9 <= out[key] <= 1e-2:
            check.warn(f"{where}.{key}", f"{out[key]:g} m looks wrong for a powder (unit missing?)")
    if not 0 <= out.get("cut_warn", 0) <= 1:
        check.error(f"{where}.cut_warn", "must be a fraction between 0 and 1")
    if "shape" in out:
        _shape(check, f"{where}.shape", out["shape"], Path(file).parent, sources)
    return out


# --------------------------------------------------------------------------------------------- run file

SIDES = ("x_minus", "x_plus", "y_minus", "y_plus")
# vrms auto: a limit scaled to the particles and the load (see demekit.run.Run.vrms_limit)
STABLE = {"vrms": F(_either("auto", "velocity")), "checks": F("int")}
# settled (fill only): the bed top moves slower than speed over the last window (see demekit.run.Run.bed_drift)
SETTLED = {"speed": F("velocity", True), "window": F("time", True)}
RUN = {
    "version": F(_version),
    "meta": F(_sub({"name": F("str"), "description": F("str"), "seed": F("int", default=0)})),
    "libraries": F(_sub({"root": F("str"), "mat": F("str"), "powder": F("str")})),
    # frame interval: defaults.frames / stage frames; timeseries.csv: one row per chunk; resolved_config.yaml: always
    "output": F(_sub({
        "dir": F("str", True),
        "overwrite": F("bool", default=False),
    }), True),
    "solver": F(_sub({
        # CUDA device number as this process sees it: DEME's two threads (dT: forces and integration, kT: contact
        # detection) share it. Two numbers [a, b]: dT on a, kT on b. Added 2026-12-12 to try two MIG slices of one
        # H100: the user found that slow and dropped it (rules.md section 9). Never run on two whole GPUs
        "device": F(_devices, default=0),
        "step_size": F(_either("auto", "time"), default="auto"),
        # auto step = this x Rayleigh time; 0.05 is the validated value (0.1 jitters above 150 MPa with Crr 0)
        "step_fraction": F("dimensionless", default=0.05),
        # DEME time integrator; DEME's own default extended_taylor gains energy on undamped oscillation
        "integrator": _choice("centered_difference", "extended_taylor", "forward_euler",
                              default="centered_difference"),
        # contact force model: hertz = DEME's Hertz-Mindlin with the Hertz contact radius sqrt(R* delta)
        # (force_models/hertz_rstar.cu); deme = DEME's own, sqrt(2) stiffer for equal spheres and walls;
        # thornton = hertz plus Thornton's elastic-perfectly plastic normal law with the materials' plastic.py
        # (force_models/thornton.cu)
        "contact_model": _choice("hertz", "deme", "thornton", default="hertz"),
        "max_velocity": F("velocity"),
        "error_out_velocity": F("velocity"),
        # DEME's per-section GPU timers (what ShowTimingStats prints); demekit does not read them and with them off the
        # stepping was 21% faster (135,713 spheres, H100, 2026-12-11), so they are on only when asked for
        "gpu_timers": F("bool", default=False),
        # contact forces summed onto the particles inside the force kernel instead of in a separate pass: 9% faster
        # with the same packing and wall pressures (same run). Left out = on for sphere-only runs, the only case
        # checked, off for clumps and mesh particles
        "collect_forces_in_kernel": F("bool"),
        # base velocity of DEME's contact margin: contacts are searched within (particle speed + this) x step x ~45
        # steps of every sphere. auto = 0.04 x smallest radius / Rayleigh time, at most DEME's own 3 m/s, for
        # sphere-only runs (run.margin_velocity: with density x1e4 DEME's 3 m/s tripled the candidate pairs); clumps
        # and mesh particles keep DEME's own
        "margin_velocity": F(_either("auto", "velocity"), default="auto"),
        # contact-detection bin size as a multiple of the smallest sphere radius, adaptive bin size off. Left out =
        # DEME adapts it: in the c2 LPSCl run it wandered 5..64 length units and 7 was 7% faster (2026-12-11, that
        # powder only)
        "bin_size": F("dimensionless"),
    }), True),
    "composition": F(_sub({
        "powders": F("any", True),
        "amount": F(_sub({"n_particles": F("int"), "solid_volume": F("volume"),
                          "loading": F("areal_density"),   # solid mass per die floor area, e.g. "10 mg/cm^2"
                          "height_after_press": F("length")}), True),
    }), True),
    "domain": F(_sub({
        "shape": _choice("box", "cylinder", default="box"),
        "size": F("any"),
        "radius": F("length"),
        "height": F("length"),
        "origin": _choice("bottom_center", default="bottom_center"),
    }), True),
    "walls": F("any", True),
    "defaults": F(_sub({
        "chunk_time": F("time"),
        "max_speed": F("velocity"),
        "inertial_number_max": F("dimensionless"),
        "stable": F(_sub(STABLE)),
        "max_time": F("time"),
        "on_timeout": _choice("warn", "stop"),
        "frames": F(_sub({"every": F("time")})),
        # wall stages: the state to go on from (clumps, contacts, walls) every so much simulated time, for a run that
        # may be cut off: stages/checkpoint_*, python -m demekit.run ... --restart checkpoint (run.Run.checkpoint)
        "checkpoint": F(_sub({"every": F("time")})),
    }), default={}),
    "stages": F("any", True),
    "macros": F(lambda c, w, v: c.error(w, "not supported yet") or _MISSING),
    "sweep": F(lambda c, w, v: c.error(w, "not supported yet") or _MISSING),
}
BUILTIN_DEFAULTS = {"inertial_number_max": 1e-3, "on_timeout": "warn", "stable": {"vrms": "auto", "checks": 10},
                    "frames": {"every": 0.0}, "checkpoint": {"every": 0.0}}

WALL = {
    "type": _choice("fixed", "servo", required=True),
    "at": _choice("bottom", "top", "sides", *SIDES, required=True),
    "material": F("any", True),
    "override": F("any"),
    "area": F(_either("auto", "area"), default="auto"),
    "measure": F("bool", default=True),
    "mass": F("mass"),
    "start": F(_either("above_bed", "length"), default="above_bed"),
}
STAGE_COMMON = {
    "name": F("str", True),
    "wall": F("str"),
    "motion": F("any"),
    "motions": F("any"),   # {wall: motion, ...}: several walls in one stage, each with its own motion
    "fill": F("any"),
    "until": F("any", True),
    "max_time": F("time"),
    "on_timeout": _choice("warn", "stop"),
    "frames": F(_sub({"every": F("time")})),
    "checkpoint": F(_sub({"every": F("time")})),
    "chunk_time": F("time"),
    "max_speed": F("velocity"),
    "stable": F(_sub(STABLE)),
    "save": F("any"),
}
FILL = {
    "powders": F("any", default="all"),
    # random_loose: particles placed at random without overlap (bounding spheres) at loose_fraction of the die
    # volume they need, then they settle under gravity, optionally thrown down at inject_velocity
    "method": _choice("random_loose", default="random_loose"),
    "loose_fraction": F("dimensionless", default=0.3),
    "inject_velocity": F("velocity", default=0.0),
}
# gain: share of the pressure error the servo wall closes per chunk, using the bed stiffness it measures; auto = 0.5
_GAIN = F(_either("auto", "dimensionless"), default="auto")
MOTIONS = {
    "velocity": {"velocity": F("velocity", True)},
    "servo": {"servo": F("pressure", True), "ramp": F("time", default=0.0), "gain": _GAIN,
              "max_speed": F("velocity")},
    "hold": {"hold": F("pressure", True), "gain": _GAIN, "max_speed": F("velocity")},
    "fixed": {"fixed": F("bool", True)},
}
CONDITION_DIMS = {"pressure": "pressure", "height": "length", "strain": "dimensionless"}
CONDITIONS = ("pressure", "height", "strain", "time", "contact", "stable", "settled")


def _domain(check, d):
    shape = d.get("shape", "box")
    if shape == "box":
        size = d.get("size")
        if not (isinstance(size, list) and len(size) == 3):
            check.error("domain.size", "box needs size: [x, y, height]")
        else:
            conv = [_convert(check, f"domain.size[{i}]", v, F("length")) for i, v in enumerate(size)]
            if _MISSING not in conv:
                d["size"] = conv
        for key in ("radius", "height"):
            if key in d:
                check.error(f"domain.{key}", "only for shape: cylinder (box uses size)")
    else:
        for key in ("radius", "height"):
            if key not in d:
                check.error("domain", f"cylinder needs '{key}'")
        if "size" in d:
            check.error("domain.size", "only for shape: box (cylinder uses radius, height)")
    dims = d.get("size") or [d.get("radius"), d.get("height")]
    if any(isinstance(v, float) and not 1e-7 <= v <= 1e-1 for v in dims):
        check.warn("domain", "a dimension is outside 0.1 um .. 10 cm (unit missing?)")


def _walls(check, raw, domain, mlib):
    if not isinstance(raw, dict) or not raw:
        check.error("walls", "expected a mapping of wall name: definition")
        return {}
    walls, used_faces = {}, {}
    for name, w in raw.items():
        where = f"walls.{name}"
        if not _name_ok(check, where, name):
            continue
        out = _fields(check, where, w, WALL)
        if not isinstance(w, dict):
            continue
        out["material"] = _material(check, f"{where}.material", w.get("material"), w.get("override"), mlib)
        out.pop("override", None)
        at = out.get("at")
        if at in SIDES and domain.get("shape") == "cylinder":
            check.error(f"{where}.at", f"'{at}' needs a box die; a cylinder has one side wall ('sides')")
        faces = SIDES if at == "sides" else (at,)
        for face in faces:
            if face in used_faces:
                check.error(f"{where}.at", f"face '{face}' is already wall '{used_faces[face]}'")
            used_faces[face] = name
        if out.get("type") == "fixed" and "start" in w:
            check.warn(f"{where}.start", "ignored for a fixed wall")
        elif "start" in w and at != "top":
            check.warn(f"{where}.start", "only the top wall is moved to its start; this wall starts at the die face")
        walls[name] = out
    for face in ("bottom",):
        if face not in used_faces:
            check.error("walls", "no wall at the bottom")
    if "top" not in used_faces:
        check.warn("walls", "no wall at the top; nothing can press the powder")
    if not any(f in used_faces for f in SIDES):
        check.warn("walls", "no side walls; powder can flow out of the die")
    return walls


def _motion(check, where, m, wall):
    if not isinstance(m, dict):
        check.error(where, "expected e.g. {servo: '300 MPa'} or {fixed: true}")
        return None
    kinds = [k for k in MOTIONS if k in m]
    if len(kinds) != 1:
        check.error(where, f"give exactly one of {', '.join(MOTIONS)}")
        return None
    kind = kinds[0]
    out = _fields(check, where, m, MOTIONS[kind])
    if kind == "fixed" and out.get("fixed") is False:
        check.error(where, "use 'fixed: true' (or another motion)")
    if kind != "fixed" and wall is not None and wall.get("type") == "fixed":
        check.error(where, f"'{kind}' needs a servo wall; this wall is fixed")
    if kind == "velocity" and wall is not None and wall.get("at") == "sides":
        check.error(where, "'velocity' has no single sign for the four 'sides' planes; use servo/hold, or walls on "
                           "x_minus, x_plus, y_minus, y_plus")
    if kind in ("servo", "hold"):
        out["pressure"] = out.pop(kind)
        if out["pressure"] < 0:
            check.error(where, "target pressure must not be negative")
        gain = out.get("gain", "auto")
        if gain != "auto" and not 0 < gain < 2:
            check.error(f"{where}.gain", "must be between 0 and 2 (share of the error closed per chunk)")
        elif gain != "auto" and gain > 1:
            check.warn(f"{where}.gain", "above 1 the wall overshoots every chunk; 0.3-0.7 is safe")
    if kind == "velocity" and out.get("velocity") == 0:
        check.warn(where, "velocity 0; use {fixed: true} to stop the wall")
    out.pop("fixed", None)
    return {"kind": kind, **out}


def _until(check, where, c, stage_walls, walls, stable):
    """``stage_walls``: the walls the stage moves; a wall condition without 'wall:' applies to every one of them."""
    if not isinstance(c, dict):
        check.error(where, f"expected a condition mapping, got {c!r}")
        return None
    for group in ("all", "any"):
        if group in c:
            if len(c) != 1:
                check.error(where, f"'{group}' must be the only key at its level")
            items = c[group]
            if not isinstance(items, list) or not items:
                check.error(f"{where}.{group}", "expected a non-empty list of conditions")
                return None
            subs = [_until(check, f"{where}.{group}[{i}]", x, stage_walls, walls, stable)
                    for i, x in enumerate(items)]
            return {group: subs}
    kinds = [k for k in CONDITIONS if k in c]
    if len(kinds) != 1:
        check.error(where, f"give exactly one of {', '.join(CONDITIONS)}, all, any")
        return None
    kind = kinds[0]
    allowed = {kind, "wall"} if kind in ("pressure", "height", "strain", "contact") else {kind}
    for key in c:
        if key not in allowed:
            check.error(f"{where}.{key}", f"unknown key for a '{kind}' condition")
    value = c[kind]
    if kind in ("pressure", "height", "strain", "contact"):
        names = [c["wall"]] if "wall" in c else list(stage_walls)
        if not names:
            check.error(where, f"'{kind}' needs a wall: set the stage 'wall' (or 'motions') or add 'wall:' here")
            return None
        if len(names) > 1:   # a stage moving several walls: every one of them must meet the condition
            return {"all": [_until(check, where, {**c, "wall": n}, stage_walls, walls, stable) for n in names]}
        wall = names[0]
        if wall not in walls:
            check.error(where, f"wall '{wall}' is not defined{_suggest(wall, walls)}")
            return None
        if kind in ("pressure", "contact") and not walls[wall].get("measure", True):
            check.error(where, f"wall '{wall}' has measure: false")
    if kind in CONDITION_DIMS:
        try:
            op, v = parse_condition(value, CONDITION_DIMS[kind])
        except UnitError as e:
            check.error(f"{where}.{kind}", str(e))
            return None
        out = {"type": kind, "op": op, "value": v, "wall": wall}
        if kind != "strain" and walls[wall].get("type") == "fixed" and kind == "height":
            check.warn(where, f"height of fixed wall '{wall}' never changes")
        return out
    if kind == "time":
        t = _convert(check, f"{where}.time", value, F("time"))
        if t is not _MISSING and t <= 0:
            check.error(f"{where}.time", "must be positive")
        return None if t is _MISSING else {"type": "time", "value": t}
    if kind == "contact":
        if value is not True:
            check.error(f"{where}.contact", "use 'contact: true'")
        return {"type": "contact", "wall": wall}
    if kind == "settled":
        if not isinstance(value, dict):
            check.error(f"{where}.settled", "use {speed: ..., window: ...}")
            return None
        crit = _fields(check, f"{where}.settled", value, SETTLED)
        for key in ("speed", "window"):
            if isinstance(crit.get(key), float) and crit[key] <= 0:
                check.error(f"{where}.settled.{key}", "must be positive")
        return {"type": "settled", **crit}
    # stable
    if value is True:
        crit = dict(stable)
    elif isinstance(value, dict):
        crit = {**stable, **_fields(check, f"{where}.stable", value, STABLE)}
    else:
        check.error(f"{where}.stable", "use 'stable: true' or {vrms: ... | auto, checks: N}")
        return None
    for key in ("vrms", "checks"):
        if key not in crit:
            check.error(where, f"stable needs '{key}' (here or in defaults.stable)")
    # 0 or less ends the stage at its first check (the streak test 'n >= checks' is true from the start)
    if isinstance(crit.get("checks"), int) and crit["checks"] < 1:
        check.error(f"{where}.stable.checks", "must be at least 1")
    return {"type": "stable", **crit}


def _walk(cond):
    if cond is None:
        return
    for group in ("all", "any"):
        if group in cond:
            for sub in cond[group]:
                yield from _walk(sub)
            return
    yield cond


def _stages(check, raw, walls, defaults, powders):
    if not isinstance(raw, list) or not raw:
        check.error("stages", "expected a non-empty list")
        return []
    base = {**BUILTIN_DEFAULTS, **defaults}
    base["stable"] = {**BUILTIN_DEFAULTS["stable"], **defaults.get("stable", {})}
    stages, names, n_fill = [], set(), 0
    for i, s in enumerate(raw):
        where = f"stages[{i}]"
        if isinstance(s, dict) and isinstance(s.get("name"), str):
            where = f"stages[{i}] ({s['name']})"
        out = _fields(check, where, s, STAGE_COMMON)
        if not isinstance(s, dict):
            continue
        name = out.get("name")
        if name is not None and _name_ok(check, f"{where}.name", name):
            if name in names:
                check.error(f"{where}.name", "duplicate stage name")
            if name == "checkpoint":
                check.error(f"{where}.name", "'checkpoint' names the files of checkpoint.every; use another name")
            names.add(name)

        eff = {k: base.get(k) for k in ("chunk_time", "max_speed", "max_time", "on_timeout")}
        eff["stable"] = {**base["stable"], **out.get("stable", {})}
        eff["frames"] = {**base["frames"], **out.get("frames", {})}
        # a fill goes on from its frames (--resume): the top wall is not placed yet, which a checkpoint does not record
        eff["checkpoint"] = {"every": 0.0} if "fill" in s else {**base["checkpoint"], **out.get("checkpoint", {})}
        if "fill" in s and "checkpoint" in out:
            check.error(f"{where}.checkpoint", "a fill stage has no checkpoints; it goes on from its frames (--resume)")
        for k in ("chunk_time", "max_speed", "max_time", "on_timeout"):
            if k in out:
                eff[k] = out[k]
        for k in ("chunk_time", "max_time"):
            if eff[k] is None:
                check.error(where, f"no '{k}' (set it in the stage or in defaults)")
            elif eff[k] <= 0:
                check.error(where, f"'{k}' must be positive")

        has_motion, has_motions, has_fill = "motion" in s, "motions" in s, "fill" in s
        if has_motion + has_motions + has_fill != 1:
            check.error(where, "give exactly one of 'motion' (one wall), 'motions' (several walls) or 'fill'")
        wall_name = out.get("wall")
        if wall_name is not None and wall_name not in walls:
            check.error(f"{where}.wall", f"wall '{wall_name}' is not defined{_suggest(wall_name, walls)}")
        result = {"name": name}
        # resolved form of a wall stage: motions = {wall: motion} ('motion' + 'wall' is the one-wall shorthand)
        if has_motion:
            if wall_name is None:
                check.error(where, "a 'motion' stage needs 'wall'")
            raw_motions = {wall_name: s["motion"]} if wall_name is not None else {}
        elif has_motions:
            if wall_name is not None:
                check.error(f"{where}.wall", "with 'motions' the walls are its keys; remove 'wall'")
            raw_motions = s["motions"]
            if not isinstance(raw_motions, dict) or not raw_motions:
                check.error(f"{where}.motions", "expected a mapping of wall name: motion")
                raw_motions = {}
        if has_motion or has_motions:
            motions = {}
            for wname, mo in raw_motions.items():
                key = f"{where}.motion" if has_motion else f"{where}.motions.{wname}"
                if wname not in walls:
                    if has_motions:
                        check.error(key, f"wall '{wname}' is not defined{_suggest(wname, walls)}")
                    continue
                motions[wname] = _motion(check, key, mo, walls[wname])
            result["motions"] = motions
        elif has_fill:
            if wall_name is not None:
                check.error(f"{where}.wall", "a 'fill' stage moves no wall")
            fill = _fields(check, f"{where}.fill", s["fill"], FILL)
            if fill.get("powders", "all") != "all":
                check.error(f"{where}.fill.powders", "only 'all' is supported for now (layer-by-layer filling later)")
            if not 0 < fill.get("loose_fraction", 0.3) < 0.6:
                check.error(f"{where}.fill.loose_fraction", "must be between 0 and 0.6")
            n_fill += 1
            result["fill"] = fill

        stage_walls = list(result.get("motions", {})) or ([wall_name] if wall_name in walls else [])
        until = _until(check, f"{where}.until", s.get("until"), stage_walls, walls, eff["stable"])
        result["until"] = until
        if not has_fill and any(cond and cond.get("type") == "settled" for cond in _walk(until)):
            check.error(f"{where}.until", "'settled' is for fill stages (in a wall stage the bed top is the wall)")
        for wname, motion in result.get("motions", {}).items():
            if not motion or motion["kind"] not in ("servo", "hold"):
                continue
            target = motion["pressure"]
            for cond in _walk(until):
                if cond and cond.get("type") == "pressure" and cond.get("wall") == wname:
                    if cond["op"] in (">=", ">") and cond["value"] > target:
                        check.warn(f"{where}.until", f"waits for pressure {cond['op']} {cond['value']:g} Pa "
                                                     f"but the servo target is {target:g} Pa")
                    if cond["op"] in ("<=", "<") and cond["value"] < target:
                        check.warn(f"{where}.until", f"waits for pressure {cond['op']} {cond['value']:g} Pa "
                                                     f"but the servo target is {target:g} Pa")

        save = out.get("save", [])
        if not isinstance(save, list) or any(x not in ("clumps", "contacts", "walls") for x in save):
            check.error(f"{where}.save", "expected a list from: clumps, contacts, walls")
            save = []
        result.update(eff, save=save)
        stages.append(result)
    if n_fill != 1 or "fill" not in stages[0]:
        check.error("stages", "the first stage must be the only 'fill' stage (layer-by-layer filling later)")
    return stages


def _substitute(check, text, values):
    def repl(m):
        node = values
        for part in m.group(1).split("."):
            if not isinstance(node, dict) or part not in node:
                check.error("output.dir", f"'{{{m.group(1)}}}' does not name a value")
                return m.group(0)
            node = node[part]
        return str(node)
    return re.sub(r"\{([A-Za-z0-9_.]+)\}", repl, text)


def load_run(path):
    """Read a run file and everything it refers to. Returns the resolved config (SI) or raises ConfigError."""
    path = Path(path).resolve()
    check = _Check()
    raw = _read_yaml(check, path)
    if raw is None:
        raise ConfigError(check.errors)
    run = _fields(check, path.name, raw, RUN)

    meta = run.get("meta", {"seed": 0})
    meta.setdefault("name", path.stem)
    _name_ok(check, "meta.name", meta["name"])

    libs = run.get("libraries", {})
    root = path.parent / libs["root"] if "root" in libs else path.parent.parent
    mat_path = path.parent / libs["mat"] if "mat" in libs else root / "mat"
    powder_path = path.parent / libs["powder"] if "powder" in libs else root / "powder"
    mlib = Library(check, mat_path.resolve(), ("materials", "pairs"), "libraries.mat")
    plib = Library(check, powder_path.resolve(), ("powders",), "libraries.powder")
    sources = {"code": code_status(), "run": {str(path): sha256(path)},
               "libraries": {**mlib.files, **plib.files}, "psa": {}, "shapes": {}}

    comp = run.get("composition", {})
    powders = {}
    entries = comp.get("powders")
    if not isinstance(entries, dict) or not entries:
        check.error("composition.powders", "expected a mapping of powder name: {mass_fraction: ...}")
        entries = {}
    for name, c in entries.items():
        where = f"composition.powders.{name}"
        c = _fields(check, where, c, {"mass_fraction": F("dimensionless", True), "override": F("any")})
        p = _powder(check, where, name, c.get("override"), plib, mlib, sources)
        if p is not None and "mass_fraction" in c:
            if c["mass_fraction"] <= 0:
                check.error(f"{where}.mass_fraction", "must be positive")
            p["mass_fraction"] = c["mass_fraction"]
            powders[name] = p
    total = sum(p["mass_fraction"] for p in powders.values())
    if powders and abs(total - 1) > 1e-6:
        check.warn("composition.powders", f"mass fractions sum to {total:g}; normalized to 1")
        for p in powders.values():
            p["mass_fraction"] /= total
    amount = comp.get("amount", {})
    if len(amount) != 1:
        check.error("composition.amount", "give exactly one of n_particles, solid_volume, loading, height_after_press")
    elif amount.get("n_particles", 1) < 1:
        check.error("composition.amount.n_particles", "must be at least 1")
    elif isinstance(amount.get("loading"), float):
        if amount["loading"] <= 0:
            check.error("composition.amount.loading", "must be positive")
        scaled = [n for n, p in powders.items() if p["material"]["density"] > 3e4]
        if scaled:
            check.warn("composition.amount.loading", f"converted to particles with the material density as given; "
                       f"{', '.join(scaled)} is above 30 g/cm^3 (density-scaled?), so the particle count is "
                       "smaller by that factor")

    domain = run.get("domain", {})
    if domain:
        _domain(check, domain)
    walls = _walls(check, raw.get("walls"), domain, mlib) if "walls" in raw else {}
    stages = _stages(check, raw.get("stages"), walls, run.get("defaults", {}), powders) if "stages" in raw else []

    solver = run.get("solver", {})
    for key in ("step_size", "step_fraction", "margin_velocity", "bin_size"):
        if isinstance(solver.get(key), float) and solver[key] <= 0:
            check.error(f"solver.{key}", "must be positive")

    output = run.get("output", {})
    if "dir" in output:
        output["dir"] = _substitute(check, output["dir"], {"meta": meta})

    used = {m["name"] for m in [p["material"] for p in powders.values()] + [w["material"] for w in walls.values()]
            if m and m["name"]}
    pairs = _pairs(check, mlib, used)

    mats = [(f"composition.powders.{n}", p["material"]) for n, p in powders.items()] + \
           [(f"walls.{n}", w["material"]) for n, w in walls.items()]
    plastic = [where for where, m in mats if m and "plastic" in m]
    for where, m in mats:
        if m and m.get("plastic", {}).get("py", 1.0) <= 0:
            check.error(f"{where}.material.plastic.py", "must be positive")
    if solver.get("contact_model") == "thornton" and not plastic:
        check.warn("solver.contact_model", "thornton, but no material has plastic.py: every contact stays elastic "
                                           "(same as hertz)")
    elif solver.get("contact_model") != "thornton" and plastic:
        check.warn("solver.contact_model", f"{solver.get('contact_model')} ignores plastic.py of "
                                           f"{', '.join(plastic)}; use thornton for plasticity")

    if check.errors:
        raise ConfigError(check.errors, check.warnings)
    return {
        "meta": meta,
        "output": output,
        "solver": solver,
        "composition": {"powders": powders, "amount": amount},
        "pairs": pairs,
        "domain": domain,
        "walls": walls,
        "defaults": run.get("defaults", {}),
        "stages": stages,
        "sources": sources,
        "warnings": check.warnings,
    }


def output_dir(resolved):
    return Path(resolved["output"]["dir"]).expanduser()


def save_resolved(resolved, out_dir=None):
    """Write the merged SI config next to the results. Returns the file path."""
    out_dir = Path(out_dir).expanduser() if out_dir else output_dir(resolved)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "resolved_config.yaml"
    header = "# Merged input in SI units (m, s, Pa, kg, kg/m^3, m/s). Written by demekit.config.\n"
    target.write_text(header + yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return target


def _describe(cond):
    if cond is None:
        return "?"
    for group in ("all", "any"):
        if group in cond:
            return f"{group}(" + ", ".join(_describe(c) for c in cond[group]) + ")"
    t = cond["type"]
    if t in CONDITION_DIMS:
        return f"{cond['wall']}.{t} {cond['op']} {cond['value']:g}"
    if t == "time":
        return f"time {cond['value']:g} s"
    if t == "contact":
        return f"{cond['wall']} contact"
    if t == "settled":
        return f"settled(bed top < {cond.get('speed', '?')} m/s over {cond.get('window', '?')} s)"
    return f"stable(vrms {cond.get('vrms', '?')}, x{cond.get('checks', '?')})"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check a run YAML and print the resolved values (SI).")
    parser.add_argument("run", type=Path)
    parser.add_argument("--save", type=Path, help="Write resolved_config.yaml into this folder")
    args = parser.parse_args(argv)
    try:
        r = load_run(args.run)
    except ConfigError as e:
        print(e)
        for w in e.warnings:
            print(f"  warning: {w}")
        return 1
    print(f"run '{r['meta']['name']}' -> {r['output']['dir']}")
    for name, p in r["composition"]["powders"].items():
        m = p["material"]
        sizes = (f"d {p['diameter']:g} m (single size)" if "diameter" in p else
                 f"d {p.get('d_min', 'min')}..{p.get('d_max', 'max')} m, {p['n_bins']} bins {p['bin_mode']}")
        print(f"  powder {name}: {p['mass_fraction']:.3f} mass, material {m['name']} "
              f"(rho {m['density']:g}, E {m['E']:g}), {sizes}, {p['shape']['type']}")
    for name, w in r["walls"].items():
        print(f"  wall {name}: {w['type']} at {w['at']}, material {w['material']['name']}")
    for key, v in r["pairs"].items():
        print(f"  pair {key}: {v}")
    for s in r["stages"]:
        what = "; ".join(f"{w} {mo['kind']} {({k: v for k, v in mo.items() if k != 'kind'})}"
                         for w, mo in s.get("motions", {}).items() if mo) or "- fill {}"
        print(f"  stage {s['name']}: {what} until {_describe(s['until'])} (max {s['max_time']:g} s)")
    for w in r["warnings"]:
        print(f"  warning: {w}")
    if args.save:
        print(f"saved {save_resolved(r, args.save)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
