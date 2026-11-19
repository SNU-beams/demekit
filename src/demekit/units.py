"""Unit strings ("300 MPa", "100 um", "20 us") to SI floats, with a dimension check per key."""

import re

# Factor to SI for each accepted unit, grouped by dimension
UNITS = {
    "length": {"m": 1.0, "mm": 1e-3, "um": 1e-6, "nm": 1e-9},
    "area": {"m^2": 1.0, "mm^2": 1e-6, "um^2": 1e-12},
    "volume": {"m^3": 1.0, "mm^3": 1e-9, "um^3": 1e-18},
    "time": {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9},
    "pressure": {"Pa": 1.0, "kPa": 1e3, "MPa": 1e6, "GPa": 1e9},
    "density": {"kg/m^3": 1.0, "g/cm^3": 1e3},
    "areal_density": {"kg/m^2": 1.0, "g/m^2": 1e-3, "g/cm^2": 10.0, "mg/cm^2": 1e-2},  # electrode loading
    "velocity": {"m/s": 1.0, "mm/s": 1e-3, "um/s": 1e-6},
    "mass": {"kg": 1.0, "g": 1e-3, "mg": 1e-6, "ug": 1e-9},
    "force": {"N": 1.0, "mN": 1e-3, "uN": 1e-6},
    "dimensionless": {},
}
SI_NAME = {"length": "m", "area": "m^2", "volume": "m^3", "time": "s", "pressure": "Pa", "density": "kg/m^3",
           "areal_density": "kg/m^2", "velocity": "m/s", "mass": "kg", "force": "N", "dimensionless": ""}

_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_QUANTITY = re.compile(rf"^\s*({_NUMBER})\s*(\S*)\s*$")
_CONDITION = re.compile(r"^\s*(>=|<=|>|<)\s*(.+)$")
OPERATORS = (">=", "<=", ">", "<")


class UnitError(ValueError):
    pass


def _normalize_unit(unit):
    # Micro sign (U+00B5) and Greek mu (U+03BC) both mean micro
    return unit.replace("µ", "u").replace("μ", "u")


def dimension_of(unit):
    unit = _normalize_unit(unit)
    for dim, table in UNITS.items():
        if unit in table:
            return dim
    return None


def to_si(value, dim):
    """Number (already SI) or "<number> <unit>" string -> float in SI. Raises UnitError."""
    if isinstance(value, bool):
        raise UnitError(f"expected a {dim} value, got {value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        raise UnitError(f"expected a {dim} value, got {value!r}")
    m = _QUANTITY.match(value)
    if not m:
        raise UnitError(f"cannot read {value!r} as '<number> <unit>'")
    number, unit = float(m.group(1)), _normalize_unit(m.group(2))
    if not unit:
        return number  # bare number in a string, e.g. YAML reads 1e-3 as a string
    if dim == "dimensionless":
        raise UnitError(f"{value!r} has a unit but this key is dimensionless")
    factor = UNITS[dim].get(unit)
    if factor is None:
        other = dimension_of(unit)
        if other:
            raise UnitError(f"{value!r} is a {other}, expected a {dim} ({', '.join(UNITS[dim])})")
        raise UnitError(f"unknown unit {unit!r} in {value!r}; {dim} units: {', '.join(UNITS[dim])}")
    # Round away float noise such as 20 * 1e-6 = 1.9999999999999998e-05
    return float(f"{number * factor:.15g}")


def parse_condition(text, dim):
    """'>= 300 MPa' -> ('>=', 3e8)."""
    if not isinstance(text, str):
        raise UnitError(f"expected '<operator> <value>' such as '>= 300 MPa', got {text!r}")
    m = _CONDITION.match(text)
    if not m:
        raise UnitError(f"{text!r} needs an operator first ({', '.join(OPERATORS)})")
    return m.group(1), to_si(m.group(2), dim)


def compare(op, a, b):
    return {">=": a >= b, "<=": a <= b, ">": a > b, "<": a < b}[op]
