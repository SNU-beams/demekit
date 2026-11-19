"""Particle size distribution (PSA table or lognormal) -> simulation size bins -> integer particle counts.

Steps (ASSB_compaction_settings.md, section 7):
  1. read the table and average the repeat measurements, or build a lognormal (d50 + gsd, or d10/d50/d90)
  2. cut to [d_min, d_max]; a measured bin crossing a cut is split in proportion to ln d; renormalize
  3. n_bins simulation bins, equal_volume or log spaced
  4. representative diameter per bin preserves volume AND count: d_k = (6 V_k / (pi N_k))^(1/3)
  5. mass fractions -> solid volume fractions -> integer counts (largest remainder)

Inside a measured bin the volume is taken as uniform in ln d (the usual laser-diffraction reading),
so the counts in step 4 are exact integrals, not centre-point estimates.
All diameters are volume-equivalent sphere diameters in metres.

    python -m demekit.psa lib/run/example.yaml [--out DIR]
"""

import argparse
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

UM = 1e-6
_HEADER = re.compile(r"^\s*Size\b.*%\s*(Volume|Number)\s+In", re.IGNORECASE)
_ROW = re.compile(r"^\s*([0-9.eE+-]+)\s*(?:[\t ]+([0-9.eE+-]+))?\s*$")


class PSAError(ValueError):
    pass


def _decode(raw, encoding):
    if encoding != "auto":
        return raw.decode(encoding)
    for enc in ("utf-8", "cp949"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("latin-1")


def read_malvern(path, encoding="auto"):
    """Malvern-style export: per measurement a 'Size (µm)  % Volume In' header, rows 'edge value', and a last
    edge without a value. Returns (basis, [(edges_um, values_percent), ...]) in file order."""
    text = _decode(Path(path).read_bytes(), encoding)
    runs, cur, basis = [], None, None
    for n, line in enumerate(text.splitlines(), 1):
        m = _HEADER.match(line)
        if m:
            this = m.group(1).lower()
            if basis and this != basis:
                raise PSAError(f"{path}:{n}: mixes '% Volume In' and '% Number In' tables")
            basis = this
            cur = ([], [])
            runs.append(cur)
            continue
        if cur is None:
            continue
        m = _ROW.match(line)
        if not m:
            if line.strip():
                cur = None  # e.g. the measurement number line between tables
            continue
        edges, vals = cur
        if edges and vals and len(vals) < len(edges):
            raise PSAError(f"{path}:{n}: row after the closing edge of a table")
        edges.append(float(m.group(1)))
        if m.group(2) is not None:
            vals.append(float(m.group(2)))
        else:
            cur = None  # value-less last edge closes the table
    if not runs:
        raise PSAError(f"{path}: no 'Size ... % Volume In' table found")
    out = []
    for k, (edges, vals) in enumerate(runs, 1):
        if len(edges) != len(vals) + 1:
            raise PSAError(f"{path}: measurement {k} has {len(edges)} sizes and {len(vals)} values; "
                           "expected one more size (bin edges)")
        e = np.array(edges)
        if np.any(np.diff(e) <= 0) or e[0] <= 0:
            raise PSAError(f"{path}: measurement {k} sizes are not positive and increasing")
        out.append((e, np.array(vals)))
    return basis, out


@dataclass
class VolumeDistribution:
    """Volume fraction per bin [edges[i], edges[i+1]] (metres), uniform in ln d inside each bin."""
    edges: np.ndarray
    frac: np.ndarray

    def __post_init__(self):
        self.cum = np.concatenate([[0.0], np.cumsum(self.frac)])
        self.logw = np.log(self.edges[1:] / self.edges[:-1])

    def Q(self, d):
        """Cumulative volume fraction below d."""
        d = min(max(d, self.edges[0]), self.edges[-1])
        i = min(np.searchsorted(self.edges, d, side="right") - 1, len(self.frac) - 1)
        return self.cum[i] + self.frac[i] * math.log(d / self.edges[i]) / self.logw[i]

    def inverse(self, q):
        """Smallest d with Q(d) = q."""
        q = min(max(q, 0.0), self.cum[-1])
        i = int(np.searchsorted(self.cum, q, side="left")) - 1
        i = min(max(i, 0), len(self.frac) - 1)
        while self.frac[i] == 0 and i + 1 < len(self.frac) and self.cum[i + 1] <= q:
            i += 1
        if self.frac[i] == 0:
            return self.edges[i]
        return self.edges[i] * math.exp((q - self.cum[i]) / self.frac[i] * self.logw[i])

    def quantile(self, q):
        return self.inverse(q * self.cum[-1])

    def number_integral(self, a, b):
        """Particles per unit total volume with diameters in [a, b]: integral of dV / (pi/6 d^3)."""
        total = 0.0
        lo = max(np.searchsorted(self.edges, a, side="right") - 1, 0)
        hi = min(np.searchsorted(self.edges, b, side="left"), len(self.frac))
        for i in range(lo, hi):
            x, y = max(a, self.edges[i]), min(b, self.edges[i + 1])
            if y <= x or self.frac[i] == 0:
                continue
            density = self.frac[i] / self.logw[i]  # volume fraction per unit ln d
            total += density * (6 / math.pi) * (x ** -3 - y ** -3) / 3
        return total

    def nonzero_range(self):
        nz = np.nonzero(self.frac > 0)[0]
        return self.edges[nz[0]], self.edges[nz[-1] + 1]


def load_distribution(psa):
    """``psa`` is a resolved ``powders.*.psa`` mapping. Returns (VolumeDistribution, info dict)."""
    fmt = psa.get("format", "auto")
    if fmt not in ("auto", "malvern_volume_in"):
        raise PSAError(f"format {fmt!r} is not supported")
    basis_in_file, runs = read_malvern(psa["file"], psa.get("encoding", "auto"))
    basis = psa.get("basis", "volume")
    if basis != basis_in_file:
        raise PSAError(f"{psa['file']}: config says basis '{basis}' but the table is '% {basis_in_file.title()} In'")
    chosen = psa.get("runs", "all")
    idx = list(range(len(runs))) if chosen == "all" else [r - 1 for r in chosen]
    for r in idx:
        if not 0 <= r < len(runs):
            raise PSAError(f"{psa['file']}: measurement {r + 1} requested but the file has {len(runs)}")
    if not psa.get("average", True) and len(idx) > 1:
        raise PSAError(f"{psa['file']}: average: false needs a single measurement in 'runs' "
                       f"(file has {len(runs)})")
    edges = runs[idx[0]][0]
    for r in idx[1:]:
        if not np.allclose(runs[r][0], edges):
            raise PSAError(f"{psa['file']}: measurements {idx[0] + 1} and {r + 1} use different size edges")
    vals = np.mean([runs[r][1] for r in idx], axis=0)
    spread = max((np.max(np.abs(runs[r][1] - vals)) for r in idx), default=0.0)
    if basis == "number":
        centres = np.sqrt(edges[1:] * edges[:-1])
        vals = vals * centres ** 3
    if vals.sum() <= 0:
        raise PSAError(f"{psa['file']}: all values are zero")
    dist = VolumeDistribution(edges * UM, vals / vals.sum())
    info = {"measurements_in_file": len(runs), "measurements_used": [r + 1 for r in idx],
            "sum_percent": float(np.mean([runs[r][1].sum() for r in idx])),
            "max_repeat_deviation_percent_points": float(spread)}
    info["source"] = (f"PSA {Path(psa['file']).name}, measurements {info['measurements_used']} "
                      f"(max repeat deviation {spread:.2f} %-points)")
    return dist, info


Z_QUANTILE = {"d10": -1.2815515655446004, "d50": 0.0, "d90": 1.2815515655446004}  # standard normal quantiles


def _normal_cdf(x):
    return 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


def lognormal_distribution(logn, warnings, name=""):
    """``logn`` is a resolved ``powders.*.lognormal`` mapping (SI). Returns (VolumeDistribution, info).

    ln d is normal with mean mu and std s in the given basis. From d10/d50/d90: least squares of
    ln d_q = mu + s z_q. A number-basis distribution is converted to volume basis by mu_v = mu_n + 3 s^2
    (Hatch-Choate); the shape stays lognormal.
    """
    given = {k: logn[k] for k in Z_QUANTILE if k in logn}
    if "gsd" in logn:
        mu, s = math.log(logn["d50"]), math.log(logn["gsd"])
        how = f"lognormal d50 {logn['d50'] / UM:g} um, gsd {logn['gsd']:g}"
    else:
        z = np.array([Z_QUANTILE[k] for k in given])
        y = np.log(np.array(list(given.values())))
        s = float(np.sum((z - z.mean()) * (y - y.mean())) / np.sum((z - z.mean()) ** 2))
        mu = float(y.mean() - s * z.mean())
        how = "lognormal fitted to " + ", ".join(f"{k} {v / UM:g} um" for k, v in given.items())
        misfit = {k: math.exp(mu + s * Z_QUANTILE[k]) / v - 1 for k, v in given.items()}
        how += " (fit " + ", ".join(f"{k} {100 * e:+.1f}%" for k, e in misfit.items()) + ")"
        worst = max(misfit, key=lambda k: abs(misfit[k]))
        if abs(misfit[worst]) > 0.05:
            warnings.append(f"{name}: a lognormal cannot match the given quantiles; fitted {worst} is off by "
                            f"{100 * misfit[worst]:+.1f}%")
    basis = logn.get("basis", "volume")
    if basis == "number":
        mu += 3 * s * s
    how += f", {basis} basis; volume gsd {math.exp(s):.3f}, volume d50 {math.exp(mu) / UM:.3f} um"
    # Fine grid over +-5 s; the default simulation range is +-3 s (99.7% of the volume)
    edges = np.exp(np.linspace(mu - 5 * s, mu + 5 * s, 1001))
    frac = np.diff(_normal_cdf((np.log(edges) - mu) / s))
    dist = VolumeDistribution(edges, frac / frac.sum())
    info = {"source": how, "mu_ln_m": mu, "sigma_ln": s,
            "default_range": (math.exp(mu - 3 * s), math.exp(mu + 3 * s))}
    return dist, info


def _cut(dist, d_min, d_max):
    """Distribution restricted to [d_min, d_max] (split bins at the cuts, renormalized)."""
    edges = [d_min] + [e for e in dist.edges if d_min < e < d_max] + [d_max]
    frac = np.array([dist.Q(b) - dist.Q(a) for a, b in zip(edges[:-1], edges[1:])])
    kept = frac.sum()
    if kept <= 0:
        raise PSAError(f"no volume between {d_min / UM:g} and {d_max / UM:g} um")
    return VolumeDistribution(np.array(edges), frac / kept), kept


@dataclass
class BinnedPowder:
    name: str
    measured: VolumeDistribution
    cut: VolumeDistribution
    d_min: float
    d_max: float
    cut_below: float
    cut_above: float
    bounds: np.ndarray            # n_bins + 1 bin boundaries
    diameters: np.ndarray         # representative (count-preserving) diameter per bin
    volume_frac: np.ndarray       # share of the powder's volume per bin
    number_per_volume: np.ndarray  # particles per m^3 of this powder's solid
    info: dict = field(default_factory=dict)
    counts: np.ndarray = None


def bin_powder(name, powder, warnings=None):
    """Steps 1-4 for one resolved powder (see demekit.config). ``warnings`` collects text."""
    warnings = warnings if warnings is not None else []
    if "diameter" in powder:
        # Single size: one bin, nothing to cut. The distribution is a sliver around d so quantiles and plots work.
        d = powder["diameter"]
        dist = VolumeDistribution(np.array([d * (1 - 1e-9), d * (1 + 1e-9)]), np.array([1.0]))
        return BinnedPowder(name, dist, dist, d, d, 0.0, 0.0, np.array([d, d]), np.array([d]), np.array([1.0]),
                            np.array([6 / (math.pi * d ** 3)]), {"source": f"single size {d / UM:g} um"})
    if "lognormal" in powder:
        dist, info = lognormal_distribution(powder["lognormal"], warnings, name)
        lo, hi = info["default_range"]
    else:
        dist, info = load_distribution(powder["psa"])
        lo, hi = dist.nonzero_range()
    d_min = powder.get("d_min", lo)
    d_max = powder.get("d_max", hi)
    if d_min < dist.edges[0] or d_max > dist.edges[-1]:
        raise PSAError(f"{name}: d_min/d_max outside the measured range "
                       f"{dist.edges[0] / UM:g}..{dist.edges[-1] / UM:g} um")
    cut, kept = _cut(dist, d_min, d_max)
    below, above = dist.Q(d_min), max(1 - dist.Q(d_max), 0.0)
    if below + above > powder.get("cut_warn", 0.05):
        warnings.append(f"{name}: cutting removes {100 * (below + above):.1f}% of the volume "
                        f"({100 * below:.1f}% below d_min, {100 * above:.1f}% above d_max)")

    n = powder["n_bins"]
    if powder.get("bin_mode", "equal_volume") == "equal_volume":
        bounds = np.array([d_min] + [cut.inverse(k / n) for k in range(1, n)] + [d_max])
    else:
        bounds = np.geomspace(d_min, d_max, n + 1)
    vol = np.array([cut.Q(b) - cut.Q(a) for a, b in zip(bounds[:-1], bounds[1:])])
    num = np.array([cut.number_integral(a, b) for a, b in zip(bounds[:-1], bounds[1:])])
    diam = np.where(num > 0, (6 * vol / (math.pi * np.where(num > 0, num, 1))) ** (1 / 3), np.nan)
    if np.any(vol <= 0):
        warnings.append(f"{name}: {int(np.sum(vol <= 0))} bin(s) hold no volume; use fewer bins or bin_mode: "
                        "equal_volume")
    return BinnedPowder(name, dist, cut, d_min, d_max, below, above, bounds, diam, vol, num, info)


def _largest_remainder(real, total):
    base = np.floor(real).astype(int)
    order = np.argsort(-(real - base), kind="stable")
    base[order[:total - base.sum()]] += 1
    return base


def die_area(domain):
    """Floor area of the die (m^2)."""
    if domain.get("shape", "box") == "box":
        return domain["size"][0] * domain["size"][1]
    return math.pi * domain["radius"] ** 2


def allocate(resolved):
    """Steps 1-5 for every powder in a resolved run. Returns ({name: BinnedPowder}, warnings)."""
    warnings = []
    powders = {}
    vol_share = {}
    for name, p in resolved["composition"]["powders"].items():
        powders[name] = bin_powder(name, p, warnings)
        vol_share[name] = p["mass_fraction"] / p["material"]["density"]
    total_share = sum(vol_share.values())
    flat = []  # (powder, bin, particles per m^3 of mixed solid)
    for name, bp in powders.items():
        phi = vol_share[name] / total_share
        bp.info["solid_volume_fraction"] = phi
        for k, v in enumerate(bp.number_per_volume):
            flat.append((name, k, phi * v))
    rate = np.array([x[2] for x in flat])

    amount = resolved["composition"]["amount"]
    if "n_particles" in amount:
        total = amount["n_particles"]
    elif "solid_volume" in amount:
        total = int(round(rate.sum() * amount["solid_volume"]))
    elif "loading" in amount:
        # solid mass = loading x die floor area; its volume = mass x sum(mass fraction / density)
        total = int(round(rate.sum() * amount["loading"] * die_area(resolved["domain"]) * total_share))
    else:
        raise PSAError("composition.amount.height_after_press is not supported yet; use n_particles or "
                       "solid_volume")
    if total < 1:
        raise PSAError(f"composition.amount {amount} gives {total} particles; raise it")
    counts = _largest_remainder(rate / rate.sum() * total, total)
    for name, bp in powders.items():
        bp.counts = np.array([c for (pn, _, _), c in zip(flat, counts) if pn == name])
        empty = int(np.sum(bp.counts == 0))
        if empty == len(bp.counts):
            warnings.append(f"{name}: got no particles at n = {total} (mass fraction too small)")
        elif empty:
            warnings.append(f"{name}: {empty} bin(s) got 0 particles at n = {total}; the coarse end is not "
                            "represented (more particles or fewer bins)")
    return powders, warnings


def discrete_quantile(diameters, counts, q):
    """d at cumulative volume fraction q of the generated particles (interpolated in ln d between bins)."""
    ok = counts > 0
    d, v = diameters[ok], counts[ok] * diameters[ok] ** 3
    if len(d) == 0:
        return float("nan")
    cum = np.cumsum(v) / v.sum()
    mid = cum - v / v.sum() / 2  # each bin's volume sits around its own diameter
    return float(np.exp(np.interp(q, mid, np.log(d))))


def report(powders, out_dir=None):
    """Print the bin tables; write psa_<powder>_bins.csv and psa_compare.png into ``out_dir`` if given."""
    lines = []
    for name, bp in powders.items():
        lines.append(f"\n{name}: cut {bp.d_min / UM:.3g}..{bp.d_max / UM:.3g} um, removed "
                     f"{100 * bp.cut_below:.2f}% below + {100 * bp.cut_above:.2f}% above (volume)\n"
                     f"  from {bp.info['source']}")
        lines.append(f"  {'bin':>3} {'from um':>8} {'to um':>8} {'d_k um':>8} {'vol %':>7} {'count':>8} "
                     f"{'count %':>8}")
        total = bp.counts.sum() if bp.counts is not None else 0
        for k in range(len(bp.diameters)):
            c = bp.counts[k] if bp.counts is not None else 0
            lines.append(f"  {k:>3} {bp.bounds[k] / UM:8.3f} {bp.bounds[k + 1] / UM:8.3f} "
                         f"{bp.diameters[k] / UM:8.3f} {100 * bp.volume_frac[k]:7.2f} {c:8d} "
                         f"{100 * c / max(total, 1):8.2f}")
        lines.append(f"  {'':>3} {'d10':>8} {'d50':>8} {'d90':>8}   (um, volume basis)")
        rows = [("input", [bp.measured.quantile(q) for q in (0.1, 0.5, 0.9)]),
                ("cut", [bp.cut.quantile(q) for q in (0.1, 0.5, 0.9)])]
        if bp.counts is not None:
            rows.append(("generated", [discrete_quantile(bp.diameters, bp.counts, q) for q in (0.1, 0.5, 0.9)]))
        ref = rows[1][1]
        for label, ds in rows:
            err = "" if label != "generated" else "   vs cut: " + ", ".join(
                f"{100 * (a / b - 1):+.1f}%" for a, b in zip(ds, ref))
            lines.append(f"  {label:>9} " + " ".join(f"{x / UM:8.3f}" for x in ds) + err)
        lines.append(f"  solid volume fraction in the mix: {bp.info.get('solid_volume_fraction', 1):.3f}")
    text = "\n".join(lines)
    print(text)
    if out_dir is None:
        return text
    out_dir = Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "psa_summary.txt").write_text(text.lstrip("\n") + "\n", encoding="utf-8")
    for name, bp in powders.items():
        with open(out_dir / f"psa_{name}_bins.csv", "w", encoding="utf-8") as fh:
            fh.write("bin,from_m,to_m,d_m,volume_fraction,number_per_m3,count\n")
            for k in range(len(bp.diameters)):
                c = bp.counts[k] if bp.counts is not None else ""
                fh.write(f"{k},{bp.bounds[k]:.6e},{bp.bounds[k + 1]:.6e},{bp.diameters[k]:.6e},"
                         f"{bp.volume_frac[k]:.6f},{bp.number_per_volume[k]:.6e},{c}\n")
    try:
        _plot(powders, out_dir / "psa_compare.png")
    except ImportError:
        print("matplotlib is not installed; skipped psa_compare.png")
    return text


def _plot(powders, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(powders), figsize=(6 * len(powders), 4.2), squeeze=False)
    for ax, (name, bp) in zip(axes[0], powders.items()):
        m = bp.measured
        ax.plot(m.edges / UM, m.cum, color="0.6", lw=1.5, label="input")
        c = bp.cut
        ax.plot(c.edges / UM, c.cum, color="tab:blue", lw=2, label="cut + renormalized")
        if bp.counts is not None and bp.counts.sum():
            v = bp.counts * bp.diameters ** 3
            cum = np.cumsum(v) / v.sum()
            ax.step(np.concatenate([[bp.d_min], bp.diameters, [bp.d_max]]) / UM,
                    np.concatenate([[0], cum, [1]]), where="post", color="tab:red", lw=1.5,
                    label=f"generated ({bp.counts.sum()} particles)")
        for b in bp.bounds:
            ax.axvline(b / UM, color="tab:blue", lw=0.5, ls=":")
        ax.set_xscale("log")
        if bp.d_max > bp.d_min:
            ax.set_xlim(max(m.nonzero_range()[0], bp.d_min / 3) / UM, min(m.nonzero_range()[1], bp.d_max * 3) / UM)
        else:
            ax.set_xlim(bp.d_min / 2 / UM, bp.d_min * 2 / UM)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("volume-equivalent diameter (um)")
        ax.set_ylabel("cumulative volume fraction Q3")
        ax.set_title(name)
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    from .config import ConfigError, load_run

    parser = argparse.ArgumentParser(description="Bin the PSA of every powder in a run and allocate counts.")
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, help="Write bin CSVs, summary and psa_compare.png here")
    args = parser.parse_args(argv)
    try:
        resolved = load_run(args.run)
        powders, warnings = allocate(resolved)
    except (ConfigError, PSAError) as e:
        print(e)
        return 1
    report(powders, args.out)
    for w in warnings:
        print(f"warning: {w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
