"""Result figures from a run folder's timeseries.csv (PNG).

    python -m demekit.plots <run output folder>

compaction.png  top-wall pressure vs solid fraction, one colour per stage
history.png     wall pressures, bed height and translational v_rms vs time, stages marked
"""

import csv
import sys
from pathlib import Path

import numpy as np

# Categorical slots in fixed order (reference palette, light mode); stages take them in run order
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def read(folder):
    rows = list(csv.DictReader(open(Path(folder) / "timeseries.csv", encoding="utf-8")))
    stages = list(dict.fromkeys(r["stage"] for r in rows))

    def col(name):
        return np.array([float(r[name]) if r.get(name) not in (None, "", "nan") else np.nan for r in rows])

    return rows, stages, col


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def plot(folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = Path(folder).expanduser()
    rows, stages, col = read(folder)
    stage = np.array([r["stage"] for r in rows])
    color = {s: SERIES[i % len(SERIES)] for i, s in enumerate(stages)}
    t, phi = col("time"), col("solid_fraction")
    walls = [c[:-9] for c in rows[0] if c.endswith("_pressure")]
    top = "top" if "top" in walls else walls[-1]

    # compaction curve
    fig, ax = plt.subplots(figsize=(6.4, 4.4), facecolor=SURFACE)
    _style(ax)
    p = col(f"{top}_pressure") / 1e3
    for s in stages:
        k = stage == s
        if k.sum() == 0:
            continue
        ax.plot(phi[k], p[k], color=color[s], lw=2, marker="o", ms=3, label=s)
    ax.set_xlabel("solid fraction")
    ax.set_ylabel(f"{top} wall pressure (kPa)")
    ax.set_title(f"{folder.name}: compaction curve", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(folder / "compaction.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)

    # time histories: one measure per panel, shared time axis
    fig, axes = plt.subplots(4, 1, figsize=(7.2, 8.4), sharex=True, facecolor=SURFACE)
    wall_colors = {w: SERIES[i] for i, w in enumerate(walls)}
    for w in walls:
        axes[0].plot(t, col(f"{w}_pressure") / 1e3, color=wall_colors[w], lw=1.6, label=w)
    axes[0].set_ylabel("pressure (kPa)")
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK2, ncol=len(walls))
    axes[1].plot(t, col("bed_height") * 1e3, color=SERIES[0], lw=1.6)
    axes[1].set_ylabel("bed height (mm)")
    axes[2].plot(t, phi, color=SERIES[0], lw=1.6)
    axes[2].set_ylabel("solid fraction")
    axes[3].semilogy(t, col("vrms"), color=SERIES[0], lw=1.6)
    axes[3].set_ylabel("v_rms, translational (m/s)")
    axes[3].set_xlabel("time (s)")
    starts = [t[np.argmax(stage == s)] for s in stages]
    for ax in axes:
        _style(ax)
        for x0 in starts[1:]:
            ax.axvline(x0, color=INK2, lw=0.6, ls=":")
    for s, x0 in zip(stages, starts):
        axes[0].annotate(s, (x0, 1.0), xycoords=("data", "axes fraction"), xytext=(2, 2),
                         textcoords="offset points", fontsize=7, color=INK2, rotation=0, va="bottom")
    fig.tight_layout()
    fig.savefig(folder / "history.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return folder / "compaction.png", folder / "history.png"


if __name__ == "__main__":
    for path in plot(sys.argv[1]):
        print(path)
