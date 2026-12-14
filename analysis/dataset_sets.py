"""Microstructure parameters and coercive field of the four data sets (paper Fig. 2).

Minimal box plot after Tufte: a dot marks the median, the gap around it the middle 50 %,
and thin lines run to the minimum and maximum. The dotted lines mark the thresholds of the
generalization set. Grain diameter and easy-axis angle are taken over all grains, the other
quantities over the structures.

The grains and labels are read from data_cache.pkl, the aspect ratio and the maximum angle
of the easy axes (sampling bound from parameters.txt) from structures_overview.csv of the data
record. The sets are those of micromagnetic_gnn.dataset.default_gs_data. Run from the repo root::

    python analysis/dataset_sets.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from micromagnetic_gnn.dataset import default_gs_data
from micromagnetic_gnn.plotstyle import STYLE, figure_dir

CACHE = Path("data_cache.pkl")
OVERVIEW = Path("structures_overview.csv")
SETS = ["train", "val", "test", "gen"]
SHORT = {"train": "train", "val": "val", "test": "test", "gen": "gen."}
N_EXPECTED = {"train": 1143, "val": 152, "test": 229, "gen": 88}
INK = "#1a1a1a"
THRESH = {"N": 1500.0, "l_d": 30000.0}  # selection of the generalization set

# (key, axis label, log axis)
ROWS = [
    ("N", r"Grains per structure, $N$", True),
    ("l_d", r"Domain edge length, $l_d$ (nm)", True),
    ("deq", r"Grain diameter (nm)", True),
    ("AR", r"Aspect ratio, AR", False),
    ("t_gb", r"Boundary thickness, $t_\mathrm{gb}$ (nm)", False),
    ("theta", r"Easy-axis angle, $\theta$ (deg)", False),
    ("cone", r"Maximum angle, $\theta_\mathrm{max}$ (deg)", False),
    ("Hc", r"Coercive field, $H_\mathrm{C}$ (T)", False),
]


def collect():
    """Values of every quantity and the set label of each value."""
    values = {k: [] for k, *_ in ROWS}
    labels = {k: [] for k, *_ in ROWS}
    with open(OVERVIEW, newline="") as fh:
        overview = {r["folder"]: r for r in csv.DictReader(fh)}
    for s, structures in zip(SETS, default_gs_data(cache_path=CACHE)):
        assert len(structures) == N_EXPECTED[s], (s, len(structures))
        for gs in structures:
            p = gs.params
            row = overview[Path(p["folder"]).name]
            grains = list(gs.grains.values())
            ea = np.array([g.params["easy_axis"] for g in grains], float)
            per_structure = {"N": p["no_grains"], "l_d": p["size_x"], "AR": row["aspect_ratio"], "t_gb": p["gb_t"],
                             "cone": row["cone_angle_deg"], "Hc": p["coercivity"]}
            per_grain = {
                "deq": [(6 * g.volume / np.pi) ** (1 / 3) for g in grains],
                # angle between easy axis and field axis, 0..90 deg
                "theta": np.degrees(np.arccos(np.abs(ea[:, 2]) / np.linalg.norm(ea, axis=1))),
            }
            for k, v in per_structure.items():
                values[k].append(float(v))
                labels[k].append(s)
            for k, v in per_grain.items():
                values[k].extend(np.asarray(v, float))
                labels[k].extend([s] * len(v))
    return {k: (np.array(values[k]), np.array(labels[k])) for k in values}


def main() -> int:
    data = collect()
    print("medians per set (train, val, test, gen):")
    for k, (v, lab) in data.items():
        print(f"  {k:6s}" + "".join(f" {np.median(v[lab == s]):10.2f}" for s in SETS))

    plt.style.use(str(STYLE))
    plt.rcParams["savefig.bbox"] = "standard"  # keep the page at the printed width
    fig, axes = plt.subplots(4, 2, figsize=(3.45, 4.30))
    fig.subplots_adjust(left=0.098, right=0.968, top=0.99, bottom=0.065, wspace=0.27, hspace=0.62)
    for ax, (k, title, logx) in zip(axes.flat, ROWS):
        v, lab = data[k]
        for j, s in enumerate(SETS):
            vs = v[lab == s]
            q1, med, q3 = np.percentile(vs, [25, 50, 75])
            ax.hlines(j, vs.min(), q1, color=INK, lw=0.7, zorder=3)
            ax.hlines(j, q3, vs.max(), color=INK, lw=0.7, zorder=3)
            ax.plot([med], [j], "o", color=INK, ms=3.0, mew=0, zorder=4)
        if logx:
            ax.set_xscale("log")
            ax.minorticks_off()
        ax.set_ylim(3.6, -0.6)  # training on top
        ax.set_yticks(range(4), [SHORT[s] for s in SETS])
        ax.tick_params(axis="y", length=0, labelsize=6.6, pad=2)
        ax.tick_params(axis="x", labelsize=6.4, pad=1.2)
        ax.grid(False)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_bounds(v.min(), v.max())  # range frame
        if k == "N":
            ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
        if k == "deq":
            ax.set_xticks([10, 100, 1000, 10000], [r"$10^1$", r"$10^2$", r"$10^3$", r"$10^4$"])
        if k == "Hc":
            ax.set_xticks([3, 4, 5])
        if k in THRESH:
            ax.axvline(THRESH[k], color=INK, lw=0.8, ls=(0, (1.2, 1.2)), zorder=0)
        ax.set_xlabel(title, fontsize=6.8, labelpad=1.2)

    out = figure_dir() / "dataset_sets.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
