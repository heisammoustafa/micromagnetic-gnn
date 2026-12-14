"""Saliency figure of the paper: the four highest scores, (a) test set, (b) test set with
optimized easy axes.

Reads the scores that analysis/saliency_figures.py caches in the figure directory
(``<target>_saliency_scores.json`` and ``<target>_saliency_scores_opt.json``), so run that
script first. No model is needed here.

Run from the repo root::

    python analysis/saliency_top4.py --target bhmax
    python analysis/saliency_top4.py --target coercivity
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from micromagnetic_gnn.plotstyle import STYLE, figure_dir

NODE_COLOR, EDGE_COLOR, GLOBAL_COLOR = "#4878cf", "#d65f5f", "#6acc65"
FEATURES = {  # score key: (label in the figure, color)
    "easy_axis": ("easy axis", NODE_COLOR),
    "log_volume": ("log grain volume", NODE_COLOR),
    "diameq": ("equivalent diameter", NODE_COLOR),
    "edge_per_len": ("edge-length ratio", NODE_COLOR),
    "face_normal": ("unit normal", EDGE_COLOR),
    "face_distance": ("centroid to face center", EDGE_COLOR),
    "center_distance": ("centroid distance", EDGE_COLOR),
    "face_area": ("log face area", EDGE_COLOR),
    "face_circumference": ("log face circumference", EDGE_COLOR),
    "gb_t": ("grain boundary thickness", GLOBAL_COLOR),
}
LEFT = {"bhmax": 0.40, "coercivity": 0.445}  # room for the longest label
TOP = 4


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--target", choices=sorted(LEFT), required=True)
    args = ap.parse_args()

    plt.style.use(str(STYLE))
    plt.rcParams["savefig.bbox"] = "standard"  # keep the page exactly one column wide
    figures = figure_dir()

    fig, axes = plt.subplots(2, 1, figsize=(3.4, 2.45))
    fig.subplots_adjust(left=LEFT[args.target], right=0.955, top=0.885, bottom=0.145, hspace=0.38)
    used = set()
    for ax, tag, suffix in zip(axes, ("(a)", "(b)"), ("", "_opt")):
        scores = json.loads((figures / f"{args.target}_saliency_scores{suffix}.json").read_text())
        top = sorted(scores.items(), key=lambda kv: -kv[1])[:TOP]
        keys, values = [k for k, _ in top], [v for _, v in top]
        used.update(FEATURES[k][1] for k in keys)
        ax.barh(range(TOP), values, height=0.7, color=[FEATURES[k][1] for k in keys])
        ax.set_yticks(range(TOP), [FEATURES[k][0] for k in keys])
        ax.set_ylim(TOP - 0.5, -0.5)  # largest on top
        ax.set_xlim(0, 1.17 * values[0])  # room for the number at the longest bar
        for i, v in enumerate(values):
            ax.text(v + 0.012 * values[0], i, f"{v:.2f}" if values[0] > 1 else f"{v:.3f}",
                    va="center", ha="left", fontsize=7, color="#333333")
        ax.grid(False)
        ax.tick_params(axis="y", length=0, pad=3, labelsize=8)
        ax.tick_params(axis="x", labelsize=7.5, pad=1.5)
        fig.text(0.012, ax.get_position().y1, tag, fontsize=9, fontweight="bold", va="top")
    axes[-1].set_xlabel("Saliency score", fontsize=8, labelpad=2)

    legend = [(NODE_COLOR, "node feature"), (EDGE_COLOR, "edge feature"), (GLOBAL_COLOR, "global feature")]
    handles = [Patch(color=c, label=lab) for c, lab in legend if c in used]
    spacing = dict(columnspacing=1.0, handletextpad=0.4) if len(handles) == 3 else {}  # three entries need less room
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=8,
               borderaxespad=0.1, **spacing)

    out = figures / f"{args.target}_saliency_top4.pdf"
    fig.savefig(out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
