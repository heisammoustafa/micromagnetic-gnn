"""Compact calibration figure of the coercivity model: one row, four panels, no PIT histogram.

    (a) MC dropout: reliability     (b) MC dropout: sigma vs residual spread
    (c) Deep ensemble: reliability  (d) Deep ensemble: sigma vs residual spread

In every panel the in-distribution test set and the generalization set are overlaid. Same predictions as
``calibration_coercivity.py`` (MC dropout, member 15, 30 passes as in the paper table) and ``ensemble_coercivity.py`` (members 15-19, deterministic), so
the numbers (ECE, s) are those of the paper's calibration table. The members share split, features and scaler, so member 15 is
both the MC-dropout model and the first ensemble member and the data are loaded once.

Run from the repo root::

    python analysis/calibration_compact.py                  # writes figures/calibration_compact.{pdf,png}
    python analysis/calibration_compact.py --width 7.1      # figure width in inches (default: the figure* width of the paper)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import torch

from micromagnetic_gnn.checkpoints import DEFAULT_CACHE, load_coercivity_ensemble
from micromagnetic_gnn.inference import (
    calibration_curve,
    ensemble_predict,
    mc_predict,
    sigma_reliability,
    summarise,
)
from micromagnetic_gnn.plotstyle import C_GEN, C_REF, C_TEST, STYLE, figure_dir

SPLITS = (("test", "test set", C_TEST), ("ext", "generalization set", C_GEN))


def predict_all(args, device):
    """{'mc': {split: (y_true, y_mean, sigma)}, 'ens': {...}} for the test and generalization splits."""
    members = load_coercivity_ensemble(members=args.ensemble_members, device=device)
    head = members[0]
    _, _, test_ds, ext_ds = head.datasets(args.cache)
    datasets = {"test": test_ds, "ext": ext_ds}
    out = {"mc": {}, "ens": {}}
    for name, ds in datasets.items():
        loader = head.loader(ds)
        for m in members:
            m.model.eval()
        y_mean, _, _, std_tot, y_true = ensemble_predict([m.model for m in members], loader, head.scaler, 1, device)
        out["ens"][name] = (y_true.reshape(-1), y_mean.reshape(-1), std_tot.reshape(-1))
        head.model.train()  # dropout on: MC dropout of member 15
        y_mean, y_std, y_true = mc_predict(head.model, loader, head.scaler, args.mc_samples, device)
        head.model.eval()
        out["mc"][name] = (y_true.reshape(-1), y_mean.reshape(-1), y_std.reshape(-1))
    return out


def reliability_panel(ax, runs):
    ax.plot([0, 1], [0, 1], color=C_REF, ls="--", lw=0.8, zorder=2)
    for name, _, color in SPLITS:
        y, mu, sd = runs[name]
        z = (y - mu) / np.clip(sd, 1e-12, None)
        expected, observed = calibration_curve(z)
        ax.plot(expected, observed, "o-", ms=2.4, lw=1.2, color=color, zorder=3)
        ax.fill_between(expected, expected, observed, alpha=0.12, color=color, linewidth=0)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("expected coverage"); ax.set_ylabel("observed coverage")


def sigma_limits(all_runs, n_bins):
    """common axis limits of the sigma panels (both models, both sets)"""
    vals = []
    for runs in all_runs:
        for name, _, _ in SPLITS:
            y, mu, sd = runs[name]
            vals.extend(sigma_reliability(np.abs(y - mu), np.clip(sd, 1e-12, None), n_bins)[:2])
    return min(v.min() for v in vals) / 1.25, max(v.max() for v in vals) * 1.25


def sigma_panel(ax, runs, n_bins, lim):
    """Mean predicted sigma vs RMS residual per equal-count sigma bin, log-log (sigma spans a decade between the two sets)."""
    pts = {}
    for name, _, _ in SPLITS:
        y, mu, sd = runs[name]
        ps, rms, _ = sigma_reliability(np.abs(y - mu), np.clip(sd, 1e-12, None), n_bins)
        pts[name] = (ps, rms)
    lo, hi = lim
    ax.plot([lo, hi], [lo, hi], color=C_REF, ls="--", lw=0.8, zorder=2)
    for name, _, color in SPLITS:
        ax.scatter(*pts[name], s=11, color=color, linewidths=0, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal", adjustable="box")
    ticks = [t for t in (0.05, 0.1, 0.2, 0.5, 1.0) if lo < t < hi]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        axis.set_major_formatter(matplotlib.ticker.FixedFormatter([f"{t:g}" for t in ticks]))
        axis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel(r"predicted $\sigma$ (T)"); ax.set_ylabel("RMS residual (T)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mc-samples", type=int, default=30, help="MC-dropout passes (the paper table uses M = 30)")
    ap.add_argument("--n-bins", type=int, default=10)
    ap.add_argument("--ensemble-members", type=int, nargs="+", default=[15, 16, 17, 18, 19])
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--width", type=float, default=7.1, help="figure width in inches")
    ap.add_argument("--height", type=float, default=2.45, help="figure height in inches")
    ap.add_argument("--from-saved", action="store_true", help="re-draw from figures/calibration_compact_data.npz (no model run)")
    args = ap.parse_args()

    data = figure_dir() / "calibration_compact_data.npz"
    if args.from_saved:
        z = np.load(data)
        runs = {m: {n: tuple(z[f"{m}_{n}_{k}"] for k in ("y", "mu", "sd")) for n, _, _ in SPLITS} for m in ("mc", "ens")}
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device: {device}")
        runs = predict_all(args, device)
        np.savez(data, **{f"{m}_{n}_{k}": a for m in runs for n in runs[m] for k, a in zip(("y", "mu", "sd"), runs[m][n])})
    for model in ("mc", "ens"):
        for name, label, _ in SPLITS:
            s = summarise(*[a.reshape(-1, 1) for a in runs[model][name]])
            print(f"{model:3s} {name:5s}: ECE {s['ece']:.3f}  s {s['sigma_scale']:.2f}  cov1sigma {s['cov_1sigma']:.2f}  RMSE {s['rmse']:.3f}")

    rc = {"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
          "legend.fontsize": 7.5}
    with plt.style.context(str(STYLE)), plt.rc_context(rc):
        fig, axes = plt.subplots(1, 4, figsize=(args.width, args.height))
        titles = ["(a) MC dropout", "(b) MC dropout", "(c) Deep ensemble", "(d) Deep ensemble"]
        subs = ["reliability", r"$\sigma$ vs residual", "reliability", r"$\sigma$ vs residual"]
        lim = sigma_limits([runs["mc"], runs["ens"]], args.n_bins)
        reliability_panel(axes[0], runs["mc"]); sigma_panel(axes[1], runs["mc"], args.n_bins, lim)
        reliability_panel(axes[2], runs["ens"]); sigma_panel(axes[3], runs["ens"], args.n_bins, lim)
        for ax, t, s in zip(axes, titles, subs):
            ax.set_title(f"{t}\n{s}", fontsize=8, linespacing=1.15)
        handles = [plt.Line2D([], [], marker="o", ms=3.2, lw=1.2, color=c, label=l) for _, l, c in SPLITS]
        handles.append(plt.Line2D([], [], color=C_REF, ls="--", lw=0.8, label="ideal"))
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=0.6)
        out = figure_dir() / "calibration_compact.pdf"
        fig.savefig(out)
        fig.savefig(out.with_suffix(".png"), dpi=300)
        plt.close(fig)
    print(f"saved {out} (+ .png)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
