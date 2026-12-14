"""(BH)max of the magnet = GNN output times f_mag^2 (paper Figs. and Tab. of (BH)max).

The GNN (results/bhmax.tar) predicts (BH)*max, the value for f_mag = 1. One run of it
(30 MC dropout passes) gives
  - the parity figure and the error-vs-size figure of the magnet value
    (bhmax_prediction_magnet.pdf, bhmax_gen_magnet.pdf),
  - all numbers of the metrics table: GNN output against (BH)*max, and
    GNN x f_mag^2 against the magnet value,
  - per_structure_bhmax_magnet.csv with both quantities for every structure.
The figure code is copied from analysis/edge_model_figures.py.

Needs magnet/data_cache.pkl from analysis/make_magnet_cache.py. Run from the repo root::

    python analysis/bhmax_magnet_figures.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

from micromagnetic_gnn.checkpoints import load_bhmax_model
from micromagnetic_gnn.dataset import default_gs_data
from micromagnetic_gnn.inference import mc_predict
from micromagnetic_gnn.plotstyle import C_REF, C_TRAIN, STYLE, figure_dir, width

OUT = figure_dir()
MAGNET_CACHE = Path("magnet/data_cache.pkl")
SPLITS = ("train", "val", "test", "gen")


def parity(ax, y, p, title, text_loc="upper left"):
    lo, hi = float(min(y.min(), p.min())), float(max(y.max(), p.max()))
    pad = 0.04 * (hi - lo)
    lims = (lo - pad, hi + pad)
    ax.scatter(y, p, s=9, color=C_TRAIN, linewidths=0, zorder=3)
    ax.plot(lims, lims, color=C_REF, ls="--", lw=0.9, zorder=4)
    r2 = 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    x = 0.96 if "right" in text_loc else 0.04
    yy = 0.04 if "lower" in text_loc else 0.96
    ax.text(x, yy, f"$R^2$ = {r2:.3f}\nRMSE = {rmse:.3f}", transform=ax.transAxes,
            va="bottom" if "lower" in text_loc else "top",
            ha="right" if "right" in text_loc else "left",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#e6e5e1"))
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal")
    ax.set_title(title)


def gen_vs_size(err_gen, gen_s, err_test, test_s, out):
    def axes_of(structs):
        return (np.array([g.params["no_grains"] for g in structs], float),
                np.array([g.params["size_x"] for g in structs], float) / 1000)

    n_gen, size_gen = axes_of(gen_s)
    n_test, size_test = axes_of(test_s)
    both = np.concatenate([err_gen, err_test])
    norm = mcolors.LogNorm(vmin=both[both > 0].min(), vmax=both.max())
    with plt.rc_context({"axes.grid": False}):
        fig, ax = plt.subplots(figsize=(3.4, 2.9))
        ax.scatter(n_test, size_test, c=err_test, s=16, marker="x", linewidths=0.9,
                   norm=norm, cmap="viridis")
        sc = ax.scatter(n_gen, size_gen, c=err_gen, s=18, marker="o", linewidths=0,
                        norm=norm, cmap="viridis")
        fig.colorbar(sc, ax=ax).set_label(r"$|\Delta (BH)_\mathrm{max}|$  (kJ/m$^3$)")
        ax.set_xlabel("grains per structure, $N$")
        ax.set_ylabel(r"domain edge length  ($\mathrm{\mu}$m)")
        ax.legend(handles=[
            Line2D([], [], marker="x", ls="None", color=C_REF, markersize=4,
                   markeredgewidth=0.9, label="test set"),
            Line2D([], [], marker="o", ls="None", color=C_REF, markersize=4,
                   markeredgewidth=0, label="generalization set"),
        ], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
            borderaxespad=0.3, handletextpad=0.2, columnspacing=1.2)
        fig.tight_layout()
        fig.savefig(out)
        fig.savefig(out.with_suffix(".png"))
        plt.close(fig)


def metrics(y, p):
    e = y - p
    return (1 - np.sum(e**2) / np.sum((y - y.mean()) ** 2),
            float(np.sqrt(np.mean(e**2))), float(np.mean(np.abs(e))))


def main() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trained = load_bhmax_model(device=device)
    assert list(trained.features["global_features"]) == ["gb_t"]
    datasets = trained.datasets("data_cache.pkl")
    old = default_gs_data(cache_path="data_cache.pkl")
    new = default_gs_data(cache_path=MAGNET_CACHE)
    trained.model.train()

    rec = {}
    for name, ds, g_old, g_new in zip(SPLITS, datasets, old, new):
        assert [g.params["folder"] for g in g_new] == [g.params["folder"] for g in g_old]
        mean, _, true = mc_predict(trained.model, trained.loader(ds), trained.scaler, 30, device)
        grain_pred = mean[:, 0] * 1e-3
        grain_true = true[:, 0] * 1e-3
        f = np.array([g.params["f_mag"] for g in g_new])
        y_new = np.array([g.params["bhmax"] for g in g_new]) * 1e-3
        assert np.allclose(grain_true, [g.params["bhmax_orig"] * 1e-3 for g in g_new], rtol=1e-6)
        rec[name] = dict(
            folder=[g.params["folder"] for g in g_new], f=f,
            N=np.array([g.params["no_grains"] for g in g_new], float),
            size=np.array([g.params["size_x"] for g in g_new], float) / 1000,
            grain_true=grain_true, grain_pred=grain_pred,
            mag_true=y_new, mag_pred=grain_pred * f**2, structs=g_new)

    with open(OUT / "per_structure_bhmax_magnet.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["folder", "split", "N", "size_x_um", "f_mag", "grain_sim_kJm3",
                    "grain_gnn_kJm3", "magnet_sim_kJm3", "magnet_gnn_x_f2_kJm3"])
        for name, r in rec.items():
            for i in range(len(r["f"])):
                w.writerow([r["folder"][i], name, int(r["N"][i]), f"{r['size'][i]:.4f}",
                            f"{r['f'][i]:.5f}", f"{r['grain_true'][i]:.4f}", f"{r['grain_pred'][i]:.4f}",
                            f"{r['mag_true'][i]:.4f}", f"{r['mag_pred'][i]:.4f}"])

    # ---- table numbers
    for name, r in rec.items():
        sel = [(name, np.ones(len(r["f"]), bool))]
        if name == "gen":
            big = r["N"] > 1500
            sel += [("gen N>1500", big), ("gen N<=1500", ~big)]
        for label, m in sel:
            g = metrics(r["grain_true"][m], r["grain_pred"][m])
            c = metrics(r["mag_true"][m], r["mag_pred"][m])
            print(f"RES {label:<12} n={m.sum():4d} | GRAIN R2 {g[0]:.3f} RMSE {g[1]:.3f} MAE {g[2]:.3f} "
                  f"| MAGNET R2 {c[0]:.3f} RMSE {c[1]:.3f} MAE {c[2]:.3f} "
                  f"| label std grain {r['grain_true'][m].std():.1f} magnet {r['mag_true'][m].std():.1f}")

    # ---- counts quoted in the text, both quantities
    r = rec["gen"]
    for q in ("grain", "mag"):
        err = np.abs(r[f"{q}_true"] - r[f"{q}_pred"])
        hi = err > 5
        small = r["N"] <= 1500
        print(f"RES {q}: gen errors > 5 kJ/m3: {hi.sum()} of {len(hi)}; of these N<=1500: {(hi & small).sum()}")
        if hi.any():
            print(f"RES {q}: those graphs have N {int(r['N'][hi].min())}-{int(r['N'][hi].max())}, "
                  f"edge {r['size'][hi].min():.0f}-{r['size'][hi].max():.0f} um")
        print(f"RES {q}: largest gen error {err.max():.1f} kJ/m3; "
              f"gen N<=1500 mean abs err {err[small].mean():.2f}, N>1500 {err[~small].mean():.2f}")
    err_t = np.abs(rec["test"]["mag_true"] - rec["test"]["mag_pred"])
    print(f"RES test magnet: largest error {err_t.max():.2f} kJ/m3")

    # ---- figures
    plt.style.use(STYLE)
    fig, axes = plt.subplots(1, 3, figsize=(width(1.0), 2.5))
    for ax, name, title in zip(axes, ("train", "test", "gen"), ("train", "test", "generalization")):
        parity(ax, rec[name]["mag_true"], rec[name]["mag_pred"], title,
               "lower right" if name == "gen" else "upper left")
        ax.set_xlabel(r"simulated $(BH)_\mathrm{max}$  (kJ/m$^3$)")
    axes[0].set_ylabel(r"predicted $(BH)_\mathrm{max}$  (kJ/m$^3$)")
    fig.tight_layout()
    fig.savefig(OUT / "bhmax_prediction_magnet.pdf")
    fig.savefig(OUT / "bhmax_prediction_magnet.png")
    plt.close(fig)
    gen_vs_size(np.abs(rec["gen"]["mag_true"] - rec["gen"]["mag_pred"]), rec["gen"]["structs"],
                np.abs(rec["test"]["mag_true"] - rec["test"]["mag_pred"]), rec["test"]["structs"],
                OUT / "bhmax_gen_magnet.pdf")
    print("RES figures written")


if __name__ == "__main__":
    main()
