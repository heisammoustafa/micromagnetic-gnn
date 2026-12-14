"""Copy of data_cache.pkl with the maximum energy product of the whole magnet.

``params["bhmax"]`` in data_cache.pkl is (BH)*max, the value for f_mag = 1, which the
GNN is trained on. The magnet value (BH)max uses the polarization averaged over the
whole cubic domain, f_mag * J, where f_mag is the volume fraction of the magnetic
grains. It is taken from ``structures_overview.csv`` of the data record (column
``bhmax_magnet_J_per_m3``). f_mag is recomputed here from the grain volumes and
checked against the CSV.

The copy is written to ``magnet/data_cache.pkl`` with
``params["bhmax"]`` = magnet value, ``params["bhmax_orig"]`` = (BH)*max and
``params["f_mag"]``. data_cache.pkl itself is only read.

Run from the repo root, with data_cache.pkl and structures_overview.csv next to it::

    python analysis/make_magnet_cache.py
"""

from __future__ import annotations

import csv
import pickle
from pathlib import Path

CACHE = Path("data_cache.pkl")
OVERVIEW = Path("structures_overview.csv")
OUT = Path("magnet/data_cache.pkl")


def main() -> int:
    with open(OVERVIEW, newline="") as fh:
        rows = {r["folder"]: r for r in csv.DictReader(fh)}
    with open(CACHE, "rb") as fh:
        structures = pickle.load(fh)

    for gs in structures:
        p = gs.params
        row = rows[Path(p["folder"]).name]
        f = sum(g.volume for g in gs.grains.values()) / float(p["size_x"]) ** 3
        assert abs(f - float(row["f_mag"])) < 1e-4, p["folder"]
        assert abs(float(p["bhmax"]) - float(row["bhmax_star_J_per_m3"])) < 0.01, p["folder"]
        p["bhmax_orig"], p["f_mag"], p["bhmax"] = float(p["bhmax"]), f, float(row["bhmax_magnet_J_per_m3"])

    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "wb") as fh:
        pickle.dump(structures, fh)
    print(f"wrote {OUT} ({len(structures)} structures)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
