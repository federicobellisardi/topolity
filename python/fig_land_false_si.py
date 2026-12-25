#!/usr/bin/env python3
"""Supplementary Fig. (land_false_counts): rejected transformed configurations per city, v2 pipeline.

The tested grid is the main ensemble of submit_rerun_v2.sh: 14 rotations, 10 translation distances (250 m to
2.5 km) in 4 directions (9 for Madrid and Santiago) and 7 expansions per axis. Variants rejected by the land
check are not written by step 1 (most are removed by the pre-filter), so a family's rejections are counted as
grid size minus the variants of that family present in the step-2 table (study_config.step2_table). Writes
output/land_false_v2/land_false_counts.{pdf,png,csv}.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from study_config import GRID_DIR, ORIGINAL, ROOT, step2_table, study_cities  # noqa: E402
from vehicle_ratio_sweep import main_ensemble_mask  # noqa: E402

OUT_DIR = ROOT / "output" / "land_false_v2"
FAMILIES = [("rotate", "#fdae61", "Rotation"), ("translate", "#2b83ba", "Translation"),
            ("scale", "#2ca25f", "Scale")]


N_ROTATIONS, N_DISTANCES, N_EXPANSIONS = 14, 10, 7 * 2
EXTRA_DIRECTION_CITIES = {"madrid": 9, "santiago": 9}   # cardinal + 30, 45, 135, 225, 315 degrees


def city_counts(city: str, grid_dir: str) -> dict:
    d = pd.read_csv(step2_table(city, grid_dir)).drop_duplicates("filename", keep="last")
    d = d[main_ensemble_mask(d["filename"]) & (d["filename"] != ORIGINAL)]
    name = d["filename"].str.replace("graph_", "", regex=False)
    present = {"rotate": int(name.str.startswith("rot_").sum()),
               "translate": int(name.str.startswith("trans_").sum()),
               "scale": int(name.str.startswith("scale_").sum())}
    grid = {"rotate": N_ROTATIONS, "translate": N_DISTANCES * EXTRA_DIRECTION_CITIES.get(city, 4),
            "scale": N_EXPANSIONS}
    if any(present[f] > grid[f] for f in grid):
        raise SystemExit(f"{city}: more variants than the grid ({present} vs {grid})")
    out = {"n_grid": sum(grid.values()), "n_admissible": sum(present.values())}
    out.update({f: grid[f] - present[f] for f in grid})
    out["n_rejected"] = out["n_grid"] - out["n_admissible"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--grid-dir", default=GRID_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    rows = [{"city": c, **city_counts(c, args.grid_dir)} for c in study_cities(args.grid_dir)]
    df = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_dir / "land_false_counts.csv", index=False)

    d = df[df["n_rejected"] > 0].sort_values("n_rejected")
    fig, ax = plt.subplots(figsize=(8.5, max(5, 0.24 * len(d))))
    left = np.zeros(len(d))
    for f, color, label in FAMILIES:
        ax.barh(d["city"].str.capitalize(), d[f], left=left, color=color, edgecolor="black", lw=0.6,
                height=0.7, label=label)
        left += d[f].to_numpy()
    ax.set_xlabel("Number of rejected transformed configurations", fontsize=13)
    ax.tick_params(axis="y", labelsize=11, rotation=30)
    ax.tick_params(axis="x", labelsize=11)
    ax.set_ylim(-0.6, len(d) - 0.4)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower right", fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out_dir / "land_false_counts.pdf")
    fig.savefig(args.out_dir / "land_false_counts.png", dpi=200)
    print(f"{len(df)} cities, {len(d)} with rejections, {int(df.n_rejected.sum())} rejected of "
          f"{int(df.n_grid.sum())} tested -> {args.out_dir}")


if __name__ == "__main__":
    main()
