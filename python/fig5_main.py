#!/usr/bin/env python3
"""Fig. 5: W_Tot of the transformed embeddings of Madrid and Santiago by family, v2 pipeline.

Box plots of total_energy_on_3d_path_J over the main ensemble (rotations, translations >= 200 m, expansions;
no contractions, as in Methods) read from the step-2 tables (study_config.step2_table); the red line marks the
observed embedding (O). Writes output/fig5_v2/fig5.{pdf,png}; --out writes elsewhere.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from study_config import ORIGINAL, ROOT, step2_table  # noqa: E402
from vehicle_ratio_sweep import main_ensemble_mask  # noqa: E402

CITIES = [("madrid", "Madrid"), ("santiago", "Santiago")]
FAMILIES = [("rot_", "Rotation", "#e8a96f"), ("trans_", "Translation", "#2e7ab5"), ("scale_", "Rescaling", "#3a9a5b")]
ENERGY = "total_energy_on_3d_path_J"


def load(city: str) -> tuple[float, list[pd.Series]]:
    d = pd.read_csv(step2_table(city)).drop_duplicates("filename", keep="last")
    if "method_version" in d and set(d["method_version"].astype(str)) != {"2"}:
        raise SystemExit(f"{city}: step-2 table is not method_version 2")
    e0 = float(d.loc[d["filename"] == ORIGINAL, ENERGY].iloc[0])
    d = d[main_ensemble_mask(d["filename"]) & (d["filename"] != ORIGINAL)]
    name = d["filename"].str.replace("graph_", "", regex=False)
    return e0, [d.loc[name.str.startswith(p), ENERGY] for p, _, _ in FAMILIES]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "output" / "fig5_v2" / "fig5.pdf")
    args = ap.parse_args()

    fig, axes = plt.subplots(2, 1, figsize=(3.6, 4.3))
    for ax, (city, title), lab in zip(axes, CITIES, "ab"):
        e0, groups = load(city)
        bp = ax.boxplot([g / 1e13 for g in groups], widths=0.6, patch_artist=True, showfliers=False,
                        medianprops={"color": "#333333", "lw": 0.8},
                        whiskerprops={"lw": 0.6}, capprops={"lw": 0.6}, boxprops={"lw": 0.6})
        for patch, (_, _, color) in zip(bp["boxes"], FAMILIES):
            patch.set_facecolor(color)
        ax.axhline(e0 / 1e13, color="red", lw=1.0)
        ax.text(1.0, e0 / 1e13, " O", color="red", fontsize=11, fontweight="bold", va="center",
                transform=ax.get_yaxis_transform(), clip_on=False)
        ax.set_xticks(range(1, 4), [f for _, f, _ in FAMILIES], fontsize=8)
        ax.set_ylabel(r"$W_{\mathrm{Tot}}$ ($10^{13}$ J)", fontsize=8)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_title(title, color="#1010a0", fontsize=11, fontweight="bold")
        ax.text(-0.27, 1.08, lab, transform=ax.transAxes, fontsize=14, fontweight="bold")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        n = [len(g) for g in groups]
        print(f"{city}: O={e0:.4e} J, n={n}, family minima="
              + ", ".join(f"{g.min() / e0 - 1:+.2%}" for g in groups))
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    fig.savefig(args.out.with_suffix(".png"), dpi=300)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
