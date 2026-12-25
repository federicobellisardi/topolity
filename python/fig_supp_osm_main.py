#!/usr/bin/env python3
"""Supplementary Fig. 7: cities with a lower-energy displaced configuration, FUA (a) vs OSM municipality (b).

Reads the classification written by vehicle_ratio_sweep.py for both domains:

    python python/vehicle_ratio_sweep.py                                   # FUA (graphs_fine_grid)
    python python/vehicle_ratio_sweep.py --grid-dir graphs_fine_grid_osm --exclude tokyo
    python python/fig_supp_osm_main.py

A city is shown when its status is 'displaced_lower' (same main ensemble and 0.05 % tie rule as SI Table 1);
Delta = 100 (W_min / W_orig - 1) at the paper's vehicle ratio.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SWEEP = ROOT / "output" / "vehicle_ratio_sweep"
OUT_DIR = ROOT / "output" / "supp_osm_comparison"
SI_BUILDER = ROOT / "supplementary" / "python" / "build_gravitational_supplementary.py"


def display_names() -> dict[str, str]:
    """CITY_DISPLAY_NAMES of the SI builder, read without importing it."""
    tree = ast.parse(SI_BUILDER.read_text())
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "CITY_DISPLAY_NAMES":
            return ast.literal_eval(node.value)
    raise KeyError("CITY_DISPLAY_NAMES not found")


def displaced(grid_dir: str) -> pd.DataFrame:
    d = pd.read_csv(SWEEP / grid_dir / "city_ratio_robustness.csv")
    return d[d["status"] == "displaced_lower"].sort_values("delta_paper_pct")[["city", "delta_paper_pct"]]


def lollipop(ax, d: pd.DataFrame, names: dict[str, str]) -> None:
    y = range(len(d))[::-1]
    ax.hlines(list(y), d["delta_paper_pct"], 0, color="#c9d6e3", lw=1.5, zorder=1)
    ax.scatter(d["delta_paper_pct"], list(y), s=45, color="#f4a259", edgecolor="#5a3b1c", lw=0.6, zorder=2)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(list(y), [names.get(c, c) for c in d["city"]], rotation=20, fontsize=9)
    ax.set_ylim(-0.6, len(d) - 0.4)
    ax.set_xlabel(r"$\Delta W_{\mathrm{Tot}}$ (%)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--osm-grid-dir", default="graphs_fine_grid_osm")
    ap.add_argument("--out", type=Path, default=OUT_DIR / "supp_osm_comparison.pdf")
    args = ap.parse_args()

    names = display_names()
    fua, osm = displaced("graphs_fine_grid"), displaced(args.osm_grid_dir)
    fig, (a, b) = plt.subplots(2, 1, figsize=(8.5, 8.5),
                               gridspec_kw={"height_ratios": [max(len(fua), 3), max(len(osm), 3) * 0.45]})
    lollipop(a, fua, names)
    lollipop(b, osm, names)
    for ax, lab in ((a, "a"), (b, "b")):
        ax.text(-0.13, 1.0, lab, transform=ax.transAxes, fontsize=18, fontweight="bold", va="top")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    fig.savefig(args.out.with_suffix(".png"), dpi=200)
    print(f"FUA: {len(fua)} cities, OSM: {len(osm)} cities -> {args.out}")


if __name__ == "__main__":
    main()
