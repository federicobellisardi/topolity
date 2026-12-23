"""Main-text Fig. 3: concentration of the uphill elevation gain over the road segments.

(a) Lorenz curves of the uphill gain per road segment (directed arc of the street graph) for Barcelona, Rome,
    Madrid, Boston and Santiago.
(b) Barcelona: mean uphill gain of the segments in hexagonal cells, with log colour scale and colour-bar
    ticks at the quantiles (Q0, Q50, Q75, Q100) of the positive segment values (v2: gains above 1 m, the
    vertical resolution of SRTM; see --colour-floor); cells whose segments are
    at or above the 70th percentile are redrawn on a coarser grid with dark-red outlines.

Input (``--source v2``, default): output/segment_work_v2/<city>/arc_work_segments_original.csv, written by the
corrected (v2) step 2 for the observed configuration:

    python pipeline_production/fine_grid_gravitational_work.py --segments-only \
        --cities barcelone rome madrid boston santiago

Column ``vertical_gain_m``: Dh+_e, the cumulative uphill gain of arc e along its DEM profile sampled every 10 m
(the same profile that enters the city totals), NOT weighted by the OD flows; graphs_fine_grid/graph_original.pkl
(FUA network). The export also holds the OD flow routed through each arc and the flow-weighted altitudinal work
m g Dh+_e F_e, whose sum over the arcs equals the altitudinal term of the step-2 table
(segment_work_check_original.json); ``--source v2-flow`` plots that quantity instead.

``--source v1`` reads the round-1 input (data/data_processed/<city>/graphs/arc_work_segments_original.csv,
column ``segment_work``: uphill elevation difference between the end nodes of each arc on the round-1 network,
not weighted by the OD flows), used for the round-1 figure. Kept only for the comparison.

The script prints, per city, the Gini index and the share of the total carried by the top 10% of segments.

Usage:
    python python/fig3_main.py                      # -> paper_v2/images/fig3_regenerated.{pdf,png}
    python python/fig3_main.py --out paper_v2/images/fig3   # overwrite the paper figure
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import contextily as ctx
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "data_processed"
CITIES = {"barcelone": "Barcelona", "rome": "Rome", "madrid": "Madrid", "boston": "Boston",
          "santiago": "Santiago"}
MAP_CITY = "barcelone"
COLORS = ["#08519c", "#3182bd", "#6baed6", "#9e9ac8", "#756bb1", "#54278f", "#bd0026", "#f03b20"]
CMAP = LinearSegmentedColormap.from_list("no_yellow", COLORS, N=256)
MM = 1 / 25.4
CONF_FILE = ROOT / "conf" / "conf.json"   # holds api_keys.carto (not versioned)


def carto_basemap_url(style: str = "light_all") -> str:
    """CARTO Positron tiles (with labels, as in the submitted figure); the key avoids watermarked tiles."""
    url = f"https://basemaps.cartocdn.com/rastertiles/{style}/{{z}}/{{x}}/{{y}}.png"
    try:
        key = json.loads(CONF_FILE.read_text())["api_keys"]["carto"]
    except (FileNotFoundError, KeyError, json.JSONDecodeError) as e:
        print(f"[basemap] CARTO API key not found in {CONF_FILE} ({e!r}); tiles will be watermarked.")
        return url
    return f"{url}?key={key}"


V2_DIR = ROOT / "output" / "segment_work_v2"
V2_COLS = {"v2": "vertical_gain_m", "v2-flow": "altitudinal_work_on_3d_path_J"}


def load(city: str, source: str = "v2") -> pd.DataFrame:
    """Segment table with columns x, y (lon/lat of the segment midpoint) and w (value per segment)."""
    if source in V2_COLS:
        df = pd.read_csv(V2_DIR / city / "arc_work_segments_original.csv")
        return pd.DataFrame({"x": df.mid_x, "y": df.mid_y, "w": df[V2_COLS[source]].astype(float)})
    df = pd.read_csv(DATA / city / "graphs" / "arc_work_segments_original.csv")
    return pd.DataFrame({"x": (df.start_x + df.end_x) / 2, "y": (df.start_y + df.end_y) / 2,
                         "w": df.segment_work.astype(float)})


def lorenz(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lorenz curve (x: share of segments, y: share of work), segments sorted by increasing work."""
    s = np.sort(w)
    y = np.r_[0.0, np.cumsum(s) / s.sum()]
    x = np.linspace(0.0, 1.0, len(s) + 1)
    # keep the points where the value changes (the curve is linear in between)
    keep = np.r_[True, np.diff(np.r_[s, np.inf]) != 0]
    return x[keep], y[keep]


def gini(w: np.ndarray) -> float:
    x, y = lorenz(w)
    return 1.0 - 2.0 * np.trapezoid(y, x)


def top_share(w: np.ndarray, frac: float = 0.10) -> float:
    s = np.sort(w)[::-1]
    return s[: int(round(frac * len(s)))].sum() / s.sum()


def panel_lorenz(ax, data: dict[str, np.ndarray], ylabel: str = "Cumulative share of total work") -> None:
    ax.plot([0, 1], [0, 1], ls="--", color="0.4", lw=0.8)
    for city, w in data.items():
        x, y = lorenz(w)
        ax.plot(x, y, lw=1.0, label=CITIES[city])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Cumulative share of segments")
    ax.set_ylabel(ylabel)
    ax.grid(True, lw=0.3, alpha=0.4)
    ax.legend(frameon=False, ncol=2, loc="upper left", handlelength=1.6, columnspacing=1.0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def panel_map(ax, cax, df: pd.DataFrame, gridsize: int, highlight_pct: float, zoom: int,
              scale: float = 1.0, unit: str = "", floor: float = 0.0) -> None:
    t = Transformer.from_crs(4326, 3857, always_xy=True)
    x, y = t.transform(df.x.values, df.y.values)
    v = df.w.values.astype(float)
    pos = v[v > floor]   # values entering the colour scale and its quantile ticks
    norm = LogNorm(vmin=float(np.percentile(pos, 1)), vmax=float(pos.max()))

    pad = 0.02
    ax.set_xlim(x.min() - pad * np.ptp(x), x.max() + pad * np.ptp(x))
    ax.set_ylim(y.min() - pad * np.ptp(y), y.max() + pad * np.ptp(y))
    ax.set_aspect("equal")
    ctx.add_basemap(ax, crs=3857, source=carto_basemap_url(), zoom=zoom, attribution=False)
    ax.hexbin(x, y, C=v, gridsize=gridsize, cmap=CMAP, norm=norm, reduce_C_function=np.mean,
              alpha=0.7, edgecolors="none", mincnt=1, zorder=2)
    hi = v >= np.percentile(v, highlight_pct)
    ax.hexbin(x[hi], y[hi], C=v[hi], gridsize=int(gridsize * 0.7), cmap=CMAP, norm=norm,
              reduce_C_function=np.mean, alpha=0.9, edgecolors="darkred", linewidths=0.3, mincnt=1, zorder=3)
    ax.set_xticks([])
    ax.set_yticks([])

    q = np.percentile(pos, [0, 25, 50, 75, 100])
    sm = mpl.cm.ScalarMappable(cmap=CMAP, norm=norm)
    cb = plt.colorbar(sm, cax=cax)
    cb.set_ticks(q)
    fmt = (lambda val: f"{val / scale:.3g}") if unit else (lambda val: f"{int(round(val))}" if val >= 10 else f"{val:.2g}")
    cb.set_ticklabels([f"Q{p} ({fmt(val)})" if p != 25 else "" for p, val in zip((0, 25, 50, 75, 100), q)])
    if unit:
        cb.set_label(f"Altitudinal work per segment ({unit})")
    cb.minorticks_off()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "paper_v2" / "images" / "fig3_regenerated"),
                    help="output path without extension (.pdf and .png are written)")
    ap.add_argument("--gridsize", type=int, default=100, help="hexagons across the map (base layer)")
    ap.add_argument("--highlight-pct", type=float, default=70.0)
    ap.add_argument("--zoom", type=int, default=12, help="basemap tile zoom")
    ap.add_argument("--source", choices=["v2", "v2-flow", "v1"], default="v2",
                    help="v2: uphill gain per segment, corrected pipeline (default); v2-flow: flow-weighted "
                         "altitudinal work per segment; v1: round-1 input (comparison only)")
    ap.add_argument("--colour-floor", type=float, default=1.0,
                    help="v2 map only: gains <= this value (m) are left out of the colour scale and its quantiles "
                         "(default 1 m, the vertical resolution of SRTM; smaller gains come from the bilinear "
                         "interpolation of the 1-m DEM values). Lorenz curves and indices use all segments.")
    args = ap.parse_args()

    frames = {c: load(c, args.source) for c in CITIES}
    data = {c: f.w.values for c, f in frames.items()}
    for c, w in data.items():
        print(f"{CITIES[c]:10s} segments={len(w):7d}  zero-work={np.mean(w <= 0):.1%}  "
              f"top10%={top_share(w):.1%}  Gini={gini(w):.3f}")

    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                         "legend.fontsize": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(85 * MM, 112 * MM))
    ax_a = fig.add_axes([0.13, 0.60, 0.84, 0.37])
    ax_b = fig.add_axes([0.02, 0.02, 0.80, 0.48])
    cax = fig.add_axes([0.83, 0.02, 0.03, 0.48])
    panel_lorenz(ax_a, data, "Cumulative share of total uphill gain" if args.source == "v2"
                 else "Cumulative share of total work")
    scale, unit = (1e9, "GJ") if args.source == "v2-flow" else (1.0, "")
    floor = args.colour_floor if args.source == "v2" else 0.0
    panel_map(ax_b, cax, frames[MAP_CITY], args.gridsize, args.highlight_pct, args.zoom, scale, unit, floor)
    # align the colour bar with the map after the equal-aspect adjustment
    fig.canvas.draw()
    pb = ax_b.get_position()
    cax.set_position([pb.x1 + 0.01, pb.y0, 0.03, pb.height])
    for ax, letter in ((ax_a, "a"), (ax_b, "b")):
        p = ax.get_position()
        fig.text(0.0, p.y1 + 0.005, letter, fontsize=10, weight="bold", va="bottom")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=600, bbox_inches="tight")
    print(f"written {out}.pdf/.png")


if __name__ == "__main__":
    main()
