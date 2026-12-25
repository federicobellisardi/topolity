#!/usr/bin/env python3
"""OD-weighted gravitational work for fine-grid graph variants."""

import os
import sys
import pickle
import re
import gc
from pathlib import Path
import argparse
from typing import Dict, Tuple, List, Set
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import networkx as nx
import networkit as nk
from networkit import distance
from pyproj import Transformer

from terrain import GeoDEM, MetricFrame, clean_elevation_profile, resample_polyline


# Constants
DS = 10.0    # Sampling interval along edges (meters)

M_PHYS_KG = 1200.0
G_PHYS = 9.81

# O/D points: uniform random points in each cell, snapped to the nearest network
# node inside the cell; origins and destinations are drawn independently and the
# totals are averaged over OD_SAMPLES realisations.
OD_SAMPLES = 5
OD_SEED = 42

# Bump whenever the energy computation changes, so --resume never mixes outputs.
METHOD_VERSION = "2"

# CRS for the cells grid (matches wheight.py conf)
CELLS_CRS = "EPSG:3857"

DEBUG_LENGTHS = True
ROOT = Path(__file__).resolve().parents[1]   # repository root
DEFAULT_DATA_ROOT = ROOT / "data" / "data_processed"


def graph_looks_lonlat(G: nx.MultiDiGraph) -> bool:
    xs = []
    ys = []

    for _, data in list(G.nodes(data=True))[:1000]:
        x = data.get("x", data.get("lon"))
        y = data.get("y", data.get("lat"))
        if x is not None and y is not None:
            xs.append(float(x))
            ys.append(float(y))

    if not xs:
        return False

    return (
        max(abs(np.array(xs))) <= 180
        and max(abs(np.array(ys))) <= 90
    )


def graph_bounds(G: nx.MultiDiGraph) -> Tuple[float, float, float, float]:
    """(minx, miny, maxx, maxy) of nodes and edge geometries."""
    xs = [d["x"] for _, d in G.nodes(data=True)]
    ys = [d["y"] for _, d in G.nodes(data=True)]
    for _, _, d in G.edges(data=True):
        geom = d.get("geometry")
        if geom is not None:
            gx0, gy0, gx1, gy1 = geom.bounds
            xs += [gx0, gx1]
            ys += [gy0, gy1]
    return min(xs), min(ys), max(xs), max(ys)


def sample_od_nodes(G: nx.MultiDiGraph, cells_df: pd.DataFrame, n_samples: int,
                    seed: int) -> List[Tuple[Dict[int, int], Dict[int, int]]]:
    """
    Draw `n_samples` independent (origin_map, dest_map) pairs.

    For every cell, origin and destination points are drawn uniformly in the cell
    rectangle and each is snapped to the nearest network node lying inside the
    cell (metric distance in a local frame). Cells without nodes map to None.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    frame = MetricFrame.from_graph(G)
    nodes = np.array(list(G.nodes()))
    lon = np.fromiter((d["x"] for _, d in G.nodes(data=True)), float, count=len(nodes))
    lat = np.fromiter((d["y"] for _, d in G.nodes(data=True)), float, count=len(nodes))
    x_m, y_m = frame.to_metric(lon, lat)

    rng = np.random.default_rng(seed)
    origin_maps = [{} for _ in range(n_samples)]
    dest_maps = [{} for _ in range(n_samples)]
    for row in cells_df.sort_values("cell").itertuples(index=False):
        inside = np.flatnonzero((lon >= row.lon_min) & (lon <= row.lon_max)
                                & (lat >= row.lat_min) & (lat <= row.lat_max))
        # Draw for every cell, even empty ones, so draws do not depend on the network.
        p_lon = rng.uniform(row.lon_min, row.lon_max, size=2 * n_samples)
        p_lat = rng.uniform(row.lat_min, row.lat_max, size=2 * n_samples)
        if inside.size == 0:
            for k in range(n_samples):
                origin_maps[k][row.cell] = None
                dest_maps[k][row.cell] = None
            continue
        px, py = frame.to_metric(p_lon, p_lat)
        d2 = (px[:, None] - x_m[inside][None, :])**2 + (py[:, None] - y_m[inside][None, :])**2
        picked = nodes[inside[np.argmin(d2, axis=1)]]
        for k in range(n_samples):
            origin_maps[k][row.cell] = picked[2 * k].item()
            dest_maps[k][row.cell] = picked[2 * k + 1].item()
    return list(zip(origin_maps, dest_maps))


def compute_lambda_from_fuel_params(
    consumption_l_per_100km: Tuple[float, float] = (5.0, 8.0),
    energy_mj_per_l: float = 36.0,
    efficiency: float = 0.25,
) -> Dict[str, float]:
    """
    Compute lambda from transport-energy parameters using:
        lambda = eta * E_l * c

    Returns lambda both in MJ/100km and J/m.
    """
    c_min, c_max = consumption_l_per_100km
    c_mean = 0.5 * (c_min + c_max)

    # lambda in MJ/100km
    lambda_min_mj_per_100km = efficiency * energy_mj_per_l * c_min
    lambda_max_mj_per_100km = efficiency * energy_mj_per_l * c_max
    lambda_mean_mj_per_100km = efficiency * energy_mj_per_l * c_mean

    # Convert MJ/100km to J/m: multiply by 10
    lambda_min_j_per_m = lambda_min_mj_per_100km * 10.0
    lambda_max_j_per_m = lambda_max_mj_per_100km * 10.0
    lambda_mean_j_per_m = lambda_mean_mj_per_100km * 10.0

    return {
        "eta": efficiency,
        "E_l_MJ_per_L": energy_mj_per_l,
        "c_min_L_per_100km": c_min,
        "c_max_L_per_100km": c_max,
        "c_mean_L_per_100km": c_mean,
        "lambda_min_MJ_per_100km": lambda_min_mj_per_100km,
        "lambda_max_MJ_per_100km": lambda_max_mj_per_100km,
        "lambda_mean_MJ_per_100km": lambda_mean_mj_per_100km,
        "lambda_min_J_per_m": lambda_min_j_per_m,
        "lambda_max_J_per_m": lambda_max_j_per_m,
        "lambda_mean_J_per_m": lambda_mean_j_per_m,
    }


# Use mean lambda from fuel parameters as default horizontal-cost weight (J/m).
_LAMBDA_DEFAULTS = compute_lambda_from_fuel_params()
HORIZONTAL_COST_WEIGHT = _LAMBDA_DEFAULTS["lambda_mean_J_per_m"]


def parse_filename(filename: str) -> Tuple[str, float]:
    """
    Parse graph filename to extract transformation type and parameter.
    
    Returns:
        (variant_name, parameter_value)
    
    Examples:
        graph_original.pkl -> ('original', 0.0)
        graph_rot_+10p00deg.pkl -> ('rotation', 10.0)
        graph_rot_-15p00deg.pkl -> ('rotation', -15.0)
        graph_trans_1500m_a+075.pkl -> ('translation_075', 1500.0)
        graph_trans_2500m_a+255.pkl -> ('translation_255', 2500.0)
        graph_scale_ns_1p050.pkl -> ('scale_ns', 1.05)
        graph_scale_ew_0p950.pkl -> ('scale_ew', 0.95)
    """
    if 'original' in filename:
        return ('original', 0.0)
    
    # Rotation pattern: graph_rot_[+/-]XXpXXdeg.pkl
    rot_match = re.search(r'rot_([+-])(\d+)p(\d+)deg', filename)
    if rot_match:
        sign = 1 if rot_match.group(1) == '+' else -1
        deg = int(rot_match.group(2)) + int(rot_match.group(3)) / 100.0
        deg = sign * deg
        # Convert angles > 180° to negative equivalents for symmetric centering at 0°
        if deg > 180:
            deg = deg - 360
        return ('rotation', deg)
    
    # Translation pattern: graph_trans_XXXXm_a+YYY.pkl
    trans_match = re.search(r'trans_(\d+)m_a\+(\d+)', filename)
    if trans_match:
        distance = int(trans_match.group(1))
        angle = int(trans_match.group(2))
        variant_name = f'translation_{angle:03d}'
        return (variant_name, distance)

    # Scale patterns: graph_scale_ns_1p050.pkl or graph_scale_ew_0p950.pkl
    scale_match = re.search(r'scale_(ns|ew)_([0-9]+p[0-9]+)', filename)
    if scale_match:
        axis = scale_match.group(1)
        factor = float(scale_match.group(2).replace('p', '.'))
        variant_name = f'scale_{axis}'
        return (variant_name, factor)
    
    return ('unknown', 0.0)


def _select_edge_data(G: nx.MultiDiGraph, u, v, data: Dict = None) -> Dict:
    """Select one representative edge-attribute dict for (u, v)."""
    if data is not None:
        return data

    edge_data = G.get_edge_data(u, v)
    if edge_data is None:
        return {}

    # DiGraph-style attrs dict
    if not isinstance(edge_data, dict):
        return {}
    if not edge_data:
        return {}

    first_val = next(iter(edge_data.values()))
    if not isinstance(first_val, dict):
        return edge_data

    # MultiDiGraph keyed dict: choose candidate with minimum length.
    candidates = list(edge_data.values())
    best = None
    best_len = float("inf")
    for cand in candidates:
        c_len = cand.get("length")
        if c_len is None and cand.get("geometry") is not None:
            c_len = float(cand["geometry"].length)
        if c_len is None:
            c_len = float("inf")
        if c_len < best_len:
            best_len = c_len
            best = cand
    return best if best is not None else candidates[0]


def _oriented_edge_coords(G: nx.MultiDiGraph, u, v, data: Dict) -> np.ndarray:
    """Edge polyline in lon/lat, oriented from u to v (uphill gain is directional)."""
    xu, yu = G.nodes[u]["x"], G.nodes[u]["y"]
    xv, yv = G.nodes[v]["x"], G.nodes[v]["y"]
    geom = data.get("geometry")
    if geom is None:
        return np.array([[xu, yu], [xv, yv]], dtype=float)
    c = np.asarray(geom.coords, dtype=float)[:, :2]
    if np.hypot(c[0, 0] - xu, c[0, 1] - yu) > np.hypot(c[-1, 0] - xu, c[-1, 1] - yu):
        c = c[::-1]
    return c


def compute_edge_profile(
        G: nx.MultiDiGraph,
        u,
        v,
        dem: GeoDEM,
        frame: MetricFrame,
        ds: float = DS,
        elevation_source: str = "dem",
        edge_data: Dict = None,
    ) -> Tuple[float, float, float, List[Dict]]:
    """
    Resample the edge every ~ds metres and return

        L_2D   = sum sqrt(dx^2 + dy^2)
        L_3D   = sum sqrt(dx^2 + dy^2 + dz^2)
        Dh^+   = sum max(0, z_{i+1} - z_i)

    with z sampled bilinearly from the DEM at every point (elevation_source='dem')
    or, for the legacy mode, interpolated linearly between the node elevations.
    Both terms use the same profile cleaned by terrain.clean_elevation_profile.
    """
    data = _select_edge_data(G, u, v, edge_data)
    lon, lat = _oriented_edge_coords(G, u, v, data).T
    x, y = frame.to_metric(lon, lat)
    xs, ys = resample_polyline(x, y, ds)
    n_pts = len(xs)
    lon_s, lat_s = frame.to_lonlat(xs, ys)

    if elevation_source == "dem":
        if dem is None:
            raise RuntimeError("elevation_source='dem' requires a DEM")
        elevs = dem.sample(lon_s, lat_s)
    else:
        z_u = G.nodes[u].get("z", np.nan)
        z_v = G.nodes[v].get("z", np.nan)
        elevs = np.linspace(float(z_u), float(z_v), n_pts)
    elevs = clean_elevation_profile(elevs)

    dxy = np.hypot(np.diff(xs), np.diff(ys))
    dz = np.diff(elevs)
    up = np.clip(dz, 0.0, None)

    segment_results = [
        {
            "start_coord": (lon_s[i], lat_s[i]),
            "end_coord": (lon_s[i + 1], lat_s[i + 1]),
            "vertical_gain_m": float(up[i]),
        }
        for i in range(n_pts - 1)
    ]
    return (float(dxy.sum()), float(np.sqrt(dxy**2 + dz**2).sum()),
            float(up.sum()), segment_results)


class ODWorkEvaluator:
    """OD-weighted gravitational work evaluator (aligned to wheight.py logic)."""
    def __init__(self, G: nx.MultiDiGraph, dem: GeoDEM, ds: float = DS,
                 keep_segments: bool = False, elevation_source: str = 'dem'):
        if not graph_looks_lonlat(G):
            raise ValueError("ODWorkEvaluator expects a lon/lat (EPSG:4326) graph")
        self.G = G
        self.dem = dem
        self.ds = ds
        self.keep_segments = keep_segments
        self.elevation_source = elevation_source
        self.frame = MetricFrame.from_graph(G)

        self.node2id = {n: i for i, n in enumerate(G.nodes())}
        self.id2node = {i: n for n, i in self.node2id.items()}

        # Precompute per-edge positive vertical gain [m] and 2D/3D lengths [m]
        self.arc_vertical_gain_m = {}
        self.arc_length_2d = {}
        self.arc_length_3d = {}
        # With keep_segments, the OD flow routed through every arc (mean over the O/D realisations),
        # filled by compute_total_lengths_2d_and_3d_dijkstra and exported by write_segment_work_csv.
        self.arc_flow_on_2d_path = {} if keep_segments else None
        self.arc_flow_on_3d_path = {} if keep_segments else None

        # Select one representative arc per (u, v) to avoid overwriting duplicates in MultiDiGraph.
        seen_arcs = set()
        for u, v in tqdm(G.edges(), desc="Precomputing edge work", leave=False):
            if (u, v) in seen_arcs:
                continue
            seen_arcs.add((u, v))

            l2d, l3d, gain, _ = compute_edge_profile(
                G, u, v, self.dem, self.frame,
                ds=self.ds,
                elevation_source=self.elevation_source,
            )
            key = (self.node2id[u], self.node2id[v])
            self.arc_vertical_gain_m[key] = gain
            self.arc_length_2d[key] = l2d
            self.arc_length_3d[key] = l3d

        if DEBUG_LENGTHS and self.arc_length_2d:
            l2 = np.array(list(self.arc_length_2d.values()), dtype=float)
            l3 = np.array(list(self.arc_length_3d.values()), dtype=float)

            valid = (l2 > 0) & np.isfinite(l2) & np.isfinite(l3)
            ratios = l3[valid] / l2[valid]

            print("\n[DEBUG] Edge length diagnostics")
            print(f"  2D length min/median/max [m]: {np.min(l2[valid]):.3f}, {np.median(l2[valid]):.3f}, {np.max(l2[valid]):.3f}")
            print(f"  3D length min/median/max [m]: {np.min(l3[valid]):.3f}, {np.median(l3[valid]):.3f}, {np.max(l3[valid]):.3f}")
            print(f"  L3D/L2D min/median/max: {np.min(ratios):.6f}, {np.median(ratios):.6f}, {np.max(ratios):.6f}")
            print(f"  suspicious ratios < 0.999999: {np.sum(ratios < 0.999999)} / {len(ratios)}")
            print(f"  suspicious ratios > 2: {np.sum(ratios > 2)} / {len(ratios)}")
            
        # Build two NetworKit graphs:
        # - nkG_2d: Dijkstra on planar/geometric 2D length
        # - nkG_3d: Dijkstra on true 3D terrain-following length
        n = len(self.node2id)

        nkG_2d = nk.Graph(n, weighted=True, directed=G.is_directed())
        nkG_3d = nk.Graph(n, weighted=True, directed=G.is_directed())

        for (u_id, v_id), length_2d in self.arc_length_2d.items():
            length_3d = self.arc_length_3d.get((u_id, v_id), length_2d)

            nkG_2d.addEdge(u_id, v_id, float(length_2d))
            nkG_3d.addEdge(u_id, v_id, float(length_3d))

        self.nkG_2d = nkG_2d
        self.nkG_3d = nkG_3d

        # Backward compatibility
        self.nkG = self.nkG_2d


    def compute_total_lengths_for_graph(
            self,
            nk_graph,
            origin_map: Dict[int, int],
            dest_map: Dict[int, int],
            od_by_origin: Dict[int, Dict[int, float]],
            arc_flow: Dict[Tuple[int, int], float] = None,
        ) -> Tuple[float, float, float]:
        """
        Route every OD pair from origin_map[o] to dest_map[d] on `nk_graph` and return
        the flow-weighted totals (vertical uphill gain, 2D length, 3D length).

        If `arc_flow` is given, the flow of every routed pair is also added to each arc of its
        path, so that sum_e arc_vertical_gain_m[e] * arc_flow[e] equals the returned vertical gain.
        """
        total_vertical_gain_m = 0.0
        total_length_2d = 0.0
        total_length_3d = 0.0

        for origin_cell, flows in tqdm(od_by_origin.items(), desc="OD shortest paths", leave=False):
            sid = self.node2id.get(origin_map.get(origin_cell))
            if sid is None:
                continue

            runner = distance.Dijkstra(nk_graph, sid, True)
            runner.run()

            for dest_cell, flow_total in flows.items():
                tid = self.node2id.get(dest_map.get(dest_cell))
                if tid is None or not flow_total:
                    continue
                if tid == sid:
                    continue  # zero-length trip

                path = runner.getPath(tid)
                if not path:
                    continue

                path_vertical_gain_m = 0.0
                path_length_2d = 0.0
                path_length_3d = 0.0
                for a_id, b_id in zip(path[:-1], path[1:]):
                    path_vertical_gain_m += self.arc_vertical_gain_m.get((a_id, b_id), 0.0)
                    path_length_2d += self.arc_length_2d.get((a_id, b_id), 0.0)
                    path_length_3d += self.arc_length_3d.get((a_id, b_id), 0.0)
                    if arc_flow is not None:
                        arc_flow[(a_id, b_id)] = arc_flow.get((a_id, b_id), 0.0) + flow_total

                total_vertical_gain_m += flow_total * path_vertical_gain_m
                total_length_2d += flow_total * path_length_2d
                total_length_3d += flow_total * path_length_3d

        return total_vertical_gain_m, total_length_2d, total_length_3d

    def compute_total_lengths_2d_and_3d_dijkstra(
        self,
        od_samples: List[Tuple[Dict[int, int], Dict[int, int]]],
        od_work_df: pd.DataFrame,
        od_hol_df: pd.DataFrame,
    ) -> Dict[str, np.ndarray]:
        """
        Totals on paths routed with 2D and 3D edge lengths, one value per
        (origin_map, dest_map) realisation in `od_samples`.
        """
        od_by_origin: Dict[int, Dict[int, float]] = {}
        for od_df in (od_work_df, od_hol_df):
            for origin, dest, flow in od_df.itertuples(index=False, name=None):
                d = od_by_origin.setdefault(origin, {})
                d[dest] = d.get(dest, 0.0) + float(flow)

        out = {k: [] for k in (
            "vertical_gain_on_2d_path", "path_length_2d_on_2d_path", "path_length_3d_on_2d_path",
            "vertical_gain_on_3d_path", "path_length_2d_on_3d_path", "path_length_3d_on_3d_path",
        )}
        flow2 = self.arc_flow_on_2d_path
        flow3 = self.arc_flow_on_3d_path
        if self.keep_segments:
            flow2.clear()
            flow3.clear()
        for origin_map, dest_map in od_samples:
            v2, l2_2, l3_2 = self.compute_total_lengths_for_graph(self.nkG_2d, origin_map, dest_map, od_by_origin,
                                                                  arc_flow=flow2)
            v3, l2_3, l3_3 = self.compute_total_lengths_for_graph(self.nkG_3d, origin_map, dest_map, od_by_origin,
                                                                  arc_flow=flow3)
            for k, val in zip(out, (v2, l2_2, l3_2, v3, l2_3, l3_3)):
                out[k].append(val)
        if self.keep_segments and od_samples:
            # mean over the realisations, like the city totals
            for flows in (flow2, flow3):
                for key in flows:
                    flows[key] /= len(od_samples)
        return {k: np.asarray(v, dtype=float) for k, v in out.items()}


SEGMENT_COLUMNS = [
    "u", "v", "start_x", "start_y", "end_x", "end_y", "mid_x", "mid_y",
    "length_2d_m", "length_3d_m", "vertical_gain_m",
    "flow_on_2d_path", "flow_on_3d_path",
    "altitudinal_work_on_2d_path_J", "altitudinal_work_on_3d_path_J",
]


def write_segment_work_csv(evaluator: "ODWorkEvaluator", path: Path, mass_kg: float = M_PHYS_KG,
                           g: float = G_PHYS) -> pd.DataFrame:
    """Per-arc export of the flow-weighted altitudinal work (one row per directed arc of the graph).

    For arc e: vertical_gain_m = Dh^+_e (DEM sampled every DS m, same profile as the city totals),
    flow_on_*_path = OD flow routed through e on the 2D / 3D shortest paths (mean over the O/D
    realisations), altitudinal_work_on_*_path_J = m g Dh^+_e flow_e. Summed over the arcs,
    altitudinal_work_on_3d_path_J equals m g vertical_gain_on_3d_path_m of the step-2 table.
    Start/end are the arc's end nodes (lon/lat), mid is the midpoint of the polyline.
    Requires an evaluator built with keep_segments=True after compute_total_lengths_2d_and_3d_dijkstra.
    """
    if evaluator.arc_flow_on_3d_path is None:
        raise ValueError("the evaluator was built without keep_segments=True")
    G, frame = evaluator.G, evaluator.frame
    rows = []
    for (u_id, v_id), gain in evaluator.arc_vertical_gain_m.items():
        u, v = evaluator.id2node[u_id], evaluator.id2node[v_id]
        lon, lat = _oriented_edge_coords(G, u, v, _select_edge_data(G, u, v)).T
        x, y = frame.to_metric(lon, lat)
        cum = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
        half = 0.5 * cum[-1]
        mx, my = (np.interp(half, cum, x), np.interp(half, cum, y)) if cum[-1] > 0 else (x[0], y[0])
        mlon, mlat = frame.to_lonlat(np.atleast_1d(mx), np.atleast_1d(my))
        f2 = evaluator.arc_flow_on_2d_path.get((u_id, v_id), 0.0)
        f3 = evaluator.arc_flow_on_3d_path.get((u_id, v_id), 0.0)
        rows.append((u, v, G.nodes[u]["x"], G.nodes[u]["y"], G.nodes[v]["x"], G.nodes[v]["y"],
                     float(mlon[0]), float(mlat[0]),
                     evaluator.arc_length_2d[(u_id, v_id)], evaluator.arc_length_3d[(u_id, v_id)], gain,
                     f2, f3, mass_kg * g * gain * f2, mass_kg * g * gain * f3))
    df = pd.DataFrame(rows, columns=SEGMENT_COLUMNS)
    df.to_csv(path, index=False)
    return df


def load_expected_graph_filenames(graphs_dir: Path) -> Set[str]:
    """
    Use fine_grid_stats.csv as the authoritative list of graph variants for the current grid.
    Only original plus on-land variants should be analyzed in step-2.
    """
    stats_csv = graphs_dir / "fine_grid_stats.csv"
    if not stats_csv.exists():
        return set()

    stats_df = pd.read_csv(stats_csv)
    if "variant" not in stats_df.columns or "on_land" not in stats_df.columns:
        return set()

    on_land = stats_df["on_land"].astype(str).str.lower().eq("true")
    variants = stats_df.loc[on_land, "variant"].astype(str).tolist()
    return {f"graph_{variant}.pkl" for variant in variants}


def list_graph_files(graphs_dir: Path) -> List[Path]:
    """List graph pickle files in deterministic order, filtered to the current stats grid when available."""
    pkl_files = sorted(graphs_dir.glob("graph_*.pkl"))
    allowed_filenames = load_expected_graph_filenames(graphs_dir)
    if allowed_filenames:
        before = len(pkl_files)
        pkl_files = [path for path in pkl_files if path.name in allowed_filenames]
        print(f"Found {len(pkl_files)} graph files in current fine_grid_stats.csv (filtered from {before})")
    else:
        print(f"Found {len(pkl_files)} graph files")
    return pkl_files


def load_cells_minimal(path: Path) -> pd.DataFrame:
    """Load cells file and convert bbox to lon/lat like wheight.py does."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df = df.rename(columns={'cell_id': 'cell'})

    transformer = Transformer.from_crs(CELLS_CRS, "EPSG:4326", always_xy=True)

    if set(['x_min', 'y_min', 'x_max', 'y_max']).issubset(df.columns):
        lon_min, lat_min = transformer.transform(df['x_min'].to_numpy(), df['y_min'].to_numpy())
        lon_max, lat_max = transformer.transform(df['x_max'].to_numpy(), df['y_max'].to_numpy())
        df['lon_min'], df['lat_min'], df['lon_max'], df['lat_max'] = lon_min, lat_min, lon_max, lat_max
    elif set(['lon_min', 'lat_min', 'lon_max', 'lat_max']).issubset(df.columns):
        if df['lon_min'].abs().max() > 360:  # heuristically detect EPSG:3857 meters
            lon_min, lat_min = transformer.transform(df['lon_min'].to_numpy(), df['lat_min'].to_numpy())
            lon_max, lat_max = transformer.transform(df['lon_max'].to_numpy(), df['lat_max'].to_numpy())
            df['lon_min'], df['lat_min'], df['lon_max'], df['lat_max'] = lon_min, lat_min, lon_max, lat_max
    elif set(['min_lon', 'min_lat', 'max_lon', 'max_lat']).issubset(df.columns):
        df = df.rename(columns={'min_lon': 'lon_min', 'min_lat': 'lat_min', 'max_lon': 'lon_max', 'max_lat': 'lat_max'})
    else:
        raise KeyError(f"Missing bounding box columns in {path}; available columns: {list(df.columns)}")

    if 'cent_lon' not in df.columns or 'cent_lat' not in df.columns:
        df['cent_lon'] = 0.5 * (df['lon_min'] + df['lon_max'])
        df['cent_lat'] = 0.5 * (df['lat_min'] + df['lat_max'])

    return df[['cell', 'cent_lon', 'cent_lat', 'lon_min', 'lat_min', 'lon_max', 'lat_max']]

def load_od_minimal(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path).rename(columns={
        'cell_origin': 'origin',
        'cell_destination': 'dest',
        'count': 'flow'
    })
    df['flow'] = pd.to_numeric(df['flow'], errors='coerce').fillna(0)
    df = df[df['flow'] > 0].reset_index(drop=True)
    return df


def analyze_graphs(graph_files: List[Path], dem_file: Path, output_csv: Path, city: str,
                   resume: bool = False, save_segments: bool = False,
                   gc_every: int = 1, horizontal_cost_weight: float = HORIZONTAL_COST_WEIGHT,
                   elevation_source: str = 'dem',
                   data_root: Path = DEFAULT_DATA_ROOT,
                   od_samples: int = OD_SAMPLES, od_seed: int = OD_SEED) -> pd.DataFrame:
    """
    Compute OD-weighted vertical gain, path lengths, and mobility energy for all graphs and save results to CSV.

    Returns:
        DataFrame with columns: filename, variant_type, parameter, total_work, vertical_work, horizontal_work, num_nodes, num_edges
    """
    existing_done = set()
    wrote_header = False
    allowed_filenames = {path.name for path in graph_files}
    new_expected_cols = {
        'filename',
        'total_work',
        'vertical_work',
        'horizontal_work',
        'vertical_gain_on_2d_path_m',
        'path_length_2d_on_2d_path_m',
        'path_length_3d_on_2d_path_m',
        'vertical_gain_on_3d_path_m',
        'path_length_2d_on_3d_path_m',
        'path_length_3d_on_3d_path_m',
        'total_energy_on_2d_path_J',
        'total_energy_on_3d_path_J',
        'method_version',
    }
    
    if output_csv.exists():
        if not resume:
            backup = output_csv.with_suffix('.prev.csv')
            output_csv.replace(backup)
            wrote_header = False
            print(f"Existing CSV moved to {backup} because resume=False")

        else:
            try:
                existing_df = pd.read_csv(output_csv)

                missing = new_expected_cols - set(existing_df.columns)
                if not missing and set(existing_df['method_version'].astype(str)) != {METHOD_VERSION}:
                    missing = {'method_version'}
                if missing:
                    backup = output_csv.with_suffix('.bak.csv')
                    output_csv.replace(backup)
                    print(f"Existing CSV lacked new columns; moved to {backup}")
                    resume = False
                    wrote_header = False
                else:
                    existing_filenames = set(existing_df['filename'].astype(str).tolist())
                    stale_rows = sorted(existing_filenames - allowed_filenames)
                    if stale_rows:
                        backup = output_csv.with_suffix('.stale-grid.bak.csv')
                        output_csv.replace(backup)
                        print(
                            "Existing CSV contains variants outside the current fine_grid_stats grid; "
                            f"moved to {backup}"
                        )
                        resume = False
                        wrote_header = False
                        existing_done = set()
                    else:
                        existing_done = existing_filenames
                        wrote_header = True
                        print(f"\nResume enabled: found {len(existing_done)} results in {output_csv}")

            except Exception as e:
                print(f"Warning: could not read existing CSV {output_csv}: {e}")
                resume = False
                wrote_header = False
                
                
    to_process = [p for p in graph_files if (not resume or p.name not in existing_done)]
    print(f"\nAnalyzing {len(to_process)} graphs (skipped {len(graph_files) - len(to_process)} already done)...")
    
    base_dir = Path(data_root) / city
    cells_dir = base_dir / f"{city}_basic_model/1000_cells"
    cells_file = cells_dir / "cell_coordinates.csv"
    od_w_file = cells_dir / "od_matrix_working_day.csv"
    od_h_file = cells_dir / "od_matrix_holiday.csv"

    print(f"\nLoading cells and OD flows for city '{city}'")
    cells_df = load_cells_minimal(cells_file)
    od_work = load_od_minimal(od_w_file)
    od_hol = load_od_minimal(od_h_file)

    # Sample O/D nodes on the original graph, loaded once. Node ids move rigidly
    # with every transformed variant, so all variants share the same draws
    # (common random numbers for the comparison between configurations).
    original_file = next((p for p in graph_files if 'original' in p.name), None)
    if original_file is None and graph_files:
        original_file = graph_files[0]
    if original_file is None:
        return pd.DataFrame()

    with open(original_file, 'rb') as f:
        G_original = pickle.load(f)
    od_node_samples = sample_od_nodes(G_original, cells_df, od_samples, od_seed)
    del G_original
    gc.collect()

    new_rows = []
    for idx, pkl_file in enumerate(tqdm(to_process, desc="Computing OD-weighted mobility energy"), start=1):
        filename = pkl_file.name
        try:
            with open(pkl_file, 'rb') as f:
                G = pickle.load(f)
        except Exception as e:
            print(f"Error loading {filename}: {e}")
            continue

        variant_type, parameter = parse_filename(filename)
        dem = GeoDEM(dem_file, graph_bounds(G)) if elevation_source == 'dem' else None
        evaluator = ODWorkEvaluator(
            G,
            dem,
            ds=DS,
            keep_segments=save_segments,
            elevation_source=elevation_source,
        )

        per_sample = evaluator.compute_total_lengths_2d_and_3d_dijkstra(
            od_node_samples,
            od_work,
            od_hol,
        )
        # Spread of the total energy across O/D realisations (sampling uncertainty)
        e2d_samples = (M_PHYS_KG * G_PHYS * per_sample["vertical_gain_on_2d_path"]
                       + horizontal_cost_weight * per_sample["path_length_2d_on_2d_path"])
        e3d_samples = (M_PHYS_KG * G_PHYS * per_sample["vertical_gain_on_3d_path"]
                       + horizontal_cost_weight * per_sample["path_length_3d_on_3d_path"])
        ddof = 1 if len(od_node_samples) > 1 else 0
        length_results = {k: float(v.mean()) for k, v in per_sample.items()}

        
        if DEBUG_LENGTHS:
            print("\n[DEBUG] OD-weighted path diagnostics")
            print(
                "  2D-path: L3D/L2D =",
                length_results["path_length_3d_on_2d_path"]
                / length_results["path_length_2d_on_2d_path"]
            )
            print(
                "  3D-path: L3D/L2D =",
                length_results["path_length_3d_on_3d_path"]
                / length_results["path_length_2d_on_3d_path"]
            )

        vertical_gain_2dpath_m = length_results["vertical_gain_on_2d_path"]
        horizontal_length_2d_on_2dpath_m = length_results["path_length_2d_on_2d_path"]
        horizontal_length_3d_on_2dpath_m = length_results["path_length_3d_on_2d_path"]

        vertical_gain_3dpath_m = length_results["vertical_gain_on_3d_path"]
        horizontal_length_2d_on_3dpath_m = length_results["path_length_2d_on_3d_path"]
        horizontal_length_3d_on_3dpath_m = length_results["path_length_3d_on_3d_path"]

        vertical_energy_2dpath_J = M_PHYS_KG * G_PHYS * vertical_gain_2dpath_m
        vertical_energy_3dpath_J = M_PHYS_KG * G_PHYS * vertical_gain_3dpath_m

        horizontal_energy_2d_on_2dpath_J = horizontal_cost_weight * horizontal_length_2d_on_2dpath_m
        horizontal_energy_3d_on_2dpath_J = horizontal_cost_weight * horizontal_length_3d_on_2dpath_m

        horizontal_energy_2d_on_3dpath_J = horizontal_cost_weight * horizontal_length_2d_on_3dpath_m
        horizontal_energy_3d_on_3dpath_J = horizontal_cost_weight * horizontal_length_3d_on_3dpath_m

        total_energy_2dpath_J = vertical_energy_2dpath_J + horizontal_energy_2d_on_2dpath_J
        total_energy_3dpath_J = vertical_energy_3dpath_J + horizontal_energy_3d_on_3dpath_J

        row = {
            "filename": filename,
            "variant_type": variant_type,
            "parameter": parameter,

            # Legacy/backward-compatible columns
            "total_work": total_energy_2dpath_J,
            "vertical_work": vertical_gain_2dpath_m,
            "horizontal_work": horizontal_length_2d_on_2dpath_m,

            # Explicit aliases
            "vertical_gain_m": vertical_gain_2dpath_m,
            "horizontal_length_2d_m": horizontal_length_2d_on_2dpath_m,
            "total_energy_J": total_energy_2dpath_J,

            # Dijkstra computed on 2D edge lengths
            "vertical_gain_on_2d_path_m": vertical_gain_2dpath_m,
            "path_length_2d_on_2d_path_m": horizontal_length_2d_on_2dpath_m,
            "path_length_3d_on_2d_path_m": horizontal_length_3d_on_2dpath_m,
            "vertical_energy_on_2d_path_J": vertical_energy_2dpath_J,
            "horizontal_energy_2d_on_2d_path_J": horizontal_energy_2d_on_2dpath_J,
            "horizontal_energy_3d_on_2d_path_J": horizontal_energy_3d_on_2dpath_J,
            "total_energy_on_2d_path_J": total_energy_2dpath_J,

            # Dijkstra computed on 3D edge lengths
            "vertical_gain_on_3d_path_m": vertical_gain_3dpath_m,
            "path_length_2d_on_3d_path_m": horizontal_length_2d_on_3dpath_m,
            "path_length_3d_on_3d_path_m": horizontal_length_3d_on_3dpath_m,
            "vertical_energy_on_3d_path_J": vertical_energy_3dpath_J,
            "horizontal_energy_2d_on_3d_path_J": horizontal_energy_2d_on_3dpath_J,
            "horizontal_energy_3d_on_3d_path_J": horizontal_energy_3d_on_3dpath_J,
            "total_energy_on_3d_path_J": total_energy_3dpath_J,

            # Short aliases
            "total_energy_2d_J": total_energy_2dpath_J,
            "total_energy_3d_J": total_energy_3dpath_J,

            # O/D sampling: mean over realisations above, spread here
            "total_energy_on_2d_path_J_sd": float(e2d_samples.std(ddof=ddof)),
            "total_energy_on_3d_path_J_sd": float(e3d_samples.std(ddof=ddof)),
            "od_samples": len(od_node_samples),
            "od_seed": od_seed,

            # Model parameters (needed to re-weight the components a posteriori)
            "mass_kg": M_PHYS_KG,
            "horizontal_cost_weight_J_per_m": horizontal_cost_weight,
            "elevation_source": elevation_source,
            "method_version": METHOD_VERSION,

            # Graph metadata
            "num_nodes": G.number_of_nodes(),
            "num_edges": G.number_of_edges(),
        }
        new_rows.append(row)
        print(
            f"  {filename}: "
            f"VGAIN_2D={vertical_gain_2dpath_m:,.0f} m, "
            f"L2D_2D={horizontal_length_2d_on_2dpath_m:,.0f} m, "
            f"L3D_2D={horizontal_length_3d_on_2dpath_m:,.0f} m, "
            f"E_2D={total_energy_2dpath_J:,.0f} J, "
            f"VGAIN_3D={vertical_gain_3dpath_m:,.0f} m, "
            f"L2D_3D={horizontal_length_2d_on_3dpath_m:,.0f} m, "
            f"L3D_3D={horizontal_length_3d_on_3dpath_m:,.0f} m, "
            f"E_3D={total_energy_3dpath_J:,.0f} J"
        )

        if save_segments:
            variant_name = filename.replace('graph_', '').replace('.pkl', '')
            seg_work_csv = output_csv.parent / f'arc_work_segments_{variant_name}.csv'
            write_segment_work_csv(evaluator, seg_work_csv)
            print(f"    Segment work saved → {seg_work_csv.name}")

        try:
            pd.DataFrame([row]).to_csv(output_csv, mode='a', header=not wrote_header, index=False)
            wrote_header = True
        except Exception as e:
            print(f"Warning: failed to append to {output_csv}: {e}")

        # Explicit memory cleanup between variants (important for large city graphs).
        del evaluator
        del dem
        del G
        if idx % max(1, int(gc_every)) == 0:
            gc.collect()
    
    try:
        merged_df = pd.read_csv(output_csv)
        if 'filename' in merged_df.columns:
            merged_df = merged_df.drop_duplicates(subset=['filename'], keep='last')
        for col in ['parameter', 'total_work', 'num_nodes', 'num_edges']:
            if col in merged_df.columns:
                merged_df[col] = pd.to_numeric(merged_df[col], errors='coerce')
        for col in ['vertical_work', 'horizontal_work']:
            if col in merged_df.columns:
                merged_df[col] = pd.to_numeric(merged_df[col], errors='coerce')
        # New 2D/3D columns
        for col in [
            'vertical_gain_on_2d_path_m',
            'path_length_2d_on_2d_path_m',
            'path_length_3d_on_2d_path_m',
            'vertical_gain_on_3d_path_m',
            'path_length_2d_on_3d_path_m',
            'path_length_3d_on_3d_path_m',
            'total_energy_on_2d_path_J',
            'total_energy_on_3d_path_J',
        ]:
            if col in merged_df.columns:
                merged_df[col] = pd.to_numeric(merged_df[col], errors='coerce')
        return merged_df
    except Exception:
        df = pd.DataFrame(new_rows)
        return df


def plot_work_vs_parameter(df: pd.DataFrame, output_dir: Path):
    """
    Create scatter plots showing gravitational work vs transformation parameter.
    
    Expected: parabola with minimum at original configuration.
    Note: total_work is a composite metric: vertical_work + lambda * horizontal_work.
    """
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (14, 10)
    
    df_rotation = df[df['variant_type'] == 'rotation'].copy()
    df_original = df[df['variant_type'] == 'original'].copy()
    df_scale_ns = df[df['variant_type'] == 'scale_ns'].copy()
    df_scale_ew = df[df['variant_type'] == 'scale_ew'].copy()

    translation_types = [vt for vt in df['variant_type'].unique() if vt.startswith('translation_')]

    # Separate translations by direction based on actual convention:
    # 0°=East, 90°=North, 180°=West, 270°=South
    df_trans_ns = []  # North-South: angles close to 90° and 270°
    df_trans_we = []  # West-East: angles close to 0° and 180°
    
    for trans_type in translation_types:
        angle = int(trans_type.split('_')[1])
        df_trans = df[df['variant_type'] == trans_type].copy()
        
        # North-South: 90° ±45° (45-135°) and 270° ±45° (225-315°)
        if (45 <= angle <= 135) or (225 <= angle <= 315):
            df_trans_ns.append(df_trans)
        # West-East: 0° ±45° (315-45°) and 180° ±45° (135-225°)
        else:
            df_trans_we.append(df_trans)
    
    df_trans_ns = pd.concat(df_trans_ns, ignore_index=True) if df_trans_ns else pd.DataFrame()
    df_trans_we = pd.concat(df_trans_we, ignore_index=True) if df_trans_we else pd.DataFrame()
    
    fig, axes = plt.subplots(1, 5, figsize=(30, 6))
    
    # 1. Rotation plot
    ax = axes[0]
    if len(df_rotation) > 0:
        ax.scatter(df_rotation['parameter'], df_rotation['total_energy_on_3d_path_J'], 
                  s=100, alpha=0.7, c='steelblue', edgecolors='black', linewidth=1.5)
        
        if len(df_original) > 0:
            ax.scatter([0], df_original['total_energy_on_3d_path_J'].values, 
                      s=200, alpha=0.9, c='red', marker='*', 
                      edgecolors='darkred', linewidth=2, 
                      label='Original', zorder=10)
        
        # Fit parabola only if R² > 0.95
        if len(df_rotation) >= 3 and 1==0:  # Disabled for rotations
            coeffs = np.polyfit(df_rotation['parameter'], df_rotation['total_energy_on_3d_path_J'], 2)
            x_fit = np.linspace(df_rotation['parameter'].min(), 
                               df_rotation['parameter'].max(), 100)
            y_fit = np.polyval(coeffs, x_fit)
            
            y_mean = df_rotation['total_energy_on_3d_path_J'].mean()
            ss_tot = np.sum((df_rotation['total_energy_on_3d_path_J'] - y_mean)**2)
            ss_res = np.sum((df_rotation['total_energy_on_3d_path_J'] - np.polyval(coeffs, df_rotation['parameter']))**2)
            r2 = 1 - (ss_res / ss_tot)
            
            if r2 > 0.95:
                ax.plot(x_fit, y_fit, 'r--', linewidth=2, alpha=0.6, 
                       label=f'Parabolic fit (R²={r2:.3f})')
                
                vertex_x = -coeffs[1] / (2 * coeffs[0])
                ax.axvline(vertex_x, color='green', linestyle=':', linewidth=1.5, 
                          label=f'Vertex: {vertex_x:.1f}°')
    
    ax.set_xlabel('Rotation Angle (degrees)', fontsize=12, fontweight='bold')
    ax.set_ylabel(r'$W_{TOT}$', fontsize=12, fontweight='bold')
    # ax.set_title('Gravitational Work vs Rotation', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. Translation North-South plot
    ax = axes[1]
    if len(df_trans_ns) > 0:
        for trans_type in df_trans_ns['variant_type'].unique():
            angle = int(trans_type.split('_')[1])
            df_subset = df_trans_ns[df_trans_ns['variant_type'] == trans_type]
            
            # Plot South (270°) on left (negative x) and North (90°) on right (positive x)
            if 225 <= angle <= 315:  # South direction (270°)
                ax.scatter(-df_subset['parameter'], df_subset['total_energy_on_3d_path_J'], 
                          s=100, alpha=0.7, edgecolors='black', linewidth=1.5,
                          label=f'South ({angle}°)')
            else:  # North direction (90°)
                ax.scatter(df_subset['parameter'], df_subset['total_energy_on_3d_path_J'], 
                          s=100, alpha=0.7, edgecolors='black', linewidth=1.5,
                          label=f'North ({angle}°)')
    
    if len(df_original) > 0:
        ax.scatter([0], df_original['total_energy_on_3d_path_J'].values, 
                  s=200, alpha=0.9, c='red', marker='*', 
                  edgecolors='darkred', linewidth=2, 
                  label='Original', zorder=10)
    
    ax.set_xlabel('Translation Distance (meters)', fontsize=12, fontweight='bold')
    ax.set_ylabel(r'$W_{TOT}$', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Translation West-East plot
    ax = axes[2]
    if len(df_trans_we) > 0:
        for trans_type in df_trans_we['variant_type'].unique():
            angle = int(trans_type.split('_')[1])
            df_subset = df_trans_we[df_trans_we['variant_type'] == trans_type]
            
            # Plot West (180°) on left (negative x) and East (0°) on right (positive x)
            if 135 <= angle <= 225:  # West direction (180°)
                ax.scatter(-df_subset['parameter'], df_subset['total_energy_on_3d_path_J'], 
                          s=100, alpha=0.7, edgecolors='black', linewidth=1.5,
                          label=f'West ({angle}°)')
            else:  # East direction (0°)
                ax.scatter(df_subset['parameter'], df_subset['total_energy_on_3d_path_J'], 
                          s=100, alpha=0.7, edgecolors='black', linewidth=1.5,
                          label=f'East ({angle}°)')
    
    if len(df_original) > 0:
        ax.scatter([0], df_original['total_energy_on_3d_path_J'].values, 
                  s=200, alpha=0.9, c='red', marker='*', 
                  edgecolors='darkred', linewidth=2, 
                  label='Original', zorder=10)
    
    ax.set_xlabel('Translation Distance (meters)', fontsize=12, fontweight='bold')
    ax.set_ylabel(r'$W_{TOT}$', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 4. Scale North-South plot
    ax = axes[3]
    if len(df_scale_ns) > 0:
        ax.scatter(df_scale_ns['parameter'], df_scale_ns['total_energy_on_3d_path_J'],
                   s=100, alpha=0.7, c='#2ca02c', edgecolors='black', linewidth=1.5,
                   label='Scale NS')
    if len(df_original) > 0:
        ax.scatter([1.0], df_original['total_energy_on_3d_path_J'].values,
                   s=200, alpha=0.9, c='red', marker='*',
                   edgecolors='darkred', linewidth=2,
                   label='Original', zorder=10)
    ax.set_xlabel('NS Scale Factor', fontsize=12, fontweight='bold')
    ax.set_ylabel(r'$W_{TOT}$', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 5. Scale East-West plot
    ax = axes[4]
    if len(df_scale_ew) > 0:
        ax.scatter(df_scale_ew['parameter'], df_scale_ew['total_energy_on_3d_path_J'],
                   s=100, alpha=0.7, c='#ff7f0e', edgecolors='black', linewidth=1.5,
                   label='Scale EW')
    if len(df_original) > 0:
        ax.scatter([1.0], df_original['total_energy_on_3d_path_J'].values,
                   s=200, alpha=0.9, c='red', marker='*',
                   edgecolors='darkred', linewidth=2,
                   label='Original', zorder=10)
    ax.set_xlabel('EW Scale Factor', fontsize=12, fontweight='bold')
    ax.set_ylabel(r'$W_{TOT}$', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_file = output_dir / "fine_grid_gravitational_work.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved: {output_file}")

    output_file_pdf = output_dir / "fine_grid_gravitational_work.pdf"
    plt.savefig(output_file_pdf, dpi=300, bbox_inches='tight')
    print(f"Plot saved: {output_file_pdf}")


def print_summary(df: pd.DataFrame):
    """Print summary statistics."""
    print("\nMOBILITY ENERGY SUMMARY")

    df_orig = df[df['variant_type'] == 'original']
    if len(df_orig) > 0:
        orig_work = df_orig['total_energy_on_3d_path_J'].values[0]
        print(f"\nOriginal total energy (vertical + horizontal weighted): {orig_work:,.0f}")

    if {'vertical_energy_on_3d_path_J', 'horizontal_energy_3d_on_3d_path_J'}.issubset(df.columns):
        print("\nComponent columns available: vertical_energy_on_3d_path_J, horizontal_energy_3d_on_3d_path_J")
        if len(df_orig) > 0:
            print(f"Original vertical_energy_on_3d_path_J: {df_orig['vertical_energy_on_3d_path_J'].values[0]:,.0f}")
            print(f"Original horizontal_energy_3d_on_3d_path_J: {df_orig['horizontal_energy_3d_on_3d_path_J'].values[0]:,.0f}")
    
    for variant_type in df['variant_type'].unique():
        if variant_type == 'original':
            continue
        
        df_var = df[df['variant_type'] == variant_type]
        print(f"\n{variant_type}:")
        print(f"  Count: {len(df_var)}")
        print(f"  Min energy: {df_var['total_energy_on_3d_path_J'].min():,.0f} J at {df_var.loc[df_var['total_energy_on_3d_path_J'].idxmin(), 'parameter']}")
        print(f"  Max energy: {df_var['total_energy_on_3d_path_J'].max():,.0f} J at {df_var.loc[df_var['total_energy_on_3d_path_J'].idxmax(), 'parameter']}")
        print(f"  Mean energy: {df_var['total_energy_on_3d_path_J'].mean():,.0f} J")
        
        if len(df_orig) > 0:
            pct_change = ((df_var['total_energy_on_3d_path_J'] - orig_work) / orig_work * 100)
            print(f"  Change from original: {pct_change.min():.1f}% to {pct_change.max():.1f}%")

    if {'vertical_energy_on_3d_path_J', 'horizontal_energy_3d_on_3d_path_J'}.issubset(df.columns):
        print("\nComponent means by variant:")
        for variant_type in df['variant_type'].unique():
            if variant_type == 'original':
                continue
            df_var = df[df['variant_type'] == variant_type]
            print(f"  {variant_type}: mean vertical={df_var['vertical_energy_on_3d_path_J'].mean():,.0f}, mean horizontal={df_var['horizontal_energy_3d_on_3d_path_J'].mean():,.0f}")


def city_dem_file(base_dir: Path, city: str) -> Path:
    """SRTM DEM of a city as used by step 2 (dem/ first, then land/)."""
    dem_file = base_dir / "dem" / f"{city}_dem.tif"
    if not dem_file.exists():
        alt_dem = base_dir / "land" / f"{city}_dem.tif"
        if alt_dem.exists():
            return alt_dem
        print(f"Warning: DEM file not found at {dem_file} or {alt_dem}")
    return dem_file


def export_segment_work(city: str, out_dir: Path, data_root: Path = DEFAULT_DATA_ROOT,
                        grid_dir: str = "graphs_fine_grid", variant: str = "original",
                        dem_file: Path = None,
                        horizontal_cost_weight: float = HORIZONTAL_COST_WEIGHT,
                        elevation_source: str = 'dem',
                        od_samples: int = OD_SAMPLES, od_seed: int = OD_SEED) -> Dict:
    """Per-arc flow-weighted altitudinal work of one configuration, without touching the step-2 table.

    Same inputs and the same steps as analyze_graphs: O/D draws on graph_original.pkl with the same seed,
    DEM profiles every DS m, 2D and 3D shortest paths, mean over the O/D realisations. Writes
    <out_dir>/arc_work_segments_<variant>.csv (see write_segment_work_csv) and
    <out_dir>/segment_work_check_<variant>.json, which compares the sum over the arcs with the city
    totals recomputed here and with the row of the step-2 table (fine_grid_gravitational_work.csv).
    """
    import json

    base_dir = Path(data_root) / city
    graphs_dir = base_dir / grid_dir
    dem_file = Path(dem_file) if dem_file is not None else city_dem_file(base_dir, city)
    graph_files = list_graph_files(graphs_dir)
    original_file = next((p for p in graph_files if 'original' in p.name), None) or graph_files[0]
    target_file = graphs_dir / f"graph_{variant}.pkl"

    cells_dir = base_dir / f"{city}_basic_model/1000_cells"
    cells_df = load_cells_minimal(cells_dir / "cell_coordinates.csv")
    od_work = load_od_minimal(cells_dir / "od_matrix_working_day.csv")
    od_hol = load_od_minimal(cells_dir / "od_matrix_holiday.csv")
    with open(original_file, 'rb') as f:
        G_original = pickle.load(f)
    od_node_samples = sample_od_nodes(G_original, cells_df, od_samples, od_seed)
    del G_original
    with open(target_file, 'rb') as f:
        G = pickle.load(f)

    dem = GeoDEM(dem_file, graph_bounds(G)) if elevation_source == 'dem' else None
    evaluator = ODWorkEvaluator(G, dem, ds=DS, keep_segments=True, elevation_source=elevation_source)
    per_sample = evaluator.compute_total_lengths_2d_and_3d_dijkstra(od_node_samples, od_work, od_hol)
    totals = {k: float(v.mean()) for k, v in per_sample.items()}

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seg = write_segment_work_csv(evaluator, out_dir / f"arc_work_segments_{variant}.csv")

    check = {
        "city": city, "variant": variant, "graph_file": str(target_file.relative_to(ROOT)),
        "dem_file": str(dem_file.relative_to(ROOT)), "method_version": METHOD_VERSION,
        "od_samples": od_samples, "od_seed": od_seed, "ds_m": DS, "mass_kg": M_PHYS_KG,
        "n_arcs": int(len(seg)), "n_graph_edges": int(G.number_of_edges()),
        "n_arcs_with_flow_3d": int((seg.flow_on_3d_path > 0).sum()),
    }
    for path in ("2d", "3d"):
        arc_sum_m = float((seg.vertical_gain_m * seg[f"flow_on_{path}_path"]).sum())
        check[f"sum_arcs_vertical_gain_on_{path}_path_m"] = arc_sum_m
        check[f"recomputed_vertical_gain_on_{path}_path_m"] = totals[f"vertical_gain_on_{path}_path"]
        check[f"sum_arcs_altitudinal_work_on_{path}_path_J"] = float(seg[f"altitudinal_work_on_{path}_path_J"].sum())
    table = graphs_dir / "fine_grid_gravitational_work.csv"
    if table.exists():
        tab = pd.read_csv(table)
        row = tab[tab["filename"] == target_file.name]
        if len(row):
            row = row.iloc[-1]
            check["step2_table"] = str(table.relative_to(ROOT))
            check["step2_method_version"] = str(row.get("method_version"))
            for path in ("2d", "3d"):
                ref = float(row[f"vertical_gain_on_{path}_path_m"])
                check[f"step2_vertical_gain_on_{path}_path_m"] = ref
                check[f"rel_diff_sum_arcs_vs_step2_{path}"] = (
                    check[f"sum_arcs_vertical_gain_on_{path}_path_m"] - ref) / ref
            check["step2_vertical_energy_on_3d_path_J"] = float(row["vertical_energy_on_3d_path_J"])
    (out_dir / f"segment_work_check_{variant}.json").write_text(json.dumps(check, indent=2))
    print(json.dumps(check, indent=2))
    return check


def main(cities: List[str], resume: bool = False, save_segments: bool = False, low_memory: bool = False,
         horizontal_cost_weight: float = HORIZONTAL_COST_WEIGHT,
         elevation_source: str = 'dem',
         data_root: Path = DEFAULT_DATA_ROOT,
         polygon_source: str = 'fua',
         od_samples: int = OD_SAMPLES,
         od_seed: int = OD_SEED,
         dem_file: Path = None):
    """Main execution for one or multiple cities (dem_file overrides the SRTM DEM; single city only)."""
    if not cities:
        print("Error: No cities specified")
        sys.exit(1)

    # Directory suffix matches the one used by dem_extractor_fine_grid.py
    _sfx = "" if polygon_source == "fua" else f"_{polygon_source}"

    for city in cities:
        print(f"\nFINE GRID MOBILITY ENERGY ANALYSIS: {city.upper()}  (source={polygon_source})")

        base_dir = Path(data_root) / city
        graphs_dir = base_dir / f"graphs_fine_grid{_sfx}"
        output_dir = base_dir / f"graphs_fine_grid{_sfx}"
        city_dem = Path(dem_file) if dem_file is not None else city_dem_file(base_dir, city)
        print(f"DEM: {city_dem}")

        if not graphs_dir.exists():
            print(f"Error: Graphs directory not found: {graphs_dir}")
            continue
        
        print(f"\nGraphs directory: {graphs_dir}")
        print(f"Output directory: {output_dir}")
        
        # List graph files and stream them one by one to keep RAM bounded.
        graph_files = list_graph_files(graphs_dir)
        
        if len(graph_files) == 0:
            print(f"No graphs found for {city}")
            continue
        
        output_csv = output_dir / "fine_grid_gravitational_work.csv"
        
        df = analyze_graphs(
            graph_files,
            city_dem,
            output_csv=output_csv,
            city=city,
            resume=resume,
            save_segments=save_segments,
            gc_every=1 if low_memory else 5,
            horizontal_cost_weight=horizontal_cost_weight,
            elevation_source=elevation_source,
            data_root=data_root,
            od_samples=od_samples,
            od_seed=od_seed,
        )

        if 'filename' in df.columns:
            df = df.drop_duplicates(subset=['filename'], keep='last')
        print(f"\nResults up to date: {output_csv}")

        print_summary(df)

        plot_work_vs_parameter(df, output_dir)

        print("Completed for " + city)

    print("\nALL ANALYSES COMPLETE")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compute gravitational work for fine-grid graph variants')
    parser.add_argument('--city', type=str, default=None, help='Single city name (for backward compatibility)')
    parser.add_argument('--cities', type=str, nargs='+', default=None, help='Multiple city names to process')
    parser.add_argument('--resume', action='store_true', help='Skip already computed graphs and append new results')
    parser.add_argument('--save-segments', action='store_true',
                        help='Also export the per-arc flow-weighted altitudinal work of each graph '
                             '(arc_work_segments_<variant>.csv next to the step-2 table)')
    parser.add_argument('--dem-file', type=Path, default=None,
                        help='DEM to sample instead of <city>/dem/<city>_dem.tif (e.g. the USGS 3DEP DEM of '
                             'Chicago and Dallas); single city only')
    parser.add_argument('--segments-only', action='store_true',
                        help='Only export the per-arc work of one configuration (--variant) to --segments-dir, '
                             'check it against the step-2 table and exit; the step-2 table is not modified')
    parser.add_argument('--variant', type=str, default='original', help='configuration for --segments-only')
    parser.add_argument('--segments-dir', type=Path, default=ROOT / 'output' / 'segment_work_v2',
                        help='output root for --segments-only (one folder per city)')
    parser.add_argument('--low-memory', action='store_true',
                        help='Force extra memory cleanup between graphs')
    parser.add_argument('--horizontal-cost-weight', type=float, default=HORIZONTAL_COST_WEIGHT,
                        help=f'Weight for horizontal travel cost in the composite score (default: lambda_mean={HORIZONTAL_COST_WEIGHT:.1f} J/m)')
    parser.add_argument('--elevation-source', choices=['node', 'dem'], default='dem',
                        help='Elevation along each edge: dem (bilinear DEM sample every DS m, default) '
                             'or node (legacy: linear between step-1 node elevations)')
    parser.add_argument('--od-samples', type=int, default=OD_SAMPLES,
                        help=f'Number of O/D point realisations per cell (default: {OD_SAMPLES})')
    parser.add_argument('--od-seed', type=int, default=OD_SEED,
                        help=f'Seed for the O/D point sampling (default: {OD_SEED})')
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT,
                        help=f'Root directory containing the city folders (default: {DEFAULT_DATA_ROOT})')
    parser.add_argument('--polygon-source', type=str, choices=['fua', 'osm'], default='fua',
                        help='Must match the --polygon-source used in step-1: '
                             '"fua" reads from graphs_fine_grid/, "osm" reads from graphs_fine_grid_osm/')
    cli_args = parser.parse_args()

    # Support both --city (single) and --cities (multiple) for compatibility
    cities_to_process = cli_args.cities if cli_args.cities else ([cli_args.city] if cli_args.city else ["santiago"])
    if cli_args.dem_file is not None and len(cities_to_process) != 1:
        parser.error("--dem-file needs a single city")
    if cli_args.segments_only:
        _sfx = "" if cli_args.polygon_source == "fua" else f"_{cli_args.polygon_source}"
        for c in cities_to_process:
            export_segment_work(c, cli_args.segments_dir / c, data_root=cli_args.data_root,
                                grid_dir=f"graphs_fine_grid{_sfx}", variant=cli_args.variant,
                                horizontal_cost_weight=cli_args.horizontal_cost_weight,
                                elevation_source=cli_args.elevation_source,
                                od_samples=cli_args.od_samples, od_seed=cli_args.od_seed)
        sys.exit(0)
    main(
        cities=cities_to_process,
        resume=cli_args.resume,
        save_segments=cli_args.save_segments,
        low_memory=cli_args.low_memory,
        horizontal_cost_weight=cli_args.horizontal_cost_weight,
        elevation_source=cli_args.elevation_source,
        data_root=cli_args.data_root,
        polygon_source=cli_args.polygon_source,
        od_samples=cli_args.od_samples,
        od_seed=cli_args.od_seed,
        dem_file=cli_args.dem_file,
    )
