"""Per-arc export of the flow-weighted altitudinal work (Fig. 3) is consistent with the city totals."""

import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fine_grid_gravitational_work import G_PHYS, M_PHYS_KG, ODWorkEvaluator, write_segment_work_csv  # noqa: E402


def _hilly_grid(n=5, step_deg=0.01, lon0=2.0, lat0=41.4, seed=0):
    """Directed grid with random node elevations (elevation_source='node', no DEM needed)."""
    rng = np.random.default_rng(seed)
    G = nx.MultiDiGraph()
    for i in range(n):
        for j in range(n):
            G.add_node(i * n + j, x=lon0 + i * step_deg, y=lat0 + j * step_deg, z=float(rng.uniform(0, 80)))
    for i in range(n):
        for j in range(n):
            for di, dj in ((1, 0), (0, 1)):
                if i + di < n and j + dj < n:
                    u, v = i * n + j, (i + di) * n + (j + dj)
                    for a, b in ((u, v), (v, u)):
                        G.add_edge(a, b, geometry=LineString([(G.nodes[a]["x"], G.nodes[a]["y"]),
                                                              (G.nodes[b]["x"], G.nodes[b]["y"])]))
    return G


def _od(n_nodes, seed=1):
    rng = np.random.default_rng(seed)
    cells = range(6)
    samples = [({c: int(rng.integers(n_nodes)) for c in cells}, {c: int(rng.integers(n_nodes)) for c in cells})
               for _ in range(3)]
    od_w = pd.DataFrame([(o, d, float(rng.integers(1, 20))) for o in cells for d in cells if o != d],
                        columns=["origin", "dest", "flow"])
    od_h = od_w.assign(flow=od_w.flow * 0.5)
    return samples, od_w, od_h


def test_arc_work_sums_to_city_total(tmp_path):
    G = _hilly_grid()
    samples, od_w, od_h = _od(G.number_of_nodes())
    ev = ODWorkEvaluator(G, None, keep_segments=True, elevation_source="node")
    tot = ev.compute_total_lengths_2d_and_3d_dijkstra(samples, od_w, od_h)
    seg = write_segment_work_csv(ev, tmp_path / "seg.csv")

    assert len(seg) == G.number_of_edges()   # one row per directed arc
    for p in ("2d", "3d"):
        assert (seg.vertical_gain_m * seg[f"flow_on_{p}_path"]).sum() == pytest.approx(
            tot[f"vertical_gain_on_{p}_path"].mean(), rel=1e-12)
        assert seg[f"altitudinal_work_on_{p}_path_J"].sum() == pytest.approx(
            M_PHYS_KG * G_PHYS * tot[f"vertical_gain_on_{p}_path"].mean(), rel=1e-12)
        # the flow on the arcs also reproduces the flow-weighted path length
        assert (seg.length_2d_m * seg[f"flow_on_{p}_path"]).sum() == pytest.approx(
            tot[f"path_length_2d_on_{p}_path"].mean(), rel=1e-12)
    assert np.allclose(pd.read_csv(tmp_path / "seg.csv")[["flow_on_3d_path"]].to_numpy(),
                       seg[["flow_on_3d_path"]].to_numpy())


def test_single_trip_flow_on_its_path():
    """One trip of flow 7 along a straight row: every arc of the path carries 7, the others 0."""
    G = _hilly_grid(n=3)
    samples = [({0: 0}, {1: 6})]            # node 0 -> node 6 (two arcs along x)
    od = pd.DataFrame([(0, 1, 7.0)], columns=["origin", "dest", "flow"])
    ev = ODWorkEvaluator(G, None, keep_segments=True, elevation_source="node")
    ev.compute_total_lengths_2d_and_3d_dijkstra(samples, od, od.iloc[0:0])
    nid = ev.node2id
    path = {(nid[0], nid[3]), (nid[3], nid[6])}
    for key, f in ev.arc_flow_on_2d_path.items():
        assert f == (7.0 if key in path else 0.0)
    assert set(ev.arc_flow_on_2d_path) == path


def test_keep_segments_does_not_change_totals():
    G = _hilly_grid()
    samples, od_w, od_h = _od(G.number_of_nodes())
    a = ODWorkEvaluator(G, None, keep_segments=False, elevation_source="node")
    b = ODWorkEvaluator(G, None, keep_segments=True, elevation_source="node")
    ta = a.compute_total_lengths_2d_and_3d_dijkstra(samples, od_w, od_h)
    tb = b.compute_total_lengths_2d_and_3d_dijkstra(samples, od_w, od_h)
    for k in ta:
        assert np.array_equal(ta[k], tb[k])
    with pytest.raises(ValueError):
        write_segment_work_csv(a, Path("unused.csv"))
