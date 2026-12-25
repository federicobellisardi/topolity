# Reproducing the results of the paper

This file lists, for every result of the paper, the script that produces it, its inputs and its outputs.
All paths are relative to the repository root. Figure outputs are written to `paper_v2/` (the manuscript
folder, not distributed with the code) or to `output/`.

All results come from the pipeline in this repository (`METHOD_VERSION = "2"` in
`pipeline_production/fine_grid_gravitational_work.py`), for the 56 cities of the study.

## 1. Environment

The environment is locked: `requirements-lock.txt` pins every package imported by the analysis code and
all its dependencies to the versions used for the results; `environment.yml` adds Python 3.13.2 from
conda-forge.

```bash
conda env create -f environment.yml
conda activate topolity
export PYTHONNOUSERSITE=1                 # ignore packages installed with pip --user
export OMP_NUM_THREADS=2                  # the scripts use numpy/scipy threads
```

Tests (about 10 s):

```bash
python -m pytest -q python/tests
(cd pipeline_production && python -m pytest -q tests)
```

All tests except `python/tests/test_paper_classification.py` run on synthetic inputs and need no data. That
module recomputes the classification of the 56 cities from their step-2 result tables with the rules of
`python/study_config.py` and checks it against Supplementary Table 1 (26 / 4 / 26 cities). The result tables
are derived from the restricted OD flows (Section 2); without them the module is reported as skipped.

## 2. Data

1. **Public**: code (this repository), OpenStreetMap networks, SRTM and USGS 3DEP elevation models, WorldPop
   population, GHSL FUA boundaries, transit routes and parameters, open OD data of the Spanish Ministry of
   Transport (MITMA).
2. **Restricted**: the geolocated records from which the OD flows were built, obtained under a data-sharing
   agreement. They cannot be shared.
3. **Available from the authors on request**: the aggregated 1 km OD matrices and the result tables.
4. **Reproducible from public data alone**: the transport-mode test of Supplementary Note 9 with the MITMA OD
   flows (Section 5) and the unit tests.

Inputs are stored under `data/` at the repository root and are not version-controlled (a symbolic link is
fine).

| Input | Location | Origin | Shareable |
|---|---|---|---|
| Street networks | downloaded by step 1 | OpenStreetMap (ODbL) | yes |
| DEM | `data/data_processed/<city>/dem/<city>_dem.tif` | SRTM | yes |
| Population | `data/worldpop/raw/2020/` | WorldPop 2020 | yes |
| FUA boundaries, city boxes | `data/metropolis.json`, FUA layer | GHSL / repository | yes |
| OD flows (1 km cells) | `data/data_processed/<city>/<city>_basic_model/1000_cells/` | geolocated records | **no** (aggregated matrices on request) |
| Barcelona working-day OD (gravity fit) | `multi_city_settlement.city_paths("barcelone")["od_working"]` | same | **no** |
| Transit networks | `data/data_processed/<city>/transit/osm_rail_routes_v2.json`, `osm_bus_routes.json` | OpenStreetMap route relations | yes |
| Transit parameters | `python/config/{barcelona,madrid}_multimodal_params.json` | operator reports, cited in the files | yes |

## 3. Pipeline: steps 1 and 2 (all cities, cluster)

The Slurm scripts in `pipeline_production/` read the Python interpreter (`PY`) and the submission helper
(`RUNLOG`) from `pipeline_production/local.env` (copy `local.env.example`). `DRY_RUN=1` (default) prints
the commands.

| Step | Script | Output per city |
|---|---|---|
| 1. Graphs and transformed embeddings (DEM sampled every 10 m) | `pipeline_production/dem_extractor_fine_grid.py` | `data/data_processed/<city>/graphs_fine_grid/graph_*.pkl` |
| 2. OD-weighted work on 3-D shortest paths (K = 5 seeded OD draws) | `pipeline_production/fine_grid_gravitational_work.py` | `.../graphs_fine_grid/fine_grid_gravitational_work.csv` |
| 2b. Per-segment values of the observed configuration (Fig. 3) | `fine_grid_gravitational_work.py --segments-only --cities <cities>` | `output/segment_work_v2/<city>/` |
| All cities, FUA (steps 1 and 2) | `pipeline_production/submit_rerun_v2.sh` | as above |
| All cities, OSM municipality boundary (SI Note 6) | `pipeline_production/submit_rerun_osm_v2.sh` | `.../graphs_fine_grid_osm/` |

Single city, e.g.:

```bash
python pipeline_production/dem_extractor_fine_grid.py --city santiago --step-meters 250 --num-points 10 \
    --rotation-angles -40 -30 -20 -15 -10 -5 -1 1 5 10 15 20 30 40 --use-fua --land-check full --resume
python pipeline_production/fine_grid_gravitational_work.py --city santiago --resume
```

## 4. All-city analyses (read the step-2 tables; minutes)

Study-wide rules (excluded cities, minimum translation, tie rule, elevation model per city) are defined in
`python/study_config.py`. Chicago and Dallas use the USGS 3DEP bare-earth DEM.

| Result | Command | Output |
|---|---|---|
| City classification (Supplementary Table 1), robustness to the vehicle ratio r | `python python/vehicle_ratio_sweep.py` | `output/vehicle_ratio_sweep/graphs_fine_grid/` |
| Classification with the OSM municipality boundary (SI Note 6) | `python python/vehicle_ratio_sweep.py --grid-dir graphs_fine_grid_osm --exclude tokyo` | `output/vehicle_ratio_sweep/graphs_fine_grid_osm/` |
| Regenerative braking, net rise Z_c | `python python/net_rise.py` | `output/net_rise/graphs_fine_grid/` |
| Constrained cities (Supplementary Table 2) | `python python/constrained_audit.py --all` | `output/tables/constrained_audit_*.csv` |
| USGS 3DEP DEM for Chicago and Dallas | `python python/dem_3dep.py --city <city>` | `data/data_processed/<city>/dem/<city>_dem_3dep13.tif` |
| Step 2 with 3DEP (cluster; then `--merge`) | `CITY=<city> bash pipeline_production/submit_step2_alt_dem.sh` | `output/step2_alt_dem/<city>/3dep13/` |
| Fig. 2 | `python python/fig2_main.py` | `paper_v2/images/fig2.*` |
| Fig. 3 (after step 2b for barcelone, rome, madrid, boston, santiago) | `python python/fig3_main.py` | `paper_v2/images/fig3_regenerated.*` |
| Fig. 4 | `python python/fig4_main.py` | `paper_v2/images/fig4.*` |
| Fig. 5 | `python python/fig5_main.py` | `output/fig5_v2/` |
| Fig. 6 | `python python/fig6_main.py` | `paper_v2/images/fig6.*` |
| Supplementary Figs 2-3 (per-city profiles) | `python python/fig_si_profiles.py --per-part 12` | `paper_v2/supp_images/figures/supporting_profiles/` |
| Rejected transformations per city (SI Note 5) | `python python/fig_land_false_si.py` | `output/land_false_v2/` |
| OSM municipality boundary (Supplementary Fig. 7) | `python python/fig_supp_osm_main.py` | `output/supp_osm_comparison/` |
| Contractions (SI Note 8) | `python python/fig_shrink_si.py` | `paper_v2/supp_images/shrink.*` |
| Counterexample maps and overview (SI Notes 1 and 4) | `python supplementary/python/build_gravitational_supplementary.py` | `figures/supplementary/` |

## 5. Densification (Fig. 7) and transport modes (SI Note 9)

| Result | Command | Output |
|---|---|---|
| Fig. 7 (car), candidate cells, gravity-model fit | `python python/multi_city_settlement.py` (city `barcelone`) | `output/terrain_aware_densification/barcelone/` |
| Fig. 7 (paper file, from the saved selection) | `python python/fig7_main.py` | `paper_v2/images/fig7.{pdf,png}` |
| MITMA OD flows (district trips -> 1 km cells) | `python python/mitma_od.py` | `data/data_processed/<city>/<city>_mitma_model/1000_cells/` |
| Transformations by mode (cluster, one task per embedding) | `OD=<twitter or mitma_ge2km> CITY=<barcelone or madrid> bash pipeline_production/submit_transform_multimodal.sh` | `output/transform_multimodal*/<city>/sums/` |
| Transformations by mode, merge and worst case | `python python/barcelona_transform_multimodal.py --city <city> --merge [--od mitma_ge2km]` | `output/transform_multimodal*/<city>/` |
| Densification by mode | `python python/barcelona_multimodal_robustness.py` | `output/barcelona_multimodal_robustness/` |
| Margins at the measured vehicle parameters (Supplementary Table 3) | `python python/measured_params_check.py` | `output/tables/measured_params_margins.csv` |
| SI transport-mode figures | `python python/fig_barcelona_modes.py --od mitma_ge2km`, `fig_madrid.py --od mitma_ge2km`, `fig_barcelona_densification_modes.py` | `paper_v2/supp_images/transport_modes/` |

## Limitations

- The OD flows cannot be redistributed, so steps 2 and 2b, Sections 4 and 5 (except the MITMA rows) and
  `test_paper_classification.py` need the aggregated matrices or the result tables, available from the
  authors on request.
- Fig. 1 is a concept figure.
