#!/usr/bin/env bash
set -euo pipefail

# Corrected (v2) pipeline with the OSM municipality boundary instead of the FUA (Supplementary Note 6):
# steps 1 and 2 for every city of the study, with the same transformation grid, OD draws and energy
# parameters as the main FUA run (submit_rerun_v2.sh). Outputs go to data/data_processed/<city>/graphs_fine_grid_osm/;
# the previous (v1) OSM results are archived as graphs_fine_grid_osm_v1/ (never overwritten).
#
#   DRY_RUN=1 bash pipeline_production/submit_rerun_osm_v2.sh            # print the commands only (default)
#   DRY_RUN=0 bash pipeline_production/submit_rerun_osm_v2.sh            # archive + submit (Slurm submit node)
#   DRY_RUN=0 CITIES="lima rome" bash pipeline_production/submit_rerun_osm_v2.sh
#   RESUME_ONLY=1 M1=300 M2=500 DRY_RUN=0 CITIES="djakarta londres manille" bash pipeline_production/submit_rerun_osm_v2.sh
#                                                                       # resubmit after OOM, no archiving
#
# The municipality boundaries (<city>/land_osm/<city>_osm_boundary.geojson) and the base street networks
# (<city>/graphs_osm/graph_original.pkl) are read from the cache: a city without a cached boundary is skipped
# rather than falling back to the city bounding box. Tokyo has no single OSM boundary and is excluded, as in
# Supplementary Note 6. Chicago and Dallas use the USGS 3DEP bare-earth DEM in step 2, as in the main analysis.

_topolity_root() {
  local d
  for d in "${TOPOLITY_ROOT:-}" "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." 2>/dev/null && pwd)" "${SLURM_SUBMIT_DIR:-}"; do
    [[ -n "$d" && -f "$d/python/study_config.py" ]] && { echo "$d"; return 0; }
  done
  echo "cannot locate the topolity repository: set TOPOLITY_ROOT" >&2; return 1
}
ROOT="$(_topolity_root)"
# Machine-specific settings (PY, RUNLOG), not versioned: see pipeline_production/local.env.example
if [[ -f "$ROOT/pipeline_production/local.env" ]]; then source "$ROOT/pipeline_production/local.env"; fi
PY="${PY:-python}"
RUNLOG="${RUNLOG:-runlog}"
DATA_ROOT="$ROOT/data/data_processed"
STEP1="$ROOT/pipeline_production/dem_extractor_fine_grid.py"
STEP2="$ROOT/pipeline_production/fine_grid_gravitational_work.py"
ARCHIVE_SUFFIX="${ARCHIVE_SUFFIX:-_v1}"

T1="${T1:-300:00}"; M1="${M1:-128}"; C1="${C1:-4}"
T2="${T2:-120:00}"; M2="${M2:-128}"; C2="${C2:-4}"
OD_SAMPLES="${OD_SAMPLES:-5}"

# Same grid as submit_rerun_v2.sh (main FUA run).
STEP1_GRID=(
  --step-meters 250 --num-points 10
  --rotation-angles -40 -30 -20 -15 -10 -5 -1 1 5 10 15 20 30 40
)
EXPANSIONS="1.02 1.05 1.08 1.10 1.12 1.15 1.20"
CONTRACTIONS="0.80 0.85 0.88 0.90 0.92 0.95 0.98"
EXTRA_CITIES="santiago madrid"
EXTRA_ANGLES="30 45 135 225 315"
ALT_DEM_CITIES="chicago dallas"     # USGS 3DEP bare earth, as in python/study_config.py
ALT_DEM_TAG="3dep13"
DRY_RUN="${DRY_RUN:-1}"
CITIES="${CITIES:-}"
EXCLUDE_CITIES="${EXCLUDE_CITIES:-pekin shanghai tokyo}"
RESUME_ONLY="${RESUME_ONLY:-0}"  # 1 = do not archive; continue graphs_fine_grid_osm (e.g. after OOM)

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

cd "$ROOT"

for f in "$PY" "$RUNLOG" "$STEP1" "$STEP2"; do
  [[ -e "$f" ]] || { echo "[abort] missing $f" >&2; exit 1; }
done
if [[ "$DRY_RUN" != "1" ]]; then
  command -v run >/dev/null || { echo "[abort] 'run' not in PATH on $(hostname)" >&2; exit 1; }
  command -v sbatch >/dev/null || { echo "[abort] 'sbatch' not in PATH on $(hostname): use a Slurm submit node" >&2; exit 1; }
fi

submit() {  # prints the job id, empty on failure
  local out
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "  runlog $*" >&2
    echo "DRYRUN"
    return 0
  fi
  out="$("$RUNLOG" "$@" 2>&1)" || true
  echo "$out" >&2
  sed -nE 's/^Submitted batch job ([0-9]+).*/\1/p' <<<"$out" | tail -n1
}

archive() {  # sets ARCHIVED=1 if something was moved
  local src="$1" dst="$1$ARCHIVE_SUFFIX"
  ARCHIVED=0
  [[ -e "$src" ]] || return 0
  if [[ -d "$src" && -z "$(ls -A "$src")" ]]; then
    return 0
  fi
  if [[ -e "$dst" ]]; then
    echo "[abort] $dst already exists; refusing to overwrite an archive" >&2
    exit 1
  fi
  echo "  mv $src -> $dst" >&2
  if [[ "$DRY_RUN" != "1" ]]; then
    mv "$src" "$dst"
    ARCHIVED=1
  fi
}

restore() {
  local src="$1" dst="$1$ARCHIVE_SUFFIX"
  if [[ -e "$dst" && ! -e "$src" ]]; then
    mv "$dst" "$src"
    echo "  restored $src" >&2
  fi
}

if [[ -z "$CITIES" ]]; then
  CITIES="$(find "$DATA_ROOT" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" | sort)"
fi

submitted=() failed=() skipped=()

for city in $CITIES; do
  [[ -f "$DATA_ROOT/$city/data_useful.csv" ]] || continue
  if [[ " $EXCLUDE_CITIES " == *" $city "* ]]; then
    echo "[skip] $city (excluded)" >&2
    continue
  fi
  if [[ ! -s "$DATA_ROOT/$city/land_osm/${city}_osm_boundary.geojson" ]]; then
    echo "[skip] $city (no cached OSM municipality boundary)" >&2
    skipped+=("$city")
    continue
  fi
  dem_args=()
  if [[ " $ALT_DEM_CITIES " == *" $city "* ]]; then
    dem="$DATA_ROOT/$city/dem/${city}_dem_${ALT_DEM_TAG}.tif"
    [[ -f "$dem" ]] || { echo "[abort] missing $dem" >&2; exit 1; }
    dem_args=(--dem-file "$dem")
  fi
  fg_dir="$DATA_ROOT/$city/graphs_fine_grid_osm"
  if [[ "$RESUME_ONLY" == "1" ]]; then
    [[ -e "$fg_dir$ARCHIVE_SUFFIX" ]] || { echo "[skip] $city (RESUME_ONLY: no archive, never submitted)" >&2; continue; }
    echo "[$city] resume" >&2
    ARCHIVED=0
  else
    if [[ -e "$fg_dir$ARCHIVE_SUFFIX" ]] && { [[ ! -e "$fg_dir" ]] || [[ -z "$(ls -A "$fg_dir")" ]]; }; then
      echo "[skip] $city (already submitted: $fg_dir$ARCHIVE_SUFFIX exists)" >&2
      continue
    fi
    echo "[$city]" >&2
    archive "$fg_dir"
  fi

  scales="$EXPANSIONS"
  extra=()
  if [[ " $EXTRA_CITIES " == *" $city "* ]]; then
    scales="$EXPANSIONS $CONTRACTIONS"
    extra=(--extra-translation-angles $EXTRA_ANGLES)
  fi
  # shellcheck disable=SC2086
  j1="$(submit -t "$T1" -m "$M1" -c "$C1" -j "fgosm2_${city}" -K fgosm2_step1 \
        "$PY" -u "$STEP1" --base-path "$DATA_ROOT" --city "$city" \
        "${STEP1_GRID[@]}" --ns-scale-factors $scales --ew-scale-factors $scales "${extra[@]}" \
        --workers 1 --seed 42 --resume --dem-mode tree --low-memory --polygon-source osm --land-check full)"
  if [[ -z "$j1" ]]; then
    echo "[error] step-1 submission failed for $city" >&2
    [[ "$ARCHIVED" == "1" ]] && restore "$fg_dir"
    failed+=("$city")
    continue
  fi

  j2="$(submit -t "$T2" -m "$M2" -c "$C2" -j "fgwosm2_${city}" -K fgwosm2_step2 -d "$j1" \
        "$PY" -u "$STEP2" --data-root "$DATA_ROOT" --city "$city" --resume --low-memory \
        --polygon-source osm --od-samples "$OD_SAMPLES" "${dem_args[@]}")"
  [[ -n "$j2" ]] || { echo "[error] step-2 submission failed for $city (step-1 job $j1 is queued)" >&2; failed+=("$city:step2"); }
  submitted+=("$city")
done

echo "Submitted: ${#submitted[@]} cities" >&2
(( ${#skipped[@]} )) && echo "Skipped (no boundary): ${skipped[*]}" >&2
if (( ${#failed[@]} )); then
  echo "Failed: ${failed[*]}" >&2
  exit 1
fi
echo "Done." >&2
