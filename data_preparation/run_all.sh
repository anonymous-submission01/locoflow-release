#!/usr/bin/env bash
# Runs the paper's data preparation after SynthSeg: scan tables, meshes,
# quality control and cohorts, subject splits, and dataset folders.
# run_synthseg.sh must have been run first for every cohort. README.md explains
# how to run every step, and DETAILS.md gives the paper's settings of the scan
# tables, meshes and quality control.
#
# Environment variables (the paths are examples):
#   WORK=/path/to/work                                         everything is written here
#   MESH_PYTHON=/path/to/envs/locoflow/bin/python              LoCoFlow environment with the extras
#   SHAPEWORKS_PYTHON=/path/to/envs/shapeworks/bin/python      made by the ShapeWorks 6.6.1 installer
#   DEFORMETRICA_PYTHON=/path/to/envs/deformetrica/bin/python  environments/deformetrica_requirements.txt
#   CUDA_VISIBLE_DEVICES=0                                     GPU for Deformetrica
#   WORKERS=8                                                  processes for surface extraction
#
#   ADNI_SEG=...        SynthSeg root of ADNI, with <root>/<scan_id>/<scan_id>.synthseg.mgz
#   ADNI_CLINICAL=...   ADNIMERGE table
#   ADNI_AGE_MODE=...   baseline-plus-exam-date (default) or per-visit, see clinical.py
#   AIBL_SEG=... AIBL_CLINICAL=...                                          optional cohort
#   OASIS_SEG=... OASIS_INVENTORY=... OASIS_DEMOGRAPHICS=... OASIS_CDR=...  optional cohort
# An external cohort whose *_SEG variable is not set is skipped.
#
# Outputs:
#   $WORK/scans/<cohort>.csv          scan tables (clinical.py)
#   $WORK/meshes/<cohort>/            mesh runs (meshes.py). ADNI is the reference run of the others
#   $WORK/selection/<cohort>/         QC tables, master cohort, keep tables, splits (qc.py, split.py)
#   $WORK/datasets/<structure>/       LoCoFlow dataset folders: meshes.npy, faces.npy, scans.csv,
#                                     with <structure> left_hippocampus or left_lateral_ventricle
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${WORK:?set WORK}" "${MESH_PYTHON:?set MESH_PYTHON}" "${SHAPEWORKS_PYTHON:?set SHAPEWORKS_PYTHON}"
: "${DEFORMETRICA_PYTHON:?set DEFORMETRICA_PYTHON}" "${ADNI_SEG:?set ADNI_SEG}" "${ADNI_CLINICAL:?set ADNI_CLINICAL}"
WORKERS="${WORKERS:-4}"
STRUCTURES=(left_hippocampus left_lateral_ventricle)
export PYTHONDONTWRITEBYTECODE=1

# Mesh one cohort: meshes <name> <segmentation root> <diagnoses> [reference run]
meshes() {
  local name="$1" seg="$2" diagnoses="$3" reference="${4:-}"
  local out="$WORK/meshes/$name"
  local ref=()
  if [ -n "$reference" ]; then ref=(--reference-root "$reference"); fi
  "$MESH_PYTHON" "$HERE/meshes.py" manifest --output-root "$out" --segmentation-root "$seg" \
      --scans "$WORK/scans/$name.csv" --diagnoses $diagnoses
  "$MESH_PYTHON" "$HERE/meshes.py" raw --output-root "$out" --workers "$WORKERS"
  "$MESH_PYTHON" "$HERE/meshes.py" raw-gate --output-root "$out"
  "$MESH_PYTHON" "$HERE/meshes.py" smooth --output-root "$out" --workers "$WORKERS"   # sigma 0.5 voxel
  "$MESH_PYTHON" "$HERE/meshes.py" smooth-gate --output-root "$out"
  "$MESH_PYTHON" "$HERE/meshes.py" prepare --output-root "$out" ${ref[@]+"${ref[@]}"}
  "$SHAPEWORKS_PYTHON" "$HERE/meshes.py" rigid --output-root "$out" ${ref[@]+"${ref[@]}"}   # 100 iterations
  "$DEFORMETRICA_PYTHON" "$HERE/meshes.py" correspond --output-root "$out" ${ref[@]+"${ref[@]}"}   # 10 iterations, GPU
  "$MESH_PYTHON" "$HERE/meshes.py" validate --output-root "$out" ${ref[@]+"${ref[@]}"}
}

# QC, cohort rules and split of one cohort: select_cohort <name> <split mode>.
# Extra options: the arrays QC_OPTS (qc.py mesh-qc) and SELECT_OPTS (qc.py select).
select_cohort() {
  local name="$1" mode="$2" out="$WORK/selection/$1"
  "$MESH_PYTHON" "$HERE/qc.py" mesh-qc --mesh-root "$WORK/meshes/$name" \
      --output-dir "$out/mesh_qc" ${QC_OPTS[@]+"${QC_OPTS[@]}"}
  "$MESH_PYTHON" "$HERE/qc.py" select --mesh-qc-dir "$out/mesh_qc" --mesh-root "$WORK/meshes/$name" \
      --output-dir "$out" ${SELECT_OPTS[@]+"${SELECT_OPTS[@]}"}
  "$MESH_PYTHON" "$HERE/split.py" --selection-dir "$out" --mode "$mode"
}

# 1. Scan tables
mkdir -p "$WORK/scans"
"$MESH_PYTHON" "$HERE/clinical.py" adni --clinical "$ADNI_CLINICAL" \
    --age-mode "${ADNI_AGE_MODE:-baseline-plus-exam-date}" \
    --segmentation-root "$ADNI_SEG" --out "$WORK/scans/ADNI.csv"
[ -n "${AIBL_SEG:-}" ] && "$MESH_PYTHON" "$HERE/clinical.py" aibl --clinical "$AIBL_CLINICAL" \
    --segmentation-root "$AIBL_SEG" --out "$WORK/scans/AIBL.csv"
[ -n "${OASIS_SEG:-}" ] && "$MESH_PYTHON" "$HERE/clinical.py" oasis --inventory "$OASIS_INVENTORY" \
    --demographics "$OASIS_DEMOGRAPHICS" --cdr "$OASIS_CDR" --segmentation-root "$OASIS_SEG" \
    --out "$WORK/scans/OASIS-3.csv"

# 2. Meshes. ADNI meshes every scan with a CN or AD visit diagnosis, and its medoid,
#    scale and atlas define the shared space. The external cohorts mesh every scan
#    with a clinical row and register the ADNI template to it.
meshes ADNI "$ADNI_SEG" "CN AD"
[ -n "${AIBL_SEG:-}" ] && meshes AIBL "$AIBL_SEG" any "$WORK/meshes/ADNI"
[ -n "${OASIS_SEG:-}" ] && meshes OASIS-3 "$OASIS_SEG" any "$WORK/meshes/ADNI"

# 3. QC, cohort rules and splits. ADNI uses the defaults of qc.py: no subject with an
#    MCI visit, any extra mesh piece is a failure, shape outliers above the 0.995
#    quantile, and both scans of a failing pair excluded. Its split is stratified,
#    80% train, 10% val and 10% test.
QC_OPTS=()
SELECT_OPTS=()
select_cohort ADNI stratified
#    The external cohorts allow small extra pieces, find shape outliers within each
#    interval, and exclude only the blamed scan. Every subject is a test subject.
QC_OPTS=(--multi-component-volume-tolerance-pct 1.0 --pair-outlier-method stratified_mad
         --pair-outlier-mad-multiplier 8)
SELECT_OPTS=(--pair-exclusion-policy culprit)
[ -n "${AIBL_SEG:-}" ] && select_cohort AIBL all-test
[ -n "${OASIS_SEG:-}" ] && select_cohort OASIS-3 all-test

# 4. One dataset folder per structure, ADNI first.
for structure in "${STRUCTURES[@]}"; do
  cohorts=(--cohort "ADNI=$WORK/selection/ADNI")
  [ -n "${AIBL_SEG:-}" ] && cohorts+=(--cohort "AIBL=$WORK/selection/AIBL")
  [ -n "${OASIS_SEG:-}" ] && cohorts+=(--cohort "OASIS-3=$WORK/selection/OASIS-3")
  "$MESH_PYTHON" "$HERE/build_dataset.py" --structure "$structure" "${cohorts[@]}" \
      --out "$WORK/datasets/$structure"
done
