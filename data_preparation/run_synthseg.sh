#!/usr/bin/env bash
# SynthSeg segmentation of T1-weighted MRI, as used for every cohort of the paper
# (FreeSurfer 7.4.1).
#
# Usage:  bash run_synthseg.sh SCAN_LIST OUTPUT_ROOT [THREADS]
#
#   SCAN_LIST    text file with one scan per line: <scan_id><TAB><input>.
#                <input> is a FreeSurfer subject folder or a T1-weighted image
#                (NIfTI or MGZ). For a subject folder, mri/orig.mgz is used, which
#                is already conformed to 256 voxels of 1 mm along each axis. Without
#                it, mri/orig/001.mgz or mri/rawavg.mgz is used and conformed with
#                mri_convert --conform, like an image file.
#                <scan_id> must follow the cohort's naming rule in README.md,
#                because it becomes the folder name.
#   OUTPUT_ROOT  receives OUTPUT_ROOT/<scan_id>/<scan_id>.synthseg.mgz and .synthseg.stats
#   THREADS      CPU threads for SynthSeg (default 2)
#
# Set TASK_INDEX=<n> to process one scan only, for example in a cluster array job.
# n counts the non-empty lines of SCAN_LIST from 0.
#
# The SynthSeg call is mri_synthseg --i <input> --o <output> --threads <n> --cpu,
# without --robust, --parc or --vol. Later steps use label 17 (left hippocampus)
# and label 4 (left lateral ventricle). A scan whose left (17) or right (53)
# hippocampus label is empty fails and is not written.
set -uo pipefail

if [ "$#" -lt 2 ]; then
  sed -n '2,24p' "$0"
  exit 1
fi
SCAN_LIST="$1"
OUTPUT_ROOT="$2"
THREADS="${3:-2}"
GATE_LABELS="17 53"

for tool in mri_synthseg mri_convert mri_info mri_segstats; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "[ERROR] $tool not found. Source FreeSurfer 7 first"
    exit 1
  fi
done
export OMP_NUM_THREADS="$THREADS" TF_CPP_MIN_LOG_LEVEL=2

segment_one() {
  local scan_id="$1" input="$2"
  local out_seg="$OUTPUT_ROOT/$scan_id/$scan_id.synthseg.mgz"
  if [ -s "$out_seg" ] && mri_info "$out_seg" >/dev/null 2>&1; then
    echo "[SKIP] $scan_id: existing segmentation"
    return 0
  fi
  local work status
  work="$(mktemp -d)"
  segment_in "$work" "$scan_id" "$input"
  status=$?
  rm -rf "$work"
  return "$status"
}

segment_in() {
  local work="$1" scan_id="$2" input="$3"
  local out_dir="$OUTPUT_ROOT/$scan_id"
  local out_seg="$out_dir/$scan_id.synthseg.mgz"
  local out_stats="$out_dir/$scan_id.synthseg.stats"

  # Choose the volume given to SynthSeg. Anything other than FreeSurfer's orig.mgz is conformed.
  local source="" conform=1
  if [ -d "$input" ]; then
    if [ -s "$input/mri/orig.mgz" ]; then
      source="$input/mri/orig.mgz"; conform=0
    elif [ -s "$input/mri/orig/001.mgz" ]; then
      source="$input/mri/orig/001.mgz"
    elif [ -s "$input/mri/rawavg.mgz" ]; then
      source="$input/mri/rawavg.mgz"
    fi
  elif [ -s "$input" ]; then
    source="$input"
  fi
  if [ -z "$source" ]; then
    echo "[FAIL] $scan_id: no usable T1 volume in $input"
    return 1
  fi
  local synthseg_input="$source"
  if [ "$conform" -eq 1 ]; then
    # The grid of FreeSurfer's orig.mgz (256 voxels of 1 mm along each axis),
    # so that every cohort reaches SynthSeg on the same grid.
    if mri_convert --conform "$source" "$work/conformed.mgz" >/dev/null 2>&1 && [ -s "$work/conformed.mgz" ]; then
      synthseg_input="$work/conformed.mgz"
    else
      echo "[WARN] $scan_id: mri_convert --conform failed, so the volume is segmented as it is"
    fi
  fi

  if ! mri_synthseg --i "$synthseg_input" --o "$work/seg.mgz" --threads "$THREADS" --cpu; then
    echo "[FAIL] $scan_id: mri_synthseg failed"
    return 1
  fi
  mri_segstats --seg "$work/seg.mgz" --sum "$work/seg.stats" >/dev/null
  for label in $GATE_LABELS; do
    local voxels
    voxels="$(awk -v want="$label" '!/^#/ && $2 == want {print $3; exit}' "$work/seg.stats")"
    if ! [[ "$voxels" =~ ^[0-9]+$ ]] || [ "$voxels" -le 0 ]; then
      echo "[FAIL] $scan_id: label $label is empty"
      return 1
    fi
  done
  mkdir -p "$out_dir"
  cp "$work/seg.stats" "$out_stats"
  cp "$work/seg.mgz" "$out_seg.partial" && mv -f "$out_seg.partial" "$out_seg"
  echo "[OK] $scan_id"
}

line_number=0
failures=0
while IFS=$'\t' read -r scan_id input || [ -n "${scan_id:-}" ]; do
  scan_id="${scan_id//$'\r'/}"
  input="${input//$'\r'/}"
  [ -z "$scan_id" ] && continue
  if [ -n "${TASK_INDEX:-}" ] && [ "$line_number" -ne "$TASK_INDEX" ]; then
    line_number=$((line_number + 1))
    continue
  fi
  line_number=$((line_number + 1))
  # Read from /dev/null, so the tools cannot consume the scan list on stdin.
  segment_one "$scan_id" "$input" < /dev/null || failures=$((failures + 1))
done < "$SCAN_LIST"
echo "done: $failures failure(s)"
[ "$failures" -eq 0 ]
