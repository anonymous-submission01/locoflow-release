#!/usr/bin/env python3
"""Check the meshes and pairs of scans of one cohort's mesh run, then select the cohort.

mesh-qc reads the meshes of a meshes.py run, without changing them, and writes:

  input_records.csv       one row per scan and structure, with the scan table columns
  scan_qc.csv             geometry flags of each scan: failures and warnings
  adjacent_pair_qc.csv    each pair of consecutive scans: volume rates and shape change

select applies the cohort rules to those tables and writes:

  master.csv              the clinical cohort before mesh exclusions. split.py
                          draws the subject split on it
  <structure>_keep.csv    the scans kept for one structure, with the path of the mm mesh
  <structure>_excluded.csv and selection_summary.json

The cohort rules of select are:

  1. Drop scans without a visit diagnosis. With --restrict-diagnoses, keep only
     some baseline diagnoses.
  2. Check that every baseline diagnosis is in --allowed-diagnoses and, unless
     --allow-non-strict-subjects is given, that no subject has an MCI visit. The
     mesh-qc filter strict_no_mci already removes such subjects, so this is a
     check that stops with an error.
  3. Drop subjects whose visit diagnosis changes, for example CN at one visit and
     AD at another.
  4. Keep subjects with at least two scans. This is the master cohort.
  5. For each structure, drop the scans with a failure of that structure and the
     scans blamed for a strong pair failure of that structure
     (--pair-exclusion-policy).
  6. Keep subjects that still have at least two scans.

The mesh checks are computed for every structure. The cohort of a structure uses
only its own flags.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

STRUCTURES = ("left_hippocampus", "left_lateral_ventricle")
DIAGNOSES = ("CN", "MCI", "AD")
MESH_KINDS = ("raw", "smooth", "correspondence")


# Helpers.


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write a dictionary as JSON, converting NumPy numbers and paths."""

    def default(value: Any) -> Any:
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, Path):
            return str(value)
        raise TypeError(type(value))

    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(dict(payload), indent=2, default=default)
    path.write_text(text + "\n", encoding="utf-8")


def progress(stage: str, index: int, total: int, every: int = 500) -> None:
    """Print a progress line for the first, last and every 500th item."""
    if index == 1 or index == total or index % every == 0:
        print(f"[{stage}] {index:,} of {total:,}", flush=True)


def truthy(value: object) -> bool:
    """Read a boolean written to CSV, such as True, true, 1 or yes."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return False
    return str(value).strip().lower() in {"1", "true", "t", "yes", "y"}


def flag(frame: pd.DataFrame, column: str) -> pd.Series:
    """Read a boolean column back from CSV. A missing column is all False."""
    if column not in frame:
        return pd.Series(False, index=frame.index)
    return frame[column].map(truthy)


def normalize_diagnosis(value: object) -> str | None:
    """Write CN, MCI and AD in upper case and keep other labels as they are.

    Missing values become None.
    """
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "na"}:
        return None
    return text.upper() if text.upper() in DIAGNOSES else text


def visit_month(value: object) -> float:
    """Return the month of a visit code such as bl or m12, or of a number."""
    if value is None or pd.isna(value):
        return np.nan
    text = str(value).strip().lower()
    if text in {"bl", "sc", "screening", "baseline"}:
        return 0.0
    match = re.fullmatch(r"m(\d+)", text)
    if match:
        return float(match.group(1))
    try:
        return float(text)
    except ValueError:
        return np.nan


def safe_float(value: object) -> float:
    """Return value as a finite float, or NaN."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        return np.nan
    return result if np.isfinite(result) else np.nan


def percent_error(observed: float, expected: float) -> float:
    """Return 100 (observed - expected) / expected, or NaN if it is undefined."""
    if not np.isfinite(observed) or not np.isfinite(expected) or expected == 0.0:
        return np.nan
    return 100.0 * (observed - expected) / expected


def median_mad_bounds(
    values: pd.Series, multiplier: float
) -> tuple[float, float, float, float]:
    """Return the median, the MAD, and the outlier bounds around the median.

    The bounds are the median plus and minus multiplier scaled MADs.

    The MAD is scaled by 1.4826, so that it matches the standard deviation for
    normal data. The bounds are infinite when the MAD is zero.
    """
    finite = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)
    finite = finite.dropna()
    if finite.empty:
        return np.nan, np.nan, np.nan, np.nan
    median = float(finite.median())
    mad = float(np.median(np.abs(finite.to_numpy() - median)))
    scale = 1.4826 * mad
    if scale <= 1.0e-12:
        return median, mad, -np.inf, np.inf
    return median, mad, median - multiplier * scale, median + multiplier * scale


# Meshes.


def mesh_paths(mesh_root: Path, structure: str, scan_id: str) -> dict[str, str]:
    """Return the paths of the raw, smoothed and correspondence meshes of one scan."""
    base = mesh_root / structure
    final_mm = base / "minimal_smooth_correspondence" / "final_ply_mm"
    return {
        "raw_mesh_path": str(base / "raw_ply" / f"{scan_id}.ply"),
        "smooth_mesh_path": str(base / "minimal_smooth_ply" / f"{scan_id}.ply"),
        "correspondence_mesh_path": str(final_mm / f"{scan_id}.ply"),
    }


def load_mesh(path: str | Path) -> dict[str, Any]:
    """Read a mesh without any repair and return its arrays and properties.

    spurious_fraction is the share of the enclosed volume held by all pieces but
    the largest. Tiny interior bubbles are extra pieces with almost no volume,
    unlike a surface split in two.
    """
    import trimesh

    loaded = trimesh.load(Path(path), force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        if not loaded.geometry:
            raise ValueError("empty mesh scene")
        loaded = trimesh.util.concatenate(tuple(loaded.geometry.values()))

    vertices = np.asarray(loaded.vertices, dtype=np.float64)
    parts = loaded.split(only_watertight=False)
    spurious = 0.0
    if len(parts) > 1:
        volumes = sorted((abs(float(part.volume)) for part in parts), reverse=True)
        if sum(volumes) > 0:
            spurious = float(sum(volumes[1:]) / sum(volumes))

    return {
        "vertices": vertices,
        "faces": np.asarray(loaded.faces, dtype=np.int64),
        "volume": abs(float(loaded.volume)),
        "area": float(loaded.area),
        "watertight": bool(loaded.is_watertight),
        "winding_consistent": bool(loaded.is_winding_consistent),
        "components": int(len(parts)),
        "finite": bool(np.isfinite(vertices).all()),
        "spurious_fraction": spurious,
    }


def topology_hash(faces: np.ndarray) -> str:
    """Return a hash of a face array, to compare connectivity between meshes."""
    contiguous = np.ascontiguousarray(np.asarray(faces, dtype=np.int64))
    return sha256(contiguous.tobytes()).hexdigest()


def kabsch_align(target: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Rigidly align source points to target points (rotation and translation)."""
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    source_zero = source - source_center
    target_zero = target - target_center

    u_matrix, _, vt_matrix = np.linalg.svd(source_zero.T @ target_zero)
    rotation = u_matrix @ vt_matrix
    if np.linalg.det(rotation) < 0.0:  # a reflection: flip the last axis
        u_matrix[:, -1] *= -1.0
        rotation = u_matrix @ vt_matrix
    return source_zero @ rotation + target_center


# Records.


def load_records(
    mesh_root: Path,
    manifest_path: Path,
    structures: tuple[str, ...],
    cohort_filter: str,
) -> pd.DataFrame:
    """Return one row per scan and structure, with table columns, volumes and paths.

    strict_no_mci keeps subjects with a CN or AD baseline diagnosis and no MCI
    visit among their segmented scans. all keeps every scan of the manifest.
    """
    manifest = pd.read_csv(
        manifest_path, dtype={"scan_id": str, "subject_id": str, "visit": str}
    )
    months = pd.to_numeric(manifest["visit_month"], errors="coerce")
    manifest["visit_month"] = months.fillna(manifest["visit"].map(visit_month))
    manifest["age_years"] = pd.to_numeric(manifest["age"], errors="coerce")
    for column in ("baseline_diagnosis", "visit_diagnosis"):
        manifest[column] = manifest[column].map(normalize_diagnosis)
    manifest["strict_subject_no_mci"] = manifest["strict_subject_no_mci"].map(truthy)

    if cohort_filter == "strict_no_mci":
        keep = manifest["baseline_diagnosis"].isin(("CN", "AD"))
        keep &= manifest["strict_subject_no_mci"]
        manifest = manifest.loc[keep].copy()
    if manifest.empty:
        raise RuntimeError(f"no scans remain after the cohort filter {cohort_filter!r}")

    volume_columns = [
        "scan_id",
        "mask_volume_mm3",
        "raw_mesh_volume_mm3",
        "raw_surface_area_mm2",
        "smooth_mesh_volume_mm3",
        "smooth_surface_area_mm2",
        "status",
    ]
    frames = []
    for structure in structures:
        qc = pd.read_csv(mesh_root / structure / "mesh_qc.csv", dtype={"scan_id": str})
        present = [column for column in volume_columns if column in qc]
        merged = manifest.merge(
            qc.loc[:, present], on="scan_id", how="left", validate="one_to_one"
        )
        merged["structure"] = structure
        paths = merged["scan_id"].map(
            lambda scan_id: mesh_paths(mesh_root, structure, scan_id)
        )
        for key in ("raw_mesh_path", "smooth_mesh_path", "correspondence_mesh_path"):
            merged[key] = paths.map(lambda value, key=key: value[key])
        merged["mesh_pipeline_status"] = merged["status"].fillna("missing").astype(str)
        frames.append(merged)

    records = pd.concat(frames, ignore_index=True, sort=False)
    numeric = (
        "visit_month",
        "age_years",
        "mask_volume_mm3",
        "raw_mesh_volume_mm3",
        "raw_surface_area_mm2",
        "smooth_mesh_volume_mm3",
        "smooth_surface_area_mm2",
    )
    for column in numeric:
        if (
            column in records
        ):  # a resumed mesh run has no mask volumes for scans it skipped
            records[column] = pd.to_numeric(records[column], errors="coerce")

    order = ["structure", "subject_id", "visit_month", "visit", "scan_id"]
    return records.sort_values(order, kind="stable").reset_index(drop=True)


# Scan checks.


def inspect_mesh(path: str, prefix: str) -> dict[str, Any]:
    """Read one mesh and return its properties, with the given column prefix."""
    result: dict[str, Any] = {
        f"{prefix}_mesh_exists": Path(path).is_file(),
        f"{prefix}_mesh_load_ok": False,
        f"{prefix}_vertices_actual": np.nan,
        f"{prefix}_faces_actual": np.nan,
        f"{prefix}_components_actual": np.nan,
        f"{prefix}_watertight_actual": False,
        f"{prefix}_winding_consistent_actual": False,
        f"{prefix}_finite_vertices_actual": False,
        f"{prefix}_volume_actual_mm3": np.nan,
        f"{prefix}_surface_area_actual_mm2": np.nan,
        f"{prefix}_spurious_component_volume_pct": np.nan,
    }
    if not result[f"{prefix}_mesh_exists"]:
        return result
    try:
        mesh = load_mesh(path)
    except Exception as exc:
        result[f"{prefix}_mesh_load_error"] = f"{type(exc).__name__}: {exc}"
        return result

    result.update(
        {
            f"{prefix}_mesh_load_ok": True,
            f"{prefix}_vertices_actual": len(mesh["vertices"]),
            f"{prefix}_faces_actual": len(mesh["faces"]),
            f"{prefix}_components_actual": mesh["components"],
            f"{prefix}_watertight_actual": mesh["watertight"],
            f"{prefix}_winding_consistent_actual": mesh["winding_consistent"],
            f"{prefix}_finite_vertices_actual": mesh["finite"],
            f"{prefix}_volume_actual_mm3": mesh["volume"],
            f"{prefix}_surface_area_actual_mm2": mesh["area"],
            f"{prefix}_spurious_component_volume_pct": 100.0
            * mesh["spurious_fraction"],
        }
    )
    if prefix == "correspondence":
        result["correspondence_topology_hash"] = topology_hash(mesh["faces"])
    return result


def inspect_scans(records: pd.DataFrame) -> pd.DataFrame:
    """Read the three meshes of every scan and compare their volumes."""
    copied = (
        "scan_id",
        "subject_id",
        "visit",
        "structure",
        "baseline_diagnosis",
        "visit_diagnosis",
        "visit_month",
        "age_years",
        "mask_volume_mm3",
    )
    rows = []
    total = len(records)
    for index, row in enumerate(records.to_dict("records"), start=1):
        progress("scan QC", index, total)
        result = {key: row.get(key) for key in copied}
        result["pipeline_status"] = row.get("mesh_pipeline_status")
        result["raw_volume_reported_mm3"] = row.get("raw_mesh_volume_mm3")
        result["smooth_volume_reported_mm3"] = row.get("smooth_mesh_volume_mm3")
        for prefix in MESH_KINDS:
            result.update(inspect_mesh(row[f"{prefix}_mesh_path"], prefix))

        smooth_reported = float(row.get("smooth_mesh_volume_mm3", np.nan))
        mask_volume = float(row.get("mask_volume_mm3", np.nan))
        result["correspondence_vs_smooth_volume_pct"] = percent_error(
            result["correspondence_volume_actual_mm3"], smooth_reported
        )
        result["raw_vs_mask_volume_pct"] = percent_error(
            result["raw_volume_actual_mm3"], mask_volume
        )
        result["smooth_vs_mask_volume_pct_actual"] = percent_error(
            result["smooth_volume_actual_mm3"], mask_volume
        )

        # Area over volume^(2/3) measures how folded the surface is, whatever its size.
        volume = result["smooth_volume_actual_mm3"]
        area = result["smooth_surface_area_actual_mm2"]
        ratio = area / (volume ** (2.0 / 3.0)) if volume > 0 else np.nan
        result["smooth_surface_area_volume_ratio"] = ratio
        rows.append(result)
    return pd.DataFrame.from_records(rows)


def add_mesh_flags(quality: pd.DataFrame, args: argparse.Namespace) -> None:
    """Add the flags of single meshes: files, faces, holes, winding, pieces, volume."""
    # The common face array of a structure is the most frequent one.
    hashes = quality.groupby("structure")["correspondence_topology_hash"]
    quality["expected_correspondence_topology_hash"] = hashes.transform(
        lambda values: values.dropna().mode().iloc[0]
        if not values.dropna().empty
        else ""
    )
    quality["flag_correspondence_topology_mismatch"] = quality[
        "correspondence_topology_hash"
    ].notna() & quality["correspondence_topology_hash"].ne(
        quality["expected_correspondence_topology_hash"]
    )

    for prefix in MESH_KINDS:
        exists = quality[f"{prefix}_mesh_exists"].astype(bool)
        loaded = quality[f"{prefix}_mesh_load_ok"].astype(bool)
        finite = quality[f"{prefix}_finite_vertices_actual"].astype(bool)
        quality[f"flag_{prefix}_mesh_missing"] = ~exists
        quality[f"flag_{prefix}_mesh_load_failed"] = ~loaded
        quality[f"flag_{prefix}_nonfinite_vertices"] = ~finite

    # The raw surface is never used later, so its problems are only warnings.
    raw_pieces = quality["raw_components_actual"].fillna(0)
    quality["flag_raw_multiple_components_review"] = raw_pieces.gt(1)
    raw_watertight = quality["raw_watertight_actual"].astype(bool)
    quality["flag_raw_not_watertight_review"] = ~raw_watertight

    for prefix in ("smooth", "correspondence"):
        watertight = quality[f"{prefix}_watertight_actual"].astype(bool)
        winding = quality[f"{prefix}_winding_consistent_actual"].astype(bool)
        pieces = quality[f"{prefix}_components_actual"].fillna(0)
        quality[f"flag_{prefix}_not_watertight"] = ~watertight
        quality[f"flag_{prefix}_bad_winding"] = ~winding
        quality[f"flag_{prefix}_multiple_components"] = pieces.ne(1)

    # Extra pieces with almost no volume are a warning instead of a failure.
    tolerance = float(args.multi_component_volume_tolerance_pct)
    if tolerance > 0.0:
        for prefix in ("smooth", "correspondence"):
            spurious = quality[f"{prefix}_spurious_component_volume_pct"].fillna(0.0)
            minor = spurious.le(tolerance)
            split_flag = quality[f"flag_{prefix}_multiple_components"]
            quality[f"flag_{prefix}_minor_extra_components_review"] = split_flag & minor
            quality[f"flag_{prefix}_multiple_components"] = split_flag & ~minor

    volume_error = quality["correspondence_vs_smooth_volume_pct"].abs()
    limit = float(args.correspondence_volume_error_pct)
    quality["flag_correspondence_volume_error"] = volume_error.gt(limit)


def add_outlier_flags(
    quality: pd.DataFrame, args: argparse.Namespace
) -> dict[str, Any]:
    """Flag ratios far from the median of their structure. These are warnings."""
    thresholds: dict[str, Any] = {}
    metrics = (
        "raw_vs_mask_volume_pct",
        "smooth_vs_mask_volume_pct_actual",
        "smooth_surface_area_volume_ratio",
    )
    multiplier = float(args.scan_outlier_mad_multiplier)
    for structure, index in quality.groupby("structure").groups.items():
        for metric in metrics:
            values = quality.loc[index, metric]
            median, mad, low, high = median_mad_bounds(values, multiplier)
            thresholds[f"{structure}.{metric}"] = {
                "median": median,
                "mad": mad,
                "low": low,
                "high": high,
            }
            name = f"flag_{metric.replace('_actual', '')}_outlier"
            quality.loc[index, name] = values.lt(low) | values.gt(high)
    return thresholds


def add_summary_flags(quality: pd.DataFrame) -> None:
    """Combine the flags into hard_mesh_qc_flag and review_mesh_qc_flag."""
    status_ok = quality["pipeline_status"].isin(("ok", "skipped_existing"))
    quality["flag_pipeline_status_not_ok"] = ~status_ok

    hard = []
    for kind in ("mesh_missing", "mesh_load_failed", "nonfinite_vertices"):
        hard += [f"flag_{prefix}_{kind}" for prefix in MESH_KINDS]
    for kind in ("not_watertight", "bad_winding", "multiple_components"):
        hard += [f"flag_{prefix}_{kind}" for prefix in ("smooth", "correspondence")]
    hard += [
        "flag_correspondence_topology_mismatch",
        "flag_correspondence_volume_error",
        "flag_pipeline_status_not_ok",
    ]
    quality["hard_mesh_qc_flag"] = quality[hard].any(axis=1)

    review = [
        column
        for column in quality
        if column.startswith("flag_") and column not in hard
    ]
    quality["review_mesh_qc_flag"] = quality[review].any(axis=1)


def scan_quality(
    records: pd.DataFrame, args: argparse.Namespace
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Flag each scan. A failure removes a scan from the cohort. A warning does not.

    Failures: a raw, smoothed or correspondence mesh that is missing,
    unreadable or not finite. A smoothed or correspondence mesh that is open,
    has inconsistent winding or is in several pieces. Extra pieces below
    --multi-component-volume-tolerance-pct of the volume give only a warning.
    Correspondence faces that differ from the most common faces of the
    structure. A correspondence volume off the smoothed volume by more than
    --correspondence-volume-error-pct. A failed mesh stage.

    Warnings: raw meshes in several pieces or open, because the raw surface is
    never used later. Outliers of the raw to mask and smoothed to mask volume
    ratios, and of the surface to volume ratio, more than 5 scaled MADs from the
    median of the structure.
    """
    quality = inspect_scans(records)
    add_mesh_flags(quality, args)
    thresholds = add_outlier_flags(quality, args)
    add_summary_flags(quality)
    return quality, thresholds


# Pair checks.


def log_rate(source: pd.Series, target: pd.Series, years: pd.Series) -> pd.Series:
    """Return the annualised log change in %/year, 100 ln(target / source) / years."""
    result = pd.Series(np.nan, index=source.index, dtype=float)
    valid = source.gt(0) & target.gt(0) & years.gt(0)
    ratio = target.loc[valid] / source.loc[valid]
    result.loc[valid] = 100.0 * np.log(ratio) / years.loc[valid]
    return result


def adjacent_pairs(records: pd.DataFrame) -> pd.DataFrame:
    """List the consecutive scans of each subject and structure.

    Scans are ordered by visit month, age, visit code and scan id. Pairs with
    no positive time between the scans are skipped.
    """
    rows = []
    order = ["visit_month", "age_years", "visit", "scan_id"]
    for (structure, subject_id), group in records.groupby(
        ["structure", "subject_id"], sort=True
    ):
        ordered = group.sort_values(order, kind="stable")
        for index in range(1, len(ordered)):
            source, target = ordered.iloc[index - 1], ordered.iloc[index]
            months = safe_float(target["visit_month"]) - safe_float(
                source["visit_month"]
            )
            delta_years = months / 12.0
            if not np.isfinite(delta_years) or delta_years <= 0.0:
                continue
            rows.append(
                {
                    "structure": structure,
                    "subject_id": str(subject_id),
                    "source_scan_id": str(source["scan_id"]),
                    "target_scan_id": str(target["scan_id"]),
                    "delta_years": delta_years,
                    "source_volume_mm3": safe_float(
                        source.get("smooth_mesh_volume_mm3")
                    ),
                    "target_volume_mm3": safe_float(
                        target.get("smooth_mesh_volume_mm3")
                    ),
                    "source_raw_volume_mm3": safe_float(
                        source.get("raw_mesh_volume_mm3")
                    ),
                    "target_raw_volume_mm3": safe_float(
                        target.get("raw_mesh_volume_mm3")
                    ),
                    "source_surface_area_mm2": safe_float(
                        source.get("smooth_surface_area_mm2")
                    ),
                    "target_surface_area_mm2": safe_float(
                        target.get("smooth_surface_area_mm2")
                    ),
                    "source_correspondence_mesh_path": source[
                        "correspondence_mesh_path"
                    ],
                    "target_correspondence_mesh_path": target[
                        "correspondence_mesh_path"
                    ],
                }
            )
    return pd.DataFrame.from_records(rows)


def shape_measurements(pairs: pd.DataFrame) -> pd.DataFrame:
    """Measure the displacement of corresponding vertices of each pair, after alignment.

    The RMS and the 95th percentile displacement are given in mm per year.
    """
    cache: dict[str, dict[str, Any]] = {}

    def cached(path: str) -> dict[str, Any]:
        if path not in cache:
            cache[path] = load_mesh(path)
        return cache[path]

    rows = []
    for index, row in enumerate(pairs.to_dict("records"), start=1):
        progress("pair QC", index, len(pairs))
        try:
            source = cached(str(row["source_correspondence_mesh_path"]))
            target = cached(str(row["target_correspondence_mesh_path"]))
            if not np.array_equal(source["faces"], target["faces"]):
                raise ValueError("the two meshes do not have the same faces")
            aligned = kabsch_align(target["vertices"], source["vertices"])
            distance = np.linalg.norm(target["vertices"] - aligned, axis=1)
            years = float(row["delta_years"])
            rows.append(
                {
                    "shape_rms_displacement_mm_per_year": float(
                        np.sqrt(np.mean(distance**2)) / years
                    ),
                    "shape_p95_displacement_mm_per_year": float(
                        np.quantile(distance, 0.95) / years
                    ),
                    "shape_measurement_error": "",
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "shape_rms_displacement_mm_per_year": np.nan,
                    "shape_p95_displacement_mm_per_year": np.nan,
                    "shape_measurement_error": f"{type(exc).__name__}: {exc}",
                }
            )
    measured = pd.DataFrame.from_records(rows)
    return pd.concat([pairs.reset_index(drop=True), measured], axis=1)


def add_volume_rates(pairs: pd.DataFrame) -> None:
    """Add the annualised volume and surface area changes of each pair."""
    years = pairs["delta_years"]
    pairs["signed_volume_change_pct_per_year"] = log_rate(
        pairs["source_volume_mm3"], pairs["target_volume_mm3"], years
    )
    pairs["absolute_volume_change_pct_per_year"] = pairs[
        "signed_volume_change_pct_per_year"
    ].abs()
    pairs["raw_signed_volume_change_pct_per_year"] = log_rate(
        pairs["source_raw_volume_mm3"], pairs["target_raw_volume_mm3"], years
    )
    pairs["surface_area_change_pct_per_year"] = log_rate(
        pairs["source_surface_area_mm2"], pairs["target_surface_area_mm2"], years
    )


def add_change_flags(pairs: pd.DataFrame, args: argparse.Namespace) -> None:
    """Flag failed measurements, large changes, and raw and smooth disagreement."""
    error_text = pairs["shape_measurement_error"].astype(str)
    pairs["flag_pair_shape_measurement_failed"] = error_text.ne("")

    rate = pairs["absolute_volume_change_pct_per_year"]
    pairs["flag_large_volume_jump"] = rate.gt(
        float(args.volume_rate_warning_pct_per_year)
    )
    pairs["flag_extreme_volume_jump"] = rate.gt(
        float(args.volume_rate_extreme_pct_per_year)
    )
    area_rate = pairs["surface_area_change_pct_per_year"].abs()
    pairs["flag_surface_area_jump"] = area_rate.gt(
        float(args.surface_area_jump_warning_pct)
    )

    # Raw and smoothed volumes change in opposite directions, both by over 5% a year.
    smooth = pairs["signed_volume_change_pct_per_year"]
    raw = pairs["raw_signed_volume_change_pct_per_year"]
    pairs["flag_raw_smooth_sign_disagreement"] = (
        (np.sign(smooth) != np.sign(raw)) & smooth.abs().gt(5.0) & raw.abs().gt(5.0)
    )


def quantile_flags(values: pd.Series, quantile: float) -> tuple[pd.Series, float]:
    """Flag values above a quantile of all values."""
    finite = values.dropna()
    threshold = float(finite.quantile(quantile)) if not finite.empty else np.nan
    return values.gt(threshold), threshold


def stratified_mad_flags(
    totals: pd.Series, strata: pd.Series, multiplier: float, stratum_min: int
) -> tuple[pd.Series, dict[float, float]]:
    """Flag totals above median plus multiplier scaled MADs within each stratum.

    A stratum with fewer than stratum_min values uses all values instead.
    """
    flagged = pd.Series(False, index=totals.index)
    thresholds = {}
    for interval, positions in totals.groupby(strata).groups.items():
        sample = totals.loc[positions].dropna()
        reference = sample if len(sample) >= stratum_min else totals.dropna()
        if reference.empty:
            continue
        median = float(reference.median())
        mad = float((reference - median).abs().median()) * 1.4826
        threshold = median + multiplier * mad
        thresholds[interval] = threshold
        flagged.loc[positions] = totals.loc[positions].gt(threshold)
    return flagged, thresholds


def add_shape_outlier_flags(
    pairs: pd.DataFrame, args: argparse.Namespace
) -> dict[str, Any]:
    """Flag pairs whose shape changes much more than in other pairs of the structure."""
    thresholds: dict[str, Any] = {"pair_outlier_method": args.pair_outlier_method}
    metrics = (
        "shape_rms_displacement_mm_per_year",
        "shape_p95_displacement_mm_per_year",
    )
    for structure, index in pairs.groupby("structure").groups.items():
        for metric in metrics:
            values = pairs.loc[index, metric].replace([np.inf, -np.inf], np.nan)
            if args.pair_outlier_method == "quantile":
                quantile = float(args.shape_rate_outlier_quantile)
                flagged, threshold = quantile_flags(values, quantile)
                key = f"{structure}.{metric}_q{args.shape_rate_outlier_quantile}"
                thresholds[key] = threshold
                pairs.loc[index, f"flag_{metric}_outlier"] = flagged
                continue

            # The annualised rate divides a nearly constant measurement floor by
            # the interval, so one bound on it mostly flags short intervals.
            # Instead, threshold the total displacement within each interval.
            years = pairs.loc[index, "delta_years"]
            flagged, by_interval = stratified_mad_flags(
                values * years,
                years.round(2),
                float(args.pair_outlier_mad_multiplier),
                int(args.pair_interval_stratum_min),
            )
            for interval, threshold in by_interval.items():
                thresholds[
                    f"{structure}.{metric}_total_mm_interval_{interval}"
                ] = threshold
            pairs.loc[index, f"flag_{metric}_outlier"] = flagged
    return thresholds


def pair_quality(
    records: pd.DataFrame, scans: pd.DataFrame, args: argparse.Namespace
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Flag each pair of consecutive scans. A strong pair failure is any of:

    - an extreme volume change: the smoothed volume changes by more than 50% a
      year, as an annualised log change,
    - raw and smoothed volumes that change in opposite directions, both by more
      than 5% a year,
    - a shape outlier: the RMS or 95th percentile vertex displacement after
      rigid alignment is an outlier. With --pair-outlier-method quantile it lies
      above the 0.995 quantile of the annualised displacement of the structure.
      With stratified_mad it lies above the median plus k scaled MADs of the total
      displacement among pairs with the same interval, rounded to 0.01 year.
      Intervals with fewer than --pair-interval-stratum-min pairs use all pairs
      of the structure.
    """
    pairs = adjacent_pairs(records)
    if pairs.empty:
        return pairs, {}

    # Warnings of the two scans of each pair.
    review = scans.set_index(["structure", "scan_id"])["review_mesh_qc_flag"]
    for end in ("source", "target"):
        keys = list(zip(pairs["structure"], pairs[f"{end}_scan_id"]))
        pairs[f"{end}_review_mesh_qc_flag"] = [review.get(key, np.nan) for key in keys]

    add_volume_rates(pairs)
    pairs = shape_measurements(pairs)
    add_change_flags(pairs, args)
    thresholds = add_shape_outlier_flags(pairs, args)

    shape_flags = [column for column in pairs if column.startswith("flag_shape_")]
    source_review = pairs["source_review_mesh_qc_flag"].fillna(True).astype(bool)
    target_review = pairs["target_review_mesh_qc_flag"].fillna(True).astype(bool)
    pairs["flag_pair_involves_review_scan"] = source_review | target_review

    strong = [
        "flag_extreme_volume_jump",
        "flag_raw_smooth_sign_disagreement",
        *shape_flags,
    ]
    pairs["strong_pair_qc_flag"] = pairs[strong].any(axis=1)
    any_flags = [
        "flag_large_volume_jump",
        "flag_surface_area_jump",
        "flag_pair_involves_review_scan",
        *shape_flags,
    ]
    pairs["any_pair_qc_flag"] = pairs[any_flags].any(axis=1)
    return pairs, thresholds


def run_mesh_qc(args: argparse.Namespace) -> None:
    """The mesh-qc sub-command."""
    mesh_root = args.mesh_root.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = args.manifest or mesh_root / "manifests" / "selected_scans.csv"
    structures = tuple(args.structures)

    records = load_records(mesh_root, manifest, structures, args.cohort_filter)
    records.to_csv(output / "input_records.csv", index=False)
    scans, scan_thresholds = scan_quality(records, args)
    pairs, pair_thresholds = pair_quality(records, scans, args)
    scans.to_csv(output / "scan_qc.csv", index=False)
    pairs.to_csv(output / "adjacent_pair_qc.csv", index=False)

    settings = (
        "multi_component_volume_tolerance_pct",
        "pair_outlier_method",
        "shape_rate_outlier_quantile",
        "pair_outlier_mad_multiplier",
        "pair_interval_stratum_min",
        "volume_rate_extreme_pct_per_year",
        "correspondence_volume_error_pct",
        "scan_outlier_mad_multiplier",
    )
    summary = {
        "cohort_filter": args.cohort_filter,
        "structures": list(structures),
        "settings": {key: getattr(args, key) for key in settings},
        "scan_records": int(len(scans)),
        "subjects": int(records["subject_id"].nunique()),
        "hard_flagged_scan_records": int(scans["hard_mesh_qc_flag"].sum()),
        "adjacent_pairs": int(len(pairs)),
        "strong_flagged_pairs": (
            int(pairs["strong_pair_qc_flag"].sum()) if not pairs.empty else 0
        ),
        "scan_thresholds": scan_thresholds,
        "pair_thresholds": pair_thresholds,
    }
    write_json(output / "mesh_qc_summary.json", summary)
    shown = (
        "scan_records",
        "subjects",
        "hard_flagged_scan_records",
        "adjacent_pairs",
        "strong_flagged_pairs",
    )
    print(json.dumps({key: summary[key] for key in shown}, indent=2))


# Cohort selection.


def build_master(
    records: pd.DataFrame, args: argparse.Namespace
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply rules 1 to 4: subjects with a stable diagnosis and two or more scans."""
    scans = records.drop_duplicates("scan_id", keep="first").copy()

    # Rule 1. OASIS-3 scans without a CDR within one year have no visit diagnosis.
    unlabelled = scans["visit_diagnosis"].isna()
    if unlabelled.any():
        print(
            f"  dropping {int(unlabelled.sum())} scan(s) with no visit diagnosis",
            flush=True,
        )
        scans = scans.loc[~unlabelled].copy()
    if args.restrict_diagnoses:
        kept = scans["baseline_diagnosis"].astype(str).isin(args.restrict_diagnoses)
        scans = scans.loc[kept].copy()
        if scans.empty:
            raise ValueError(
                f"no scans left after restricting to {args.restrict_diagnoses}"
            )

    # Rule 2. These are checks, because mesh-qc has already filtered the cohort.
    strict = scans["strict_subject_no_mci"].map(truthy)
    if not args.allow_non_strict_subjects and not strict.all():
        raise ValueError("the strict input contains a subject with an MCI visit")
    allowed = None if args.allowed_diagnoses == ["any"] else set(args.allowed_diagnoses)
    if allowed and not scans["baseline_diagnosis"].isin(allowed).all():
        found = sorted(set(scans["baseline_diagnosis"].dropna()))
        raise ValueError(f"baseline diagnoses outside {sorted(allowed)}: {found}")

    # Rule 3. Keep subjects with a single visit diagnosis.
    visit_sets = scans.groupby("subject_id", sort=True)["visit_diagnosis"].agg(
        lambda values: sorted({str(value) for value in values if pd.notna(value)})
    )
    stable_subjects = set(visit_sets.loc[visit_sets.map(len).eq(1)].index.astype(str))
    is_stable = visit_sets.index.astype(str).isin(stable_subjects)
    changers = (
        visit_sets.loc[~is_stable].rename("observed_visit_diagnoses").reset_index()
    )
    stable = scans.loc[scans["subject_id"].astype(str).isin(stable_subjects)].copy()

    # Rule 4. Keep subjects with at least two scans.
    visits = stable.groupby("subject_id", sort=True)["scan_id"].nunique()
    longitudinal = set(visits.loc[visits.ge(2)].index.astype(str))
    master = stable.loc[stable["subject_id"].astype(str).isin(longitudinal)].copy()
    order = ["subject_id", "visit_month", "visit", "scan_id"]
    master = master.sort_values(order, kind="stable").reset_index(drop=True)

    duplicates = master.loc[
        master.duplicated(["subject_id", "visit_month"], keep=False)
    ]
    if not duplicates.empty:
        if not args.drop_duplicate_visit_months:
            raise ValueError(
                "some subjects have two scans at the same visit month, perhaps repeats "
                "in one session. Pass --drop-duplicate-visit-months to keep the first"
            )
        dropped = len(duplicates) - duplicates["subject_id"].nunique()
        print(f"  dropping {dropped} repeat scan(s) on the same date", flush=True)
        master = master.drop_duplicates(["subject_id", "visit_month"], keep="first")
        master = master.reset_index(drop=True)

    for _, group in master.groupby("subject_id", sort=False):
        if (group["visit_month"].diff().dropna() <= 0).any():
            raise ValueError("the master cohort has visit times that do not increase")

    master["diagnosis"] = master["baseline_diagnosis"]
    labels = {args.negative_diagnosis: 0, args.positive_diagnosis: 1}
    master["label"] = master["diagnosis"].map(labels).fillna(-1).astype(int)
    return master, changers


def blamed_endpoints(
    strong: pd.DataFrame, structure_scans: pd.DataFrame, policy: str
) -> dict[int, tuple[str, ...]]:
    """Choose which scan or scans of each strong pair failure to exclude.

    both_endpoints: both scans. culprit: a scan shared by two failing pairs, or
    else the scan of the pair that has a warning of its own, or else the later
    scan.
    """
    rows = [
        (index, str(row.source_scan_id), str(row.target_scan_id))
        for index, row in enumerate(strong.itertuples(index=False))
    ]
    if policy == "both_endpoints":
        return {index: (source, target) for index, source, target in rows}

    appearances: Counter[str] = Counter()
    for _index, source, target in rows:
        appearances[source] += 1
        appearances[target] += 1
    reviewed = structure_scans.loc[
        flag(structure_scans, "review_mesh_qc_flag"), "scan_id"
    ]
    reviewed = set(reviewed.astype(str))

    blamed: dict[int, tuple[str, ...]] = {}
    for index, source, target in rows:
        shared = [scan for scan in (source, target) if appearances[scan] > 1]
        if shared:
            blamed[index] = tuple(dict.fromkeys(shared))
            continue
        suspects = [scan for scan in (source, target) if scan in reviewed]
        blamed[index] = (suspects[0],) if len(suspects) == 1 else (target,)
    return blamed


def exclusion_reasons(
    structure: str,
    master: pd.DataFrame,
    structure_qc: pd.DataFrame,
    pair_qc: pd.DataFrame,
    policy: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict, list[dict]]:
    """Find the scans to exclude for one structure (rule 5), with the reason of each."""
    candidate_ids = set(master["scan_id"].astype(str))
    hard_rows = flag(structure_qc, "hard_mesh_qc_flag")
    hard = structure_qc.loc[hard_rows, ["scan_id"]].assign(
        reason="hard_mesh_geometry_or_correspondence_failure"
    )

    in_structure = pair_qc["structure"] == structure
    in_master = (
        pair_qc["subject_id"].astype(str).isin(set(master["subject_id"].astype(str)))
    )
    pairs = pair_qc.loc[in_structure & in_master]
    strong = pairs.loc[flag(pairs, "strong_pair_qc_flag")]
    blamed = blamed_endpoints(strong, structure_qc, policy)
    pair_rows = [
        {
            "scan_id": scan_id,
            "reason": "strong_adjacent_shape_or_extreme_volume_failure",
        }
        for position in range(len(strong))
        for scan_id in blamed[position]
        if scan_id in candidate_ids
    ]

    reasons = pd.concat(
        [hard, pd.DataFrame(pair_rows, columns=["scan_id", "reason"])],
        ignore_index=True,
    )
    if reasons.empty:
        reasons = pd.DataFrame(columns=["scan_id", "qc_exclusion_reasons"])
    else:
        joined = reasons.groupby("scan_id", sort=True)["reason"].agg(
            lambda values: ";".join(sorted(set(values)))
        )
        reasons = joined.rename("qc_exclusion_reasons").reset_index()
    return reasons, hard, strong, blamed, pair_rows


def check_keep_table(
    structure: str,
    final: pd.DataFrame,
    structure_qc: pd.DataFrame,
    blamed: dict[int, tuple[str, ...]],
) -> None:
    """Check the kept scans of one structure and raise an error on any problem."""
    kept_ids = set(final["scan_id"].astype(str))
    selected_qc = structure_qc.loc[structure_qc["scan_id"].astype(str).isin(kept_ids)]
    endpoints = {scan for scans in blamed.values() for scan in scans}

    failures = []
    if any(not Path(path).is_file() for path in final["mesh_path_mm"]):
        failures.append("missing_mm_correspondence_meshes")
    if flag(selected_qc, "hard_mesh_qc_flag").any():
        failures.append("hard_qc_failure_in_keep")
    if kept_ids & endpoints:
        failures.append("blamed_pair_endpoint_in_keep")
    if final.groupby("subject_id")["scan_id"].nunique().lt(2).any():
        failures.append("subject_with_fewer_than_two_visits")
    if final["correspondence_topology_hash"].nunique() != 1:
        failures.append("more_than_one_face_array")
    if not final["visit_diagnosis"].eq(final["baseline_diagnosis"]).all():
        failures.append("diagnosis_not_stable")
    if failures:
        raise RuntimeError(f"cohort check failed for {structure}: {failures}")


def structure_cohort(
    structure: str,
    master: pd.DataFrame,
    scan_qc: pd.DataFrame,
    pair_qc: pd.DataFrame,
    mesh_root: Path,
    policy: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Apply rules 5 and 6 for one structure.

    Returns the kept scans, the excluded scans and a summary.
    """
    candidate_ids = set(master["scan_id"].astype(str))
    is_candidate = scan_qc["scan_id"].astype(str).isin(candidate_ids)
    structure_qc = scan_qc.loc[
        (scan_qc["structure"] == structure) & is_candidate
    ].copy()
    if len(structure_qc) != len(candidate_ids):
        raise ValueError(
            f"expected one {structure} QC row per master scan, "
            f"found {len(structure_qc)} for {len(candidate_ids)}"
        )

    # Rule 5. Exclude the scans with a failure or blamed for a strong pair failure.
    reasons, hard, strong, blamed, pair_rows = exclusion_reasons(
        structure, master, structure_qc, pair_qc, policy
    )
    excluded_ids = set(reasons["scan_id"].astype(str))
    kept = master.loc[~master["scan_id"].astype(str).isin(excluded_ids)].copy()

    # Rule 6. Drop subjects left with a single scan.
    counts = kept.groupby("subject_id", sort=True)["scan_id"].nunique()
    single = set(counts.loc[counts.lt(2)].index.astype(str))
    is_single = kept["subject_id"].astype(str).isin(single)
    singleton_rows = kept.loc[is_single].assign(
        qc_exclusion_reasons="fewer_than_two_visits_after_structure_qc"
    )
    final = kept.loc[~is_single].copy()
    order = ["subject_id", "visit_month", "visit", "scan_id"]
    final = final.sort_values(order, kind="stable").reset_index(drop=True)

    # Mesh path, volume and face hash of each kept scan.
    final["structure"] = structure
    final_mm = mesh_root / structure / "minimal_smooth_correspondence" / "final_ply_mm"
    final["mesh_path_mm"] = [
        str(final_mm / f"{scan_id}.ply") for scan_id in final["scan_id"]
    ]
    values = structure_qc.set_index("scan_id")
    final["correspondence_volume_mm3"] = final["scan_id"].map(
        values["correspondence_volume_actual_mm3"]
    )
    final["correspondence_topology_hash"] = final["scan_id"].map(
        values["correspondence_topology_hash"]
    )
    check_keep_table(structure, final, structure_qc, blamed)

    excluded = pd.concat(
        [
            reasons.merge(master, on="scan_id", how="left", validate="one_to_one"),
            singleton_rows,
        ],
        ignore_index=True,
        sort=False,
    )
    subjects_by_diagnosis = final.drop_duplicates("subject_id")[
        "diagnosis"
    ].value_counts()
    summary = {
        "scans": int(final["scan_id"].nunique()),
        "subjects": int(final["subject_id"].nunique()),
        "subjects_by_diagnosis": subjects_by_diagnosis.sort_index()
        .astype(int)
        .to_dict(),
        "hard_mesh_scans": int(len(hard)),
        "strong_pairs": int(len(strong)),
        "strong_pair_excluded_scans": int(len({row["scan_id"] for row in pair_rows})),
        "post_qc_single_scan_rows": int(len(singleton_rows)),
        "subjects_removed_from_master": int(
            master["subject_id"].nunique() - final["subject_id"].nunique()
        ),
    }
    return final, excluded, summary


def run_select(args: argparse.Namespace) -> None:
    """The select sub-command."""
    qc_dir = args.mesh_qc_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    records = pd.read_csv(
        qc_dir / "input_records.csv",
        dtype={"scan_id": str, "subject_id": str, "visit": str},
    )
    scan_qc = pd.read_csv(
        qc_dir / "scan_qc.csv", dtype={"scan_id": str, "subject_id": str}
    )
    pair_qc = pd.read_csv(
        qc_dir / "adjacent_pair_qc.csv",
        dtype={"source_scan_id": str, "target_scan_id": str, "subject_id": str},
    )

    master, changers = build_master(records, args)
    columns = [
        "scan_id",
        "subject_id",
        "diagnosis",
        "label",
        "baseline_diagnosis",
        "visit_diagnosis",
        "visit",
        "visit_month",
        "age_years",
        "strict_subject_no_mci",
    ]
    master.loc[:, columns].to_csv(output / "master.csv", index=False)
    changers.to_csv(output / "excluded_diagnosis_changers.csv", index=False)

    policy_keys = (
        "allowed_diagnoses",
        "allow_non_strict_subjects",
        "restrict_diagnoses",
        "drop_duplicate_visit_months",
        "pair_exclusion_policy",
        "negative_diagnosis",
        "positive_diagnosis",
    )
    master_diagnoses = master.drop_duplicates("subject_id")["diagnosis"].value_counts()
    summary: dict[str, Any] = {
        "policy": {key: getattr(args, key) for key in policy_keys},
        "master": {
            "scans": int(len(master)),
            "subjects": int(master["subject_id"].nunique()),
            "diagnosis_changers": int(len(changers)),
            "subjects_by_diagnosis": master_diagnoses.sort_index()
            .astype(int)
            .to_dict(),
        },
        "structures": {},
    }

    mesh_root = args.mesh_root.expanduser().resolve()
    keep_columns = columns + [
        "structure",
        "mesh_path_mm",
        "correspondence_volume_mm3",
        "correspondence_topology_hash",
    ]
    excluded_columns = (
        "scan_id",
        "subject_id",
        "visit",
        "visit_month",
        "baseline_diagnosis",
        "visit_diagnosis",
        "qc_exclusion_reasons",
    )
    for structure in args.structures:
        final, excluded, structure_summary = structure_cohort(
            structure, master, scan_qc, pair_qc, mesh_root, args.pair_exclusion_policy
        )
        final.loc[:, keep_columns].to_csv(output / f"{structure}_keep.csv", index=False)
        present = [column for column in excluded_columns if column in excluded]
        excluded.loc[:, present].to_csv(
            output / f"{structure}_excluded.csv", index=False
        )
        summary["structures"][structure] = structure_summary

    write_json(output / "selection_summary.json", summary)
    print(json.dumps(summary, indent=2, default=str))


# Command line.


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser with the mesh-qc and select sub-commands."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    mesh = sub.add_parser(
        "mesh-qc",
        help="check each scan and each pair of consecutive scans (reads meshes only)",
    )
    mesh.add_argument(
        "--mesh-root",
        required=True,
        type=Path,
        help="the --output-root of the meshes.py run",
    )
    mesh.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="scan list (default: <mesh-root>/manifests/selected_scans.csv)",
    )
    mesh.add_argument(
        "--output-dir", required=True, type=Path, help="folder for the QC tables"
    )
    mesh.add_argument("--structures", nargs="+", default=list(STRUCTURES))
    mesh.add_argument(
        "--cohort-filter",
        choices=("strict_no_mci", "all"),
        default="strict_no_mci",
        help="strict_no_mci: CN or AD at baseline and no MCI visit. "
        "all: every meshed scan",
    )
    mesh.add_argument(
        "--multi-component-volume-tolerance-pct",
        type=float,
        default=0.0,
        help="extra pieces that hold at most this %% of the volume give a warning, "
        "not a failure (0 for ADNI in the paper, 1.0 for the external cohorts)",
    )
    mesh.add_argument(
        "--pair-outlier-method",
        choices=("quantile", "stratified_mad"),
        default="quantile",
        help="quantile for ADNI in the paper, stratified_mad for the external cohorts",
    )
    mesh.add_argument("--shape-rate-outlier-quantile", type=float, default=0.995)
    mesh.add_argument("--pair-outlier-mad-multiplier", type=float, default=8.0)
    mesh.add_argument("--pair-interval-stratum-min", type=int, default=30)
    mesh.add_argument(
        "--volume-rate-warning-pct-per-year",
        type=float,
        default=20.0,
        help="flag in adjacent_pair_qc.csv only, does not exclude scans",
    )
    mesh.add_argument("--volume-rate-extreme-pct-per-year", type=float, default=50.0)
    mesh.add_argument(
        "--surface-area-jump-warning-pct",
        type=float,
        default=20.0,
        help="flag in adjacent_pair_qc.csv only, does not exclude scans",
    )
    mesh.add_argument("--scan-outlier-mad-multiplier", type=float, default=5.0)
    mesh.add_argument(
        "--correspondence-volume-error-pct",
        type=float,
        default=1.0,
        help="a correspondence volume further than this %% "
        "from the smoothed volume is a failure",
    )

    select = sub.add_parser(
        "select", help="apply the cohort rules and write the master and keep tables"
    )
    select.add_argument(
        "--mesh-qc-dir", required=True, type=Path, help="the --output-dir of mesh-qc"
    )
    select.add_argument(
        "--mesh-root",
        required=True,
        type=Path,
        help="the --output-root of the meshes.py run",
    )
    select.add_argument(
        "--output-dir", required=True, type=Path, help="folder for the cohort tables"
    )
    select.add_argument("--structures", nargs="+", default=list(STRUCTURES))
    select.add_argument(
        "--allowed-diagnoses",
        nargs="+",
        default=["CN", "AD"],
        help="baseline diagnoses, or any",
    )
    select.add_argument(
        "--allow-non-strict-subjects",
        action="store_true",
        help="skip the check that no subject has an MCI visit",
    )
    select.add_argument(
        "--restrict-diagnoses",
        nargs="+",
        default=None,
        help="keep only these baseline diagnoses",
    )
    select.add_argument(
        "--drop-duplicate-visit-months",
        action="store_true",
        help="keep the first of two scans of a subject at the same visit time",
    )
    select.add_argument(
        "--pair-exclusion-policy",
        choices=("both_endpoints", "culprit"),
        default="both_endpoints",
        help="both_endpoints for ADNI in the paper, culprit for the external cohorts",
    )
    select.add_argument(
        "--negative-diagnosis", default="CN", help="diagnosis with label 0"
    )
    select.add_argument(
        "--positive-diagnosis", default="AD", help="diagnosis with label 1"
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    commands = {"mesh-qc": run_mesh_qc, "select": run_select}
    commands[args.command](args)


if __name__ == "__main__":
    main()
