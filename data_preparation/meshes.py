#!/usr/bin/env python3
"""Turn SynthSeg label maps into surfaces, then into meshes in vertex correspondence.

There is one sub-command per stage. Each stage reads the files of the previous
stage under --output-root:

  manifest     match the SynthSeg segmentations with the scan table of clinical.py
  raw          marching cubes of each structure's label, kept for quality control only
  raw-gate     stop unless every raw mesh was made, or --allow-partial-cohort is given
  smooth       Gaussian smoothing (sigma 0.5 voxel) of the largest piece of the label,
               then the smallest repair that makes the surface watertight
  smooth-gate  stop unless every smoothed mesh is watertight, or --allow-partial-cohort
  prepare      centre each surface on its bounding box, scale all by one factor
  rigid        ShapeWorks rigid alignment to the medoid surface (ShapeWorks environment)
  correspond   Deformetrica atlas or registration to a template, volume rescaling and
               conversion back to mm (Deformetrica environment)
  validate     counts, identical faces and volume preservation

With --reference-root, the output root of another run, a cohort reuses that run's
common scale, rigid reference surface and template. Its meshes then share the
vertices, faces and frame of the reference cohort. This is how the external
cohorts were put in the space of the ADNI training cohort.

Output layout for each structure, under --output-root:

  manifests/selected_scans.csv                  scans to mesh, with their table columns
  <structure>/raw_ply/<scan>.ply                marching-cubes surface of the label
  <structure>/minimal_smooth_ply/<scan>.ply     smoothed surface, mm, scanner frame
  <structure>/minimal_smooth_prepared_ply/      centred and scaled surfaces
  <structure>/minimal_smooth_rigid_ply/         rigidly aligned surfaces
  <structure>/minimal_smooth_correspondence/
      input_vtk/, deformetrica/                 Deformetrica input and output
      template.vtk                              the template, in the scaled frame
      final_ply/<scan>.ply                      meshes in correspondence, scaled frame
      final_ply_mm/<scan>.ply                   the same in mm: the dataset meshes
  <structure>/raw_mesh_qc.csv, minimal_smooth_qc.csv, mesh_qc.csv,
      prepare_*.json, prepare_*.csv, rigid_*.json, rigid_*.csv
  reports/*.json                                one summary per stage
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import platform
import re
import shutil
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

# The prepare stage scales surfaces so that the largest one spans
# 1 / GLOBAL_SCALE_BUFFER of the unit length.
GLOBAL_SCALE_BUFFER = 1.2
SUCCESS_STATUSES = frozenset({"ok", "skipped_existing"})
RECONSTRUCTION_SUBJECT = re.compile(r"__subject_(.+)\.vtk$")
ANY_DIAGNOSIS = "any"
DIAGNOSIS_CHOICES = ("CN", "MCI", "AD")


@dataclass(frozen=True)
class StructureSpec:
    """A structure to mesh and its SynthSeg label."""

    name: str
    label: int
    display_name: str


STRUCTURES: dict[str, StructureSpec] = {
    "left_hippocampus": StructureSpec("left_hippocampus", 17, "Left hippocampus"),
    "left_lateral_ventricle": StructureSpec(
        "left_lateral_ventricle", 4, "Left lateral ventricle"
    ),
    "right_hippocampus": StructureSpec("right_hippocampus", 53, "Right hippocampus"),
    "right_lateral_ventricle": StructureSpec(
        "right_lateral_ventricle", 43, "Right lateral ventricle"
    ),
}
DEFAULT_STRUCTURES = ("left_hippocampus", "left_lateral_ventricle")


@dataclass(frozen=True)
class MeshTask:
    """One surface to extract: one scan and one structure."""

    scan_id: str
    subject_id: str
    visit: str
    diagnosis: str
    segmentation_path: str
    structure_name: str
    label: int
    raw_path: str
    smooth_path: str = ""
    gaussian_sigma: float = 0.5
    closing_iterations: int = 0
    fill_holes: bool = False
    crop_margin: int = 4
    component_policy: str = "largest"
    overwrite: bool = False


# Paths and small helpers.


def print_header(title: str) -> None:
    """Print the name of a stage."""
    print(f"\n{title}", flush=True)


def write_json(path: Path, payload: Any) -> None:
    """Write a JSON file, creating its folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_table(path: Path):
    """Read a CSV table with the identifiers as text."""
    import pandas as pd

    text_columns = {"scan_id": "string", "subject_id": "string", "visit": "string"}
    return pd.read_csv(path, dtype=text_columns)


def save_table(frame, path: Path) -> None:
    """Write a table as CSV, creating its folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def reports_dir(root: Path) -> Path:
    return root / "reports"


def selected_manifest_path(root: Path) -> Path:
    return root / "manifests" / "selected_scans.csv"


def structure_root(root: Path, structure: str) -> Path:
    return root / structure


def raw_ply_dir(root: Path, structure: str) -> Path:
    return structure_root(root, structure) / "raw_ply"


def smooth_ply_dir(root: Path, structure: str) -> Path:
    return structure_root(root, structure) / "minimal_smooth_ply"


def prepared_ply_dir(root: Path, structure: str) -> Path:
    return structure_root(root, structure) / "minimal_smooth_prepared_ply"


def rigid_ply_dir(root: Path, structure: str) -> Path:
    return structure_root(root, structure) / "minimal_smooth_rigid_ply"


def correspondence_root(root: Path, structure: str) -> Path:
    return structure_root(root, structure) / "minimal_smooth_correspondence"


def final_ply_dir(root: Path, structure: str) -> Path:
    return correspondence_root(root, structure) / "final_ply"


def final_ply_mm_dir(root: Path, structure: str) -> Path:
    return correspondence_root(root, structure) / "final_ply_mm"


def prepare_metadata_path(root: Path, structure: str) -> Path:
    return structure_root(root, structure) / "prepare_metadata.json"


def rigid_metadata_path(root: Path, structure: str) -> Path:
    return structure_root(root, structure) / "rigid_metadata.json"


def parse_structures(values: Sequence[str] | None) -> list[StructureSpec]:
    """Return the structures to process. "all" means every known structure."""
    names = list(values or DEFAULT_STRUCTURES)
    if "all" in names:
        names = list(STRUCTURES)
    return [STRUCTURES[name] for name in dict.fromkeys(names)]


def parse_diagnoses(values: Sequence[str] | None) -> list[str]:
    """Return the visit diagnoses to mesh. "any" keeps every scan with a table row."""
    diagnoses = [str(value).upper() for value in (values or ("CN", "AD"))]
    if ANY_DIAGNOSIS.upper() in diagnoses:
        return [ANY_DIAGNOSIS]
    if "ALL" in diagnoses:
        diagnoses = list(DIAGNOSIS_CHOICES)
    invalid = sorted(set(diagnoses).difference(DIAGNOSIS_CHOICES))
    if invalid:
        raise ValueError(f"unsupported diagnoses: {invalid}")
    return list(dict.fromkeys(diagnoses))


def true_values(series):
    """Read a boolean column written to CSV."""
    return series.map(lambda value: str(value).strip().lower() in {"1", "true", "yes"})


def load_mesh(path: Path):
    """Read a mesh with trimesh, without any processing."""
    import trimesh

    return trimesh.load(path, force="mesh", process=False)


# Manifest.


def discover_segmentations(segmentation_root: Path):
    """List every <scan_id>/<scan_id>.synthseg.mgz, as written by run_synthseg.sh."""
    import pandas as pd

    records = [
        {"scan_id": path.parent.name, "segmentation_path": str(path)}
        for path in sorted(segmentation_root.glob("*/*.synthseg.mgz"))
    ]
    if not records:
        raise FileNotFoundError(f"no SynthSeg segmentations under {segmentation_root}")
    return pd.DataFrame(records)


def run_stage_manifest(args: argparse.Namespace) -> None:
    """Join the segmentations and the scan table, keep the requested visit diagnoses,
    and mark the subjects with an MCI visit."""
    import pandas as pd

    print_header("Stage: manifest")
    root = Path(args.output_root).resolve()
    diagnoses = parse_diagnoses(args.diagnoses)
    scans = pd.read_csv(
        args.scans, dtype={"scan_id": str, "subject_id": str, "visit": str}
    )
    required = {
        "scan_id",
        "subject_id",
        "visit",
        "visit_month",
        "age",
        "visit_diagnosis",
        "baseline_diagnosis",
    }
    missing = sorted(required.difference(scans.columns))
    if missing:
        raise ValueError(
            f"{args.scans} lacks the columns {missing}. Write it with clinical.py"
        )

    segments = discover_segmentations(Path(args.segmentation_root).resolve())
    merged = segments.merge(scans, on="scan_id", how="left", indicator=True)
    matched = merged[merged["_merge"].eq("both")].drop(columns="_merge").copy()
    unmatched_segments = merged.loc[
        merged["_merge"].ne("both"), ["scan_id", "segmentation_path"]
    ]

    # A subject is "strict" when none of its segmented scans has an MCI visit
    # diagnosis. The flag uses every matched scan, before any filtering, and the
    # cohort rules of qc.py read it.
    has_mci = matched.groupby("subject_id")["visit_diagnosis"].transform(
        lambda values: values.fillna("").eq("MCI").any()
    )
    matched["strict_subject_no_mci"] = ~has_mci

    if diagnoses == [ANY_DIAGNOSIS]:
        eligible = matched.copy()
    else:
        eligible = matched[matched["visit_diagnosis"].isin(diagnoses)].copy()
    if args.strict_no_mci_subjects:
        eligible = eligible[eligible["strict_subject_no_mci"]].copy()
    if args.subjects_file:
        # Trial runs on a few subjects. A full run leaves this out.
        lines = Path(args.subjects_file).read_text().splitlines()
        wanted = {line.strip() for line in lines if line.strip()}
        eligible = eligible[eligible["subject_id"].astype(str).isin(wanted)].copy()

    order = ["subject_id", "visit_month", "visit"]
    eligible = eligible.sort_values(order, kind="stable").reset_index(drop=True)
    if eligible.empty:
        raise RuntimeError("no scans remain after the diagnosis and subject filters")

    save_table(eligible, selected_manifest_path(root))
    save_table(unmatched_segments, root / "manifests" / "unmatched_segmentations.csv")
    diagnosis_counts = eligible["visit_diagnosis"].value_counts(dropna=False)
    summary = {
        "total_segmentations": int(len(segments)),
        "scan_table_rows": int(len(scans)),
        "matched_scans": int(len(matched)),
        "unmatched_segmentations": int(len(unmatched_segments)),
        "selected_scans": int(len(eligible)),
        "selected_subjects": int(eligible["subject_id"].nunique()),
        "diagnoses": diagnoses,
        "strict_no_mci_subjects": bool(args.strict_no_mci_subjects),
        "subjects_file": bool(args.subjects_file),
        "structures": [asdict(spec) for spec in parse_structures(args.structures)],
        "selected_diagnosis_counts": diagnosis_counts.astype(int).to_dict(),
    }
    write_json(reports_dir(root) / "manifest_summary.json", summary)
    print(json.dumps(summary, indent=2, default=str))


# Raw and smoothed surfaces.


def component_summary(mask):
    """Return the number of pieces of a mask, their sizes and the label image."""
    import numpy as np
    from scipy import ndimage

    labels, count = ndimage.label(mask)
    if count == 0:
        return 0, [], mask.astype(bool)
    sizes = ndimage.sum(mask, labels, index=np.arange(1, count + 1))
    return int(count), [int(value) for value in sizes], labels


def largest_component(mask):
    """Keep the largest connected piece of a mask."""
    import numpy as np

    count, sizes, labels = component_summary(mask)
    if count == 0:
        return mask.astype(bool), count, sizes
    return labels == (int(np.argmax(sizes)) + 1), count, sizes


def crop_and_pad(mask, margin: int):
    """Crop a mask to the label's bounding box plus margin, then pad by one voxel."""
    import numpy as np

    coordinates = np.argwhere(mask)
    if coordinates.size == 0:
        raise ValueError("the requested SynthSeg label is empty")
    lower = np.maximum(coordinates.min(axis=0) - margin, 0)
    upper = np.minimum(coordinates.max(axis=0) + margin + 1, mask.shape)
    cropped = mask[lower[0] : upper[0], lower[1] : upper[1], lower[2] : upper[2]]
    return np.pad(cropped, 1, mode="constant", constant_values=False), lower - 1


def mesh_qc(mesh) -> dict[str, Any]:
    """Return counts, watertightness, Euler number, area and volume of a mesh."""
    import numpy as np

    components = mesh.split(only_watertight=False)
    return {
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "mesh_components": int(len(components)),
        "watertight": bool(mesh.is_watertight),
        "euler_number": int(mesh.euler_number),
        "surface_area_mm2": float(mesh.area),
        "mesh_volume_mm3": abs(float(mesh.volume)) if len(mesh.faces) else math.nan,
        "finite_vertices": bool(np.isfinite(mesh.vertices).all()),
    }


def mesh_from_binary_mask(
    image,
    mask,
    *,
    mode: str,
    gaussian_sigma: float,
    closing_iterations: int,
    fill_holes: bool,
    crop_margin: int,
    component_policy: str,
):
    """Run marching cubes at level 0.5 on a binary mask, in scanner coordinates (mm).

    mode "raw" uses the mask itself. mode "minimal_smooth" keeps the largest
    connected piece, optionally closes it and fills its holes, then applies a
    Gaussian filter with gaussian_sigma voxels.
    """
    import nibabel as nib
    import numpy as np
    import trimesh
    from scipy import ndimage
    from skimage import measure

    source_components, source_sizes, _ = component_summary(mask)
    working, origin = crop_and_pad(mask.astype(bool), crop_margin)
    post_components, post_sizes = source_components, source_sizes

    if mode == "minimal_smooth":
        if component_policy == "largest":
            working, post_components, post_sizes = largest_component(working)
        elif component_policy == "error" and source_components != 1:
            raise ValueError(f"expected one mask piece but found {source_components}")
        if closing_iterations > 0:
            working = ndimage.binary_closing(working, iterations=closing_iterations)
        if fill_holes:
            working = ndimage.binary_fill_holes(working)
        if closing_iterations > 0 or fill_holes:
            working, post_components, post_sizes = largest_component(working)
        field = ndimage.gaussian_filter(
            working.astype(np.float32), sigma=gaussian_sigma
        )
    elif mode == "raw":
        field = working.astype(np.float32)
    else:
        raise ValueError(f"unsupported mesh mode: {mode}")

    if field.min() > 0.5 or field.max() < 0.5:
        raise ValueError(
            "the marching-cubes level 0.5 is outside the cropped field range"
        )
    vertices, faces, _normals, _values = measure.marching_cubes(field, level=0.5)
    world_vertices = nib.affines.apply_affine(image.affine, vertices + origin)
    mesh = trimesh.Trimesh(vertices=world_vertices, faces=faces, process=False)
    metadata = {
        "source_voxel_components": source_components,
        "source_component_sizes": "|".join(str(value) for value in source_sizes),
        "post_smooth_voxel_components": post_components,
        "post_smooth_component_sizes": "|".join(str(value) for value in post_sizes),
        **mesh_qc(mesh),
    }
    return mesh, metadata


def minimally_repair_to_watertight_mesh(image, mask, task: MeshTask):
    """Smooth as requested, and repair only if the surface is not watertight.

    The repairs are tried in order: voxel hole filling, then one-voxel closing
    with hole filling, then filling the holes of the last mesh. A surface that
    is still open raises an error, so it never reaches the correspondence stage.
    """
    import trimesh

    # Each candidate is (name, closing iterations, fill holes). Candidates that
    # repeat earlier settings are skipped.
    candidates = [
        (
            "requested_minimal_smoothing",
            int(task.closing_iterations),
            bool(task.fill_holes),
        )
    ]
    if not task.fill_holes:
        candidates.append(
            ("minimal_voxel_hole_fill", int(task.closing_iterations), True)
        )
    if task.closing_iterations < 1 or not task.fill_holes:
        closing = max(1, int(task.closing_iterations))
        candidates.append(("minimal_one_voxel_closing_and_fill", closing, True))
    unique: list[tuple[str, int, bool]] = []
    seen: set[tuple[int, bool]] = set()
    for candidate in candidates:
        if candidate[1:] not in seen:
            unique.append(candidate)
            seen.add(candidate[1:])

    attempts: list[str] = []
    last_mesh, last_metadata = None, None
    for strategy, closing_iterations, fill_holes in unique:
        mesh, metadata = mesh_from_binary_mask(
            image,
            mask,
            mode="minimal_smooth",
            gaussian_sigma=task.gaussian_sigma,
            closing_iterations=closing_iterations,
            fill_holes=fill_holes,
            crop_margin=task.crop_margin,
            component_policy=task.component_policy,
        )
        attempts.append(strategy)
        metadata.update(
            {
                "watertight_strategy": strategy,
                "effective_closing_iterations": closing_iterations,
                "effective_fill_holes": fill_holes,
                "watertight_attempt_count": len(attempts),
                "watertight_attempts": "|".join(attempts),
            }
        )
        if mesh.is_watertight:
            return mesh, metadata
        last_mesh, last_metadata = mesh, metadata

    # Last resort: fill the holes of the last mesh.
    if last_mesh is None or last_metadata is None:
        raise RuntimeError("no smoothing candidate was made")
    repaired = last_mesh.copy()
    trimesh.repair.fill_holes(repaired)
    repaired.remove_unreferenced_vertices()
    repaired_metadata = {
        **last_metadata,
        **mesh_qc(repaired),
        "watertight_strategy": "minimal_voxel_repair_then_mesh_hole_fill",
        "watertight_attempt_count": len(attempts) + 1,
        "watertight_attempts": "|".join([*attempts, "mesh_hole_fill"]),
    }
    if repaired.is_watertight:
        return repaired, repaired_metadata
    raise ValueError(
        "minimal smoothing could not make a watertight mesh after voxel hole filling, "
        "one-voxel closing and mesh hole filling"
    )


def task_record(task: MeshTask) -> dict[str, Any]:
    """Return the first columns of a QC row for one task."""
    return {
        "scan_id": task.scan_id,
        "subject_id": task.subject_id,
        "visit": task.visit,
        "diagnosis": task.diagnosis,
        "structure": task.structure_name,
        "label": task.label,
        "segmentation_path": task.segmentation_path,
        "raw_ply": task.raw_path,
        "status": "started",
        "error": "",
    }


def failure(exc: Exception) -> dict[str, Any]:
    """Return the QC columns of a failed task."""
    return {
        "status": "failed",
        "error": f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc(),
    }


def read_label_mask(task: MeshTask, result: dict[str, Any]):
    """Read the segmentation and return the image and the mask of the task's label."""
    import nibabel as nib
    import numpy as np

    image = nib.load(task.segmentation_path)
    mask = np.asanyarray(image.dataobj) == task.label
    voxel_volume = abs(float(np.linalg.det(image.affine[:3, :3])))
    result["mask_voxels"] = int(mask.sum())
    result["mask_volume_mm3"] = float(mask.sum() * voxel_volume)
    result["voxel_volume_mm3"] = voxel_volume
    if not mask.any():
        raise ValueError("the requested SynthSeg label is empty")
    return image, mask


def process_raw_mesh_task(task: MeshTask) -> dict[str, Any]:
    """Make the raw surface of one scan and structure."""
    result = task_record(task)
    try:
        raw_path = Path(task.raw_path)
        if raw_path.is_file() and not task.overwrite:
            existing = mesh_qc(load_mesh(raw_path))
            result.update({f"raw_{key}": value for key, value in existing.items()})
            result["status"] = "skipped_existing"
            return result

        image, mask = read_label_mask(task, result)
        # Raw surfaces keep every piece and are never smoothed. They serve QC only.
        raw_mesh, raw_meta = mesh_from_binary_mask(
            image,
            mask,
            mode="raw",
            gaussian_sigma=0.0,
            closing_iterations=0,
            fill_holes=False,
            crop_margin=4,
            component_policy="largest",
        )
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_mesh.export(raw_path)
        result.update({f"raw_{key}": value for key, value in raw_meta.items()})
        result["status"] = "ok"
    except Exception as exc:
        result.update(failure(exc))
    return result


def process_smooth_task(task: MeshTask) -> dict[str, Any]:
    """Make the smoothed watertight surface of one scan and structure."""
    result = task_record(task)
    result.update(
        {
            "minimal_smooth_ply": task.smooth_path,
            "gaussian_sigma_voxels": task.gaussian_sigma,
            "closing_iterations": task.closing_iterations,
            "fill_holes": task.fill_holes,
            "crop_margin_voxels": task.crop_margin,
            "component_policy": task.component_policy,
        }
    )
    try:
        smooth_path = Path(task.smooth_path)
        if not Path(task.raw_path).is_file():
            raise FileNotFoundError(
                f"the raw mesh is needed before smoothing: {task.raw_path}"
            )
        if smooth_path.is_file() and not task.overwrite:
            existing = load_mesh(smooth_path)
            if existing.is_watertight:
                qc = mesh_qc(existing)
                result.update({f"smooth_{key}": value for key, value in qc.items()})
                result["smooth_watertight_strategy"] = "existing_verified_watertight"
                result["status"] = "skipped_existing"
                return result
            result["replaced_existing_non_watertight_smooth"] = True

        image, mask = read_label_mask(task, result)
        smooth_mesh, smooth_meta = minimally_repair_to_watertight_mesh(
            image, mask, task
        )
        smooth_path.parent.mkdir(parents=True, exist_ok=True)
        smooth_mesh.export(smooth_path)
        result.update({f"smooth_{key}": value for key, value in smooth_meta.items()})
        mask_volume = result["mask_volume_mm3"]
        result["smooth_vs_mask_volume_pct"] = (
            100.0 * (smooth_meta["mesh_volume_mm3"] - mask_volume) / mask_volume
        )
        result["status"] = "ok"
    except Exception as exc:
        result.update(failure(exc))
    return result


def run_tasks(
    tasks: Sequence[MeshTask],
    workers: int,
    function: Callable[[MeshTask], dict],
    description: str,
):
    """Run mesh tasks, in parallel when workers > 1, and return their QC rows."""
    import pandas as pd

    def report(index: int, record: dict, task: MeshTask) -> None:
        print(
            f"  [{index} of {len(tasks)}] {record['status']}: "
            f"{task.structure_name}, {task.scan_id}",
            flush=True,
        )

    print(f"{description}: {len(tasks)} task(s) with {workers} worker(s).", flush=True)
    records: list[dict[str, Any]] = []
    if workers <= 1:
        for index, task in enumerate(tasks, start=1):
            records.append(function(task))
            report(index, records[-1], task)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(function, task): task for task in tasks}
            for index, future in enumerate(as_completed(futures), start=1):
                records.append(future.result())
                report(index, records[-1], futures[future])

    frame = pd.DataFrame(records)
    if frame.empty:
        return frame
    order = ["structure", "subject_id", "visit", "scan_id"]
    return frame.sort_values(order, kind="stable").reset_index(drop=True)


def update_combined_mesh_qc(root: Path, structures: Sequence[StructureSpec]) -> None:
    """Write <structure>/mesh_qc.csv: the raw stage columns and the smooth_* columns."""
    import pandas as pd

    for spec in structures:
        raw_path = structure_root(root, spec.name) / "raw_mesh_qc.csv"
        smooth_path = structure_root(root, spec.name) / "minimal_smooth_qc.csv"
        if not raw_path.is_file():
            continue

        raw = load_table(raw_path).rename(
            columns={
                "status": "raw_status",
                "error": "raw_error",
                "traceback": "raw_traceback",
            }
        )
        ready = raw["raw_status"].map(
            lambda value: "raw_ready" if value in SUCCESS_STATUSES else "raw_failed"
        )
        if smooth_path.is_file():
            smooth = load_table(smooth_path)
            keep = [
                "scan_id",
                "structure",
                "minimal_smooth_ply",
                "status",
                "error",
                "traceback",
            ]
            keep += [
                column for column in smooth.columns if column.startswith("smooth_")
            ]
            extra = (
                "smooth_vs_mask_volume_pct",
                "replaced_existing_non_watertight_smooth",
            )
            keep += [column for column in extra if column in smooth]
            present = [column for column in keep if column in smooth.columns]
            smooth = smooth.loc[:, list(dict.fromkeys(present))].rename(
                columns={
                    "status": "smooth_status",
                    "error": "smooth_error",
                    "traceback": "smooth_traceback",
                }
            )
            combined = raw.merge(smooth, on=["scan_id", "structure"], how="left")
            combined["status"] = combined["smooth_status"].fillna(ready)
        else:
            combined = raw.copy()
            combined["smooth_status"] = pd.NA
            combined["status"] = ready
        save_table(combined, structure_root(root, spec.name) / "mesh_qc.csv")


def run_stage_raw(args: argparse.Namespace) -> None:
    """Make the raw surfaces: marching cubes of each label."""
    print_header("Stage: raw surfaces (marching cubes of the label)")
    root = Path(args.output_root).resolve()
    structures = parse_structures(args.structures)
    manifest = load_table(selected_manifest_path(root))

    tasks = [
        MeshTask(
            scan_id=str(row["scan_id"]),
            subject_id=str(row["subject_id"]),
            visit=str(row["visit"]),
            diagnosis=str(row["visit_diagnosis"]),
            segmentation_path=str(row["segmentation_path"]),
            structure_name=spec.name,
            label=spec.label,
            raw_path=str(raw_ply_dir(root, spec.name) / f"{row['scan_id']}.ply"),
            overwrite=bool(args.overwrite),
        )
        for spec in structures
        for row in manifest.to_dict("records")
    ]
    qc = run_tasks(
        tasks, max(1, int(args.workers)), process_raw_mesh_task, "Creating raw meshes"
    )

    for spec in structures:
        save_table(
            qc[qc["structure"].eq(spec.name)],
            structure_root(root, spec.name) / "raw_mesh_qc.csv",
        )
    update_combined_mesh_qc(root, structures)
    summary = {
        spec.name: qc.loc[qc["structure"].eq(spec.name), "status"]
        .value_counts()
        .astype(int)
        .to_dict()
        for spec in structures
    }
    write_json(reports_dir(root) / "raw_mesh_summary.json", summary)
    print(json.dumps(summary, indent=2))


def run_stage_smooth(args: argparse.Namespace) -> None:
    """Make the minimally smoothed watertight surfaces."""
    import pandas as pd

    print_header("Stage: minimally smoothed watertight surfaces")
    root = Path(args.output_root).resolve()
    structures = parse_structures(args.structures)
    summary: dict[str, Any] = {}

    for spec in structures:
        raw_qc_path = structure_root(root, spec.name) / "raw_mesh_qc.csv"
        if not raw_qc_path.is_file():
            raise FileNotFoundError(f"run the raw stage first: {raw_qc_path}")

        # A scan whose raw surface failed is blocked. The others become tasks.
        tasks: list[MeshTask] = []
        blocked: list[dict[str, Any]] = []
        for row in load_table(raw_qc_path).to_dict("records"):
            smooth_path = smooth_ply_dir(root, spec.name) / f"{row['scan_id']}.ply"
            if str(row.get("status", "")) not in SUCCESS_STATUSES:
                blocked.append(
                    {
                        "scan_id": str(row["scan_id"]),
                        "subject_id": str(row.get("subject_id", "")),
                        "visit": str(row.get("visit", "")),
                        "diagnosis": str(row.get("diagnosis", "")),
                        "structure": spec.name,
                        "label": spec.label,
                        "segmentation_path": str(row.get("segmentation_path", "")),
                        "raw_ply": str(row.get("raw_ply", "")),
                        "minimal_smooth_ply": str(smooth_path),
                        "status": "blocked_by_raw_failure",
                        "error": f"raw mesh status is {row.get('status')}: "
                        f"{row.get('error', '')}",
                    }
                )
                continue
            tasks.append(
                MeshTask(
                    scan_id=str(row["scan_id"]),
                    subject_id=str(row["subject_id"]),
                    visit=str(row["visit"]),
                    diagnosis=str(row["diagnosis"]),
                    segmentation_path=str(row["segmentation_path"]),
                    structure_name=spec.name,
                    label=spec.label,
                    raw_path=str(row["raw_ply"]),
                    smooth_path=str(smooth_path),
                    gaussian_sigma=float(args.gaussian_sigma),
                    closing_iterations=int(args.closing_iterations),
                    fill_holes=bool(args.fill_holes),
                    crop_margin=int(args.crop_margin),
                    component_policy=args.component_policy,
                    overwrite=bool(args.overwrite),
                )
            )

        task_qc = run_tasks(
            tasks,
            max(1, int(args.workers)),
            process_smooth_task,
            f"Creating minimally smoothed {spec.display_name} meshes",
        )
        frames = [
            frame for frame in (task_qc, pd.DataFrame(blocked)) if not frame.empty
        ]
        if frames:
            structure_qc = pd.concat(frames, ignore_index=True, sort=False)
        else:
            structure_qc = pd.DataFrame()
        if not structure_qc.empty:
            order = ["structure", "subject_id", "visit", "scan_id"]
            structure_qc = structure_qc.sort_values(order, kind="stable")
        save_table(
            structure_qc, structure_root(root, spec.name) / "minimal_smooth_qc.csv"
        )
        if structure_qc.empty:
            summary[spec.name] = {}
        else:
            summary[spec.name] = (
                structure_qc["status"].value_counts().astype(int).to_dict()
            )

    update_combined_mesh_qc(root, structures)
    write_json(reports_dir(root) / "minimal_smooth_summary.json", summary)
    print(json.dumps(summary, indent=2))


def run_stage_gate(args: argparse.Namespace, phase: str) -> None:
    """Stop unless every scan of every structure passed the previous stage."""
    import pandas as pd

    print_header(f"Stage: {phase} gate")
    root = Path(args.output_root).resolve()
    qc_name = "raw_mesh_qc.csv" if phase == "raw" else "minimal_smooth_qc.csv"
    summary: dict[str, Any] = {
        "phase": phase,
        "allow_partial_cohort": bool(args.allow_partial_cohort),
        "passed": True,
        "structures": {},
    }
    blocking: list[str] = []

    for spec in parse_structures(args.structures):
        path = structure_root(root, spec.name) / qc_name
        if not path.is_file():
            summary["passed"] = False
            summary["structures"][spec.name] = {
                "successes": 0,
                "failures": 1,
                "issues": ["missing_qc"],
            }
            blocking.append(f"{spec.name}: missing {qc_name}")
            continue

        qc = load_table(path)
        if "status" in qc:
            ok = qc["status"].isin(SUCCESS_STATUSES)
        else:
            ok = pd.Series(False, index=qc.index)
        successes, failures = qc[ok], qc[~ok]
        issues = []
        if successes.empty:
            issues.append("no_usable_meshes")
        if not failures.empty:
            issues.append("task_failures")
        if phase == "smooth":
            if "smooth_watertight" not in successes.columns:
                issues.append("missing_watertight_qc")
            elif not true_values(successes["smooth_watertight"]).all():
                issues.append("non_watertight_meshes")

        summary["structures"][spec.name] = {
            "attempted": int(len(qc)),
            "successes": int(len(successes)),
            "failures": int(len(failures)),
            "issues": issues,
        }
        if issues:
            summary["passed"] = False
            blocking.append(f"{spec.name}: {', '.join(issues)}")

    write_json(reports_dir(root) / f"{phase}_gate_summary.json", summary)
    print(json.dumps(summary, indent=2))

    # A structure with no usable mesh at all cannot continue, even when partial
    # cohorts are allowed.
    hopeless = any(
        {"no_usable_meshes", "missing_qc"} & set(item["issues"])
        for item in summary["structures"].values()
    )
    if hopeless or (not summary["passed"] and not args.allow_partial_cohort):
        raise SystemExit(
            f"the {phase} gate stopped the pipeline: {'; '.join(blocking)}. "
            "Inspect the QC tables."
        )
    if not summary["passed"]:
        print(
            "WARNING: continuing with the successful meshes only "
            "(--allow-partial-cohort)."
        )


def successful_smooth_mesh_paths(root: Path, spec: StructureSpec) -> list[Path]:
    """Return the watertight smoothed surfaces of the current selection.

    They are read from the QC table of the smooth stage, never found by globbing.
    """
    qc_path = structure_root(root, spec.name) / "minimal_smooth_qc.csv"
    if not qc_path.is_file():
        raise FileNotFoundError(
            f"the smoothing QC of {spec.name} is missing: {qc_path}"
        )
    qc = load_table(qc_path)
    successful = qc[qc["status"].isin(SUCCESS_STATUSES)]
    if successful.empty:
        raise RuntimeError(f"no successful smoothed meshes for {spec.name}")
    if (
        "smooth_watertight" not in successful.columns
        or not true_values(successful["smooth_watertight"]).all()
    ):
        raise RuntimeError(f"the smoothing QC lists a non-watertight {spec.name} mesh")

    paths = [Path(path) for path in successful["minimal_smooth_ply"].astype(str)]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"smoothed meshes of {spec.name} are missing: {missing[:10]}"
        )
    return sorted(paths)


# Shared space: common scale, rigid frame and template.


def reference_metadata(
    reference_root: Path | None, spec: StructureSpec
) -> dict[str, Any] | None:
    """Return the scale, rigid reference and template of a finished run, or None.

    Reusing them puts this cohort in the vertex space of the reference cohort:
    the same vertex order, faces, units and rigid frame. A model fitted on the
    reference cohort then applies to this one directly.
    """
    if reference_root in (None, ""):
        return None
    root = Path(str(reference_root)).expanduser().resolve()
    template_vtk = correspondence_root(root, spec.name) / "template.vtk"
    needed = (
        prepare_metadata_path(root, spec.name),
        rigid_metadata_path(root, spec.name),
    )
    for path in (*needed, template_vtk):
        if not path.is_file():
            raise FileNotFoundError(f"the reference root lacks a required file: {path}")

    prepare_meta = json.loads(prepare_metadata_path(root, spec.name).read_text())
    rigid_meta = json.loads(rigid_metadata_path(root, spec.name).read_text())
    medoid = str(rigid_meta["reference_medoid"])
    medoid_prepared = prepared_ply_dir(root, spec.name) / f"{medoid}.ply"
    if not medoid_prepared.is_file():
        raise FileNotFoundError(
            f"the reference medoid mesh is missing: {medoid_prepared}"
        )

    return {
        "reference_root": str(root),
        "global_scale_factor": float(prepare_meta["global_scale_factor"]),
        "distance_unscale_factor": float(prepare_meta["distance_unscale_factor"]),
        "volume_unscale_factor": float(prepare_meta["volume_unscale_factor"]),
        "dimension_max_mm": float(prepare_meta["dimension_max_mm"]),
        "reference_medoid": medoid,
        "reference_medoid_prepared_ply": str(medoid_prepared),
        "template_vtk": str(template_vtk),
    }


def run_stage_prepare(args: argparse.Namespace) -> None:
    """Centre each surface on its bounding box and scale all surfaces by one factor.

    On its own a run uses scale = 1 / (1.2 times the largest bounding-box side of
    the cohort), so every surface fits in the unit box with some margin. With
    --reference-root the scale of the reference run is reused.
    """
    import pandas as pd

    print_header("Stage: centre and scale the smoothed surfaces")
    root = Path(args.output_root).resolve()
    summary: dict[str, Any] = {}

    for spec in parse_structures(args.structures):
        sources = [
            (path, load_mesh(path)) for path in successful_smooth_mesh_paths(root, spec)
        ]
        open_meshes = [path.name for path, mesh in sources if not mesh.is_watertight]
        if open_meshes:
            raise RuntimeError(
                f"refusing to prepare open {spec.name} meshes: {open_meshes[:10]}"
            )

        # The common scale: from this cohort, or from the reference run.
        dimensions = [
            float((mesh.bounds[1] - mesh.bounds[0]).max()) for _path, mesh in sources
        ]
        maximum = max(dimensions)
        reference = reference_metadata(args.reference_root, spec)
        if reference is None:
            scale = 1.0 / (maximum * GLOBAL_SCALE_BUFFER)
        else:
            scale = reference["global_scale_factor"]
            headroom = reference["dimension_max_mm"] * GLOBAL_SCALE_BUFFER
            if maximum > headroom:
                raise RuntimeError(
                    f"{spec.name}: the largest mesh is {maximum:.2f} mm, "
                    f"but the reference scale only spans {headroom:.2f} mm"
                )
            if maximum > reference["dimension_max_mm"]:
                print(
                    f"  note: the largest {spec.name} mesh is {maximum:.2f} mm and the "
                    f"reference maximum is {reference['dimension_max_mm']:.2f} mm. "
                    "It still fits in the shared box."
                )

        # Centre and scale every surface.
        destination = prepared_ply_dir(root, spec.name)
        destination.mkdir(parents=True, exist_ok=True)
        details = []
        for source_path, mesh in sources:
            volume_mm3 = abs(float(mesh.volume))
            translation = -mesh.bounding_box.centroid
            mesh.apply_translation(translation)
            mesh.apply_scale(scale)
            mesh.export(destination / source_path.name)
            details.append(
                {
                    "scan_id": source_path.stem,
                    "structure": spec.name,
                    "prepared_ply": str(destination / source_path.name),
                    "centering_translation_x_mm": float(translation[0]),
                    "centering_translation_y_mm": float(translation[1]),
                    "centering_translation_z_mm": float(translation[2]),
                    "minimal_smooth_volume_mm3": volume_mm3,
                    "global_scale_factor": float(scale),
                    "prepared_volume_scaled": abs(float(mesh.volume)),
                }
            )

        metadata = {
            "structure": asdict(spec),
            "input_count": len(sources),
            "reference": reference,
            "scale_source": "reference_root"
            if reference
            else "cohort_maximum_dimension",
            "dimension_min_mm": float(min(dimensions)),
            "dimension_max_mm": float(maximum),
            "global_scale_factor": float(scale),
            "distance_unscale_factor": float(1.0 / scale),
            "volume_unscale_factor": float((1.0 / scale) ** 3),
        }
        write_json(prepare_metadata_path(root, spec.name), metadata)
        save_table(
            pd.DataFrame(details),
            structure_root(root, spec.name) / "prepare_details.csv",
        )
        summary[spec.name] = metadata

    write_json(reports_dir(root) / "prepare_summary.json", summary)
    print(json.dumps(summary, indent=2))


@contextlib.contextmanager
def _quiet(devnull):
    """Send standard output and standard error to devnull inside the block."""
    with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
        yield


def run_stage_rigid(args: argparse.Namespace) -> None:
    """Align every prepared surface rigidly to one reference surface with ShapeWorks.

    The alignment uses rotation and translation only. On its own a run uses the
    cohort medoid as the reference (shapeworks.find_reference_mesh_index). With
    --reference-root it uses the medoid of the reference run, so both cohorts
    share one rigid frame.
    """
    import pandas as pd
    import shapeworks as sw

    print_header("Stage: ShapeWorks rigid registration")
    root = Path(args.output_root).resolve()
    summary: dict[str, Any] = {}

    # ShapeWorks prints a lot, so its output goes to devnull.
    with open(os.devnull, "w", encoding="utf-8") as devnull:
        for spec in parse_structures(args.structures):
            prepared = prepared_ply_dir(root, spec.name)
            sources = [
                prepared / path.name
                for path in successful_smooth_mesh_paths(root, spec)
            ]
            missing = [str(path) for path in sources if not path.is_file()]
            if missing:
                raise FileNotFoundError(
                    f"prepared meshes of {spec.name} are missing: {missing[:10]}"
                )
            items = []
            for path in sources:
                with _quiet(devnull):
                    items.append((path.stem, sw.Mesh(str(path))))

            # The reference surface: this cohort's medoid, or the reference run's.
            reference = reference_metadata(args.reference_root, spec)
            if reference is None:
                index = sw.find_reference_mesh_index([mesh for _name, mesh in items])
                reference_name, reference_mesh = items[index]
                reference_source = "cohort_medoid"
            else:
                reference_name = reference["reference_medoid"]
                with _quiet(devnull):
                    reference_mesh = sw.Mesh(reference["reference_medoid_prepared_ply"])
                reference_source = "reference_root_medoid"

            destination = rigid_ply_dir(root, spec.name)
            destination.mkdir(parents=True, exist_ok=True)
            details = []
            for position, (name, mesh) in enumerate(items, start=1):
                print(
                    f"  [{position} of {len(items)}] rigid registration "
                    f"{spec.name}, {name}",
                    flush=True,
                )
                prepared_volume = abs(float(load_mesh(prepared / f"{name}.ply").volume))
                output_path = destination / f"{name}.ply"
                with _quiet(devnull):
                    transform = mesh.createTransform(
                        reference_mesh,
                        sw.Mesh.AlignmentType.Rigid,
                        int(args.shapeworks_iterations),
                    )
                    mesh.applyTransform(transform)
                    mesh.write(str(output_path))
                rigid_volume = abs(float(load_mesh(output_path).volume))
                details.append(
                    {
                        "scan_id": name,
                        "structure": spec.name,
                        "rigid_ply": str(output_path),
                        "rigid_volume_scaled": rigid_volume,
                        "rigid_vs_prepared_volume_error_pct": 100.0
                        * (rigid_volume - prepared_volume)
                        / prepared_volume,
                    }
                )

            payload = {
                "input_count": len(items),
                "reference_medoid": reference_name,
                "reference_source": reference_source,
                "reference_root": reference["reference_root"] if reference else None,
                "iterations": int(args.shapeworks_iterations),
            }
            write_json(rigid_metadata_path(root, spec.name), payload)
            save_table(
                pd.DataFrame(details),
                structure_root(root, spec.name) / "rigid_details.csv",
            )
            summary[spec.name] = payload

    write_json(reports_dir(root) / "rigid_summary.json", summary)
    print(json.dumps(summary, indent=2))


# Correspondence (Deformetrica).


def write_legacy_vtk(vertices, faces, path: Path) -> None:
    """Write a triangle mesh as a legacy ASCII VTK file, which Deformetrica reads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(
            "# vtk DataFile Version 3.0\nSynthSeg mesh\nASCII\nDATASET POLYDATA\n"
        )
        handle.write(f"POINTS {len(vertices)} float\n")
        for vertex in vertices:
            handle.write(f"{vertex[0]} {vertex[1]} {vertex[2]}\n")
        handle.write(f"\nPOLYGONS {len(faces)} {len(faces) * 4}\n")
        for face in faces:
            handle.write(f"3 {face[0]} {face[1]} {face[2]}\n")


def read_legacy_vtk(path: Path):
    """Read the vertices and triangles of a legacy ASCII VTK file."""
    import numpy as np

    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    reading_points = reading_polygons = False
    points_remaining = 0
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line.startswith("POINTS"):
            points_remaining = int(line.split()[1])
            reading_points, reading_polygons = True, False
            continue
        if line.startswith("POLYGONS"):
            reading_points, reading_polygons = False, True
            continue
        if line.startswith(("CELL", "POINT_DATA", "METADATA")):
            reading_points = reading_polygons = False
            continue
        parts = line.split()
        if reading_points and points_remaining:
            if len(parts) >= 3:
                vertices.append([float(parts[0]), float(parts[1]), float(parts[2])])
                points_remaining -= 1
        elif reading_polygons and len(parts) >= 4 and parts[0] == "3":
            faces.append([int(parts[1]), int(parts[2]), int(parts[3])])
    if not vertices or not faces:
        raise ValueError(f"could not read the VTK mesh {path}")
    return np.asarray(vertices, dtype=float), np.asarray(faces, dtype=int)


def ensure_keops_build_folder() -> None:
    """Create the KeOps build folder that CUDA_VISIBLE_DEVICES implies.

    keopscore 2.3 adds _CUDA_VISIBLE_DEVICES_<devices> to the name of its build
    folder but does not create that folder, so a run pinned to one GPU fails at
    import. The name is rebuilt here exactly as keopscore builds it.
    """
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not devices:
        return
    from importlib import metadata

    try:
        version = metadata.version("keopscore")
    except metadata.PackageNotFoundError:
        return
    default_cache = str(Path.home() / ".cache" / f"keops{version}")
    cache = os.environ.get("KEOPS_CACHE_FOLDER") or default_cache
    name = "_".join(platform.uname()[:3]) + f"_p{sys.version.split(' ')[0]}"
    folder = Path(cache) / f"{name}_CUDA_VISIBLE_DEVICES_{devices.replace(',', '_')}"
    folder.mkdir(parents=True, exist_ok=True)


def run_deformetrica(
    vtk_dir: Path,
    template_file: Path,
    output_dir: Path,
    iterations: int,
    freeze_template: bool,
) -> None:
    """Deform template_file onto every surface in vtk_dir with LDDMM.

    The attachment is a varifold and the kernels run on KeOps.

    With freeze_template=False this estimates a deterministic atlas: the
    template is fitted together with the deformations. With
    freeze_template=True it registers a fixed template, Deformetrica's
    registration model. The settings are those of the paper, for shapes in the
    scaled frame of the prepare stage.
    """
    import deformetrica as dfca

    vtk_files = sorted(vtk_dir.glob("*.vtk"))
    if not vtk_files:
        raise RuntimeError(f"no VTK input meshes in {vtk_dir}")

    template_specifications = {
        "structure": {
            "deformable_object_type": "SurfaceMesh",
            "kernel_type": "keops",
            "kernel_width": 0.03,  # varifold attachment kernel width
            "noise_std": 0.01,
            "filename": str(template_file),
            "attachment_type": "varifold",
        }
    }
    estimator_options = {
        "optimization_method_type": "GradientAscent",
        "max_line_search_iterations": 10,
        "max_iterations": int(iterations),
        "initial_step_size": 0.5,
        "convergence_tolerance": 1e-6,
        "save_every_n_iters": max(10, int(iterations) // 5),
    }
    model_options = {
        "deformation_kernel_type": "keops",
        "deformation_kernel_width": 0.05,
        "number_of_timepoints": 25,
    }
    dataset = {
        "dataset_filenames": [[{"structure": str(path)}] for path in vtk_files],
        "subject_ids": [path.stem for path in vtk_files],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    deformetrica = dfca.Deformetrica(output_dir=str(output_dir), verbosity="ERROR")
    if freeze_template:
        estimate = deformetrica.estimate_registration
    else:
        estimate = deformetrica.estimate_deterministic_atlas
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
        io.StringIO()
    ):
        estimate(
            template_specifications,
            dataset,
            estimator_options=estimator_options,
            model_options=model_options,
        )


def write_vtk_inputs(rigid_paths: list[Path], vtk_input: Path) -> dict[str, float]:
    """Write every rigid surface as VTK for Deformetrica and return its volume."""
    rigid_volumes: dict[str, float] = {}
    for path in rigid_paths:
        mesh = load_mesh(path)
        rigid_volumes[path.stem] = abs(float(mesh.volume))
        write_legacy_vtk(mesh.vertices, mesh.faces, vtk_input / f"{path.stem}.vtk")
    return rigid_volumes


def choose_template(
    base: Path, vtk_input: Path, medoid: str, reference: dict[str, Any] | None
) -> Path:
    """Return the template to deform: the cohort medoid or the reference template."""
    if reference is None:
        # On its own, the atlas starts from the rigid reference surface, the medoid.
        template_input = vtk_input / f"{medoid}.vtk"
        if not template_input.is_file():
            raise RuntimeError(
                f"the medoid of the rigid stage is missing: {template_input}"
            )
        return template_input

    # Kept outside input_vtk, because every VTK file there is treated as a subject.
    template_input = base / "reference_template.vtk"
    shutil.copyfile(reference["template_vtk"], template_input)
    return template_input


def run_or_reuse_deformetrica(
    spec: StructureSpec,
    vtk_input: Path,
    deforms: Path,
    template_input: Path,
    expected: set[str],
    iterations: int,
    reference: dict[str, Any] | None,
) -> tuple[list[Path], Path, str]:
    """Run Deformetrica, or reuse its earlier output if it covers the same scans.

    Returns the deformed templates, one per scan, the estimated template and
    what was done.
    """
    template_output = (
        deforms / "DeterministicAtlas__EstimatedParameters__Template_structure.vtk"
    )
    reconstructions = sorted(deforms.glob("DeterministicAtlas__Reconstruction__*.vtk"))

    if reconstructions or template_output.is_file():
        found = {
            RECONSTRUCTION_SUBJECT.search(path.name).group(1)
            for path in reconstructions
        }
        if found != expected or not template_output.is_file():
            raise RuntimeError(
                f"the existing Deformetrica output of {spec.name} does not match the "
                "current meshes. Use a new output root"
            )
        action = "reused_existing"
    else:
        kind = (
            "registration to the reference template"
            if reference
            else "atlas estimation"
        )
        print(
            f"  Deformetrica {kind} for {spec.name} ({iterations} iterations)",
            flush=True,
        )
        run_deformetrica(
            vtk_input,
            template_input,
            deforms,
            iterations,
            freeze_template=reference is not None,
        )
        action = "registered_to_reference" if reference else "estimated"
        reconstructions = sorted(
            deforms.glob("DeterministicAtlas__Reconstruction__*.vtk")
        )

    if reference is not None and reconstructions and not template_output.is_file():
        # Deformetrica does not write a fixed template. It is the reference template.
        shutil.copyfile(template_input, template_output)
    if not reconstructions or not template_output.is_file():
        raise RuntimeError(
            f"Deformetrica did not write the expected outputs for {spec.name}"
        )
    return reconstructions, template_output, action


def rescale_to_mm(
    reconstruction: Path,
    rigid_volumes: dict[str, float],
    smooth_volume_mm3: dict[str, float],
    distance_unscale: float,
    final_ply: Path,
    final_ply_mm: Path,
    structure: str,
) -> dict[str, Any]:
    """Rescale one deformed template to the volume of its rigid surface, then to mm.

    The mesh is scaled about the origin so that its enclosed volume equals that
    of its rigid input surface. Multiplying by the inverse of the common scale
    gives mm. Returns one row of rescale_details.csv.
    """
    import trimesh

    stem = RECONSTRUCTION_SUBJECT.search(reconstruction.name).group(1)
    if stem not in rigid_volumes or stem not in smooth_volume_mm3:
        raise RuntimeError(f"Deformetrica returned an unknown subject: {stem}")

    vertices, faces = read_legacy_vtk(reconstruction)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    deformed_volume = abs(float(mesh.volume))
    if deformed_volume <= 0:
        raise RuntimeError(f"the deformed template of {stem} has no volume")

    factor = (rigid_volumes[stem] / deformed_volume) ** (1.0 / 3.0)
    mesh.vertices *= factor
    mesh.export(final_ply / f"{stem}.ply")
    physical = mesh.copy()
    physical.vertices *= distance_unscale
    physical.export(final_ply_mm / f"{stem}.ply")

    final_mm_volume = abs(float(physical.volume))
    smooth_volume = smooth_volume_mm3[stem]
    return {
        "scan_id": stem,
        "structure": structure,
        "minimal_smooth_volume_mm3": smooth_volume,
        "rigid_input_volume_scaled": rigid_volumes[stem],
        "deformetrica_volume_scaled": deformed_volume,
        "correspondence_rescale_factor": factor,
        "distance_unscale_factor": distance_unscale,
        "final_volume_mm3": final_mm_volume,
        "final_vs_smooth_volume_error_pct": 100.0
        * (final_mm_volume - smooth_volume)
        / smooth_volume,
        "final_ply_mm": str(final_ply_mm / f"{stem}.ply"),
    }


def run_stage_correspond(args: argparse.Namespace) -> None:
    """Deform a template onto every rigid surface, rescale it and convert it to mm."""
    import pandas as pd

    print_header("Stage: Deformetrica point correspondence")
    ensure_keops_build_folder()
    root = Path(args.output_root).resolve()
    iterations = int(args.deformetrica_iterations)
    summary: dict[str, Any] = {}

    for spec in parse_structures(args.structures):
        print_header(f"Correspondence: {spec.display_name}")
        rigid = rigid_ply_dir(root, spec.name)
        rigid_paths = [
            rigid / path.name for path in successful_smooth_mesh_paths(root, spec)
        ]
        missing = [str(path) for path in rigid_paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"rigid meshes of {spec.name} are missing: {missing[:10]}"
            )

        base = correspondence_root(root, spec.name)
        vtk_input, deforms = base / "input_vtk", base / "deformetrica"
        final_ply, final_ply_mm = final_ply_dir(root, spec.name), final_ply_mm_dir(
            root, spec.name
        )
        for folder in (vtk_input, final_ply, final_ply_mm):
            folder.mkdir(parents=True, exist_ok=True)

        # Inputs: the rigid surfaces as VTK, their volumes, and the smoothed volumes.
        rigid_volumes = write_vtk_inputs(rigid_paths, vtk_input)
        smooth_qc = load_table(
            structure_root(root, spec.name) / "minimal_smooth_qc.csv"
        )
        successful = smooth_qc[smooth_qc["status"].isin(SUCCESS_STATUSES)]
        smooth_volume_mm3 = {
            str(row["scan_id"]): float(row["smooth_mesh_volume_mm3"])
            for row in successful.to_dict("records")
        }
        scale_metadata = json.loads(prepare_metadata_path(root, spec.name).read_text())
        distance_unscale = float(scale_metadata["distance_unscale_factor"])
        rigid_metadata = json.loads(rigid_metadata_path(root, spec.name).read_text())

        # Deformetrica.
        reference = reference_metadata(args.reference_root, spec)
        template_input = choose_template(
            base, vtk_input, rigid_metadata["reference_medoid"], reference
        )
        reconstructions, template_output, action = run_or_reuse_deformetrica(
            spec,
            vtk_input,
            deforms,
            template_input,
            {path.stem for path in rigid_paths},
            iterations,
            reference,
        )
        template_vertices, template_faces = read_legacy_vtk(template_output)
        write_legacy_vtk(template_vertices, template_faces, base / "template.vtk")

        # Rescale every deformed template and convert it to mm.
        rows = [
            rescale_to_mm(
                reconstruction,
                rigid_volumes,
                smooth_volume_mm3,
                distance_unscale,
                final_ply,
                final_ply_mm,
                spec.name,
            )
            for reconstruction in reconstructions
        ]
        save_table(
            pd.DataFrame(rows).sort_values("scan_id"), base / "rescale_details.csv"
        )

        payload = {
            "structure": asdict(spec),
            "input_count": len(rigid_paths),
            "final_count": len(rows),
            "reference_medoid": rigid_metadata["reference_medoid"],
            "reference_root": reference["reference_root"] if reference else None,
            "template_source": "reference_root" if reference else "cohort_atlas",
            "deformetrica_iterations": iterations,
            "atlas_action": action,
            "template_vertices": int(len(template_vertices)),
            "template_faces": int(len(template_faces)),
        }
        write_json(base / "summary.json", payload)
        summary[spec.name] = payload

    write_json(reports_dir(root) / "correspondence_summary.json", summary)
    print(json.dumps(summary, indent=2))


# Validation.


def validate_topology(paths: Sequence[Path]) -> tuple[int, int, bool]:
    """Return the counts of the first mesh, and whether all meshes share its faces."""
    import numpy as np

    reference_faces, vertex_count, face_count = None, 0, 0
    for path in paths:
        mesh = load_mesh(path)
        faces = np.asarray(mesh.faces)
        if reference_faces is None:
            reference_faces, vertex_count, face_count = (
                faces,
                len(mesh.vertices),
                len(faces),
            )
        elif len(mesh.vertices) != vertex_count or not np.array_equal(
            faces, reference_faces
        ):
            return vertex_count, face_count, False
    return vertex_count, face_count, True


def check_stage_files(
    root: Path,
    spec: StructureSpec,
    expected: set[str],
    smooth_paths: list[Path],
    successful,
    requested: set[str],
) -> list[str]:
    """Check that every stage has every expected scan and that the diagnoses match."""
    failures = []
    if not expected:
        failures.append("no_successful_minimal_smooth_meshes")
    if {path.stem for path in smooth_paths} != expected:
        failures.append("minimal_smooth_stem_set_mismatch")
    if any(not load_mesh(path).is_watertight for path in smooth_paths):
        failures.append("non_watertight_minimal_smooth_mesh")

    stages = (
        ("prepared", prepared_ply_dir),
        ("rigid", rigid_ply_dir),
        ("final", final_ply_dir),
        ("final_mm", final_ply_mm_dir),
    )
    for name, folder in stages:
        present = {
            stem
            for stem in expected
            if (folder(root, spec.name) / f"{stem}.ply").is_file()
        }
        if present != expected:
            failures.append(f"{name}_stem_set_mismatch")

    diagnoses = set(successful["diagnosis"].astype(str))
    if ANY_DIAGNOSIS not in requested and not diagnoses.issubset(requested):
        failures.append("diagnosis_filter_mismatch")
    return failures


def check_topology(
    root: Path, spec: StructureSpec, stems: list[str], reference: dict[str, Any] | None
) -> tuple[list[str], int, int, bool]:
    """Check that all meshes in correspondence share one face array, in both frames."""
    failures = []
    scaled = [final_ply_dir(root, spec.name) / f"{stem}.ply" for stem in stems]
    vertex_count, face_count, same_faces = validate_topology(scaled)
    if not same_faces:
        failures.append("correspondence_topology_mismatch")
    if reference is not None:
        reference_vertices, reference_faces = read_legacy_vtk(
            Path(reference["template_vtk"])
        )
        if vertex_count != len(reference_vertices) or face_count != len(
            reference_faces
        ):
            failures.append("reference_template_topology_mismatch")
    in_mm = [final_ply_mm_dir(root, spec.name) / f"{stem}.ply" for stem in stems]
    if not validate_topology(in_mm)[2]:
        failures.append("physical_mm_topology_mismatch")
    return failures, vertex_count, face_count, same_faces


def volume_errors(
    root: Path, spec: StructureSpec, stems: list[str]
) -> list[dict[str, Any]]:
    """Measure the volume change of each scan, in the scaled frame and in mm."""

    def volume(folder: Callable[[Path, str], Path], stem: str) -> float:
        return abs(float(load_mesh(folder(root, spec.name) / f"{stem}.ply").volume))

    rows = []
    for stem in stems:
        prepared = volume(prepared_ply_dir, stem)
        final_scaled = volume(final_ply_dir, stem)
        smooth_mm3 = volume(smooth_ply_dir, stem)
        final_mm3 = volume(final_ply_mm_dir, stem)
        rows.append(
            {
                "structure": spec.name,
                "scan_id": stem,
                "normalized_volume_error_pct": 100.0
                * abs(final_scaled - prepared)
                / prepared,
                "minimal_smooth_volume_mm3": smooth_mm3,
                "final_volume_mm3": final_mm3,
                "final_vs_smooth_volume_error_pct": 100.0
                * abs(final_mm3 - smooth_mm3)
                / smooth_mm3,
            }
        )
    return rows


def run_stage_validate(args: argparse.Namespace) -> None:
    """Check that every stage has every scan, that all meshes share one face array,
    and that the volumes are kept, in both frames."""
    import pandas as pd

    print_header("Stage: validate")
    root = Path(args.output_root).resolve()
    manifest_summary = json.loads(
        (reports_dir(root) / "manifest_summary.json").read_text()
    )
    requested = set(str(value) for value in manifest_summary["diagnoses"])
    threshold = float(args.volume_error_threshold_pct)
    summary: dict[str, Any] = {"passed": True, "structures": {}}
    details = []

    for spec in parse_structures(args.structures):
        qc = load_table(structure_root(root, spec.name) / "minimal_smooth_qc.csv")
        successful = qc[qc["status"].isin(SUCCESS_STATUSES)]
        expected = set(successful["scan_id"].astype(str))
        stems = sorted(expected)
        smooth_paths = successful_smooth_mesh_paths(root, spec)
        reference = reference_metadata(args.reference_root, spec)

        failures = check_stage_files(
            root, spec, expected, smooth_paths, successful, requested
        )
        topology_failures, vertex_count, face_count, same_faces = check_topology(
            root, spec, stems, reference
        )
        failures += topology_failures

        rows = volume_errors(root, spec, stems)
        details += rows
        worst_normalised = max(
            [row["normalized_volume_error_pct"] for row in rows], default=0.0
        )
        worst_physical = max(
            [row["final_vs_smooth_volume_error_pct"] for row in rows], default=0.0
        )
        if worst_normalised > threshold:
            failures.append("normalized_volume_preservation_error")
        if worst_physical > threshold:
            failures.append("physical_volume_preservation_error")

        summary["passed"] &= not failures
        summary["structures"][spec.name] = {
            "passed": not failures,
            "failures": failures,
            "successful_meshes": len(expected),
            "failed_or_blocked_meshes": int(
                (~qc["status"].isin(SUCCESS_STATUSES)).sum()
            ),
            "vertex_count": vertex_count,
            "face_count": face_count,
            "identical_face_connectivity": same_faces,
            "max_normalized_volume_error_pct": worst_normalised,
            "max_final_vs_smooth_volume_error_pct": worst_physical,
        }

    save_table(pd.DataFrame(details), reports_dir(root) / "validation_details.csv")
    write_json(reports_dir(root) / "validation_summary.json", summary)
    print(json.dumps(summary, indent=2))
    if not summary["passed"]:
        raise SystemExit(1)


# Command line.


def add_common(parser: argparse.ArgumentParser) -> None:
    """Add the options every stage takes."""
    parser.add_argument(
        "--output-root",
        required=True,
        type=Path,
        help="output folder of this cohort's run",
    )
    parser.add_argument(
        "--reference-root",
        type=Path,
        default=None,
        help="output root of a finished run, whose scale, rigid frame "
        "and template are reused",
    )
    parser.add_argument(
        "--structures",
        nargs="+",
        default=list(DEFAULT_STRUCTURES),
        choices=["all", *STRUCTURES],
        help="structures to process "
        "(default: left hippocampus and left lateral ventricle)",
    )


def add_smoothing(parser: argparse.ArgumentParser) -> None:
    """Add the options of the smooth stage."""
    parser.add_argument(
        "--gaussian-sigma",
        type=float,
        default=0.5,
        help="Gaussian sigma in voxels (default: 0.5)",
    )
    parser.add_argument(
        "--closing-iterations",
        type=int,
        default=0,
        help="binary closing before smoothing",
    )
    parser.add_argument(
        "--fill-holes",
        action="store_true",
        help="fill holes in the mask before smoothing",
    )
    parser.add_argument(
        "--crop-margin",
        type=int,
        default=4,
        help="voxels kept around the label before meshing",
    )
    parser.add_argument(
        "--component-policy",
        choices=["largest", "error"],
        default="largest",
        help="keep the largest piece of the label, or stop if there is more than one",
    )


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser with one sub-command per stage."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    manifest = sub.add_parser(
        "manifest", help="join the segmentations with the scan table"
    )
    add_common(manifest)
    manifest.add_argument(
        "--segmentation-root",
        required=True,
        type=Path,
        help="folder with <scan_id>/<scan_id>.synthseg.mgz",
    )
    manifest.add_argument(
        "--scans", required=True, type=Path, help="scan table written by clinical.py"
    )
    manifest.add_argument(
        "--diagnoses",
        nargs="+",
        default=["CN", "AD"],
        choices=["all", "any", *DIAGNOSIS_CHOICES],
        help="visit diagnoses to mesh. any keeps every scan with a table row",
    )
    manifest.add_argument(
        "--strict-no-mci-subjects",
        action="store_true",
        help="mesh only subjects without an MCI visit "
        "(the paper filters later, in qc.py)",
    )
    manifest.add_argument(
        "--subjects-file",
        type=Path,
        default=None,
        help="text file with one subject_id per line, for trial runs",
    )

    raw = sub.add_parser("raw", help="marching-cubes surfaces of the labels")
    add_common(raw)
    raw.add_argument("--workers", type=int, default=1, help="parallel processes")
    raw.add_argument(
        "--overwrite", action="store_true", help="remake existing surfaces"
    )

    smooth = sub.add_parser("smooth", help="minimally smoothed watertight surfaces")
    add_common(smooth)
    add_smoothing(smooth)
    smooth.add_argument("--workers", type=int, default=1, help="parallel processes")
    smooth.add_argument(
        "--overwrite", action="store_true", help="remake existing surfaces"
    )

    for name in ("raw-gate", "smooth-gate"):
        gate = sub.add_parser(
            name, help="stop unless the previous stage succeeded for every scan"
        )
        add_common(gate)
        gate.add_argument(
            "--allow-partial-cohort",
            action="store_true",
            help="continue with the successful meshes only",
        )

    add_common(sub.add_parser("prepare", help="centre and scale the smoothed surfaces"))

    rigid = sub.add_parser(
        "rigid", help="ShapeWorks rigid alignment (ShapeWorks environment)"
    )
    add_common(rigid)
    rigid.add_argument(
        "--shapeworks-iterations",
        type=int,
        default=100,
        help="iterations (default: 100)",
    )

    correspond = sub.add_parser(
        "correspond", help="Deformetrica correspondence (Deformetrica environment)"
    )
    add_common(correspond)
    correspond.add_argument(
        "--deformetrica-iterations",
        type=int,
        default=10,
        help="gradient ascent iterations (10 for the paper, fewer for a quick trial)",
    )

    validate = sub.add_parser("validate", help="counts, faces and volume checks")
    add_common(validate)
    validate.add_argument(
        "--volume-error-threshold-pct",
        type=float,
        default=0.01,
        help="largest allowed volume change in percent (default: 0.01)",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    stages = {
        "manifest": run_stage_manifest,
        "raw": run_stage_raw,
        "smooth": run_stage_smooth,
        "raw-gate": lambda parsed: run_stage_gate(parsed, "raw"),
        "smooth-gate": lambda parsed: run_stage_gate(parsed, "smooth"),
        "prepare": run_stage_prepare,
        "rigid": run_stage_rigid,
        "correspond": run_stage_correspond,
        "validate": run_stage_validate,
    }
    stages[args.command](args)


if __name__ == "__main__":
    main()
