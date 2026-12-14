# Data preparation: settings and rules

This page gives the settings and rules of the segmentation, scan tables, meshes and
quality control, as used for the paper, with the run times and the cohort sizes.
[README.md](README.md) shows how to set up and run the steps, and describes the
subject split and the dataset folders.


## Segmentation

`run_synthseg.sh` prepares each input and runs SynthSeg as follows.

- If the input is a FreeSurfer subject folder, the script uses its `mri/orig.mgz`,
  which is already conformed to 256 voxels of 1 mm along each axis.
- Any other T1 image is first resampled to the same grid with
  `mri_convert --conform`, so every cohort reaches SynthSeg on the same grid.
- The script runs `mri_synthseg --i <input> --o <out> --threads <n> --cpu`, without
  `--robust` or `--parc`, and then `mri_segstats` to measure the label volumes.
- A scan fails, and is not written, if the left (17) or right (53) hippocampus label
  is empty.
- Each scan is processed in a temporary folder made with `mktemp -d`, under
  `TMPDIR` if it is set, which is deleted afterwards.


## Scan tables

The scan tables of `clinical.py` have the columns `scan_id`, `subject_id`, `visit`,
`visit_month`, `age`, `visit_diagnosis` and `baseline_diagnosis`. `age` is the age
LoCoFlow uses. `visit_month` orders the visits and gives the time between scans for
the pair checks.

The rules differ by cohort.

**ADNI**
- Age: the baseline age plus the time since the baseline exam, in days divided by
  365.25. The default `--age-mode baseline-plus-exam-date` computes this from
  ADNIMERGE, whose `AGE` column repeats the baseline age. Use `--age-mode
  per-visit` only with a table whose `AGE` column already holds the age at each
  visit, as the table used for the paper did. With `run_all.sh`, set the mode with
  `ADNI_AGE_MODE`.
- Visit month: from the visit code, so `bl` is 0 and `m06` is 6.
- Visit diagnosis: from `DX`. NL and CN become CN, MCI stays MCI and Dementia
  becomes AD. For a conversion such as "MCI to Dementia", the later diagnosis is
  used.
- Baseline diagnosis: from `DX.bl`. EMCI and LMCI become MCI. Other values, such as
  SMC, are left empty.

**AIBL**
- Age: the `AGE` column as given, in whole years at each visit. Annual rates in
  LoCoFlow use these ages, so AIBL intervals are whole years.
- Visit month: `Month.bl`.
- Visit diagnosis: from `DX`. NL becomes CN, MCI stays MCI and Dementia becomes AD.
- Baseline diagnosis: `DX.bl`.

**OASIS-3**
- Age: `AgeatEntry` plus the session day divided by 365.25.
- Visit month: the session day divided by 30.4375.
- Visit diagnosis: from the nearest UDS-B4 CDR within 365 days. CDR 0 becomes CN,
  0.5 becomes MCI, and 1 or more becomes AD. Without a CDR within 365 days the
  diagnosis is left empty.
- Baseline diagnosis: the visit diagnosis of the subject's first scan.


## Meshes

Each stage of `meshes.py` is described below, with the settings used for the paper.

### manifest

Joins the SynthSeg folders with the scan table and keeps the requested visit
diagnoses. ADNI uses `--diagnoses CN AD`, which keeps every scan with a CN or AD
visit diagnosis. The external cohorts use `--diagnoses any`. The stage also marks
the subjects that have an MCI visit among their segmented scans, in the column
`strict_subject_no_mci`, which `qc.py` uses. The cohort rules are applied later, in
`qc.py`. `--subjects-file` limits a trial run to a few subjects.

### raw

Runs marching cubes at level 0.5 on the binary label, cropped with a 4-voxel margin,
in scanner coordinates in mm. Every connected piece is kept. These raw surfaces are
used only by the quality control, which compares raw and smoothed volumes.

### raw-gate and smooth-gate

Stop the pipeline unless every scan of every structure succeeded. Smoothed
surfaces must also be watertight. `--allow-partial-cohort` continues with the
successful scans. The paper did not need it, because every scan passed.

### smooth

Keeps the largest connected piece of the label, applies a Gaussian filter to the
binary mask, and runs marching cubes at level 0.5. The paper used
`--gaussian-sigma 0.5` (in voxels). This light smoothing removes the voxel steps
while the surface stays close to the label. If the surface is not watertight, the
stage tries, in order, voxel hole filling, then one-voxel closing with hole filling,
then filling the holes of the mesh. A surface that is still open fails.

### prepare

Moves each surface so that the centre of its bounding box is at the origin, then
scales all surfaces by one common factor. The factor is 1 / (1.2 times the largest
bounding-box side over the cohort), so every surface fits in the unit box with some
margin. The Deformetrica kernel widths below are in these units. External cohorts
reuse ADNI's factor.

### rigid

Aligns every surface to one reference surface with a ShapeWorks rigid registration,
with rotation and translation but no scaling, and `--shapeworks-iterations 100`. The
reference is the medoid of the cohort's surfaces
(`shapeworks.find_reference_mesh_index`). External cohorts use ADNI's medoid, so all
cohorts share one rigid frame.

### correspond

Runs Deformetrica. For ADNI it estimates a deterministic atlas: the template starts
from the medoid and is fitted together with one deformation per scan. For an
external cohort it registers ADNI's template, held fixed, to each scan. Each
deformed template is a mesh in correspondence.

The settings are LDDMM with KeOps kernels, a deformation kernel width of 0.05, a
varifold attachment with kernel width 0.03, a noise standard deviation of 0.01 and
25 time points. The optimiser is gradient ascent with an initial step of 0.5, 10
line-search steps, `--deformetrica-iterations 10` and a tolerance of 1e-6.

Afterwards each mesh is scaled about the origin so that its enclosed volume equals
that of its rigid input surface. Multiplying by the inverse of the common scale
gives the meshes in mm, in `final_ply_mm/`.

Deformetrica fits all scans of one call together, with one step size per
iteration. A scan's mesh therefore depends slightly on the other scans in the call.
Each cohort was processed in one call. In the paper, the ADNI medoid and atlas were
computed from every meshed ADNI scan, which means all scans with a CN or AD visit
diagnosis, before the cohort rules and the split.

### validate

Checks that every stage has every scan, that all meshes in correspondence share one
face array and the size of the reference template, and that the volumes are kept.
It fails if a volume changes by more than `--volume-error-threshold-pct 0.01`.

The meshes have 2,746 vertices and 5,488 faces for the left hippocampus, and 8,346
vertices and 16,688 faces for the left lateral ventricle.


## Quality control and cohort selection

`mesh-qc` reads the meshes, without changing them, of the scans that pass the
cohort filter. With `--cohort-filter strict_no_mci`, the default, it keeps subjects
with a CN or AD baseline diagnosis and no MCI visit. With `all` it keeps every
meshed scan. It writes flags for each scan and for each pair of consecutive scans.

A scan fails, and is excluded, if any of these holds:
- a raw, smoothed or correspondence mesh is missing, unreadable or has non-finite
  vertices,
- a smoothed or correspondence mesh is not watertight, has inconsistent winding or
  is in more than one piece,
- the correspondence faces differ from the common face array of the structure,
- the correspondence volume is more than 1% off the smoothed volume
  (`--correspondence-volume-error-pct`),
- a mesh stage failed.

With `--multi-component-volume-tolerance-pct p`, extra pieces that hold at most p%
of the volume, such as tiny interior bubbles, give only a warning.

Warnings are reported but do not exclude a scan. They cover raw meshes in several
pieces or not watertight, and outliers among the scans of a structure: ratios of
raw to mask volume, smoothed to mask volume, and surface to volume that lie more
than 5 scaled MADs from the median. The MAD is scaled by 1.4826, so that it matches
the standard deviation for normal data. Such outliers can be biological.

A pair of consecutive scans fails strongly if any of these holds:
- the smoothed volume changes by more than 50% a year, measured as an annualised
  log change,
- raw and smoothed volumes change in opposite directions, each by more than 5% a
  year,
- the shape changes much more than in other pairs.

For the shape check, corresponding vertices are compared after a rigid (Kabsch)
alignment, using the RMS and the 95th percentile displacement. There are two ways
to flag an outlier:
- `--pair-outlier-method quantile`: above the 0.995 quantile of the annualised
  displacement over the pairs of the structure.
- `stratified_mad`: above the median plus 8 scaled MADs of the total displacement,
  not annualised, among pairs with the same interval rounded to 0.01 year.
  Intervals with fewer than 30 pairs use all pairs.

`select` then applies the cohort rules, which the docstring at the top of `qc.py`
lists in full (`qc.py --help` prints it). They give the master cohort,
`master.csv`, on which the subject split is drawn, and the kept scans of each
structure, `<structure>_keep.csv`. Which scans are blamed for a strong pair failure
depends on `--pair-exclusion-policy`. With `both_endpoints`, both scans of the pair
are blamed. With `culprit`, the blamed scan is the one shared by two failing pairs,
or else the one with a warning, or else the later scan.

The settings of the paper:

| Cohort | `mesh-qc` | `select` |
|---|---|---|
| ADNI | the defaults (`strict_no_mci`, tolerance 0, `quantile`) | the defaults (`--allowed-diagnoses CN AD`, `both_endpoints`) |
| AIBL, OASIS-3 | `--multi-component-volume-tolerance-pct 1.0 --pair-outlier-method stratified_mad --pair-outlier-mad-multiplier 8` | `--pair-exclusion-policy culprit` |

The ADNI settings exclude every scan with an extra mesh piece and flag a fixed
share of the pairs. The external cohorts were prepared later with looser rules:
small extra pieces are allowed, a pair's shape change is compared with pairs of the
same interval instead of being annualised, so short intervals are not flagged more
often, and only the blamed scan is removed. These rules keep more scans.


## Run times

These come from the paper's runs, with one GPU and one worker for surface
extraction, and from trial runs of this folder.

| Stage | ADNI, about 4,000 scans per structure | An external cohort, 1,000 to 2,000 scans |
|---|---|---|
| `run_synthseg.sh` | One job per scan. The paper's jobs had 2 CPU threads, 40 GB of memory and at most one hour each. | The same. |
| `raw`, `smooth` | About 5 s per scan and structure per worker, so about 10 h each with one worker. | The same rate. |
| `rigid` | 3 h for the hippocampus and 17 h for the ventricle. The medoid search compares every pair of surfaces. | 5 to 20 min, because ADNI's medoid is reused. |
| `correspond` | Atlas with 10 iterations: 1.7 h for the hippocampus and 3.8 h for the ventricle, on one GPU. | Registration: 0.5 to 1 h for the hippocampus and 1 to 2 h for the ventricle. |
| `qc.py mesh-qc` | About 10 min on 48 cores (1.5 h of CPU time), because it reads every mesh. | Under an hour on 2 threads. |
| `qc.py select`, `split.py`, `build_dataset.py` | Seconds. | Seconds. |

A trial on 4 subjects (15 scans, both structures) takes under a minute per stage,
and about two minutes for `correspond` including the first KeOps compilation.


## Cohort sizes

Cohort sizes of the paper, in subjects:

| | ADNI train, val, test | AIBL | OASIS-3 |
|---|---|---|---|
| Left hippocampus | 475, 61, 61 (test: 28 AD, 33 CN) | 148 | 385 |
| Left lateral ventricle | 477, 61, 61 | 148 | 388 |
