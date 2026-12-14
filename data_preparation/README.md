# Data preparation: from T1-weighted MRI to LoCoFlow dataset folders

This folder builds the dataset folders that LoCoFlow reads
([docs/DATA_FORMAT.md](../docs/DATA_FORMAT.md)). It makes one folder for the left
hippocampus and one for the left lateral ventricle. Each holds every scan's mesh in
millimetres, with the same vertices in the same order, and a table of the scans.
It is the pipeline we used for the paper, with the same settings.

The pipeline has six steps:

| Step | File | What it does |
|---|---|---|
| 1 | `run_synthseg.sh` | Segments each T1-weighted scan with SynthSeg (FreeSurfer 7.4.1). |
| 2 | `clinical.py` | Reads the clinical tables of ADNI, AIBL and OASIS-3 into a scan table with the age, visit and diagnosis of each scan. |
| 3 | `meshes.py` | Extracts a surface for each structure, aligns the surfaces rigidly and puts them in vertex correspondence, one stage at a time. |
| 4 | `qc.py` | Checks the meshes and pairs of scans (`mesh-qc`), then applies the cohort rules (`select`). |
| 5 | `split.py` | Splits the subjects into training, validation and test subjects, stratified by diagnosis, or makes every subject a test subject. |
| 6 | `build_dataset.py` | Writes `meshes.npy`, `faces.npy` and `scans.csv`. |

`run_all.sh` runs steps 2 to 6 for the three cohorts of the paper, configured with
environment variables ([Run everything at once](#run-everything-at-once)).
`environments/` holds the pinned package lists. All commands on this page run from
the repository root.

[DETAILS.md](DETAILS.md) gives the settings and rules of steps 1 to 4 as used for
the paper, the run times and the cohort sizes.


## Before you start

### Data

Each cohort must be requested from its provider under its data use agreement.

**ADNI**
- Images: T1-weighted MRI. The paper used the conformed volume `mri/orig.mgz` of an
  existing FreeSurfer 5.3 run of each scan.
- Clinical table: ADNIMERGE, with the columns `RID`, `VISCODE`, `EXAMDATE`,
  `EXAMDATE.bl`, `AGE`, `DX` and `DX.bl`.

**AIBL**
- Images: as for ADNI, `mri/orig.mgz` of FreeSurfer 5.3 runs.
- Clinical table: a table in ADNI format with the columns `RID`, `VISCODE`,
  `Month.bl`, `AGE`, `DX` and `DX.bl`.

**OASIS-3**
- Images: the raw T1w NIfTI of each MR session. `run_synthseg.sh` conforms them.
- Clinical tables: `OASIS3_demographics.csv` and `OASIS3_UDSb4_cdr.csv`, as CSV
  files or inside the OASIS-3 data-file zip.
- A file list of the imaging download, described under
  [Scan identifiers](#scan-identifiers).

### Scan identifiers

Scan identifiers are the names of the SynthSeg output folders, and each cohort has
its own rule.

- ADNI and AIBL: `<RID>_<VISCODE>`, for example `<RID>_bl` or `<RID>_m12`.
- OASIS-3: `<OASIS ID>_V<k>`. To find k, list all imaging sessions of the subject,
  MR and PET together, and sort their days. k is the position of the T1w session's
  day in that list. The days come from a file list of the download, a text file
  with one relative path per line, `OASIS3/<OASIS ID>/<OASIS ID>_<MR|PET>_d<day>/...`.
  You can make it by running `find OASIS3 -type f` in the folder that holds the
  download. A scan whose day has no T1w MR file is dropped.

### Software

Three Python environments are needed, because ShapeWorks and Deformetrica each
bring their own packages.

**LoCoFlow environment with extras**
- Used by `clinical.py`, `qc.py`, `split.py`, `build_dataset.py`, and every stage
  of `meshes.py` except `rigid` and `correspond`.
- Create the LoCoFlow environment of the repository (`environment.yml`), then run
  `pip install -r data_preparation/environments/locoflow_extras.txt`. This adds
  nibabel, scikit-image and trimesh.

**ShapeWorks environment**
- Used by `meshes.py rigid`.
- Install ShapeWorks 6.6.1 for Linux: unpack the release and run
  `source ./install_shapeworks.sh`. This creates a conda environment called
  `shapeworks`, with Python 3.9.13 and the `shapeworks` module. The module comes
  only with this installer.

**Deformetrica environment**
- Used by `meshes.py correspond`.
- Create a Python 3.10 virtual environment, run
  `pip install -r data_preparation/environments/deformetrica_requirements.txt`, then
  `pip install --no-deps deformetrica==4.3.0`.
- The paper ran Deformetrica 4.3 with PyTorch 2.9 and KeOps 2.3, newer than the
  versions it declares, so it is installed with `--no-deps`. These cannot share an
  environment with the PyTorch 2.0 and NumPy 1.26 of LoCoFlow.

`meshes.py` loads each tool only in the stage that needs it, so the same file runs
in all three environments. FreeSurfer 7 is needed for `run_synthseg.sh` only. The
paper used FreeSurfer 7.4.1.

The versions used for the paper's data are pinned in `environment.yml` (or
`requirements.txt`) and `data_preparation/environments/locoflow_extras.txt` for the
LoCoFlow environment, and in
`data_preparation/environments/deformetrica_requirements.txt` for Deformetrica. The
ShapeWorks installer sets its own: numpy 1.22.4, pandas 2.0.3, trimesh 3.12.6 and
vtk 9.2.2.

### Hardware

- Surface extraction, quality control and dataset building run on the CPU. Use
  `--workers` to run `raw` and `smooth` in parallel processes.
- ShapeWorks runs on the CPU.
- Deformetrica needs one NVIDIA GPU. Choose it with `CUDA_VISIBLE_DEVICES`.
- KeOps compiles its kernels the first time it runs, which needs `g++`. It keeps
  them in `~/.cache/keops2.3`, or in `KEOPS_CACHE_FOLDER` if that is set.
- NumPy uses every core for the many small matrix operations of `qc.py`. On a
  shared machine, limit it with `OMP_NUM_THREADS=4`.

[DETAILS.md](DETAILS.md#run-times) lists the run time of each stage.


## Run everything at once

After SynthSeg, `run_all.sh` runs steps 2 to 6 with the paper's settings.

```bash
export WORK=/path/to/work
export MESH_PYTHON=/path/to/envs/locoflow/bin/python
export SHAPEWORKS_PYTHON=/path/to/envs/shapeworks/bin/python
export DEFORMETRICA_PYTHON=/path/to/envs/deformetrica/bin/python
export CUDA_VISIBLE_DEVICES=0 WORKERS=8
export ADNI_SEG=/path/to/ADNI/synthseg ADNI_CLINICAL=/path/to/ADNI/ADNIMERGE.csv

# Optional external cohorts. Set the variables of each cohort you have.
export AIBL_SEG=/path/to/AIBL/synthseg AIBL_CLINICAL=/path/to/aibl_clinical.csv

bash data_preparation/run_all.sh
```

OASIS-3 uses `OASIS_SEG`, `OASIS_INVENTORY`, `OASIS_DEMOGRAPHICS` and `OASIS_CDR`.
A cohort whose `*_SEG` variable is not set is skipped. The dataset folders are
written to `$WORK/datasets/left_hippocampus/` and
`$WORK/datasets/left_lateral_ventricle/`.


## The steps one by one

### Segmentation

```bash
source $FREESURFER_HOME/SetUpFreeSurfer.sh
bash data_preparation/run_synthseg.sh scan_list.tsv /path/to/ADNI/synthseg 2
```

`scan_list.tsv` has one line per scan: the scan identifier, a tab, and the input,
a FreeSurfer subject folder or a T1-weighted image. The last argument is the number
of CPU threads.

The output for each scan is `<root>/<scan_id>/<scan_id>.synthseg.mgz` and its
`.synthseg.stats` file. To process one scan, for example in a cluster array job,
set `TASK_INDEX` to its position among the non-empty lines, counting from 0.
[DETAILS.md](DETAILS.md#segmentation) describes how each input is prepared and when
a scan fails.

### Scan tables

```bash
P=/path/to/envs/locoflow/bin/python
$P data_preparation/clinical.py adni --clinical ADNIMERGE.csv \
    --segmentation-root /path/to/ADNI/synthseg --out scans/ADNI.csv
$P data_preparation/clinical.py aibl --clinical aibl_clinical.csv \
    --segmentation-root /path/to/AIBL/synthseg --out scans/AIBL.csv
$P data_preparation/clinical.py oasis --inventory oasis3_files.txt \
    --demographics OASIS3_demographics.csv --cdr OASIS3_UDSb4_cdr.csv \
    --segmentation-root /path/to/OASIS3/synthseg --out scans/OASIS-3.csv
```

Each table has one row per segmented scan with a clinical record, and an
`.audit.json` file next to it gives the counts.
[DETAILS.md](DETAILS.md#scan-tables) gives the columns and how the ages and
diagnoses of each cohort are read.

### Meshes

`meshes.py` has one sub-command per stage. Each stage reads the files of the
previous stage under `--output-root`, and the module docstring lists the folder
layout. ADNI, the training cohort, is run first on its own. The external cohorts
then reuse its scale, rigid reference and template with
`--reference-root <ADNI output root>`. This puts them in ADNI's vertex space, with
the same vertex order, faces, units and rigid frame.

```bash
P=/path/to/envs/locoflow/bin/python
SW=/path/to/envs/shapeworks/bin/python
DF=/path/to/envs/deformetrica/bin/python
M=data_preparation/meshes.py

O=/path/to/work/meshes/ADNI
$P  $M manifest    --output-root $O --segmentation-root /path/to/ADNI/synthseg \
                   --scans scans/ADNI.csv --diagnoses CN AD
$P  $M raw         --output-root $O --workers 8
$P  $M raw-gate    --output-root $O
$P  $M smooth      --output-root $O --workers 8
$P  $M smooth-gate --output-root $O
$P  $M prepare     --output-root $O
$SW $M rigid       --output-root $O
CUDA_VISIBLE_DEVICES=0 $DF $M correspond --output-root $O
$P  $M validate    --output-root $O

# An external cohort: every scan with a clinical row, in ADNI's space.
E=/path/to/work/meshes/AIBL
$P  $M manifest    --output-root $E --segmentation-root /path/to/AIBL/synthseg \
                   --scans scans/AIBL.csv --diagnoses any
$P  $M raw         --output-root $E --workers 8
$P  $M raw-gate    --output-root $E
$P  $M smooth      --output-root $E --workers 8
$P  $M smooth-gate --output-root $E
$P  $M prepare     --output-root $E --reference-root $O
$SW $M rigid       --output-root $E --reference-root $O
CUDA_VISIBLE_DEVICES=0 $DF $M correspond --output-root $E --reference-root $O
$P  $M validate    --output-root $E --reference-root $O
```

[DETAILS.md](DETAILS.md#meshes) describes each stage and its settings for the
paper.

### Quality control and cohort selection

```bash
P=/path/to/envs/locoflow/bin/python
W=/path/to/work
$P data_preparation/qc.py mesh-qc --mesh-root $W/meshes/ADNI \
    --output-dir $W/selection/ADNI/mesh_qc
$P data_preparation/qc.py select --mesh-qc-dir $W/selection/ADNI/mesh_qc \
    --mesh-root $W/meshes/ADNI --output-dir $W/selection/ADNI
```

`mesh-qc` flags failures and warnings for each scan and each pair of consecutive
scans, and `select` applies the cohort rules. ADNI uses the defaults. The external
cohorts use looser settings, which `run_all.sh` sets and
[DETAILS.md](DETAILS.md#quality-control-and-cohort-selection) lists with the checks
and the rules.

### Subject split

```bash
P=/path/to/envs/locoflow/bin/python
$P data_preparation/split.py --selection-dir /path/to/work/selection/ADNI --mode stratified
$P data_preparation/split.py --selection-dir /path/to/work/selection/AIBL --mode all-test
```

`stratified` is used for the training cohort. Within each baseline diagnosis, it
sends about 10% of the subjects to validation, 10% to testing and the rest to
training, with `--seed 42`. `all-test` makes every subject a test subject and is
used for the external cohorts. The split is drawn on the master cohort, before the
exclusions of each structure, so both structures share one subject split. Both
modes write `splits.csv` and `split_summary.json` into the selection folder.
The docstring of `split.py`, which `--help` prints, gives the exact shuffle and
rounding.

### Dataset folders

```bash
P=/path/to/envs/locoflow/bin/python
W=/path/to/work
$P data_preparation/build_dataset.py --structure left_hippocampus \
    --out $W/datasets/left_hippocampus \
    --cohort ADNI=$W/selection/ADNI --cohort AIBL=$W/selection/AIBL \
    --cohort OASIS-3=$W/selection/OASIS-3
```

The script reads the `final_ply_mm` mesh of every kept scan and writes `meshes.npy`,
`faces.npy` and `scans.csv`, in the format of
[docs/DATA_FORMAT.md](../docs/DATA_FORMAT.md). Identifiers are prefixed with the
cohort name, and all cohorts must share one face array.
The docstring of `build_dataset.py`, which `--help` prints, gives the row order and
the other rules. The folder is ready for `scripts/fit_pca.py --data <folder> --cohort ADNI`.
