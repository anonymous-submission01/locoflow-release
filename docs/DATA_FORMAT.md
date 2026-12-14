# Data format

This page describes the files LoCoFlow reads: the dataset folder, and the
prediction files used to score other methods. The files LoCoFlow writes are
described in [USAGE.md](USAGE.md#output-files).


## Dataset folder

LoCoFlow reads one dataset folder per anatomical structure. The folder contains
everything the code needs. The shape model computes the codes from the meshes, and
the scan pairs come from the scan table.

```
<dataset>/
  meshes.npy   float32 [N, V, 3]   vertex coordinates in mm, all meshes in vertex correspondence
  faces.npy    int64   [F, 3]      the shared triangles of a closed surface
  scans.csv    N rows              one row per mesh, in the same order as meshes.npy
```

The faces may have either orientation, as long as it is the same for all faces.

A folder can hold several cohorts, told apart by the `cohort` column. In the paper
each folder holds ADNI, split into train, val and test subjects, and the external
cohorts AIBL and OASIS-3, whose scans all have the split `test`.


## scans.csv

| Column | Type | Meaning |
|---|---|---|
| `scan_id` | string | Unique scan identifier. |
| `subject_id` | string | Subject identifier, unique across cohorts. Prefixing it with the cohort name is one way. |
| `cohort` | string | Cohort name, such as `ADNI`, `AIBL` or `OASIS-3`. Scripts select it with `--cohort`. |
| `split` | `train`, `val` or `test` | The subject's split. External cohorts use `test` only. |
| `age` | float | Age at the scan in years. The scans of a subject must have different ages. |
| `label` | 0 or 1 | The diagnosis input d of the model: 0 for a control (CN) and 1 for a patient with AD. One value per subject. |
| `diagnosis` | string, optional | The subject's diagnosis, such as CN or AD. The code does not use it. |

When a folder is loaded, the code checks that:

- all the columns above are present,
- every `scan_id` is unique,
- each subject has one label and one split,
- the face indices are within the vertex range,
- there are as many rows as meshes.

Subjects with fewer than two scans are ignored. Within a subject, scans are sorted
by age. Subjects keep the order of their first row.

Outputs call the two groups `CN` (label 0) and `AD` (label 1).


## How the splits are used

The shape model and the age scaling of the network are fitted on the training
scans. The checkpoint is chosen on the validation scans, and the test scans are
used only for evaluation.

Training draws equal numbers of pairs from four groups: controls and patients,
each with adjacent pairs and with pairs that skip a scan. The training split
therefore needs subjects of both labels, including some with three or more scans.

Annual rates use the age difference between the first and the last scan. Give
`age` with the precision of the scan dates. Whole-year ages give whole-year
intervals.


## How the paper's meshes were made

The meshes of the paper were made from T1-weighted MRI with the pipeline in
`data_preparation/`, described in
[data_preparation/README.md](../data_preparation/README.md). The hippocampus meshes
have 2,746 vertices and 5,488 faces, and the lateral ventricle meshes 8,346 vertices
and 16,688 faces.

Any pipeline that gives meshes in vertex correspondence, in mm and in one common
rigid frame can be used instead. The PCA uses the meshes as they are, with no extra
centring, alignment or scaling. Small pose differences between the scans of a
subject therefore stay in the data. The velocity analyses remove rigid motion
themselves.


## Prediction files

`scripts/evaluate.py --predictions` scores the predictions of any method with the
same metrics as LoCoFlow. Give one `.npz` file per seed with these keys:

| Key | Type and shape | Meaning |
|---|---|---|
| `subject_id` | str [S] | Subjects of the evaluated split and cohort, as in `scans.csv`. A subset is allowed. |
| `first_last` | float [S, V, 3] | Each subject's last scan, predicted from its first scan. In mm, with the vertex order and frame of `meshes.npy`. |
| `history` | float [S, V, 3], optional | Each subject's last scan, predicted from each of its most recent earlier scans (at most four) and averaged vertex by vertex. For a subject with two scans this is its normal prediction. |

To write one file in Python, with arrays from the method being scored:

```python
import numpy as np

np.savez(
    "rnn_s42.npz",
    subject_id=np.asarray(subject_ids, dtype=str),
    first_last=predicted_last_meshes,
    history=predicted_history_meshes,
)
```

The observed meshes, ages and labels come from the dataset folder, so every method
is scored on the same data. A subject missing from a file is not scored for that
method, and the reported subject count shows this. A subject enters the seed
average, and the observed group rate, only if every seed's file contains it.
LoCoFlow's own predictions can be written in this format with
`evaluate.py --save-predictions`. The files are named `predictions_seed<seed>.npz`.
