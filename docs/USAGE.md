# Usage

This page lists the commands behind the tables and figures of the paper, the
outputs they write, and the definitions of the metrics.

Run every command from the repository root, after `pip install -e .` (see the
README). `train.py`, `evaluate.py` and `timing.py` run on the CPU unless you add
`--device cuda:0`.


## Before you start

Each script takes the dataset folder with `--data` and an output location with
`--out`. If you leave them out, the scripts use two environment variables instead:

```bash
export LOCOFLOW_DATA=/path/to/dataset      # a dataset folder, see docs/DATA_FORMAT.md
export LOCOFLOW_OUTPUT=/path/to/outputs    # where every output is written
```

Three scripts behave differently. `consistency.py` and `timing.py` only print their
result unless you give `--out`. `make_tables.py` always needs `--out`.

The paper uses one dataset folder per structure, holding the cohorts described in
[DATA_FORMAT.md](DATA_FORMAT.md#dataset-folder). The commands below use three
variables. Run them once for each structure.

```bash
S=hippocampus                                 # or lateral_ventricle
D=/path/to/datasets/left_hippocampus          # the dataset folder of this structure
O=/path/to/outputs/hippocampus                # the output folder of this structure
```

All hyperparameters are in `configs/locoflow.json`, described under
[Configuration](#configuration) below.


## Fit the shape model

The shape model is a PCA with 128 components, fitted on the ADNI training scans.

```bash
python scripts/fit_pca.py --data $D --cohort ADNI --out $O/shape_model.npz
```


## Train

Train three seeds of the full model, and three seeds of the variant without the
disease head, which Fig. 5 uses.

```bash
for seed in 42 43 44; do
  python scripts/train.py --data $D --pca $O/shape_model.npz --structure $S \
      --seed $seed --out $O/runs/s$seed
  python scripts/train.py --data $D --pca $O/shape_model.npz --structure $S \
      --seed $seed --no-disease-head --out $O/runs/no_head_s$seed
done
RUNS="$O/runs/s42/best.pt $O/runs/s43/best.pt $O/runs/s44/best.pt"
NOHEAD="$O/runs/no_head_s42/best.pt $O/runs/no_head_s43/best.pt $O/runs/no_head_s44/best.pt"
```

Each run folder holds:

- `best.pt`, the selected epoch,
- `last.pt`, the last epoch,
- `history.jsonl`, with the training losses and validation values of every epoch,
- `summary.json`, with the selected epoch and the run settings,
- `config.json`, the configuration used.

`--structure` picks an entry of the `structures` section of the configuration.
Only `train.py` takes it. In the paper both structures use the shared values.

### Variants of Table 3

The other rows of Table 3 are the same network trained with fewer consistency
losses. `--override` sets loss weights to zero. A run with `--override` must give
its own `--out`, so it cannot overwrite the main run.

```bash
for seed in 42 43 44; do
  python scripts/train.py --data $D --pca $O/shape_model.npz --structure $S \
      --seed $seed --out $O/runs/no_consistency_s$seed \
      --override loss.visit=0 --override loss.rand=0 --override loss.inv=0
done
```

| Table 3 row | Overrides |
|---|---|
| no consistency loss | `loss.visit=0 loss.rand=0 loss.inv=0` |
| L_visit only | `loss.rand=0 loss.inv=0` |
| L_rand only | `loss.visit=0 loss.inv=0` |
| L_inv only | `loss.visit=0 loss.rand=0` |

Each override is passed with its own `--override`. Score each row with
`evaluate.py --cohort ADNI` and `consistency.py`, as shown below.


## Evaluate (Tables 1 and 2)

Every test subject is predicted from its first scan to its last scan, in each
cohort.

```bash
for cohort in ADNI AIBL OASIS-3; do
  python scripts/evaluate.py --data $D --pca $O/shape_model.npz \
      --checkpoints $RUNS --seeds 42 43 44 \
      --split test --cohort $cohort --out $O/eval/LoCoFlow/$cohort
done
```

`summary.json` holds the table cells:

| Key | Table column | Meaning |
|---|---|---|
| `vertex` | Vertex | Vertex error, last scan predicted from the first, in mm. |
| `history` | History | The same, averaging the predictions from up to four earlier scans. |
| `vertex_long` | >6 y | Vertex error of the subjects followed for more than six years. |
| `AD.rate`, `CN.rate` | AD rate, CN rate | Predicted group rate of volume change, in %/year. |
| `AD.error`, `CN.error` | AD err., CN err. | Mean absolute error of the subjects' rates. |
| `AD.observed_rate`, `CN.observed_rate` | Observed row | Observed group rate on the same subjects. |
| `AD.recovered`, `CN.recovered` | | Predicted group rate over observed group rate. |

`--assd` adds the ASSD of every prediction as `assd`. `--save-predictions` also
writes LoCoFlow's predictions as prediction files (see
[Score other methods](#score-other-methods)).


## Measure the consistency defects (Table 3)

```bash
python scripts/consistency.py --data $D --pca $O/shape_model.npz \
    --checkpoints $RUNS --split test --cohort ADNI \
    --out $O/consistency/LoCoFlow.json
```

The file holds the composition and inverse defects of each checkpoint, and their
mean and standard deviation over seeds, in percent of the predicted change.


## Map the disease velocity (Fig. 2)

```bash
python scripts/velocity_maps.py --data $D --pca $O/shape_model.npz \
    --checkpoints $RUNS --split test --cohort ADNI --out $O/velocity_maps
```

The maps use ADNI test subjects with at least three scans spanning at least one
year. The script writes:

- `maps.json`, with the map means, the model over scans ratio and the subject
  counts,
- `maps.npz`, with the value of every map at every template vertex,
- `maps.png`, a picture of the scan map and the model map.


## Follow the velocity along the prediction (Fig. 5)

```bash
python scripts/velocity_per_year.py --data $D --pca $O/shape_model.npz \
    --checkpoints $RUNS --checkpoints-no-disease $NOHEAD \
    --split test --cohorts ADNI AIBL OASIS-3 --out $O/velocity_per_year
```

The script writes:

- `trajectories.npz`, with the speed and accumulated change of every subject at
  every year,
- `velocity_per_year.json`, with the plotted group means and their intervals,
- `velocity_per_year.png`, the figure.


## Time the predictions (Fig. 6)

```bash
python scripts/timing.py --data $D --pca $O/shape_model.npz \
    --checkpoint $O/runs/s42/best.pt --split val --device cuda:0 \
    --out $O/timing.json
```

Use `--device cpu` for the CPU times. The file holds the median time in
milliseconds for one scan and for all scans of the split, and for PCA encoding and
decoding.


## Build the tables

In these commands, `HO` is the hippocampus output folder and `LO` is the lateral
ventricle output folder.

```bash
# Table 1 (ADNI). Other methods are scored from prediction files, see below.
python scripts/make_tables.py --blocks Hippocampus "Lateral ventricle" \
    --row "LoCoFlow=$HO/eval/LoCoFlow/ADNI,$LO/eval/LoCoFlow/ADNI" \
    --row "RNN=$HO/eval/RNN/ADNI,$LO/eval/RNN/ADNI" \
    --columns vertex history AD.rate AD.error CN.rate \
    --reference LoCoFlow --observed --out tables/table1

# Table 2 (external cohorts), one call per structure.
python scripts/make_tables.py --blocks AIBL OASIS-3 \
    --row "LoCoFlow=$HO/eval/LoCoFlow/AIBL,$HO/eval/LoCoFlow/OASIS-3" \
    --columns vertex vertex_long AD.error CN.error --out tables/table2_hippocampus

# Table 3 (ADNI), one row per objective.
python scripts/make_tables.py --blocks Hippocampus "Lateral ventricle" \
    --row "LoCoFlow=$HO/eval/LoCoFlow/ADNI,$LO/eval/LoCoFlow/ADNI" \
    --consistency "LoCoFlow=$HO/consistency/LoCoFlow.json,$LO/consistency/LoCoFlow.json" \
    --columns vertex AD.rate composition inverse --observed --out tables/table3
```

Each call writes `<out>.md` and `<out>.tex`. In the paper the long follow-up
column of Table 2 is reported for OASIS-3 only.

How the cells are marked:

- Bold marks the best row of a cell and underline the second best. Only rows that
  cover every subject of the cell are ranked.
- Lower is better for errors and defects. For rates, best means closest to the
  observed group rate. For the recovered fraction, best means closest to 1.
- `--observed` adds the observed group rates as the last row.

With more than one `--row` and `--reference`, the script also writes
`<out>_tests.csv`. For each block it compares the reference row with every other
row on the subjects both rows have, in the columns `vertex`, `history`, `assd`,
`AD.error` and `CN.error`. The test is a paired Wilcoxon signed-rank test on the
seed averages of each subject, with Holm correction over the other rows.


## Score other methods

You can score another method with the same metrics. Save its predictions as one
`.npz` file per seed, in the format described in
[DATA_FORMAT.md](DATA_FORMAT.md#prediction-files), then run:

```bash
python scripts/evaluate.py --data $D \
    --predictions rnn_s42.npz rnn_s43.npz rnn_s44.npz --seeds 42 43 44 \
    --split test --cohort ADNI --out $O/eval/RNN/ADNI
```


## Configuration

`configs/locoflow.json` holds every hyperparameter, grouped in sections.

| Section | Used by | Holds |
|---|---|---|
| `shape_model` | `fit_pca.py` | The number of components fitted and kept, and the randomized PCA settings. |
| `model` | `train.py` | Network width, residual blocks, dropout and whether to use the disease head. |
| `loss` | `train.py` | Loss weights, the range of the random composition age and the smallest loss scale. |
| `training` | `train.py` | Epochs, batch size, pairs per epoch, learning rates, the consistency ramp, early stopping and CPU threads. |
| `evaluation` | `evaluate.py` | How many earlier scans the history uses, and the long follow-up threshold. |
| `velocity` | `velocity_maps.py`, `velocity_per_year.py` | Subject selection, Procrustes iterations, horizon, age limit, windows, bins and bootstrap. |
| `timing` | `timing.py` | Repeats, warm-up runs and the prediction horizon. |
| `structures` | `train.py --structure` | Changes for one structure. The paper has none. |

`train.py --override section.key=value` changes one value for one run. The value is
read as JSON, so numbers, `true`, `false` and `null` keep their type. An unknown key
is an error.


## Definitions

Vertex error. The mean Euclidean distance between corresponding vertices of the
predicted and the observed last mesh, in mm. Every test subject is predicted from
its first scan to its last scan, with its own diagnosis.

History error. The last scan is predicted from each of the most recent earlier
scans, at most four of them, and the decoded meshes are averaged vertex by vertex.
Every test subject is scored. A subject with two scans has one earlier scan, so its
history prediction is its normal prediction.

Annual volume change. With V_s the volume of the observed first mesh, V_t the
volume of the predicted or observed last mesh, and t - s the age difference in
years, the rate in %/year is

```
rate = 100 log(V_t / V_s) / (t - s)
```

The group rate is the mean over the subjects of the group. The error is the mean
absolute difference between each subject's predicted and observed rates. The
recovered fraction is the predicted group rate over the observed group rate.

Seeds and subjects. Each table value is computed in two steps: each subject is
averaged over the seeds, then the subjects are averaged. The standard deviation is
taken over seeds, of the mean of each seed.

Composition and inverse defects. These use every pair of scans (s, t) of each
subject, with the code z of the earlier scan and u = (s + t) / 2. The norms are
taken in the standardised code space.

```
change      = || Phi(z, s, t) - z ||
composition = || Phi(Phi(z, s, u), u, t) - Phi(z, s, t) ||
inverse     = || Phi(Phi(z, s, t), t, s) - z ||
```

Each defect is summed over all pairs, divided by the summed change and multiplied
by 100.

Checkpoint. After every epoch, each validation subject's last scan is predicted
from its first scan. The criterion is the mean of the CN and AD group means of the
vertex error. `best.pt` is the epoch with the lowest criterion from epoch 10, the
first epoch at full consistency weight. Training stops when the criterion has not
improved for 40 epochs.


## Output files

### Shape model (`fit_pca.py`)

`shape_model.npz` holds these arrays. Load it with
`locoflow.pca.PCAShapeModel.load(path)`.

| Key | Shape | Content |
|---|---|---|
| `mean` | [3V] | The mean shape. |
| `components` | [m, 3V] | The principal directions, with orthonormal rows. |
| `code_mean`, `code_std` | [m] | Mean and standard deviation of the training codes. |
| `faces` | [F, 3] | The template triangles. |
| `explained_variance_ratio` | [m] | Variance explained by each component. |

A mesh x, flattened to 3V numbers, has the code
z = ((x - mean) C^T - code_mean) / code_std, with C the components. Decoding
inverts both steps.

### Checkpoints (`train.py`)

`best.pt` and `last.pt` are dictionaries with these keys. Load one with
`locoflow.model.CocycleNetwork.load(path)`. The network takes standardised codes
and ages in years: `model(z, s, t, d)`.

| Key | Content |
|---|---|
| `hyperparameters` | Network sizes, `disease_head`, and the training age range `age_min` and `age_span` used to scale ages. |
| `state_dict` | The network weights. |
| `epoch`, `validation` | The epoch and its validation values. |
| `scales`, `seed`, `config` | The loss scales, the seed and the configuration of the run. |

### Evaluation (`evaluate.py`)

`subjects.csv` has one row per subject and seed, with these columns: `seed`,
`subject_id`, `cohort`, `group`, `n_scans`, `first_age`, `last_age`,
`follow_up_years`, `observed_rate`, `vertex`, `predicted_rate`, `rate_error`,
`history`, and `assd` when `--assd` is given.

`summary.json` holds the table cells described under
[Evaluate](#evaluate-tables-1-and-2). Each cell gives the mean over subjects of the
seed averages, the standard deviation over seeds, and the subject count. The
observed group rate uses the same subjects as the predicted group rate, which are
the subjects present in every seed's predictions.
