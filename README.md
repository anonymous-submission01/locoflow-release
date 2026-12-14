# LoCoFlow: Longitudinal Cocycle Flow in Latent Space for Subcortical Shape Modeling

LoCoFlow predicts how the surface of a brain structure changes between two ages.
It needs only one scan of the subject. Each prediction is a single pass through a
network, so no ODE solver is needed, however far apart the two ages are.

This repository accompanies an anonymous IPMI 2027 submission. It contains the
LoCoFlow model, its training and evaluation code, the pipeline that turns MRI into
meshes, and the scripts that produce Tables 1 to 3 and Figs. 2, 5 and 6 of the
paper. The baseline methods, Figs. 3 and 4 and the turntable of Fig. 2 below
have no code here. No data, latent codes or trained weights are included.


## What you need

- The data: ADNI, AIBL and OASIS-3, each requested from its provider
  under its data use agreement.
- Python 3.10 with PyTorch 2.0 and the packages in `environment.yml`. A CPU is
  enough and a GPU is optional.
- Only if you build the meshes yourself: FreeSurfer 7, ShapeWorks 6.6.1,
  Deformetrica 4.3 and one NVIDIA GPU. See
  [data_preparation/README.md](data_preparation/README.md).


## Installation

With conda:

```bash
conda env create -f environment.yml
conda activate locoflow
pip install -e .
```

With pip and Python 3.10:

```bash
pip install -r requirements.txt
pip install -e .
```

`pip install -e .` makes the `locoflow` package importable, so the scripts can be
run from the repository root. To check the installation, run the tests. They build
tiny meshes and datasets in memory and in a temporary folder, so they need no real
data:

```bash
python -m pytest
```


## Quick start

These commands fit the shape model, train one network and score it on the ADNI
test subjects. They use one dataset folder, described in
[docs/DATA_FORMAT.md](docs/DATA_FORMAT.md).

```bash
D=/path/to/datasets/left_hippocampus     # a dataset folder
O=/path/to/outputs/hippocampus           # where the outputs go

python scripts/fit_pca.py --data $D --cohort ADNI --out $O/shape_model.npz
python scripts/train.py --data $D --pca $O/shape_model.npz --structure hippocampus \
    --seed 42 --out $O/runs/s42
python scripts/evaluate.py --data $D --pca $O/shape_model.npz \
    --checkpoints $O/runs/s42/best.pt --seeds 42 \
    --split test --cohort ADNI --out $O/eval/LoCoFlow/ADNI
```

The scripts run on the CPU by default. Add `--device cuda:0` to `train.py`,
`evaluate.py` or `timing.py` to use a GPU. [docs/USAGE.md](docs/USAGE.md) lists the
commands for every table and figure.


## How LoCoFlow works

<p align="center">
  <img src="assets/figures/method_overview.png" width="900" alt="Method overview: (a) shape model, (b) cocycle training on the stored codes, (c) cocycle network, (d) inference from one scan">
</p>

<p align="center"><sub>
Fig. 1. Method overview: (a) the shape model, (b) training on the stored codes,
(c) the cocycle network and (d) prediction from one scan.
</sub></p>

LoCoFlow works in two stages. First, a shape model turns each mesh into a short
code. We use PCA with 128 components and keep it fixed. Second, a network moves the
code from the age of the scan to a target age, which can be later or earlier:

```math
\Phi_\theta(z,s,t,d) = z + (t-s)\,\bigl(\varphi_\mathrm{C}(z,s,t) + d\,\varphi_\mathrm{D}(z,s,t)\bigr),
\qquad \hat X_t = D\bigl(\Phi_\theta(E(X_s),s,t,d)\bigr)
```

Here *z* is the code of a scan taken at age *s*, and *t* is the target age. The
diagnosis input *d* is 0 for a control and 1 for a patient. *E* and *D* are the
encoder and decoder of the shape model. The first velocity term is shared by all
subjects, and the second is a disease velocity that *d* switches on. Because the
change is multiplied by *t - s*, the network returns *z* unchanged when *t = s*.

Training uses five losses:

| Loss | What it compares |
|---|---|
| L<sub>code</sub> | The predicted code with the stored code of the target scan. |
| L<sub>mesh</sub> | The decoded prediction with the observed target mesh, using mean L1 and L2 vertex errors. |
| L<sub>visit</sub> | A two-step prediction through the age of a middle scan with the direct prediction. Only pairs that skip a scan have one. |
| L<sub>rand</sub> | The same two-step check through a random age between the two scans. |
| L<sub>inv</sub> | The code after going to the target age and back with the starting code. |

The total loss is

```math
0.25\,L_\mathrm{code} + L_\mathrm{mesh}
+ r(e)\,\bigl(100\,L_\mathrm{visit} + 100\,L_\mathrm{rand} + 50\,L_\mathrm{inv}\bigr),
\qquad r(e) = \min(1, e/10)
```

where *e* is the epoch. The ramp *r(e)* brings in the three consistency losses
over the first ten epochs. All weights are in `configs/locoflow.json`.

The consistency losses teach the network to give the same result whether it jumps
from *s* to *t* directly or stops in between, and to come back to the start when it
goes back. With these two properties it behaves like the flow of an ODE without
solving one.


## Data

LoCoFlow reads one dataset folder per structure. The folder holds the meshes, the
triangles they share, and a table with one row per scan. All meshes have the same
vertices in the same order. [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md) describes the
format. The empty `data/` folder is a convenient place for your dataset folders.


## Preparing the data

[`data_preparation/`](data_preparation/README.md) builds the dataset folders from
T1-weighted MRI with the pipeline we used for the paper. It segments each scan with
SynthSeg, extracts a lightly smoothed surface, aligns the surfaces with ShapeWorks,
puts them in vertex correspondence with Deformetrica, checks their quality, applies
the cohort rules and splits the subjects.

After SynthSeg, `data_preparation/run_all.sh` runs every other step with the
paper's settings. [data_preparation/README.md](data_preparation/README.md) shows how
to set it up. AIBL and OASIS-3 are optional. Their meshes use the ADNI template, so
a model trained on ADNI applies to them directly.


## Reproducing the paper

[docs/USAGE.md](docs/USAGE.md) gives every command, once per structure. This table
shows which script produces what.

| Script | Produces |
|---|---|
| `fit_pca.py` | The shape model. |
| `train.py` | One trained network per seed, with and without the disease head. |
| `evaluate.py` | Tables 1 and 2: vertex, history and volume rate errors. |
| `consistency.py` | The composition and inverse defects of Table 3. |
| `velocity_maps.py` | Fig. 2: disease velocity at the scans. |
| `velocity_per_year.py` | Fig. 5: velocity and accumulated change along the prediction. |
| `timing.py` | Fig. 6: time per prediction for LoCoFlow. |
| `make_tables.py` | Markdown and LaTeX tables, with paired tests. |


## Repository layout

```
locoflow/            the LoCoFlow package: model, shape model, losses, training, metrics
scripts/             command-line scripts (table above)
configs/             locoflow.json, with every hyperparameter
data_preparation/    from MRI to dataset folders
docs/                DATA_FORMAT.md and USAGE.md
tests/               unit tests
data/                empty, for your dataset folders
assets/              figures and the turntable shown here
```


## Results

These are figures from the paper. Each caption says which subjects it uses.

<p align="center"><img src="assets/figures/fig2_velocity_maps.png" width="900" alt="Fig. 2: AD minus CN surface velocity maps"></p>

Fig. 2. Mean AD minus CN normal velocity of the surface, in mm/year, at the scans of
ADNI test subjects with at least 3 scans over at least 1 year. Rigid motion is
removed. For each model the map is the prediction as AD minus the prediction as CN.
For the scans it is the AD map minus the CN map of slopes fitted to each subject's
scans. The number under each map is its mean.

<p align="center"><img src="assets/gifs/disease_velocity_turntable.gif" width="820" alt="Turntable of the disease velocity maps of Fig. 2"></p>

Fig. 2 as a turntable of the same maps.

<p align="center"><img src="assets/figures/fig3_cn_ad_conditions.png" width="900" alt="Fig. 3: hippocampal predictions under the CN and AD conditions"></p>

Fig. 3. Hippocampal predictions from one ADNI CN scan, as CN (d = 0) and as AD
(d = 1). The percentages give the volume change since the scan.

<p align="center"><img src="assets/figures/fig4_shape_models.png" width="900" alt="Fig. 4: LoCoFlow and the Neural ODE on five shape models"></p>

Fig. 4. LoCoFlow and the Neural ODE on five shape models, on the ADNI test split:
(a) recovered AD rate, (b) ASSD and (c) vertex error. Error bars show the standard
deviation over seeds.

<p align="center"><img src="assets/figures/fig5_velocity_per_year.png" width="900" alt="Fig. 5: velocity and accumulated surface change along the prediction"></p>

Fig. 5. Velocity (a, c) and accumulated surface change (b, d) along LoCoFlow's
prediction from each subject's first scan, for the model with the diagnosis input
and for a model trained without it. Subjects come from the ADNI test split, AIBL
and OASIS-3. Circles are measured from the aligned scans and show the mean and 95%
confidence interval in two-year bins.

<p align="center"><img src="assets/figures/fig6_time_per_prediction.png" width="900" alt="Fig. 6: time per prediction"></p>

Fig. 6. Time per prediction in ms, on a log scale, as the median of 50 runs.
TransfMesh† is TransforMesh including mesh encoding and decoding.


## License

MIT License, Anonymous Authors. See [LICENSE](LICENSE).
