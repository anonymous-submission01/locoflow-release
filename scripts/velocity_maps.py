"""Map the disease velocity of the surface (Fig. 2).

Example:

    python scripts/velocity_maps.py --data $D --pca $O/shape_model.npz \\
        --checkpoints $O/runs/s42/best.pt $O/runs/s43/best.pt $O/runs/s44/best.pt \\
        --split test --cohort ADNI --out $O/velocity_maps

The maps show the mean AD minus CN normal velocity (mm/year) at the scans.
Only subjects with enough scans over a long enough span are used, as set by
eligible_min_scans and eligible_min_span_years in the velocity section of
configs/locoflow.json.

Model map: the velocity with d = 1 minus the velocity with d = 0, from the
diagonal phi(z, s, s, d) at the scans of the AD subjects, mapped through the
linear decoder and averaged over seeds. Scan map: the AD map minus the CN map
of the slopes fitted to each subject's rigidly aligned scans. Rigid motion is
removed and the normal component is taken on each scan.

The output folder receives maps.npz (the value at every template vertex),
maps.json (map means, the model over scans ratio and subject counts) and
maps.png (a picture of both maps).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from locoflow.config import load_config
from locoflow.data import load_dataset, select
from locoflow.evaluation import load_checkpoints
from locoflow.metrics.velocity import disease_velocity_maps
from locoflow.paths import data_dir, output_dir
from locoflow.pca import PCAShapeModel


def draw(
    maps: dict[str, np.ndarray], template: np.ndarray, faces: np.ndarray, path: Path
) -> None:
    """Draw the scan map and the model map with a shared diverging colour scale."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    # View along the principal axes: long axis horizontal, second axis vertical.
    centred = template - template.mean(axis=0)
    axes = np.linalg.svd(centred, full_matrices=False)[2]
    view = centred @ axes.T

    panels = (
        ("Scans", maps["scans_ad_minus_cn"]),
        ("LoCoFlow", maps["model_ad_minus_cn"]),
    )
    all_values = np.concatenate([values for _title, values in panels])
    limit = float(np.nanquantile(np.abs(all_values), 0.98)) or 1.0
    norm = TwoSlopeNorm(0.0, -limit, limit)
    span = np.ptp(view, axis=0).max() / 2.0

    fig = plt.figure(figsize=(7.0, 3.0))
    for k, (title, values) in enumerate(panels):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        face_values = np.nan_to_num(values[faces].mean(axis=1))
        colours = plt.get_cmap("RdBu_r")(norm(face_values))
        ax.add_collection3d(
            Poly3DCollection(view[faces], facecolors=colours, edgecolor="none")
        )
        ax.set_xlim(-span, span)
        ax.set_ylim(-span, span)
        ax.set_zlim(-span, span)
        ax.view_init(elev=90, azim=-90)
        ax.set_axis_off()
        ax.set_title(f"{title}\nmean {np.nanmean(values):+.3f}", fontsize=9)

    bar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap="RdBu_r"), ax=fig.axes, shrink=0.7
    )
    bar.set_label("AD minus CN normal velocity (mm/year)")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data", default=None, help="dataset folder (default: $LOCOFLOW_DATA)"
    )
    parser.add_argument(
        "--pca", type=Path, required=True, help="shape model from fit_pca.py"
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        type=Path,
        required=True,
        help="one checkpoint per seed",
    )
    parser.add_argument("--split", default="test", help="split to use (default: test)")
    parser.add_argument(
        "--cohort",
        default=None,
        help="cohort to use (default: every cohort of the split)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="configuration file (default: configs/locoflow.json)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output folder (default: $LOCOFLOW_OUTPUT/velocity_maps)",
    )
    args = parser.parse_args()

    velocity = load_config(args.config)["velocity"]
    dataset = load_dataset(data_dir(args.data))
    sequences = select(dataset, split=args.split, cohort=args.cohort)
    result = disease_velocity_maps(
        load_checkpoints(args.checkpoints),
        PCAShapeModel.load(args.pca),
        dataset,
        sequences,
        min_scans=int(velocity["eligible_min_scans"]),
        min_span=float(velocity["eligible_min_span_years"]),
        iterations=int(velocity["procrustes_iterations"]),
    )

    out = output_dir(args.out, "velocity_maps")
    np.savez(
        out / "maps.npz", template=result.template, faces=dataset.faces, **result.maps
    )

    means = {key: float(np.nanmean(value)) for key, value in result.maps.items()}
    if means["scans_ad_minus_cn"] != 0.0:
        ratio = means["model_ad_minus_cn"] / means["scans_ad_minus_cn"]
    else:
        ratio = float("nan")
    summary = {
        "map_means_mm_per_year": means,
        "model_over_scans": ratio,
        "subjects": result.counts,
    }
    (out / "maps.json").write_text(json.dumps(summary, indent=2) + "\n")
    draw(result.maps, result.template, dataset.faces, out / "maps.png")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
