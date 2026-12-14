"""Measure the time per prediction (Fig. 6).

Example:

    python scripts/timing.py --data $D --pca $O/shape_model.npz \\
        --checkpoint $O/runs/s42/best.pt --split val --device cuda:0 \\
        --out $O/timing.json

One prediction is one evaluation of Phi from a scan to horizon_years later,
set in the timing section of configs/locoflow.json. The script reports the
median wall time in milliseconds over repeated runs, after warm-up runs: for
the dynamics of one scan and of all scans of the split, and for PCA encoding
and decoding of all scans. On a GPU, CUDA is synchronised around each call.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from locoflow.config import load_config
from locoflow.data import load_dataset, select
from locoflow.model import CocycleNetwork
from locoflow.paths import data_dir
from locoflow.pca import PCAShapeModel


def median_ms(
    function: Callable[[], object], device: torch.device, repeats: int, warmup: int
) -> float:
    """Return the median wall time of function in milliseconds."""

    def sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(warmup):
        function()

    samples = []
    for _ in range(repeats):
        sync()
        begin = time.perf_counter()
        function()
        sync()
        samples.append(1000.0 * (time.perf_counter() - begin))
    return float(np.median(samples))


@torch.no_grad()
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
        "--checkpoint", type=Path, required=True, help="one LoCoFlow checkpoint"
    )
    parser.add_argument(
        "--split", default="val", help="split whose scans are timed (default: val)"
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="torch device, for example cpu or cuda:0 (default: cpu)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="CPU threads for torch (default: torch's choice)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="configuration file (default: configs/locoflow.json)",
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="output .json file (optional)"
    )
    args = parser.parse_args()

    timing = load_config(args.config)["timing"]
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)

    # Load the scans, the shape model and the network.
    dataset = load_dataset(data_dir(args.data))
    sequences = select(dataset, split=args.split)
    shape_model = PCAShapeModel.load(args.pca)
    meshes = sequences.meshes(dataset)
    model = CocycleNetwork.load(args.checkpoint).to(device).eval()
    decoder = shape_model.decoder().to(device)

    # Inputs on the device.
    z = torch.as_tensor(shape_model.encode(meshes), device=device)
    s = torch.as_tensor(sequences.ages, device=device)
    t = s + float(timing["horizon_years"])
    d = torch.as_tensor(sequences.labels, dtype=torch.float32, device=device)

    # The steps of PCAShapeModel.encode, in torch, so encoding runs on the device.
    flat = torch.as_tensor(meshes.reshape(len(meshes), -1), device=device)
    mean = torch.as_tensor(shape_model.mean, device=device)
    components = torch.as_tensor(shape_model.components, device=device)
    code_mean = torch.as_tensor(shape_model.code_mean, device=device)
    code_std = torch.as_tensor(shape_model.code_std, device=device)

    def encode() -> torch.Tensor:
        return ((flat - mean) @ components.T - code_mean) / code_std

    repeats, warmup = int(timing["repeats"]), int(timing["warmup"])

    def timed(function: Callable[[], object]) -> float:
        return median_ms(function, device, repeats, warmup)

    result = {
        "device": str(device),
        "threads": torch.get_num_threads(),
        "scans": int(len(z)),
        "repeats": repeats,
        "dynamics_ms_one_scan": timed(lambda: model(z[:1], s[:1], t[:1], d[:1])),
        "dynamics_ms_all_scans": timed(lambda: model(z, s, t, d)),
        "decode_ms_all_scans": timed(lambda: decoder(z)),
        "encode_ms_all_scans": timed(encode),
    }

    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
