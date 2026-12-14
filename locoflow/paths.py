"""Find the dataset folder and the output folder.

Every script takes --data and --out. If they are left out, the scripts read
two environment variables instead, so a shell can be set up once:

    export LOCOFLOW_DATA=/path/to/dataset     # a dataset folder (docs/DATA_FORMAT.md)
    export LOCOFLOW_OUTPUT=/path/to/outputs   # where every output is written
"""

from __future__ import annotations

import os
from pathlib import Path

DATA_VARIABLE = "LOCOFLOW_DATA"
OUTPUT_VARIABLE = "LOCOFLOW_OUTPUT"


def data_dir(value: str | os.PathLike | None = None) -> Path:
    """Return the dataset folder: value if given, else $LOCOFLOW_DATA."""
    chosen = value if value is not None else os.environ.get(DATA_VARIABLE)
    if not chosen:
        raise ValueError(f"no dataset folder. Pass --data or set ${DATA_VARIABLE}")
    return Path(chosen).expanduser()


def output_dir(value: str | os.PathLike | None = None, *parts: str) -> Path:
    """Return an output folder and create it if needed.

    The folder is value if given. Otherwise it is $LOCOFLOW_OUTPUT joined with
    parts, for example $LOCOFLOW_OUTPUT/runs/s42.
    """
    if value is not None:
        path = Path(value).expanduser()
    else:
        base = os.environ.get(OUTPUT_VARIABLE)
        if not base:
            raise ValueError(f"no output folder. Pass --out or set ${OUTPUT_VARIABLE}")
        path = Path(base).expanduser().joinpath(*parts)

    path.mkdir(parents=True, exist_ok=True)
    return path
