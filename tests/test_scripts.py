"""Command-line checks of the scripts that need no trained model."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_script(name: str, *args: str) -> subprocess.CompletedProcess:
    """Run scripts/<name> with the repository on the Python path."""
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
    command = [sys.executable, str(ROOT / "scripts" / name), *args]
    return subprocess.run(command, env=env, capture_output=True, text=True)


def write_evaluation(folder: Path, recovered: float, observed: float = -2.0) -> str:
    """Write a minimal evaluation folder, with only the AD group filled in."""
    folder.mkdir(parents=True)
    summary = {
        "settings": {"long_years": 6.0},
        "AD": {
            "rate": recovered * observed,
            "rate_sd": 0.1,
            "observed_rate": observed,
            "error": 1.0,
            "error_sd": 0.1,
            "recovered": recovered,
            "n": 10,
        },
    }
    (folder / "summary.json").write_text(json.dumps(summary))
    return str(folder)


def test_recovered_fraction_is_ranked_by_its_distance_from_one(tmp_path):
    over = write_evaluation(tmp_path / "over", recovered=1.5)
    close = write_evaluation(tmp_path / "close", recovered=0.95)
    # fmt: off
    result = run_script(
        "make_tables.py",
        "--blocks", "Hippocampus",
        "--row", f"Over={over}",
        "--row", f"Close={close}",
        "--columns", "AD.recovered", "AD.rate",
        "--out", str(tmp_path / "table"),
    )
    # fmt: on
    assert result.returncode == 0, result.stderr

    lines = (tmp_path / "table.md").read_text().splitlines()
    over_line = next(line for line in lines if line.startswith("| Over"))
    close_line = next(line for line in lines if line.startswith("| Close"))
    assert "**0.95**" in close_line
    assert "<u>1.50</u>" in over_line
    # The rate closest to the observed -2.00 is the best one.
    assert "**-1.90**" in close_line

    latex = (tmp_path / "table.tex").read_text()
    assert r"\multicolumn{2}{c}{Hippocampus}" in latex


def test_unknown_table_columns_are_rejected(tmp_path):
    folder = write_evaluation(tmp_path / "row", recovered=1.0)
    # fmt: off
    result = run_script(
        "make_tables.py",
        "--blocks", "Hippocampus",
        "--row", f"Row={folder}",
        "--columns", "AD.observed_rate",
        "--out", str(tmp_path / "table"),
    )
    # fmt: on
    assert result.returncode != 0
    assert "unknown columns" in result.stderr


def test_an_override_run_needs_its_own_output_folder():
    result = run_script("train.py", "--pca", "unused.npz", "--override", "loss.inv=0")
    assert result.returncode != 0
    assert "--out" in result.stderr


def test_a_misspelled_override_key_is_rejected(tmp_path):
    result = run_script(
        "train.py",
        "--pca",
        "unused.npz",
        "--out",
        str(tmp_path),
        "--override",
        "loss.invv=0",
    )
    assert result.returncode != 0
    assert "unknown configuration key" in result.stderr


def test_every_script_prints_its_help():
    for script in sorted((ROOT / "scripts").glob("*.py")):
        result = run_script(script.name, "--help")
        assert result.returncode == 0, f"{script.name}: {result.stderr}"
        assert "usage:" in result.stdout
