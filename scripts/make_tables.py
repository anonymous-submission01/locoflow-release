"""Build Markdown and LaTeX tables from evaluation outputs, with paired tests.

Example:

    python scripts/make_tables.py --blocks Hippocampus "Lateral ventricle" \\
        --row "LoCoFlow=$HO/eval/LoCoFlow/ADNI,$LO/eval/LoCoFlow/ADNI" \\
        --row "RNN=$HO/eval/RNN/ADNI,$LO/eval/RNN/ADNI" \\
        --columns vertex history AD.rate AD.error CN.rate \\
        --reference LoCoFlow --observed --out tables/table1

Each --row gives one evaluation folder of scripts/evaluate.py per block.
--consistency "LABEL=a.json,b.json" adds the defects of scripts/consistency.py
as the columns composition and inverse.

Columns: vertex, history, vertex_long, assd, composition, inverse, and for
each group (AD, CN) the rate, error and recovered columns, such as AD.rate.

Each cell shows the mean with the standard deviation over seeds. Bold marks
the best row and underline the second best, among the rows that cover every
subject of the cell. Lower is better for errors and defects. For rates, best
means closest to the observed group rate, and for the recovered fraction,
closest to 1.

With --reference, the reference row is compared with each other row on the
subjects both have, for the columns vertex, history, assd, AD.error and
CN.error. The test is a paired Wilcoxon signed-rank test with Holm correction
over the other rows. The results go to <out>_tests.csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from locoflow.evaluation import subject_means
from locoflow.metrics.stats import paired_comparisons

GROUPS = ("AD", "CN")
GROUP_METRICS = ("rate", "error", "recovered")
PLAIN_COLUMNS = ("vertex", "history", "vertex_long", "assd", "composition", "inverse")
KNOWN_COLUMNS = PLAIN_COLUMNS + tuple(f"{g}.{m}" for g in GROUPS for m in GROUP_METRICS)

HEADERS = {
    "vertex": "Vertex",
    "history": "History",
    "assd": "ASSD",
    "composition": "Comp.",
    "inverse": "Inverse",
    "AD.rate": "AD rate",
    "AD.error": "AD err.",
    "AD.recovered": "AD recovered",
    "CN.rate": "CN rate",
    "CN.error": "CN err.",
    "CN.recovered": "CN recovered",
}

# Columns with a paired test: the column of subjects.csv and the group.
SUBJECT_COLUMN = {
    "vertex": ("vertex", None),
    "history": ("history", None),
    "assd": ("assd", None),
    "AD.error": ("rate_error", "AD"),
    "CN.error": ("rate_error", "CN"),
}


def parse_rows(items: list[str]) -> dict[str, list[str]]:
    """Turn "LABEL=path1,path2" items into {label: [path1, path2]}."""
    rows = {}
    for item in items:
        label, _, paths = item.partition("=")
        rows[label] = paths.split(",")
    return rows


def cell_value(
    summary: dict, consistency: dict | None, column: str
) -> tuple[float, float, float | None, int]:
    """Return the mean, SD, observed rate (rates only) and subject count of one cell."""
    missing = (np.nan, np.nan, None, 0)

    if column in ("composition", "inverse"):
        entry = (consistency or {}).get(f"{column}_percent")
        if not entry:
            return missing
        return entry["mean"], entry["sd"], None, int(consistency["subjects"])

    if "." in column:
        group, metric = column.split(".")
        entry = summary.get(group)
        if entry is None:
            return missing
        if metric == "rate":
            return (
                entry["rate"],
                entry["rate_sd"],
                entry["observed_rate"],
                int(entry["n"]),
            )
        if metric == "error":
            return entry["error"], entry["error_sd"], None, int(entry["n"])
        return entry["recovered"], np.nan, None, int(entry["n"])

    entry = summary.get(column) or {}
    return (
        entry.get("mean", np.nan),
        entry.get("sd", np.nan),
        None,
        int(entry.get("n", 0)),
    )


def read_subject_means(folder: str, column: str, group: str | None) -> dict[str, float]:
    """Read subjects.csv of an evaluation folder and average each subject over seeds."""
    table = pd.read_csv(Path(folder) / "subjects.csv", dtype={"subject_id": str})
    return subject_means(table, column, group)


def ranking_key(column: str, mean: float, target: float | None) -> float | None:
    """Return the sort key of a cell (smaller is better), or None if unranked."""
    if column.endswith(".rate"):
        # Rates: closest to the observed group rate.
        return abs(mean - target) if target is not None else None
    if column.endswith(".recovered"):
        # Recovered fraction: closest to 1, the full observed rate.
        return abs(mean - 1.0)
    # Errors and defects: lower is better.
    return mean


def digits(column: str) -> int:
    """Decimal places of a column: 3 for distances in mm, 2 otherwise."""
    return 3 if column in ("vertex", "history", "vertex_long", "assd") else 2


def long_follow_up_header(summaries: list[dict]) -> str:
    """Header of vertex_long, from the follow-up threshold stored by evaluate.py."""
    for summary in summaries:
        years = summary.get("settings", {}).get("long_years")
        if years is not None:
            return f">{years:g} y"
    return "Long"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--blocks",
        nargs="+",
        required=True,
        help="block names, one per path in each row",
    )
    parser.add_argument(
        "--row",
        action="append",
        default=[],
        help="LABEL=folder_block1,folder_block2,... with evaluate.py output folders",
    )
    parser.add_argument(
        "--consistency",
        action="append",
        default=[],
        help="LABEL=file_block1,file_block2,... with consistency.py output files",
    )
    parser.add_argument(
        "--columns",
        nargs="+",
        required=True,
        help="columns to show, see the list above",
    )
    parser.add_argument(
        "--reference", default=None, help="label of the row used for the paired tests"
    )
    parser.add_argument(
        "--observed",
        action="store_true",
        help="add the observed group rates as the last row",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="output stem. Writes <out>.md, <out>.tex and, with tests, <out>_tests.csv",
    )
    args = parser.parse_args()

    unknown = [column for column in args.columns if column not in KNOWN_COLUMNS]
    if unknown:
        parser.error(
            f"unknown columns {unknown}. Known columns: {', '.join(KNOWN_COLUMNS)}"
        )
    rows = parse_rows(args.row)
    consistency = parse_rows(args.consistency)
    for label, paths in {**rows, **consistency}.items():
        if len(paths) != len(args.blocks):
            parser.error(
                f"row {label!r} gives {len(paths)} paths for {len(args.blocks)} blocks"
            )
    labels = list(dict.fromkeys(list(rows) + list(consistency)))

    # Read every cell, and run the paired tests.
    values, counts, row_observed, tests = {}, {}, {}, []
    all_summaries = []
    for b, block in enumerate(args.blocks):
        summaries = {}
        defects = {}
        for label in labels:
            if label in rows:
                summary_path = Path(rows[label][b]) / "summary.json"
                summaries[label] = json.loads(summary_path.read_text())
            else:
                summaries[label] = {}
            if label in consistency:
                defects[label] = json.loads(Path(consistency[label][b]).read_text())
            else:
                defects[label] = None
        all_summaries += list(summaries.values())

        for column in args.columns:
            for label in labels:
                mean, sd, observed, n = cell_value(
                    summaries[label], defects[label], column
                )
                values[(block, column, label)] = (mean, sd)
                counts[(block, column, label)] = n
                if observed is not None:
                    row_observed[(block, column, label)] = observed

            if args.reference not in rows or column not in SUBJECT_COLUMN:
                continue
            name, group = SUBJECT_COLUMN[column]
            reference = read_subject_means(rows[args.reference][b], name, group)
            others = {}
            for label in rows:
                if label == args.reference:
                    continue
                means = read_subject_means(rows[label][b], name, group)
                if set(means) & set(reference):
                    others[label] = means
            if reference and others:
                for result in paired_comparisons(reference, others):
                    tests.append({"block": block, "column": column, **result})

    # Rank the rows of each cell. Only rows that cover every subject are ranked.
    ranks, observed = {}, {}
    for block in args.blocks:
        for column in args.columns:
            full = max(counts[(block, column, label)] for label in labels)
            covering = [
                label
                for label in labels
                if (block, column, label) in row_observed
                and counts[(block, column, label)] == full
            ]
            if covering:
                # The observed group rate of a row that covers every subject.
                observed[(block, column)] = row_observed[(block, column, covering[0])]

            scored = []
            for label in labels:
                mean = values[(block, column, label)][0]
                if not np.isfinite(mean) or counts[(block, column, label)] != full:
                    continue
                key = ranking_key(column, mean, observed.get((block, column)))
                if key is not None:
                    scored.append((key, label))
            for rank, (_key, label) in enumerate(sorted(scored)[:2]):
                ranks[(block, column, label)] = rank

    def text(block: str, column: str, label: str, latex: bool) -> str:
        """Format one cell. Rank 0 is bold and rank 1 is underlined."""
        mean, sd = values[(block, column, label)]
        if not np.isfinite(mean):
            return "--"
        k = digits(column)
        number = f"{mean:+.{k}f}" if column.endswith(".rate") else f"{mean:.{k}f}"
        rank = ranks.get((block, column, label))
        if latex:
            marked = {0: rf"\mathbf{{{number}}}", 1: rf"\underline{{{number}}}"}
            core = marked.get(rank, number)
            return f"${core}_{{{sd:.{k}f}}}$" if np.isfinite(sd) else f"${core}$"
        marked = {0: f"**{number}**", 1: f"<u>{number}</u>"}
        core = marked.get(rank, number)
        return f"{core} ± {sd:.{k}f}" if np.isfinite(sd) else core

    # Headers. Markdown repeats the block name in every column. LaTeX puts the
    # block names in a first header row.
    headers = dict(HEADERS, vertex_long=long_follow_up_header(all_summaries))
    column_names = [headers[column] for column in args.columns]
    width = len(args.columns)

    markdown_header = ["Method"] + [
        f"{block}: {name}" for block in args.blocks for name in column_names
    ]
    markdown = [
        "| " + " | ".join(markdown_header) + " |",
        "|" + "---|" * len(markdown_header),
    ]

    block_row = " & ".join(
        [""] + [rf"\multicolumn{{{width}}}{{c}}{{{block}}}" for block in args.blocks]
    )
    name_row = " & ".join(["Method"] + column_names * len(args.blocks))
    latex = [
        r"\begin{tabular}{l" + "c" * (width * len(args.blocks)) + "}",
        r"\toprule",
        block_row + r" \\",
        name_row + r" \\",
        r"\midrule",
    ]

    # One line per method.
    for label in labels:
        cells_md = [text(b, c, label, False) for b in args.blocks for c in args.columns]
        cells_tex = [text(b, c, label, True) for b in args.blocks for c in args.columns]
        markdown.append("| " + " | ".join([label] + cells_md) + " |")
        latex.append(" & ".join([label] + cells_tex) + r" \\")

    # Observed group rates.
    if args.observed:
        cells = []
        for b in args.blocks:
            for c in args.columns:
                cells.append(f"{observed[(b, c)]:+.2f}" if (b, c) in observed else "--")
        markdown.append("| " + " | ".join(["*Observed*"] + cells) + " |")
        cells_tex = [f"${cell}$" if cell != "--" else cell for cell in cells]
        latex += [r"\midrule", " & ".join([r"\textit{Observed}"] + cells_tex) + r" \\"]
    latex += [r"\bottomrule", r"\end{tabular}"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{args.out}.md").write_text("\n".join(markdown) + "\n")
    Path(f"{args.out}.tex").write_text("\n".join(latex) + "\n")
    if tests:
        pd.DataFrame(tests).to_csv(f"{args.out}_tests.csv", index=False)
    print("\n".join(markdown))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
