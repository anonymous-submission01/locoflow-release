#!/usr/bin/env python3
"""Read the clinical tables of ADNI, AIBL and OASIS-3 into one table format.

The output has one row per segmented scan with a clinical record, with these
columns:

  scan_id             the SynthSeg folder name of the scan, as in
                      <root>/<scan_id>/<scan_id>.synthseg.mgz
  subject_id          the cohort's subject identifier
  visit               the visit code
  visit_month         months since the cohort's time origin. It orders the visits
                      and gives the time between scans for the quality control
  age                 age at the scan in years, the age LoCoFlow uses
  visit_diagnosis     diagnosis at this visit: CN, MCI or AD
  baseline_diagnosis  the subject's baseline diagnosis

The scan identifier rule of each cohort is in data_preparation/README.md under
"Scan identifiers", and its age and diagnosis rules are in
data_preparation/DETAILS.md under "Scan tables".
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DAYS_PER_MONTH = 30.4375
DAYS_PER_YEAR = 365.25
CDR_WINDOW_DAYS = 365
COLUMNS = [
    "scan_id",
    "subject_id",
    "visit",
    "visit_month",
    "age",
    "visit_diagnosis",
    "baseline_diagnosis",
]

# ADNI DX values, in the older and the newer ADNIMERGE vocabulary, mapped to CN,
# MCI or AD. A conversion such as "MCI to Dementia" takes the later diagnosis.
ADNI_VISIT_DX = {
    "NL": "CN",
    "CN": "CN",
    "MCI": "MCI",
    "Dementia": "AD",
    "NL to MCI": "MCI",
    "NL to Dementia": "AD",
    "MCI to Dementia": "AD",
    "MCI to NL": "CN",
    "Dementia to MCI": "MCI",
}
ADNI_BASELINE_DX = {
    "CN": "CN",
    "NL": "CN",
    "EMCI": "MCI",
    "LMCI": "MCI",
    "MCI": "MCI",
    "AD": "AD",
    "Dementia": "AD",
}


def to_number(column: pd.Series) -> pd.Series:
    """Read a text column as numbers. Empty strings and NA become NaN."""
    return pd.to_numeric(column.replace({"": None, "NA": None}), errors="coerce")


def to_date(column: pd.Series) -> pd.Series:
    """Read a text column as dates. Empty strings and NA become NaT."""
    return pd.to_datetime(column.replace({"": None, "NA": None}), errors="coerce")


def segmented_scans(segmentation_root: Path) -> pd.DataFrame:
    """List every <scan_id>/<scan_id>.synthseg.mgz under a SynthSeg root.

    The scan_id is split at its last underscore into subject_id and visit.
    """
    paths = sorted(segmentation_root.glob("*/*.synthseg.mgz"))
    if not paths:
        raise FileNotFoundError(f"no SynthSeg segmentations under {segmentation_root}")
    frame = pd.DataFrame({"scan_id": [path.parent.name for path in paths]})
    frame[["subject_id", "visit"]] = frame["scan_id"].str.rsplit("_", n=1, expand=True)
    return frame.sort_values("scan_id", kind="stable").reset_index(drop=True)


def viscode_month(value: object) -> float:
    """Return the month of an ADNI visit code: bl is 0 and m06 is 6."""
    text = str(value).strip()
    if text == "bl":
        return 0.0
    if text.startswith("m") and text[1:].isdigit():
        return float(int(text[1:]))
    return np.nan


def finalise(
    frame: pd.DataFrame, scans: pd.DataFrame, cohort: str
) -> tuple[pd.DataFrame, dict]:
    """Keep the segmented scans, check that each has one row, and count the result."""
    present = set(scans["scan_id"])
    matched = frame.loc[frame["scan_id"].isin(present)].copy()
    duplicated = matched.loc[matched["scan_id"].duplicated(keep=False), "scan_id"]
    if not duplicated.empty:
        count = duplicated.nunique()
        raise RuntimeError(f"{cohort}: {count} scan(s) have more than one clinical row")

    matched = matched.loc[:, COLUMNS]
    matched = matched.sort_values(["subject_id", "visit_month", "visit"], kind="stable")
    matched = matched.reset_index(drop=True)

    visits = matched.groupby("subject_id")["scan_id"].nunique()
    diagnosis_counts = matched["visit_diagnosis"].value_counts(dropna=False)
    audit = {
        "cohort": cohort,
        "segmentations": int(len(scans)),
        "scans_with_clinical_row": int(len(matched)),
        "segmentations_without_clinical_row": int(
            len(present.difference(matched["scan_id"]))
        ),
        "subjects": int(matched["subject_id"].nunique()),
        "subjects_with_two_or_more_scans": int((visits >= 2).sum()),
        "visit_diagnosis_counts": {str(k): int(v) for k, v in diagnosis_counts.items()},
        "scans_without_age": int(
            pd.to_numeric(matched["age"], errors="coerce").isna().sum()
        ),
    }
    return matched, audit


def read_member(path: Path, name: str) -> pd.DataFrame:
    """Read a CSV file given directly, or the member called name of a zip archive."""
    if path.suffix.lower() != ".zip":
        return pd.read_csv(path, low_memory=False)
    with zipfile.ZipFile(path) as archive:
        members = [member for member in archive.namelist() if member.endswith(name)]
        if not members:
            raise FileNotFoundError(f"{name} not found in {path}")
        return pd.read_csv(io.BytesIO(archive.read(members[0])), low_memory=False)


def build_adni(args: argparse.Namespace) -> tuple[pd.DataFrame, dict]:
    """Scan table of ADNI, from an ADNIMERGE table."""
    scans = segmented_scans(args.segmentation_root)
    table = pd.read_csv(args.clinical, dtype=str, keep_default_na=False)
    # ADNIMERGE.csv spells some columns with an underscore.
    table = table.rename(columns={"DX_bl": "DX.bl", "EXAMDATE_bl": "EXAMDATE.bl"})
    table["RID"] = table["RID"].str.strip()
    table["VISCODE"] = table["VISCODE"].str.strip()

    age = to_number(table["AGE"])
    if args.age_mode == "baseline-plus-exam-date":
        # ADNIMERGE repeats the baseline age on every row, so add the time
        # since the baseline exam.
        date = to_date(table["EXAMDATE"])
        baseline_date = to_date(table["EXAMDATE.bl"])
        age = age + (date - baseline_date).dt.days / DAYS_PER_YEAR

    frame = pd.DataFrame(
        {
            "scan_id": table["RID"] + "_" + table["VISCODE"],
            "subject_id": table["RID"],
            "visit": table["VISCODE"],
            "visit_month": table["VISCODE"].map(viscode_month),
            "age": age,
            "visit_diagnosis": table["DX"].map(ADNI_VISIT_DX),
            "baseline_diagnosis": table["DX.bl"].map(ADNI_BASELINE_DX),
        }
    )
    return finalise(frame, scans, "ADNI")


def build_aibl(args: argparse.Namespace) -> tuple[pd.DataFrame, dict]:
    """Scan table of AIBL, from a clinical table in ADNI format."""
    scans = segmented_scans(args.segmentation_root)
    table = pd.read_csv(args.clinical, dtype=str, keep_default_na=False)
    table["RID"] = table["RID"].str.strip()
    table["VISCODE"] = table["VISCODE"].str.strip()

    # Month.bl is the actual month of the visit. The visit code is the fallback.
    month = to_number(table["Month.bl"]).fillna(table["VISCODE"].map(viscode_month))

    # AIBL's own vocabulary first, then ADNI's longer vocabulary for anything else.
    visit_dx = table["DX"].map({"NL": "CN", "MCI": "MCI", "Dementia": "AD"})
    visit_dx = visit_dx.where(visit_dx.notna(), table["DX"].map(ADNI_VISIT_DX))
    baseline_dx = table["DX.bl"].map({"CN": "CN", "NL": "CN", "MCI": "MCI", "AD": "AD"})
    baseline_dx = baseline_dx.where(
        baseline_dx.notna(), table["DX.bl"].map(ADNI_BASELINE_DX)
    )

    frame = pd.DataFrame(
        {
            "scan_id": table["RID"] + "_" + table["VISCODE"],
            "subject_id": table["RID"],
            "visit": table["VISCODE"],
            "visit_month": month,
            "age": to_number(table["AGE"]),
            "visit_diagnosis": visit_dx,
            "baseline_diagnosis": baseline_dx,
        }
    )
    return finalise(frame, scans, "AIBL")


def build_oasis(args: argparse.Namespace) -> tuple[pd.DataFrame, dict]:
    """Scan table of OASIS-3, from the file list, the demographics and the CDR table."""
    scans = segmented_scans(args.segmentation_root)

    # Session days of each subject, from the file list of the imaging download.
    inventory = pd.read_csv(args.inventory, header=None, names=["path"])
    parts = inventory["path"].str.split("/", expand=True)
    inventory["subject"] = parts[1]
    inventory["session"] = parts[2]
    inventory["modality"] = inventory["session"].str.extract(r"_([A-Z0-9]+)_d\d+$")[0]
    day = inventory["session"].str.extract(r"_d(\d+)$")[0]
    inventory["day"] = pd.to_numeric(day, errors="coerce")
    inventory = inventory.dropna(subset=["day"]).astype({"day": int})
    inventory["is_t1w"] = inventory["path"].str.contains("_T1w.nii.gz", regex=False)
    session_days = inventory.groupby("subject")["day"].apply(
        lambda days: sorted(set(days))
    )
    is_t1w_mr = inventory["is_t1w"] & inventory["modality"].eq("MR")
    t1w_days = inventory.loc[is_t1w_mr].groupby("subject")["day"].apply(set)

    # Visit V<k> is the k-th session day of the subject, MR and PET together.
    frame = scans.copy()
    visit_index = frame["visit"].str.extract(r"^V(\d+)$")[0]
    frame["visit_index"] = pd.to_numeric(visit_index, errors="coerce")

    def session_day(row: pd.Series) -> float:
        days = session_days.get(row["subject_id"])
        index = row["visit_index"]
        if days is None or pd.isna(index) or int(index) > len(days):
            return np.nan
        return float(days[int(index) - 1])

    frame["day"] = frame.apply(session_day, axis=1)
    on_t1w_day = frame.apply(
        lambda row: row["day"] in t1w_days.get(row["subject_id"], set()), axis=1
    )
    frame = frame.loc[on_t1w_day].copy()

    # Visit diagnosis from the nearest CDR assessment within CDR_WINDOW_DAYS.
    cdr = read_member(args.cdr, "OASIS3_UDSb4_cdr.csv")
    cdr["day"] = pd.to_numeric(cdr["days_to_visit"], errors="coerce")
    cdr = cdr.dropna(subset=["day"])
    by_subject = {subject: group for subject, group in cdr.groupby("OASISID")}

    def nearest_cdr(row: pd.Series) -> float:
        group = by_subject.get(row["subject_id"])
        if group is None:
            return np.nan
        gap = (group["day"] - row["day"]).abs()
        index = gap.idxmin()  # the first of equally near assessments
        if gap.loc[index] > CDR_WINDOW_DAYS:
            return np.nan
        return float(group.loc[index, "CDRTOT"])

    cdr_total = frame.apply(nearest_cdr, axis=1)
    frame["visit_diagnosis"] = np.select(
        [cdr_total.eq(0), cdr_total.eq(0.5), cdr_total.ge(1)],
        ["CN", "MCI", "AD"],
        default=None,
    )

    # Baseline diagnosis: the visit diagnosis of the subject's first scan.
    first = frame.sort_values("day").drop_duplicates("subject_id")
    first = first[["subject_id", "visit_diagnosis"]].rename(
        columns={"visit_diagnosis": "baseline_diagnosis"}
    )
    frame = frame.merge(first, on="subject_id", how="left")

    demographics = read_member(args.demographics, "OASIS3_demographics.csv")
    entry_age = demographics.drop_duplicates("OASISID").set_index("OASISID")[
        "AgeatEntry"
    ]
    frame["age"] = frame["subject_id"].map(entry_age) + frame["day"] / DAYS_PER_YEAR
    frame["visit_month"] = frame["day"] / DAYS_PER_MONTH
    return finalise(frame, scans, "OASIS-3")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cohort", required=True)

    adni = sub.add_parser("adni", help="ADNI, from an ADNIMERGE table")
    adni.add_argument(
        "--clinical", required=True, type=Path, help="the ADNIMERGE table"
    )
    adni.add_argument(
        "--age-mode",
        choices=("baseline-plus-exam-date", "per-visit"),
        default="baseline-plus-exam-date",
        help="baseline-plus-exam-date (default): AGE is the baseline age, as in "
        "ADNIMERGE, and the time since EXAMDATE.bl is added. per-visit: AGE "
        "already holds the age at each visit",
    )

    aibl = sub.add_parser("aibl", help="AIBL, from a clinical table in ADNI format")
    aibl.add_argument(
        "--clinical", required=True, type=Path, help="the AIBL clinical table"
    )

    oasis = sub.add_parser("oasis", help="OASIS-3, from its file list and tables")
    oasis.add_argument(
        "--inventory",
        required=True,
        type=Path,
        help="file list of the OASIS-3 imaging download, "
        "one OASIS3/<subject>/<session>/... path per line",
    )
    oasis.add_argument(
        "--demographics",
        required=True,
        type=Path,
        help="OASIS3_demographics.csv, or a zip file that holds it",
    )
    oasis.add_argument(
        "--cdr",
        required=True,
        type=Path,
        help="OASIS3_UDSb4_cdr.csv, or a zip file that holds it",
    )

    for command in (adni, aibl, oasis):
        command.add_argument(
            "--segmentation-root",
            required=True,
            type=Path,
            help="folder with <scan_id>/<scan_id>.synthseg.mgz",
        )
        command.add_argument(
            "--out", required=True, type=Path, help="scan table to write (CSV)"
        )
    args = parser.parse_args()

    builders = {
        "adni": build_adni,
        "aibl": build_aibl,
        "oasis": build_oasis,
    }
    table, audit = builders[args.cohort](args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    audit_path = args.out.with_suffix(".audit.json")
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
