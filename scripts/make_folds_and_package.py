"""
Step 1 - Patient-level folds + compact training package (OASIS-1 Kaggle slices)
================================================================================
Project : Alzheimer's Disease Detection and Classification from MRI Brain Scans
          Using CNN  (CVR College of Engineering, Major Project 2026-27)

What this script does
---------------------
1. Reads dataset_manifest.csv (one row per JPG slice: image_path, class_name, subject_id).
2. Checks every patient belongs to exactly ONE class.
3. Assigns each PATIENT (not image) to one of 5 folds with StratifiedGroupKFold,
   so a person's slices can never appear in both training and testing.
   Fold 0 is guaranteed to contain one of the two Moderate patients.
4. Chooses which slices go into the training package:
     * slices 100..160, every 2nd slice (neighbouring slices are near-identical)
     * Non-Demented patients  -> first available scan (mpr) only
     * all other classes      -> every repeat scan (mpr-1..mpr-4)
   The extra repeat scans are real, separate acquisitions of the minority classes,
   which reduces class imbalance without copying images.
   For VALIDATION and TEST the notebook uses only the first scan of every patient,
   so evaluation sampling is identical for all classes.
5. Writes data/folds.csv and data/package_files.csv, and (optionally) the ZIP.

Usage
-----
    python make_folds_and_package.py --manifest <dataset_manifest.csv> \
        --data-root <folder that contains dataset/Data> --out <MAJOR_PROJECT(FINAL)> [--zip]
"""
import argparse
import os
import re
import zipfile

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

CLASS_ORDER = ["Non Demented", "Very mild Dementia", "Mild Dementia", "Moderate Dementia"]
N_FOLDS = 5
SEED = 42
SLICE_MIN, SLICE_MAX, SLICE_STEP = 100, 160, 2


def parse(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["image_path"] = df["image_path"].str.replace("\\", "/", regex=False)
    df["file"] = df["image_path"].str.split("/").str[-1]
    m = df["file"].str.extract(r"^(OAS1_\d{4})_MR(\d)_mpr-(\d+)_(\d+)\.jpg$")
    if m.isna().any().any():
        bad = df.loc[m.isna().any(axis=1), "file"].head()
        raise ValueError(f"Unexpected file names, e.g. {bad.tolist()}")
    df["session"] = m[0] + "_MR" + m[1]
    df["mpr"] = m[2].astype(int)
    df["slice"] = m[3].astype(int)
    return df


def assign_folds(subjects: pd.DataFrame) -> pd.DataFrame:
    """subjects: one row per subject with class_name. Returns subject_id -> fold."""
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = pd.Series(-1, index=subjects.index)
    for k, (_, test_idx) in enumerate(
        sgkf.split(subjects, subjects["class_name"], groups=subjects["subject_id"])
    ):
        folds.iloc[test_idx] = k
    subjects = subjects.assign(fold=folds.values)

    # Re-number folds so that fold 0 contains a Moderate patient (used for the first run).
    mod_folds = subjects.loc[subjects["class_name"] == "Moderate Dementia", "fold"].unique()
    if len(mod_folds) and mod_folds[0] != 0:
        a = mod_folds[0]
        subjects["fold"] = subjects["fold"].replace({a: 0, 0: a})
    return subjects


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data-root", default=None, help="folder containing dataset/Data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--zip", action="store_true")
    args = ap.parse_args()

    df = parse(pd.read_csv(args.manifest))

    # --- 1. one class per patient -------------------------------------------------
    per_subj = df.groupby("subject_id")["class_name"].nunique()
    if (per_subj > 1).any():
        raise ValueError(f"Patients with >1 class: {per_subj[per_subj > 1].index.tolist()}")
    if df["session"].str.endswith("_MR2").any():
        # OASIS-1 reliability re-scans: keep only the first session to avoid duplicates
        df = df[df["session"].str.endswith("_MR1")]

    subjects = df[["subject_id", "class_name"]].drop_duplicates().reset_index(drop=True)
    subjects = assign_folds(subjects)

    # --- 2. leakage check ---------------------------------------------------------
    assert subjects["subject_id"].is_unique, "a patient got more than one fold"

    # --- 3. choose slices for the package -----------------------------------------
    df = df[(df["slice"] >= SLICE_MIN) & (df["slice"] <= SLICE_MAX)
            & ((df["slice"] - SLICE_MIN) % SLICE_STEP == 0)]
    first_mpr = df.groupby("subject_id")["mpr"].transform("min")
    df["is_first_scan"] = df["mpr"] == first_mpr
    keep = df["is_first_scan"] | (df["class_name"] != "Non Demented")
    pkg = df[keep].merge(subjects[["subject_id", "fold"]], on="subject_id")
    pkg["zip_path"] = ("oasis1/" + pkg["class_name"].str.replace(" ", "_") + "/" + pkg["file"])
    pkg["label"] = pkg["class_name"].map({c: i for i, c in enumerate(CLASS_ORDER)})

    os.makedirs(os.path.join(args.out, "data"), exist_ok=True)
    subjects.to_csv(os.path.join(args.out, "data", "folds.csv"), index=False)
    cols = ["zip_path", "subject_id", "class_name", "label", "fold", "mpr", "slice", "is_first_scan"]
    pkg[cols].to_csv(os.path.join(args.out, "data", "package_files.csv"), index=False)

    # --- 4. report ----------------------------------------------------------------
    print("Patients per fold and class:")
    print(pd.crosstab(subjects["fold"], subjects["class_name"])[CLASS_ORDER])
    print("\nImages in package per class:", pkg["class_name"].value_counts()[CLASS_ORDER].to_dict())
    print("Total package images:", len(pkg))

    if args.zip:
        if not args.data_root:
            raise SystemExit("--data-root is required with --zip")
        zpath = os.path.join(args.out, "data", "oasis1_package.zip")
        src = pkg["image_path"].tolist()
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED) as z:
            for i, (s, d) in enumerate(zip(src, pkg["zip_path"])):
                z.write(os.path.join(args.data_root, s), d)
                if i % 2000 == 0:
                    print(f"  zipped {i}/{len(src)}", flush=True)
        print("ZIP written:", zpath, round(os.path.getsize(zpath) / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
