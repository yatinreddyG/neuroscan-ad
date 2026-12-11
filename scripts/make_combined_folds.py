"""
Step 3 - Combined patient-level folds for OASIS-1 (Kaggle slices) + OASIS-2 (our slices)
=========================================================================================
* One row per PERSON. OASIS-1 people have one class; OASIS-2 people can have several visits with
  different CDR scores, so they are stratified by their WORST class (highest CDR).
* StratifiedGroupKFold (5 folds, seed 42) on the worst class -> with 5 Moderate people,
  every fold gets exactly one Moderate person in its test set.
* Output: data/folds_combined.csv  (subject_id, source, worst_class, n_visits, fold)

Usage: python make_combined_folds.py --oasis1-folds data/folds.csv --oasis2-labels data/oasis2_labels.csv --out data
"""
import argparse
import os

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

CLASS_ORDER = ["Non Demented", "Very mild Dementia", "Mild Dementia", "Moderate Dementia"]
CDR_TO_CLASS = {0.0: "Non Demented", 0.5: "Very mild Dementia", 1.0: "Mild Dementia", 2.0: "Moderate Dementia"}

ap = argparse.ArgumentParser()
ap.add_argument("--oasis1-folds", required=True)
ap.add_argument("--oasis2-labels", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

o1 = pd.read_csv(a.oasis1_folds)[["subject_id", "class_name"]].rename(columns={"class_name": "worst_class"})
o1["source"], o1["n_visits"] = "OASIS-1", 1

lab = pd.read_csv(a.oasis2_labels)
o2 = (lab.groupby("Subject ID").agg(cdr=("CDR", "max"), n_visits=("MRI ID", "size")).reset_index()
         .rename(columns={"Subject ID": "subject_id"}))
o2["worst_class"], o2["source"] = o2.cdr.map(CDR_TO_CLASS), "OASIS-2"
o2 = o2.drop(columns="cdr")

people = pd.concat([o1, o2], ignore_index=True)
assert people.subject_id.is_unique, "a subject ID appears twice"

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
people["fold"] = -1
for k, (_, te) in enumerate(sgkf.split(people, people.worst_class, groups=people.subject_id)):
    people.loc[people.index[te], "fold"] = k
assert (people.fold >= 0).all()

os.makedirs(a.out, exist_ok=True)
people.to_csv(os.path.join(a.out, "folds_combined.csv"), index=False)

print("People per fold and worst class:")
print(pd.crosstab(people.fold, people.worst_class)[CLASS_ORDER])
print("\nPeople per fold and source:")
print(pd.crosstab(people.fold, people.source))
print("\nTotal:", people.groupby(["source", "worst_class"]).size().unstack()[CLASS_ORDER])
