"""Builds notebooks/04_train_combined.ipynb: the v2 method trained on OASIS-1 + OASIS-2.

Reuses the v2 cells for the data pipeline, models and training loop, and replaces:
config, setup (extract both datasets), split (combined folds, per-visit labels) and evaluation
(per scan session, plus results per source dataset).
"""
import nbformat as nbf

v2 = [c.source for c in nbf.read("notebooks/02_train_fold_v2.ipynb", 4).cells if c.cell_type == "code"]
folds_csv = open("data/folds_combined.csv").read().strip()

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Step 3 — Train on OASIS-1 + OASIS-2 combined (4 classes)
**Project:** Alzheimer's Disease Detection and Classification from MRI Brain Scans Using CNN

**Data:** 497 people. OASIS-1 Kaggle slices (347 people) + OASIS-2 slices made with the verified recipe (150 people, 373 visits; recipe match 0.99).

| People (worst stage) | OASIS-1 | OASIS-2 | Total |
|---|---|---|---|
| Non Demented | 266 | 70 | 336 |
| Very Mild | 58 | 54 | 112 |
| Mild | 21 | 23 | 44 |
| Moderate | 2 | 3 | 5 |

**Method:** same as v2 (head crop, patient-balanced sampling, partial fine-tuning, mixup). New here:
- Folds are made over **people from both datasets**; every fold's test set has exactly **1 Moderate** and 8–9 Mild people.
- OASIS-2 people have several visits; **each visit is labelled with its own CDR**, and all of a person's visits stay in the same split.
- Results are reported per **scan session** (one visit = one session) and **separately for each source dataset**.

**Colab:** needs `MAJOR_PROJECT_FINAL/oasis1_package.zip`, `package_files.csv` and the folder `oasis2/` on Drive (all already there). T4 GPU → Run all → approve Drive → copy the SUMMARY to Claude.

**Kaggle:** Add Input → your private dataset (the 5 files in `MAJOR_PROJECT(FINAL)/kaggle_upload`); Settings → Accelerator **GPU T4 x2**, Internet **On**; then **Save Version → Save & Run All (Commit)**. Kaggle may unzip the zips; the notebook handles both. Results appear under Output → `results/`.

The fold table is built into this notebook.
""")

code(r"""
# ===================== CONFIG (combined) =====================
MODEL_NAME = "efficientnet_b0"   # custom_cnn | efficientnet_b0 | efficientnet_b3 | convnext_tiny
FOLD       = 0                   # 0..4  (every fold has 1 Moderate person in its test set)

DRIVE_DIR  = "/content/drive/MyDrive/MAJOR_PROJECT_FINAL"
IMG_H, IMG_W = 224, 352
BATCH      = 32
SEED       = 42
CLASSES    = ["Non Demented", "Very mild Dementia", "Mild Dementia", "Moderate Dementia"]
STEPS_PER_EPOCH   = 500          # more data than v2, so slightly longer epochs
SAMPLING_POWER    = 0.35
FINETUNE_FRACTION = 0.40
MIXUP_ALPHA       = 0.2
SLICE_STEP        = 2            # slices 100..160, every 2nd (same as OASIS-1 package)
LOCAL_TEST = False               # internal smoke-test switch, leave False
""")

code(r"""
import os, io, json, time, zipfile, random, glob
import numpy as np, pandas as pd
import tensorflow as tf, keras
from keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             balanced_accuracy_score, accuracy_score)

ON_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
KAGGLE_INPUT = "/kaggle/input"
INDEX = None                       # Kaggle: file name -> path, when Kaggle has already unzipped the uploads

def find(name, required=True):
    roots = [KAGGLE_INPUT] if ON_KAGGLE else [DRIVE_DIR]
    hits = [h for r in roots for h in glob.glob(f"{r}/**/{name}", recursive=True)]
    assert hits or not required, f"{name} not found in {roots}"
    return hits[0] if hits else None

if not LOCAL_TEST:
    if not ON_KAGGLE:
        from google.colab import drive
        drive.mount("/content/drive")
    WORK = "/kaggle/working/data" if ON_KAGGLE else "/content/data"
    os.makedirs(WORK, exist_ok=True)
    zips = {n: find(n, required=not ON_KAGGLE) for n in
            ["oasis1_package.zip", "oasis2_part1_slices.zip", "oasis2_part2_slices.zip"]}
    if all(zips.values()):                           # zips available (Colab, or Kaggle kept them zipped)
        for n, p in zips.items():
            if not os.path.exists(f"{WORK}/.done_{n}"):
                print(f"Extracting {n} ..."); zipfile.ZipFile(p).extractall(WORK); open(f"{WORK}/.done_{n}", "w").close()
    else:                                            # Kaggle unzipped the uploads: index the images where they are
        print(f"Indexing images in {KAGGLE_INPUT} ...")
        INDEX = {}
        for root, _, files in os.walk(KAGGLE_INPUT):
            for fn in files:
                if fn.endswith(".jpg"):
                    INDEX.setdefault(fn, os.path.join(root, fn))
        print(f"  {len(INDEX)} images found")
    CSV1, CSV2 = find("package_files.csv"), find("oasis2_manifest.csv")
    OUT = (f"/kaggle/working/results" if ON_KAGGLE else f"{DRIVE_DIR}/results") + f"/v3_combined_{MODEL_NAME}_fold{FOLD}"
os.makedirs(OUT, exist_ok=True)

random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
print("TF", tf.__version__, "| Keras", keras.__version__, "| GPU:", tf.config.list_physical_devices("GPU"))
if not LOCAL_TEST and not tf.config.list_physical_devices("GPU"):
    raise SystemExit("NO GPU attached (GPU: []). Training would take 10+ hours. "
                     + ("Kaggle: Settings -> Accelerator -> GPU T4 x2, then run again." if ON_KAGGLE else
                        "Colab: Runtime -> Disconnect and delete runtime, check Runtime type = T4 GPU, reconnect, run !nvidia-smi first."))
if tf.config.list_physical_devices("GPU"):
    keras.mixed_precision.set_global_policy("mixed_float16")
""")

code(r"""
# ============ COMBINED DATA + PERSON-LEVEL SPLIT ============
FOLDS_CSV = '''
""" + folds_csv + r"""
'''
folds = pd.read_csv(io.StringIO(FOLDS_CSV.strip()))
LABEL = {c: i for i, c in enumerate(CLASSES)}

# OASIS-1 (Kaggle slices): one session per person
o1 = pd.read_csv(CSV1).drop(columns=["fold"])
o1["source"], o1["session"] = "OASIS-1", o1.subject_id + "_MR1"
o1["path"] = WORK + "/" + o1.zip_path

# OASIS-2 (our slices): same selection rules as the OASIS-1 package
o2 = pd.read_csv(CSV2)
o2 = o2[(o2.slice - 100) % SLICE_STEP == 0].copy()
o2["is_first_scan"] = o2.mpr == o2.groupby("session").mpr.transform("min")
o2 = o2[o2.is_first_scan | (o2.class_name != "Non Demented")].copy()
o2["zip_path"] = "oasis2/" + o2.class_name.str.replace(" ", "_") + "/" + o2.file
o2["path"], o2["source"], o2["label"] = WORK + "/" + o2.zip_path, "OASIS-2", o2.class_name.map(LABEL)
if INDEX is not None:                                  # Kaggle unzipped uploads: look images up by file name
    for d in (o1, o2):
        d["path"] = d.zip_path.str.split("/").str[-1].map(INDEX)
        assert d.path.notna().all(), f"{d.path.isna().sum()} images not found in {KAGGLE_INPUT}"

cols = ["path", "subject_id", "session", "source", "class_name", "label", "mpr", "slice", "is_first_scan"]
df = pd.concat([o1[cols], o2[cols]], ignore_index=True).merge(folds[["subject_id", "fold"]], on="subject_id", how="left")
assert df.fold.notna().all(), "some people have no fold"
missing = [p for p in df.path.values[:: max(1, len(df) // 800)] if not os.path.exists(p)]
assert not missing, f"Images not found, e.g. {missing[:3]}"
print(f"{len(df)} images from {df.subject_id.nunique()} people / {df.session.nunique()} sessions; sample check passed ✔")

test_df = df[(df.fold == FOLD) & df.is_first_scan].copy()          # first scan of every session, all classes alike
pool    = df[df.fold != FOLD]
people  = pool.groupby("subject_id").label.max().rename("worst").reset_index()
cand    = people[people.worst < 3]                                   # Moderate people stay in training
_, val_p = train_test_split(cand, test_size=0.12, stratify=cand.worst, random_state=SEED + FOLD)
val_df   = pool[pool.subject_id.isin(val_p.subject_id) & pool.is_first_scan].copy()
train_df = pool[~pool.subject_id.isin(val_p.subject_id)].copy()

S = lambda d: set(d.subject_id)
assert S(train_df).isdisjoint(S(val_df)) and S(train_df).isdisjoint(S(test_df)) and S(val_df).isdisjoint(S(test_df))
print("No person appears in more than one split ✔")

def show(name, d):
    t = d.groupby("class_name").agg(images=("path", "size"), sessions=("session", "nunique"),
                                    people=("subject_id", "nunique")).reindex(CLASSES)
    print(f"\n{name}: {len(d)} images, {d.session.nunique()} sessions, {d.subject_id.nunique()} people "
          f"({dict(d.drop_duplicates('subject_id').source.value_counts())})\n{t}")
for n, d in [("TRAIN", train_df), ("VALIDATION", val_df), ("TEST", test_df)]:
    show(n, d)

# ---- Balanced sampling: unit = (person, class); each unit equally likely within its class ----
train_df["unit"] = train_df.subject_id + "|" + train_df.class_name
n_unit = train_df.groupby("label").unit.nunique().reindex(range(4), fill_value=0)
share  = (n_unit ** SAMPLING_POWER); share = share / share.sum()
w = train_df.label.map(share) / train_df.label.map(n_unit) / train_df.groupby("unit").path.transform("size")
train_p = (w / w.sum()).values
print("\nTraining class share per batch:", {CLASSES[i]: round(float(share[i]), 3) for i in range(4)})
""")

code(v2[3])   # pipeline (head crop, sampler, mixup) - unchanged
code(v2[4])   # models - unchanged
code(v2[5])   # training - unchanged

code(r"""
# ============ HONEST EVALUATION ON UNSEEN PEOPLE ============
prob = model.predict(test_ds, verbose=0)
test_df[[f"p_{i}" for i in range(4)]] = prob
y, yhat = test_df.label.values, prob.argmax(1)

# Session level: average the probabilities of all slices of one scan session (one visit)
ses = test_df.groupby("session").agg(label=("label", "first"), source=("source", "first"),
                                     **{f"p_{i}": (f"p_{i}", "mean") for i in range(4)})
sy, syhat = ses.label.values, ses[[f"p_{i}" for i in range(4)]].values.argmax(1)

def metrics(t, p):
    cm = confusion_matrix(t, p, labels=range(4))
    return {"accuracy": accuracy_score(t, p), "balanced_accuracy": balanced_accuracy_score(t, p),
            "macro_f1": f1_score(t, p, average="macro", labels=list(range(4)), zero_division=0),
            "per_class_recall": dict(zip(CLASSES, np.round(cm.diagonal() / np.maximum(cm.sum(1), 1), 4).tolist())),
            "support": dict(zip(CLASSES, cm.sum(1).tolist())), "confusion_matrix": cm.tolist()}

def binary(t, p):
    t, p = (np.asarray(t) > 0).astype(int), (np.asarray(p) > 0).astype(int)
    return {"accuracy": accuracy_score(t, p), "balanced_accuracy": balanced_accuracy_score(t, p),
            "f1_demented": f1_score(t, p, zero_division=0),
            "sensitivity": float(((t == 1) & (p == 1)).sum() / max((t == 1).sum(), 1)),
            "specificity": float(((t == 0) & (p == 0)).sum() / max((t == 0).sum(), 1))}

res = {"version": "v3_combined", "model": MODEL_NAME, "fold": FOLD, "best_val_macro_f1": best,
       "train_images": len(train_df), "test_images": len(test_df), "test_sessions": len(ses),
       "test_people": test_df.subject_id.nunique(),
       "slice_level": metrics(y, yhat), "session_level": metrics(sy, syhat),
       "binary_session": binary(sy, syhat),
       "by_source": {s: {"sessions": int((ses.source == s).sum()),
                         "accuracy": accuracy_score(sy[ses.source == s], syhat[ses.source == s]),
                         "binary_accuracy": binary(sy[ses.source == s], syhat[ses.source == s])["accuracy"]}
                     for s in ["OASIS-1", "OASIS-2"] if (ses.source == s).any()}}
print(classification_report(y, yhat, labels=range(4), target_names=CLASSES, zero_division=0))
json.dump(res, open(f"{OUT}/results.json", "w"), indent=2)
test_df.drop(columns=["path"]).to_csv(f"{OUT}/test_predictions.csv", index=False)
if not LOCAL_TEST:
    model.save(f"{OUT}/model.keras")

def short(m):
    return (f"acc {m['accuracy']:.3f} | bal_acc {m['balanced_accuracy']:.3f} | macroF1 {m['macro_f1']:.3f}\n"
            f"    recall {m['per_class_recall']}\n    support {m['support']}\n    confusion {m['confusion_matrix']}")
print("\n================ SUMMARY (copy this to Claude) ================")
print(f"COMBINED {MODEL_NAME} | fold {FOLD} | train {len(train_df)} imgs | test {len(test_df)} imgs, "
      f"{len(ses)} sessions, {test_df.subject_id.nunique()} people")
print("SLICE  :", short(res["slice_level"]))
print("SESSION:", short(res["session_level"]))
b = res["binary_session"]
print(f"BINARY (session): acc {b['accuracy']:.3f} | bal_acc {b['balanced_accuracy']:.3f} | "
      f"sensitivity {b['sensitivity']:.3f} | specificity {b['specificity']:.3f}")
print("BY SOURCE:", {k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in res["by_source"].items()})
print(f"best val macro-F1 (present classes): {best:.3f}")
print("Saved to:", OUT)
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"accelerator": "GPU", "colab": {"provenance": []},
                                                "kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, "notebooks/04_train_combined.ipynb")
print("notebook 04 written")
