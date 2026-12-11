"""Builds notebooks/01_train_fold.ipynb (Colab training notebook, Step 1)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Step 1 — Patient-level training on OASIS-1 (4 classes)
**Project:** Alzheimer's Disease Detection and Classification from MRI Brain Scans Using CNN
**Classes:** Non Demented · Very mild Dementia · Mild Dementia · Moderate Dementia

The same notebook runs on **Google Colab** or **Kaggle** (it detects which).

### Colab
1. Upload `oasis1_package.zip` and `package_files.csv` (from the `data` folder) to **`MyDrive/MAJOR_PROJECT_FINAL/`**.
2. Runtime → Change runtime type → **T4 GPU**, then **Run all**. Results go to `MyDrive/MAJOR_PROJECT_FINAL/results/`.

### Kaggle (when Colab has no GPU)
1. Settings → Accelerator → **GPU T4 x2**. Settings → Internet → **On** (to download ImageNet weights).
2. **Add Input** → search **imagesoasis** → add the OASIS MRI dataset (86,437 images).
3. **Add Input** → Upload → upload **`package_files.csv`** as a new private dataset.
4. **Run All**. Results go to `/kaggle/working/results/` (Output tab).

### Both
- In the first code cell set `MODEL_NAME` (`custom_cnn`, `efficientnet_b0`, `efficientnet_b3`, `convnext_tiny`) and `FOLD` (start with 0).
- Copy the **SUMMARY** block printed at the end back to Claude.

**Why it is trustworthy:** every patient is in exactly one of train / validation / test, so the model is always tested on brains it has never seen.
""")

code(r"""
# ===================== CONFIG =====================
MODEL_NAME = "efficientnet_b0"   # custom_cnn | efficientnet_b0 | efficientnet_b3 | convnext_tiny
FOLD       = 0                   # 0..4  (fold 0 contains one Moderate patient in its test set)

DRIVE_DIR  = "/content/drive/MyDrive/MAJOR_PROJECT_FINAL"
IMG_H, IMG_W = 192, 384          # keeps the original 1:2 shape of the 248x496 slices
BATCH      = 32
SEED       = 42
CLASSES    = ["Non Demented", "Very mild Dementia", "Mild Dementia", "Moderate Dementia"]
MAX_CLASS_WEIGHT = 10.0          # caps the weight of the rarest class
LOCAL_TEST = False               # internal smoke-test switch, leave False
""")

code(r"""
import os, json, time, zipfile, random
import numpy as np, pandas as pd
import tensorflow as tf, keras
from keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             balanced_accuracy_score, accuracy_score)

import glob
ON_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ   # Kaggle sets this; Colab may also have /kaggle/input
IMG_ROOT = None                  # set when images are read straight from the public Kaggle dataset

if LOCAL_TEST:
    pass
elif ON_KAGGLE:
    # Kaggle: attach (1) the public OASIS dataset "imagesoasis" and (2) your package_files.csv
    found = glob.glob("/kaggle/input/**/package_files.csv", recursive=True)
    assert found, "package_files.csv not found - add it with 'Add Input' -> Upload"
    CSV = found[0]
    zips = glob.glob("/kaggle/input/**/oasis1_package.zip", recursive=True)
    WORK = "/kaggle/working/data"
    if zips:                                     # option A: you uploaded the zip
        if not os.path.exists(f"{WORK}/oasis1"):
            print("Extracting package ..."); zipfile.ZipFile(zips[0]).extractall(WORK)
    else:                                        # option B: read the public dataset directly
        hits = glob.glob("/kaggle/input/**/Non Demented", recursive=True)
        assert hits, "OASIS images not found - add the 'imagesoasis' dataset with 'Add Input'"
        IMG_ROOT = os.path.dirname(hits[0])      # folder that holds the 4 class folders
        print("Reading images from", IMG_ROOT)
    OUT = f"/kaggle/working/results/{MODEL_NAME}_fold{FOLD}"
else:
    from google.colab import drive
    drive.mount("/content/drive")
    WORK = "/content/data"
    if not os.path.exists(f"{WORK}/oasis1"):
        os.makedirs(WORK, exist_ok=True)
        print("Copying + extracting package ...")
        with zipfile.ZipFile(f"{DRIVE_DIR}/oasis1_package.zip") as z:
            z.extractall(WORK)
    CSV = f"{DRIVE_DIR}/package_files.csv"
    OUT = f"{DRIVE_DIR}/results/{MODEL_NAME}_fold{FOLD}"
os.makedirs(OUT, exist_ok=True)

random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
print("TF", tf.__version__, "| Keras", keras.__version__, "| GPU:", tf.config.list_physical_devices("GPU"))
if not LOCAL_TEST and not tf.config.list_physical_devices("GPU"):
    raise SystemExit("NO GPU: Colab gave this session a CPU only (GPU: []). Training would take 10+ hours. "
                     "Runtime -> Disconnect and delete runtime, check Runtime type = T4 GPU, reconnect, and run !nvidia-smi first.")
if tf.config.list_physical_devices("GPU"):
    keras.mixed_precision.set_global_policy("mixed_float16")
""")

code(r"""
# ============ PATIENT-LEVEL SPLIT ============
df = pd.read_csv(CSV)
if IMG_ROOT:   # public Kaggle dataset: <root>/<class name>/<file>
    df["path"] = IMG_ROOT + "/" + df["class_name"] + "/" + df["zip_path"].str.split("/").str[-1]
else:
    df["path"] = WORK + "/" + df["zip_path"]
missing = [p for p in df["path"].values[:: max(1, len(df) // 500)] if not os.path.exists(p)]
assert not missing, f"Images not found, e.g. {missing[:3]}"
print(f"{len(df)} images listed, sample check passed ✔")

test_df  = df[(df.fold == FOLD) & df.is_first_scan].copy()        # first scan only, all classes alike
pool     = df[df.fold != FOLD]
subj     = pool[["subject_id", "class_name"]].drop_duplicates()
# Validation patients: ~12% of training patients, stratified. Moderate patients stay in training
# because there are too few of them to spare.
cand     = subj[subj.class_name != "Moderate Dementia"]
_, val_s = train_test_split(cand, test_size=0.12, stratify=cand.class_name, random_state=SEED + FOLD)
val_df   = pool[pool.subject_id.isin(val_s.subject_id) & pool.is_first_scan].copy()
train_df = pool[~pool.subject_id.isin(val_s.subject_id)].copy()

S = lambda d: set(d.subject_id)
assert S(train_df).isdisjoint(S(val_df)) and S(train_df).isdisjoint(S(test_df)) and S(val_df).isdisjoint(S(test_df))
print("No patient appears in more than one split ✔")

def show(name, d):
    t = d.groupby("class_name").agg(images=("path", "size"), patients=("subject_id", "nunique")).reindex(CLASSES)
    print(f"\n{name}: {len(d)} images, {d.subject_id.nunique()} patients\n{t}")
for n, d in [("TRAIN", train_df), ("VALIDATION", val_df), ("TEST", test_df)]:
    show(n, d)

counts = train_df.label.value_counts().reindex(range(4), fill_value=0).values
cw = {i: float(min(MAX_CLASS_WEIGHT, len(train_df) / (4 * max(c, 1)))) for i, c in enumerate(counts)}
print("\nClass weights:", {CLASSES[i]: round(w, 2) for i, w in cw.items()})
""")

code(r"""
# ============ tf.data PIPELINE ============
def load(path, label):
    img = tf.io.decode_jpeg(tf.io.read_file(path), channels=1)
    img = tf.image.resize(img, (IMG_H, IMG_W))
    img = tf.image.grayscale_to_rgb(img)            # pretrained CNNs expect 3 channels
    return tf.cast(img, tf.float32), tf.one_hot(label, 4)   # pixel range 0..255

def make_ds(d, train):
    ds = tf.data.Dataset.from_tensor_slices((d.path.values, d.label.values.astype("int32")))
    if train:
        ds = ds.shuffle(len(d), seed=SEED, reshuffle_each_iteration=True)
    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH).prefetch(tf.data.AUTOTUNE)

train_ds, val_ds, test_ds = make_ds(train_df, True), make_ds(val_df, False), make_ds(test_df, False)
""")

code(r"""
# ============ MODELS ============
def augmentation():
    # Data augmentation (abstract requirement) - active only during training
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.04),
        layers.RandomZoom(0.08),
        layers.RandomTranslation(0.04, 0.04),
        layers.RandomContrast(0.15),
        layers.RandomBrightness(0.10, value_range=(0, 255)),
    ], name="augmentation")

def head(x, dropout=0.4):
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    return layers.Dense(4, activation="softmax", dtype="float32", name="predictions")(x)

def build_custom_cnn():
    inp = keras.Input((IMG_H, IMG_W, 3))
    x = augmentation()(inp)
    x = layers.Rescaling(1 / 255.0)(x)
    for i, f in enumerate([32, 64, 128, 256]):
        for j in range(2):
            x = layers.Conv2D(f, 3, padding="same", use_bias=False, name=f"conv{i+1}_{j+1}")(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
    return keras.Model(inp, head(x), name="custom_cnn"), None

def build_pretrained(name, weights="imagenet"):
    shape = (IMG_H, IMG_W, 3)
    if name == "efficientnet_b0":
        base = keras.applications.EfficientNetB0(include_top=False, weights=weights, input_shape=shape)
    elif name == "efficientnet_b3":
        base = keras.applications.EfficientNetB3(include_top=False, weights=weights, input_shape=shape)
    elif name == "convnext_tiny":
        base = keras.applications.ConvNeXtTiny(include_top=False, weights=weights, input_shape=shape)
    else:
        raise ValueError(name)
    base.trainable = False
    inp = keras.Input(shape)
    x = augmentation()(inp)
    x = base(x, training=False)      # these models normalise 0..255 input internally
    return keras.Model(inp, head(x), name=name), base

WEIGHTS = None if LOCAL_TEST else "imagenet"
model, base = build_custom_cnn() if MODEL_NAME == "custom_cnn" else build_pretrained(MODEL_NAME, WEIGHTS)
print(model.name, f"{model.count_params():,} parameters")
""")

code(r"""
# ============ TRAINING ============
class MacroF1(keras.callbacks.Callback):
    # Validation macro-F1 each epoch; keeps the best weights (accuracy alone hides minority classes).
    def __init__(self, patience):
        super().__init__(); self.patience = patience; self.best = -1; self.wait = 0; self.best_w = None
    def on_epoch_end(self, epoch, logs=None):
        p = self.model.predict(val_ds, verbose=0).argmax(1)
        f1 = f1_score(val_df.label.values, p, average="macro", labels=list(range(4)), zero_division=0)
        logs["val_macro_f1"] = f1
        print(f"  val_macro_f1 = {f1:.4f}")
        if f1 > self.best:
            self.best, self.wait, self.best_w = f1, 0, self.model.get_weights()
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.model.stop_training = True
    def restore(self):
        if self.best_w is not None:
            self.model.set_weights(self.best_w)

def fit(epochs, lr, patience, tag):
    model.compile(optimizer=keras.optimizers.AdamW(lr, weight_decay=1e-4),
                  loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
                  metrics=["accuracy"])
    cb = MacroF1(patience)
    t = time.time()
    h = model.fit(train_ds, validation_data=val_ds, epochs=epochs, class_weight=cw,
                  callbacks=[cb, keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.3, verbose=1)], verbose=2)
    cb.restore()
    print(f"[{tag}] best val macro-F1 {cb.best:.4f} in {(time.time()-t)/60:.1f} min")
    return pd.DataFrame(h.history).assign(phase=tag)

E = (1, 1) if LOCAL_TEST else None
if base is None:                       # custom CNN: train from scratch
    hist = fit(E[0] if E else 40, 1e-3, 7, "scratch")
else:                                  # transfer learning in two phases
    h1 = fit(E[0] if E else 3, 1e-3, 3, "head")            # 1) train the new head only
    base.trainable = True                                   # 2) fine-tune the whole network
    for l in base.layers:
        if isinstance(l, layers.BatchNormalization):
            l.trainable = False                             # keep BN statistics stable
    h2 = fit(E[1] if E else 25, 3e-5, 6, "finetune")
    hist = pd.concat([h1, h2], ignore_index=True)
hist.to_csv(f"{OUT}/history.csv", index=False)
""")

code(r"""
# ============ HONEST EVALUATION ON UNSEEN PATIENTS ============
prob = model.predict(test_ds, verbose=0)
test_df[[f"p_{i}" for i in range(4)]] = prob
y, yhat = test_df.label.values, prob.argmax(1)

# Patient-level: average the probabilities of all of a patient's slices
pat = test_df.groupby("subject_id").agg(label=("label", "first"), **{f"p_{i}": (f"p_{i}", "mean") for i in range(4)})
py, pyhat = pat.label.values, pat[[f"p_{i}" for i in range(4)]].values.argmax(1)

def metrics(t, p):
    return {"accuracy": accuracy_score(t, p), "balanced_accuracy": balanced_accuracy_score(t, p),
            "macro_f1": f1_score(t, p, average="macro", labels=list(range(4)), zero_division=0),
            "per_class_recall": dict(zip(CLASSES, np.round(
                confusion_matrix(t, p, labels=range(4)).diagonal() /
                np.maximum(np.bincount(t, minlength=4), 1), 4).tolist())),
            "confusion_matrix": confusion_matrix(t, p, labels=range(4)).tolist()}

res = {"model": MODEL_NAME, "fold": FOLD, "img_size": [IMG_H, IMG_W],
       "train_images": len(train_df), "test_images": len(test_df), "test_patients": len(pat),
       "slice_level": metrics(y, yhat), "patient_level": metrics(py, pyhat)}
print(classification_report(y, yhat, labels=range(4), target_names=CLASSES, zero_division=0))
json.dump(res, open(f"{OUT}/results.json", "w"), indent=2)
test_df.drop(columns=["path"]).to_csv(f"{OUT}/test_predictions.csv", index=False)
if not LOCAL_TEST:
    model.save(f"{OUT}/model.keras")

def short(m):
    return (f"acc {m['accuracy']:.3f} | bal_acc {m['balanced_accuracy']:.3f} | macroF1 {m['macro_f1']:.3f}\n"
            f"    recall {m['per_class_recall']}\n    confusion {m['confusion_matrix']}")
print("\n================ SUMMARY (copy this to Claude) ================")
print(f"{MODEL_NAME} | fold {FOLD} | train {len(train_df)} imgs | test {len(test_df)} imgs / {len(pat)} patients")
print("SLICE  :", short(res["slice_level"]))
print("PATIENT:", short(res["patient_level"]))
print("Saved to:", OUT)
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "accelerator": "GPU", "colab": {"provenance": []},
    "kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, "notebooks/01_train_fold.ipynb")
print("notebook written")
