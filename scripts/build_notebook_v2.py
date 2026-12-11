"""Builds notebooks/02_train_fold_v2.ipynb from the v1 builder, replacing the cells that changed.

v2 changes (see Project_Log.docx, 6 Dec 2026):
  1. Validation macro-F1 uses only classes present in validation (v1 counted absent Moderate as 0).
  2. Square-root class sampling with equal weight per patient inside each class (replaces class weights),
     so a few patients with many images cannot dominate.
  3. Anti-overfitting: only the top 40% of the pretrained network is fine-tuned, lower learning rate,
     stronger augmentation, mixup, higher dropout and weight decay, earlier stopping.
  4. Each slice is cropped to the head before resizing (removes the empty right-hand background).
  5. Summary also reports Non-Demented vs Demented (binary) results.
"""
import pickle
import re
import subprocess
import sys

# Reuse v1 cells (setup + split are unchanged except where noted)
subprocess.run([sys.executable, "-c", r'''
import re, pickle
src = open("scripts/build_notebook.py").read()
parts = re.split(r'(?m)^(?=md\(r"""|code\(r""")', src)
header, blocks = parts[0], parts[1:]
last = blocks[-1]; i = last.index("nb = nbf.v4.new_notebook"); blocks[-1] = last[:i]
pickle.dump((header, blocks), open("/tmp/nbparts.pkl", "wb"))
'''], check=True)
header, blocks = pickle.load(open("/tmp/nbparts.pkl", "rb"))

import nbformat as nbf
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

def body(block):  # text between the triple quotes of a v1 cell
    return block.split('r"""', 1)[1].rsplit('""")', 1)[0]

# ---------------- cell 0: title ----------------
md(r"""
# Step 1 (v2) — Patient-level training on OASIS-1 (4 classes)
**Project:** Alzheimer's Disease Detection and Classification from MRI Brain Scans Using CNN

**What changed from v1** (v1 result: EfficientNetB0 fold 0 = 70% accuracy, macro-F1 0.36; Mild and Moderate predicted as Very Mild; overfitting after epoch 2):
1. Validation macro-F1 now counts only the classes present in validation (v1 counted the absent Moderate class as 0).
2. **Patient-balanced sampling**: tempered class sampling (patients ** 0.35), and every patient in a class is equally likely, so patients with many images can't dominate.
3. **Less overfitting**: only the top 40% of the pretrained network is fine-tuned, a lower learning rate, stronger augmentation, mixup, more dropout, and earlier stopping.
4. Each slice is **cropped to the head** before resizing (removes empty background).
5. The summary also shows **Non-Demented vs Demented** results.

**Data:** the same Drive files as v1 (`MyDrive/MAJOR_PROJECT_FINAL/oasis1_package.zip` + `package_files.csv`) — nothing new to upload.
**Run:** T4 GPU → Run all → approve Drive → copy the SUMMARY block to Claude. (On Kaggle: GPU T4 x2, Internet on, add the `imagesoasis` dataset and `package_files.csv`.)
""")

# ---------------- cell 1: config ----------------
code(r"""
# ===================== CONFIG (v2) =====================
MODEL_NAME = "efficientnet_b0"   # custom_cnn | efficientnet_b0 | efficientnet_b3 | convnext_tiny
FOLD       = 0                   # 0..4  (fold 0 contains one Moderate patient in its test set)

DRIVE_DIR  = "/content/drive/MyDrive/MAJOR_PROJECT_FINAL"
IMG_H, IMG_W = 224, 352          # head crop is about 240 x 370 px, so this keeps its shape
BATCH      = 32
SEED       = 42
CLASSES    = ["Non Demented", "Very mild Dementia", "Mild Dementia", "Moderate Dementia"]
STEPS_PER_EPOCH   = 400          # batches per epoch drawn by the balanced sampler
SAMPLING_POWER    = 0.35         # class share proportional to (number of patients) ** 0.35
FINETUNE_FRACTION = 0.40         # fine-tune only the top 40% of the pretrained layers
MIXUP_ALPHA       = 0.2          # 0 disables mixup
LOCAL_TEST = False               # internal smoke-test switch, leave False
""")

# ---------------- cell 2: setup (unchanged) ----------------
code(body(blocks[2]).replace('OUT = f"{DRIVE_DIR}/results/{MODEL_NAME}_fold{FOLD}"',
                             'OUT = f"{DRIVE_DIR}/results/v2_{MODEL_NAME}_fold{FOLD}"')
                    .replace('OUT = f"/kaggle/working/results/{MODEL_NAME}_fold{FOLD}"',
                             'OUT = f"/kaggle/working/results/v2_{MODEL_NAME}_fold{FOLD}"'))

# ---------------- cell 3: split (unchanged, plus sampler weights) ----------------
split = body(blocks[3])
split = split.split("counts = train_df.label.value_counts()")[0]
split += r'''
# ---- Patient-balanced sampling weights (replaces class weights) ----
n_pat = train_df.groupby("label").subject_id.nunique().reindex(range(4), fill_value=0)
share = (n_pat ** SAMPLING_POWER); share = share / share.sum()             # class share per batch
img_per_pat = train_df.groupby("subject_id").path.transform("size")
pat_per_cls = train_df.label.map(n_pat)
w = train_df.label.map(share) / pat_per_cls / img_per_pat                  # equal per patient within class
train_p = (w / w.sum()).values
print("\nTraining class share per batch:", {CLASSES[i]: round(float(share[i]), 3) for i in range(4)})
print("(v1 image share was:", {CLASSES[i]: round(float((train_df.label == i).mean()), 3) for i in range(4)}, ")")
'''
code(split)

# ---------------- cell 4: pipeline ----------------
code(r"""
# ============ tf.data PIPELINE (v2: head crop + balanced sampler + mixup) ============
def load(path):
    img = tf.io.decode_jpeg(tf.io.read_file(path), channels=1)
    # crop to the head: bounding box of pixels brighter than the black background
    mask = tf.cast(img[..., 0] > 25, tf.int32)
    rows = tf.where(tf.reduce_any(mask > 0, axis=1))[:, 0]
    cols = tf.where(tf.reduce_any(mask > 0, axis=0))[:, 0]
    h, w = tf.shape(img)[0], tf.shape(img)[1]
    def crop():
        r0 = tf.maximum(tf.cast(rows[0], tf.int32) - 4, 0); r1 = tf.minimum(tf.cast(rows[-1], tf.int32) + 5, h)
        c0 = tf.maximum(tf.cast(cols[0], tf.int32) - 4, 0); c1 = tf.minimum(tf.cast(cols[-1], tf.int32) + 5, w)
        return img[r0:r1, c0:c1]
    img = tf.cond(tf.size(rows) > 10, crop, lambda: img)
    img = tf.image.resize_with_pad(tf.cast(img, tf.float32), IMG_H, IMG_W)
    return tf.image.grayscale_to_rgb(img)                      # 3 channels, range 0..255

def eval_ds(d):
    ds = tf.data.Dataset.from_tensor_slices((d.path.values, d.label.values.astype("int32")))
    return (ds.map(lambda p, y: (load(p), tf.one_hot(y, 4)), num_parallel_calls=tf.data.AUTOTUNE)
              .batch(BATCH).prefetch(tf.data.AUTOTUNE))

rng = np.random.default_rng(SEED)
paths, labels = train_df.path.values, train_df.label.values.astype("int32")
def sampler():
    while True:                                                # weighted sampling with replacement
        for i in rng.choice(len(paths), size=STEPS_PER_EPOCH * BATCH, p=train_p):
            yield paths[i], labels[i]

def mixup(x, y):
    if MIXUP_ALPHA <= 0:
        return x, y
    g1 = tf.random.gamma([tf.shape(x)[0]], MIXUP_ALPHA); g2 = tf.random.gamma([tf.shape(x)[0]], MIXUP_ALPHA)
    lam = g1 / (g1 + g2)
    idx = tf.random.shuffle(tf.range(tf.shape(x)[0]))
    lx = tf.reshape(lam, [-1, 1, 1, 1]); ly = tf.reshape(lam, [-1, 1])
    return lx * x + (1 - lx) * tf.gather(x, idx), ly * y + (1 - ly) * tf.gather(y, idx)

train_ds = (tf.data.Dataset.from_generator(sampler, output_signature=(
                tf.TensorSpec((), tf.string), tf.TensorSpec((), tf.int32)))
            .map(lambda p, y: (load(p), tf.one_hot(y, 4)), num_parallel_calls=tf.data.AUTOTUNE)
            .batch(BATCH, drop_remainder=True).map(mixup, num_parallel_calls=tf.data.AUTOTUNE)
            .prefetch(tf.data.AUTOTUNE))
val_ds, test_ds = eval_ds(val_df), eval_ds(test_df)
""")

# ---------------- cell 5: models ----------------
models = body(blocks[5])
models = models.replace("""        layers.RandomRotation(0.04),
        layers.RandomZoom(0.08),
        layers.RandomTranslation(0.04, 0.04),
        layers.RandomContrast(0.15),
        layers.RandomBrightness(0.10, value_range=(0, 255)),""",
"""        layers.RandomRotation(0.06),
        layers.RandomZoom(0.12),
        layers.RandomTranslation(0.06, 0.06),
        layers.RandomContrast(0.20),
        layers.RandomBrightness(0.15, value_range=(0, 255)),""")
models = models.replace("def head(x, dropout=0.4):", "def head(x, dropout=0.5):")
assert "RandomRotation(0.06)" in models and "dropout=0.5" in models
code(models)

# ---------------- cell 6: training ----------------
code(r"""
# ============ TRAINING (v2) ============
VAL_LABELS = sorted(val_df.label.unique().tolist())          # only classes present in validation
print("Validation macro-F1 is computed over:", [CLASSES[i] for i in VAL_LABELS])

class MacroF1(keras.callbacks.Callback):
    def __init__(self, patience):
        super().__init__(); self.patience = patience; self.best = -1; self.wait = 0; self.best_w = None
    def on_epoch_end(self, epoch, logs=None):
        p = self.model.predict(val_ds, verbose=0).argmax(1)
        f1 = f1_score(val_df.label.values, p, average="macro", labels=VAL_LABELS, zero_division=0)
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

def fit(epochs, lr, patience, tag, wd=5e-4):
    model.compile(optimizer=keras.optimizers.AdamW(lr, weight_decay=wd),
                  loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05), metrics=["accuracy"])
    cb = MacroF1(patience)
    t = time.time()
    h = model.fit(train_ds, steps_per_epoch=STEPS_PER_EPOCH, validation_data=val_ds, epochs=epochs,
                  callbacks=[cb, keras.callbacks.ReduceLROnPlateau(monitor="val_macro_f1", mode="max",
                                                                   patience=2, factor=0.3, verbose=1)], verbose=2)
    cb.restore()
    print(f"[{tag}] best val macro-F1 {cb.best:.4f} in {(time.time()-t)/60:.1f} min")
    return pd.DataFrame(h.history).assign(phase=tag), cb.best

E = (1, 1) if LOCAL_TEST else None
if base is None:                                   # custom CNN from scratch
    hist, best = fit(E[0] if E else 30, 1e-3, 6, "scratch")
else:
    h1, _ = fit(E[0] if E else 4, 1e-3, 3, "head")                 # 1) new head only
    base.trainable = True                                           # 2) fine-tune the top 40%
    n_freeze = int(len(base.layers) * (1 - FINETUNE_FRACTION))
    for i, l in enumerate(base.layers):
        l.trainable = i >= n_freeze and not isinstance(l, layers.BatchNormalization)
    print(f"Fine-tuning {sum(l.trainable for l in base.layers)} of {len(base.layers)} base layers")
    h2, best = fit(E[1] if E else 15, 1e-5, 4, "finetune")
    hist = pd.concat([h1, h2], ignore_index=True)
hist.to_csv(f"{OUT}/history.csv", index=False)
""")

# ---------------- cell 7: evaluation (+ binary) ----------------
ev = body(blocks[7])
ev = ev.replace('res = {"model": MODEL_NAME, "fold": FOLD, "img_size": [IMG_H, IMG_W],',
                'res = {"version": "v2", "model": MODEL_NAME, "fold": FOLD, "img_size": [IMG_H, IMG_W], "best_val_macro_f1": best,')
ev = ev.replace('''       "slice_level": metrics(y, yhat), "patient_level": metrics(py, pyhat)}''',
'''       "slice_level": metrics(y, yhat), "patient_level": metrics(py, pyhat)}

# Binary view: Non Demented (0) vs any dementia (1-3)
def binary(t, p):
    t, p = (np.asarray(t) > 0).astype(int), (np.asarray(p) > 0).astype(int)
    return {"accuracy": accuracy_score(t, p), "balanced_accuracy": balanced_accuracy_score(t, p),
            "f1_demented": f1_score(t, p, zero_division=0),
            "sensitivity": float(((t == 1) & (p == 1)).sum() / max((t == 1).sum(), 1)),
            "specificity": float(((t == 0) & (p == 0)).sum() / max((t == 0).sum(), 1))}
res["binary_slice"], res["binary_patient"] = binary(y, yhat), binary(py, pyhat)''')
ev = ev.replace('print("Saved to:", OUT)',
'''b = res["binary_patient"]
print(f"BINARY (patient): acc {b['accuracy']:.3f} | bal_acc {b['balanced_accuracy']:.3f} | "
      f"sensitivity {b['sensitivity']:.3f} | specificity {b['specificity']:.3f}")
print(f"best val macro-F1 (present classes): {best:.3f}")
print("Saved to:", OUT)''')
assert "binary_patient" in ev and "best_val_macro_f1" in ev
code(ev)

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "accelerator": "GPU", "colab": {"provenance": []},
    "kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, "notebooks/02_train_fold_v2.ipynb")
print("v2 notebook written")
