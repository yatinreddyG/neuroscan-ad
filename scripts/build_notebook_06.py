"""Builds notebooks/06_train_v5_wholescan.ipynb.

v5 = whole-scan attention model (multiple-instance learning).
  * One training example is one scan: K_TRAIN slices spread over slices 100-160, each prepared exactly as in v4
    (2.5D: slices k-2, k, k+2; head crop; resize with padding to 224 x 352).
  * A shared EfficientNetB3 reads every slice; a gated-attention layer (Ilse et al., 2018) with the slice position as
    an extra input learns which slices matter and combines them into one scan-level prediction.
  * Deep supervision: every slice also keeps its own prediction (loss weight 0.5), so the backbone still learns from
    every slice as in v4.
  * At test time the model reads ALL slices of the first scan of each visit, exactly the visits v4 was tested on, so
    results are directly comparable with v4 (same folds, same people, same sessions).
Data loading, folds, person-level split, balanced sampling weights and preprocessing are copied unchanged from
notebook 05.
"""
import nbformat as nbf

v4 = [c.source for c in nbf.read("notebooks/05_train_combined_v4.ipynb", 4).cells if c.cell_type == "code"]

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Step 4 (v5) — Whole-scan attention model
**Project:** Alzheimer's Disease Detection and Classification from MRI Brain Scans Using CNN

**Why v5:** v4 judges every slice on its own and then averages. Very Mild vs Mild is decided by small shrinkage spread
over many slices, which simple averaging can wash out. v5 looks at a whole scan at once:

1. **One example = one scan.** 8 slices spread over slices 100–160 (training) or all slices (testing), each prepared
   exactly as in v4 (3-slice 2.5D input, head crop, 224 × 352).
2. **Shared EfficientNetB3** reads every slice.
3. **Gated attention** (Ilse et al., 2018), with the slice position as an extra input, learns which slices matter and
   combines them into one prediction for the scan.
4. **Deep supervision:** every slice also keeps its own prediction during training (loss weight 0.5), so the backbone
   learns from every slice as in v4.

**Everything else is identical to v4:** same 497 people, same folds, same person-level split, same balanced sampling,
same training schedule. The test set is the first scan of every visit of the test people, exactly the visits v4 was
tested on, so the numbers can be compared directly with v4.

**Plan:** run fold 0 first and compare with v4 fold 0 (session accuracy 71.9%, macro-F1 0.697, binary 79.5%).
Only if v5 is clearly better do we run folds 1–4.

**Kaggle:** same dataset as notebook 05 (Add Input → `alzheimers-oasis-slices`); Settings → Accelerator **GPU T4 x2**,
Internet **On**; **Save Version → Save & Run All (Commit)**. Results appear under Output → `results/v5_mil_...`.
Copy the SUMMARY at the end to Claude.
""")

# ---- config ----
code(r'''
# ===================== CONFIG (v5: whole-scan attention model) =====================
MODEL_NAME = "efficientnet_b3"   # efficientnet_b0 | efficientnet_b3
FOLD       = 0                   # 0..4  (run fold 0 first and compare with v4 fold 0)

DRIVE_DIR  = "/content/drive/MyDrive/MAJOR_PROJECT_FINAL"
IMG_H, IMG_W = 224, 352
SEED       = 42
CLASSES    = ["Non Demented", "Very mild Dementia", "Mild Dementia", "Moderate Dementia"]
SAMPLING_POWER    = 0.35
MIXUP_ALPHA       = 0.1
SLICE_STEP        = 2            # slices 100..160, every 2nd (same as v4)
NEIGHBOUR         = 2            # channels = slices k-NEIGHBOUR, k, k+NEIGHBOUR (same as v4)
K_TRAIN           = 8            # slices per scan in each training example, spread over the whole scan
BAGS_PER_BATCH    = 4            # 4 scans x 8 slices = 32 images per step: same GPU load as v4
STEPS_PER_EPOCH   = 600          # 600 x 32 = 19,200 images per epoch, same as v4
SLICE_LOSS_WEIGHT = 0.5          # deep supervision: each slice keeps its own prediction
ATT_UNITS         = 128
HEAD_EPOCHS, FT_EPOCHS, FT_LR, FT_PATIENCE = 4, 25, 3e-5, 6
LOCAL_TEST = False               # internal smoke-test switch, leave False
''')

# ---- setup (unchanged except results folder) ----
setup = v4[1].replace("/v4_25d_{MODEL_NAME}_fold{FOLD}", "/v5_mil_{MODEL_NAME}_fold{FOLD}")
assert "/v5_mil_" in setup
code(setup)

# ---- data + split (unchanged) ----
code(v4[2])

# ---- preprocessing functions copied verbatim from v4 ----
pipe4 = v4[3]
start, end = pipe4.index("def gray(path):"), pipe4.index("def eval_ds(d):")
load_src = pipe4[start:end].strip()
assert "def load3(p_prev, p, p_next):" in load_src and "resize_with_pad" in load_src

code(r'''
# ============ v5 DATA: one example = one scan (a "bag" of slices) ============
# Preprocessing of each slice is copied unchanged from v4:
''' + load_src + r'''

def load_bag(a, b, c):
    """Vectors of K prev / centre / next paths -> (K, 224, 352, 3) float32 in 0..255."""
    return tf.map_fn(lambda t: load3(t[0], t[1], t[2]), (a, b, c),
                     fn_output_signature=tf.TensorSpec((IMG_H, IMG_W, 3), tf.float32))

def pos_of(slices):
    """Slice number -> position 0..1 inside the 100..160 range (extra input to the attention layer)."""
    return np.clip((np.asarray(slices, np.float32) - 100.0) / 60.0, 0, 1).reshape(-1, 1)

def scan_table(d):
    d = d.sort_values(["session", "mpr", "slice"]).copy()
    d["scan"] = d.session + "_mpr" + d.mpr.astype(str)
    return (d.groupby("scan", sort=False)
             .agg(subject_id=("subject_id", "first"), session=("session", "first"), source=("source", "first"),
                  label=("label", "first"), class_name=("class_name", "first"),
                  prev=("path_prev", list), mid=("path", list), nxt=("path_next", list), slices=("slice", list))
             .reset_index())

train_scans = scan_table(train_df)
val_bags, test_bags = scan_table(val_df), scan_table(test_df)
assert val_bags.session.is_unique and test_bags.session.is_unique, "val/test must have one (first) scan per visit"
print(f"Training scans: {len(train_scans)} | validation visits: {len(val_bags)} | test visits: {len(test_bags)}")
print("Slices per test scan:", test_bags.mid.str.len().describe()[["min", "mean", "max"]].round(1).to_dict())

# ---- balanced sampling of scans: class share = (people in class) ** SAMPLING_POWER; each (person, class) equally likely ----
train_scans["unit"] = train_scans.subject_id + "|" + train_scans.class_name
unit_rows = train_scans.groupby("unit").indices
unit_names = np.array(list(unit_rows))
unit_label = train_scans.groupby("unit").label.first().loc[unit_names].values
n_unit = np.bincount(unit_label, minlength=4).astype(float)
share = np.where(n_unit > 0, n_unit ** SAMPLING_POWER, 0); share = share / share.sum()
unit_p = share[unit_label] / n_unit[unit_label]; unit_p = unit_p / unit_p.sum()
print("Training class share per batch:", {CLASSES[i]: round(float(share[i]), 3) for i in range(4)})

T_prev, T_mid, T_nxt = train_scans.prev.tolist(), train_scans.mid.tolist(), train_scans.nxt.tolist()
T_sl, T_lab = train_scans.slices.tolist(), train_scans.label.values.astype("int32")
rng = np.random.default_rng(SEED + FOLD)

def pick(n, k):
    """k slice indices spread over the scan: one random slice from each of k equal segments."""
    if n >= k:
        return np.array([rng.choice(seg) for seg in np.array_split(np.arange(n), k)])
    return np.sort(rng.choice(n, k, replace=True))

def bag_sampler():
    while True:
        r = rng.choice(unit_rows[unit_names[rng.choice(len(unit_names), p=unit_p)]])
        idx = pick(len(T_mid[r]), K_TRAIN)
        yield (np.array(T_prev[r])[idx], np.array(T_mid[r])[idx], np.array(T_nxt[r])[idx],
               pos_of(np.array(T_sl[r])[idx]), T_lab[r])

def mixup_bags(x, p, y):
    if MIXUP_ALPHA <= 0:
        return x, p, y
    g1 = tf.random.gamma([tf.shape(x)[0]], MIXUP_ALPHA); g2 = tf.random.gamma([tf.shape(x)[0]], MIXUP_ALPHA)
    lam = g1 / (g1 + g2)
    idx = tf.random.shuffle(tf.range(tf.shape(x)[0]))
    lx = tf.reshape(lam, [-1, 1, 1, 1, 1]); ly = tf.reshape(lam, [-1, 1])
    return lx * x + (1 - lx) * tf.gather(x, idx), p, ly * y + (1 - ly) * tf.gather(y, idx)

def to_inputs(x, p, y):
    return {"slices_in": x, "pos_in": p}, {"bag": y, "slices": tf.repeat(y[:, None, :], tf.shape(x)[1], axis=1)}

S = tf.TensorSpec
train_ds = (tf.data.Dataset.from_generator(bag_sampler, output_signature=(
                S((K_TRAIN,), tf.string), S((K_TRAIN,), tf.string), S((K_TRAIN,), tf.string),
                S((K_TRAIN, 1), tf.float32), S((), tf.int32)))
            .map(lambda a, b, c, p, y: (load_bag(a, b, c), p, tf.one_hot(y, 4)), num_parallel_calls=tf.data.AUTOTUNE)
            .batch(BAGS_PER_BATCH, drop_remainder=True)
            .map(mixup_bags, num_parallel_calls=tf.data.AUTOTUNE).map(to_inputs)
            .prefetch(tf.data.AUTOTUNE))

def eval_ds(t):
    """One whole scan per element (all its slices), batch of 1 because scans can have different slice counts."""
    rows = list(zip(t.prev, t.mid, t.nxt, t.slices))
    def gen():
        for a, b, c, s in rows:
            yield np.array(a), np.array(b), np.array(c), pos_of(s)
    ds = tf.data.Dataset.from_generator(gen, output_signature=(S((None,), tf.string),) * 3 + (S((None, 1), tf.float32),))
    return (ds.map(lambda a, b, c, p: {"slices_in": load_bag(a, b, c), "pos_in": p}, num_parallel_calls=tf.data.AUTOTUNE)
              .batch(1).prefetch(tf.data.AUTOTUNE))

val_eval, test_eval = eval_ds(val_bags), eval_ds(test_bags)
''')

# ---- model ----
code(r'''
# ============ MODEL (v5): shared CNN per slice + gated attention over the scan ============
from keras import ops

@keras.saving.register_keras_serializable(package="neuroscan")
class MergeSlices(layers.Layer):
    """(batch, slices, H, W, C) -> (batch*slices, H, W, C), for any number of slices."""
    def call(self, x):
        return ops.reshape(x, (-1,) + tuple(x.shape[2:]))
    def compute_output_shape(self, s):
        return (None,) + tuple(s[2:])

@keras.saving.register_keras_serializable(package="neuroscan")
class SplitSlices(layers.Layer):
    """(batch*slices, D) -> (batch, slices, D), using the original input for the batch and slice counts."""
    def call(self, inputs):
        y, ref = inputs
        sh = ops.shape(ref)
        return ops.reshape(y, (sh[0], sh[1], y.shape[-1]))
    def compute_output_shape(self, shapes):
        return (shapes[1][0], shapes[1][1], shapes[0][-1])

@keras.saving.register_keras_serializable(package="neuroscan")
class GatedAttentionPool(layers.Layer):
    """Gated attention pooling (Ilse et al., 2018) with the slice position as an extra input.
    Returns the attention-weighted scan feature and the attention weight of every slice."""
    def __init__(self, units=128, **kw):
        super().__init__(**kw); self.units = units
    def build(self, shapes):
        d = shapes[0][-1]
        self.pos = layers.Dense(16, activation="relu", dtype=self.dtype_policy); self.pos.build((None, None, 1))
        self.V = layers.Dense(self.units, activation="tanh", dtype=self.dtype_policy); self.V.build((None, None, d + 16))
        self.U = layers.Dense(self.units, activation="sigmoid", dtype=self.dtype_policy); self.U.build((None, None, d + 16))
        self.w = layers.Dense(1, dtype=self.dtype_policy); self.w.build((None, None, self.units))
    def call(self, inputs):
        f, p = inputs
        f = ops.cast(f, self.compute_dtype); p = ops.cast(p, self.compute_dtype)
        h = ops.concatenate([f, self.pos(p)], axis=-1)
        a = ops.softmax(ops.squeeze(self.w(self.V(h) * self.U(h)), -1), axis=-1)
        return ops.sum(f * a[..., None], axis=1), a
    def get_config(self):
        return {**super().get_config(), "units": self.units}

def augmentation():
    # Same augmentation as v4, applied to every slice during training only
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.06),
        layers.RandomZoom(0.12),
        layers.RandomTranslation(0.06, 0.06),
        layers.RandomContrast(0.20),
        layers.RandomBrightness(0.15, value_range=(0, 255)),
    ], name="augmentation")

def build_v5(name, weights="imagenet"):
    shape = (IMG_H, IMG_W, 3)
    base = {"efficientnet_b0": keras.applications.EfficientNetB0,
            "efficientnet_b3": keras.applications.EfficientNetB3}[name](include_top=False, weights=weights, input_shape=shape)
    base.trainable = False
    x_in = keras.Input((None,) + shape, name="slices_in")
    p_in = keras.Input((None, 1), name="pos_in")
    x = MergeSlices(name="merge")(x_in)
    x = augmentation()(x)
    x = base(x, training=False)                     # EfficientNet normalises 0..255 input internally
    f = layers.GlobalAveragePooling2D(name="gap")(x)
    f = SplitSlices(name="split")([f, x_in])
    f = layers.Dropout(0.3, name="feat_drop")(f)
    s = layers.Dense(4, activation="softmax", dtype="float32", name="slices")(f)            # per-slice prediction
    z, att = GatedAttentionPool(ATT_UNITS, dtype="float32", name="attention")([f, p_in])
    z = layers.Dropout(0.5, name="scan_drop")(z)
    b = layers.Dense(4, activation="softmax", dtype="float32", name="bag")(z)               # whole-scan prediction
    model = keras.Model([x_in, p_in], {"bag": b, "slices": s}, name=f"v5_mil_{name}")
    full = keras.Model([x_in, p_in], {"bag": b, "slices": s, "att": att})                  # same layers, for analysis
    return model, full, base

WEIGHTS = None if LOCAL_TEST else "imagenet"
model, full_model, base = build_v5(MODEL_NAME, WEIGHTS)
print(model.name, f"{model.count_params():,} parameters")

infer = tf.function(lambda x: full_model(x, training=False), reduce_retracing=True)

def predict_bags(ds):
    """Whole-scan probabilities, mean of per-slice probabilities, per-slice probabilities and attention for each scan."""
    pb, pm, ps, pa = [], [], [], []
    for x in ds:
        o = infer(x)
        s = o["slices"][0].numpy()
        pb.append(o["bag"][0].numpy()); pm.append(s.mean(0)); ps.append(s); pa.append(o["att"][0].numpy())
    return np.array(pb), np.array(pm), ps, pa
''')

# ---- training ----
code(r'''
# ============ TRAINING (v5): same two-phase schedule as v4 ============
VAL_LABELS = sorted(val_bags.label.unique().tolist())          # only classes present in validation
print("Validation macro-F1 (per visit, whole-scan prediction) over:", [CLASSES[i] for i in VAL_LABELS])

class MacroF1(keras.callbacks.Callback):
    def __init__(self, patience):
        super().__init__(); self.patience = patience; self.best = -1; self.wait = 0; self.best_w = None
    def on_epoch_end(self, epoch, logs=None):
        pb, pm, _, _ = predict_bags(val_eval)
        f1 = f1_score(val_bags.label.values, pb.argmax(1), average="macro", labels=VAL_LABELS, zero_division=0)
        f1m = f1_score(val_bags.label.values, pm.argmax(1), average="macro", labels=VAL_LABELS, zero_division=0)
        logs["val_macro_f1"] = f1
        print(f"  val_macro_f1 = {f1:.4f} (whole-scan)  | {f1m:.4f} (mean of slice predictions)")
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
    ce = lambda: keras.losses.CategoricalCrossentropy(label_smoothing=0.05)
    model.compile(optimizer=keras.optimizers.AdamW(lr, weight_decay=wd),
                  loss={"bag": ce(), "slices": ce()}, loss_weights={"bag": 1.0, "slices": SLICE_LOSS_WEIGHT})
    cb = MacroF1(patience)
    t = time.time()
    h = model.fit(train_ds, steps_per_epoch=STEPS_PER_EPOCH, epochs=epochs,
                  callbacks=[cb, keras.callbacks.ReduceLROnPlateau(monitor="val_macro_f1", mode="max",
                                                                   patience=2, factor=0.3, verbose=1)], verbose=2)
    cb.restore()
    print(f"[{tag}] best val macro-F1 {cb.best:.4f} in {(time.time()-t)/60:.1f} min")
    return pd.DataFrame(h.history).assign(phase=tag), cb.best

E = (1, 1) if LOCAL_TEST else None
h1, _ = fit(E[0] if E else HEAD_EPOCHS, 1e-3, 3, "head")                    # 1) new layers only
base.trainable = True                                                      # 2) fine-tune all non-BatchNorm layers
for l in base.layers:
    l.trainable = not isinstance(l, layers.BatchNormalization)
print(f"Fine-tuning {sum(l.trainable for l in base.layers)} of {len(base.layers)} base layers")
h2, best = fit(E[1] if E else FT_EPOCHS, FT_LR, FT_PATIENCE, "finetune")
hist = pd.concat([h1, h2], ignore_index=True)
hist.to_csv(f"{OUT}/history.csv", index=False)
''')

# ---- evaluation ----
code(r'''
# ============ HONEST EVALUATION ON UNSEEN PEOPLE (same visits as v4) ============
pb, pm, ps, pa = predict_bags(test_eval)
ses = test_bags[["session", "subject_id", "source", "class_name", "label"]].copy()
ses["n_slices"] = test_bags.mid.str.len().values
ses[[f"p_{i}" for i in range(4)]] = pb          # whole-scan (attention) prediction = v5 result
ses[[f"q_{i}" for i in range(4)]] = pm          # mean of per-slice predictions (v4-style aggregation, for comparison)
ses["slices"] = [json.dumps([int(v) for v in s]) for s in test_bags.slices]
ses["attention"] = [json.dumps(np.round(a, 4).tolist()) for a in pa]
sy = ses.label.values
y_sl = np.concatenate([[l] * len(s) for l, s in zip(sy, ps)]); p_sl = np.concatenate(ps).argmax(1)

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

yb, ym = pb.argmax(1), pm.argmax(1)
res = {"version": "v5_mil", "model": MODEL_NAME, "fold": FOLD, "best_val_macro_f1": best,
       "k_train": K_TRAIN, "train_scans": len(train_scans), "test_sessions": len(ses), "test_people": ses.subject_id.nunique(),
       "session_level": metrics(sy, yb), "session_level_slice_mean": metrics(sy, ym),
       "slice_level_slice_head": metrics(y_sl, p_sl),
       "binary_session": binary(sy, yb), "binary_session_slice_mean": binary(sy, ym),
       "by_source": {s: {"sessions": int((ses.source == s).sum()),
                         "accuracy": accuracy_score(sy[ses.source == s], yb[ses.source == s]),
                         "binary_accuracy": binary(sy[ses.source == s], yb[ses.source == s])["accuracy"]}
                     for s in ["OASIS-1", "OASIS-2"] if (ses.source == s).any()}}
print(classification_report(sy, yb, labels=range(4), target_names=CLASSES, zero_division=0))
json.dump(res, open(f"{OUT}/results.json", "w"), indent=2)
ses.to_csv(f"{OUT}/test_predictions_sessions.csv", index=False)
if not LOCAL_TEST:
    model.save(f"{OUT}/model.keras")

def short(m):
    return (f"acc {m['accuracy']:.3f} | bal_acc {m['balanced_accuracy']:.3f} | macroF1 {m['macro_f1']:.3f}\n"
            f"    recall {m['per_class_recall']}\n    support {m['support']}\n    confusion {m['confusion_matrix']}")
print("\n================ SUMMARY (copy this to Claude) ================")
print(f"V5 WHOLE-SCAN {MODEL_NAME} | fold {FOLD} | train {len(train_scans)} scans | test {len(ses)} sessions, "
      f"{ses.subject_id.nunique()} people")
print("SESSION (whole-scan attention):", short(res["session_level"]))
print("SESSION (mean of slice predictions):", short(res["session_level_slice_mean"]))
print("SLICE (slice head):", short(res["slice_level_slice_head"]))
for k, nm in [("binary_session", "whole-scan"), ("binary_session_slice_mean", "slice mean")]:
    b = res[k]
    print(f"BINARY ({nm}): acc {b['accuracy']:.3f} | bal_acc {b['balanced_accuracy']:.3f} | "
          f"sensitivity {b['sensitivity']:.3f} | specificity {b['specificity']:.3f}")
print("BY SOURCE (whole-scan):", {k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()}
                                  for k, v in res["by_source"].items()})
print(f"best val macro-F1 (present classes, whole-scan): {best:.3f}")
print("Compare with v4 fold 0: session acc 0.719 | macroF1 0.697 | binary 0.795 (sens 0.686, spec 0.853)")
print("Saved to:", OUT)
''')

nb = nbf.v4.new_notebook(cells=cells, metadata={"accelerator": "GPU", "colab": {"provenance": []},
                                                "kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, "notebooks/06_train_v5_wholescan.ipynb")
print("notebook 06 written")
