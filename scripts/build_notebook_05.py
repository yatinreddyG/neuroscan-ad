"""Builds notebooks/05_train_combined_v4.ipynb.

v4 = notebook 04 (combined OASIS-1 + OASIS-2) plus:
  1. 2.5D input: the three colour channels are slices k-2, k, k+2 of the same scan (depth context),
     cropped with the same head box as the centre slice.
  2. Looser regularisation for the larger dataset: fine-tune all non-BatchNorm layers, learning rate 3e-5,
     up to 25 epochs (patience 6), lighter mixup (0.1), 600 steps per epoch.
Evaluation is identical to notebook 04, so results are directly comparable.
"""
import nbformat as nbf

v3 = [c.source for c in nbf.read("notebooks/04_train_combined.ipynb", 4).cells if c.cell_type == "code"]
md0 = [c.source for c in nbf.read("notebooks/04_train_combined.ipynb", 4).cells if c.cell_type == "markdown"][0]

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(md0.replace("# Step 3 — Train on OASIS-1 + OASIS-2 combined (4 classes)",
               "# Step 3 (v4) — Combined data with 3-slice (2.5D) input").replace(
    "**Method:** same as v2",
    "**What changed from v3** (v3 = EfficientNetB0 fold 0: 63.7% session accuracy, 75.3% binary, Moderate found, "
    "Mild 22% of slices; the model was under-fitting):\n"
    "1. **3-slice input (2.5D):** each image's three colour channels are slices k−2, k, k+2 of the same scan, so the "
    "model sees depth.\n"
    "2. **Looser regularisation** for the larger dataset: whole network fine-tuned, learning rate 3e-5, up to 25 epochs, "
    "lighter mixup.\n\n**Method otherwise:** same as v2"))

# ---- config ----
cfg = v3[0]
cfg = cfg.replace("# ===================== CONFIG (combined) =====================",
                  "# ===================== CONFIG (v4: combined + 2.5D) =====================")
cfg = cfg.replace("STEPS_PER_EPOCH   = 500          # more data than v2, so slightly longer epochs",
                  "STEPS_PER_EPOCH   = 600")
cfg = cfg.replace("FINETUNE_FRACTION = 0.40", "FINETUNE_FRACTION = 1.00         # fine-tune every non-BatchNorm layer")
cfg = cfg.replace("MIXUP_ALPHA       = 0.2", "MIXUP_ALPHA       = 0.1")
cfg = cfg.replace("SLICE_STEP        = 2            # slices 100..160, every 2nd (same as OASIS-1 package)",
                  "SLICE_STEP        = 2            # slices 100..160, every 2nd (same as OASIS-1 package)\n"
                  "NEIGHBOUR         = 2            # channels = slices k-NEIGHBOUR, k, k+NEIGHBOUR\n"
                  "HEAD_EPOCHS, FT_EPOCHS, FT_LR, FT_PATIENCE = 4, 25, 3e-5, 6")
assert "FT_LR" in cfg and "FINETUNE_FRACTION = 1.00" in cfg and "STEPS_PER_EPOCH   = 600" in cfg
code(cfg)

# ---- setup (results folder name) ----
setup = v3[1].replace("/v3_combined_{MODEL_NAME}_fold{FOLD}", "/v4_25d_{MODEL_NAME}_fold{FOLD}")
assert "v4_25d_" in setup
code(setup)

# ---- data + split: add neighbour-slice paths ----
split = v3[2]
anchor = 'cols = ["path", "subject_id", "session", "source", "class_name", "label", "mpr", "slice", "is_first_scan"]'
assert anchor in split
split = split.replace(anchor, anchor + r'''

# ---- 2.5D: paths of the neighbouring slices (same scan); fall back to the centre slice at the edges ----
def neighbours(d):
    d = d.copy()
    d["scan"] = d.session + "_mpr" + d.mpr.astype(str)
    lookup = dict(zip(zip(d.scan, d.slice), d.path))
    d["path_prev"] = [lookup.get((s, k - NEIGHBOUR), p) for s, k, p in zip(d.scan, d.slice, d.path)]
    d["path_next"] = [lookup.get((s, k + NEIGHBOUR), p) for s, k, p in zip(d.scan, d.slice, d.path)]
    return d
o1, o2 = neighbours(o1), neighbours(o2)
cols = cols + ["path_prev", "path_next"]''')
split = split.replace('print(f"{len(df)} images from',
                      'print(f"2.5D neighbours found: {(df.path_prev != df.path).mean():.1%} prev, {(df.path_next != df.path).mean():.1%} next")\n'
                      'print(f"{len(df)} images from')
code(split)

# ---- pipeline: 3-slice loader ----
code(r"""
# ============ tf.data PIPELINE (v4: 2.5D input + head crop + balanced sampler + mixup) ============
def gray(path):
    return tf.io.decode_jpeg(tf.io.read_file(path), channels=1)

def load3(p_prev, p, p_next):
    c = gray(p)
    # head box from the centre slice, applied to all three slices
    mask = c[..., 0] > 25
    rows = tf.where(tf.reduce_any(mask, axis=1))[:, 0]
    cols = tf.where(tf.reduce_any(mask, axis=0))[:, 0]
    h, w = tf.shape(c)[0], tf.shape(c)[1]
    stack = tf.concat([gray(p_prev), c, gray(p_next)], axis=-1)       # H x W x 3 (prev, centre, next)
    def crop():
        r0 = tf.maximum(tf.cast(rows[0], tf.int32) - 4, 0); r1 = tf.minimum(tf.cast(rows[-1], tf.int32) + 5, h)
        c0 = tf.maximum(tf.cast(cols[0], tf.int32) - 4, 0); c1 = tf.minimum(tf.cast(cols[-1], tf.int32) + 5, w)
        return stack[r0:r1, c0:c1]
    stack = tf.cond(tf.size(rows) > 10, crop, lambda: stack)
    return tf.image.resize_with_pad(tf.cast(stack, tf.float32), IMG_H, IMG_W)   # range 0..255

def eval_ds(d):
    ds = tf.data.Dataset.from_tensor_slices((d.path_prev.values, d.path.values, d.path_next.values,
                                             d.label.values.astype("int32")))
    return (ds.map(lambda a, b, c, y: (load3(a, b, c), tf.one_hot(y, 4)), num_parallel_calls=tf.data.AUTOTUNE)
              .batch(BATCH).prefetch(tf.data.AUTOTUNE))

rng = np.random.default_rng(SEED)
P0, P1, P2 = train_df.path_prev.values, train_df.path.values, train_df.path_next.values
labels = train_df.label.values.astype("int32")
def sampler():
    while True:
        for i in rng.choice(len(P1), size=STEPS_PER_EPOCH * BATCH, p=train_p):
            yield P0[i], P1[i], P2[i], labels[i]

def mixup(x, y):
    if MIXUP_ALPHA <= 0:
        return x, y
    g1 = tf.random.gamma([tf.shape(x)[0]], MIXUP_ALPHA); g2 = tf.random.gamma([tf.shape(x)[0]], MIXUP_ALPHA)
    lam = g1 / (g1 + g2)
    idx = tf.random.shuffle(tf.range(tf.shape(x)[0]))
    lx = tf.reshape(lam, [-1, 1, 1, 1]); ly = tf.reshape(lam, [-1, 1])
    return lx * x + (1 - lx) * tf.gather(x, idx), ly * y + (1 - ly) * tf.gather(y, idx)

train_ds = (tf.data.Dataset.from_generator(sampler, output_signature=(
                tf.TensorSpec((), tf.string), tf.TensorSpec((), tf.string), tf.TensorSpec((), tf.string),
                tf.TensorSpec((), tf.int32)))
            .map(lambda a, b, c, y: (load3(a, b, c), tf.one_hot(y, 4)), num_parallel_calls=tf.data.AUTOTUNE)
            .batch(BATCH, drop_remainder=True).map(mixup, num_parallel_calls=tf.data.AUTOTUNE)
            .prefetch(tf.data.AUTOTUNE))
val_ds, test_ds = eval_ds(val_df), eval_ds(test_df)
""")

# ---- models (unchanged) ----
code(v3[4])

# ---- training: configurable epochs / LR ----
tr = v3[5]
for a, b in [('hist, best = fit(E[0] if E else 30, 1e-3, 6, "scratch")',
              'hist, best = fit(E[0] if E else 40, 1e-3, 8, "scratch")'),
             ('h1, _ = fit(E[0] if E else 4, 1e-3, 3, "head")',
              'h1, _ = fit(E[0] if E else HEAD_EPOCHS, 1e-3, 3, "head")'),
             ('h2, best = fit(E[1] if E else 15, 1e-5, 4, "finetune")',
              'h2, best = fit(E[1] if E else FT_EPOCHS, FT_LR, FT_PATIENCE, "finetune")'),
             ('# ============ TRAINING (v2) ============', '# ============ TRAINING (v4) ============')]:
    assert a in tr, a
    tr = tr.replace(a, b)
code(tr)

# ---- evaluation (unchanged except labels) ----
ev = v3[6].replace('"version": "v3_combined"', '"version": "v4_25d"').replace(
    'print(f"COMBINED {MODEL_NAME}', 'print(f"V4 2.5D {MODEL_NAME}')
assert '"v4_25d"' in ev
code(ev)

nb = nbf.v4.new_notebook(cells=cells, metadata={"accelerator": "GPU", "colab": {"provenance": []},
                                                "kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, "notebooks/05_train_combined_v4.ipynb")
print("notebook 05 written")
