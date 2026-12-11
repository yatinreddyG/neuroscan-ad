"""Builds notebooks/07_final_model_all_data.ipynb: the final model for the app.

The 5-fold cross-validation (notebook 05, v4) measured a TRAINING PROCEDURE: EfficientNetB3, 2.5D input, head crop,
balanced sampling, two-phase fine-tuning, best epoch chosen on 12% validation people. Pooled over 720 visits of all
497 people it gave 77.4% four-stage accuracy and 83.3% dementia vs no dementia. This notebook applies that same
procedure to ALL 497 people; nothing about the recipe changes.

  Stage A  exact cross-validated procedure on all people: 12% of people (no Moderate) held out only to pick the best
           epoch and to drive the learning-rate schedule. Gives model A plus a sanity score.
  Stage B  retrain from scratch on 100% of people, replaying stage A's exact schedule (same number of epochs and the
           same learning rate in every epoch, up to the best epoch). Model B has seen the most data -> used in the app.
           Model A is kept as a documented fallback.
Cells are copied from notebook 05 wherever possible so the recipe cannot drift.
"""
import nbformat as nbf

v4 = [c.source for c in nbf.read("notebooks/05_train_combined_v4.ipynb", 4).cells if c.cell_type == "code"]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

def sub(src, pairs):
    for a, b in pairs:
        assert src.count(a) == 1, f"anchor not found exactly once: {a[:60]!r}"
        src = src.replace(a, b)
    return src

md(r"""
# Step 5 — Final model on all 497 people (for the app)
**Project:** Alzheimer's Disease Detection and Classification from MRI Brain Scans Using CNN

The 5-fold cross-validation (notebook 05, v4) measured this **training procedure** on people the model never saw:
**77.4%** four-stage accuracy and **83.3%** dementia vs no dementia (pooled over 720 visits of all 497 people).
This notebook applies the **same procedure, unchanged, to all 497 people**:

| Stage | Trains on | Purpose |
|---|---|---|
| **A** | 88% of people; 12% (no Moderate) held out to pick the best epoch, exactly as in every fold | Checked model + sanity score; records the training schedule |
| **B** | **100% of people**, from scratch, replaying stage A's schedule (same epochs, same learning rate each epoch) | **Final model for the app** (most data) |

Nothing is tested here: the honest test numbers are the cross-validation results above.

**Kaggle:** Add Input → `alzheimers-oasis-slices`; Settings → Accelerator **GPU T4 x2**, Internet **On**;
**Save Version → Save & Run All (Commit)**. About 3.5–4.5 hours. Output → `results/final_v4_alldata_efficientnet_b3/`:
`model_final_all.keras` (for the app), `model_stageA_val.keras` (fallback), `final_info.json`, histories.
Copy the SUMMARY at the end to Claude.
""")

# ---- config ----
cfg = sub(v4[0], [
    ("# ===================== CONFIG (v4: combined + 2.5D) =====================",
     "# ===================== CONFIG (final model: v4 recipe on all 497 people) ====================="),
    ('MODEL_NAME = "efficientnet_b0"', 'MODEL_NAME = "efficientnet_b3"'),
    ("FOLD       = 0", "FOLD       = -1"),
])
cfg = cfg.replace("# 0..4  (every fold has 1 Moderate person in its test set)",
                  "# -1 = no test fold: every person is used (final model)")
code(cfg)

# ---- setup: results folder ----
code(sub(v4[1], [("/v4_25d_{MODEL_NAME}_fold{FOLD}", "/final_v4_alldata_{MODEL_NAME}")]))

# ---- data: unchanged split code; with FOLD = -1 the test set is empty and the pool is everyone ----
data = sub(v4[2], [
    ('for n, d in [("TRAIN", train_df), ("VALIDATION", val_df), ("TEST", test_df)]:\n    show(n, d)',
     'assert len(test_df) == 0 and pool.subject_id.nunique() == df.subject_id.nunique() == 497, "final model must use all 497 people"\n'
     'print("\\nFinal model: no test set; all", pool.subject_id.nunique(), "people are used")\n'
     'for n, d in [("STAGE A TRAIN", train_df), ("STAGE A VALIDATION (epoch selection only)", val_df), ("STAGE B TRAIN (everyone)", df)]:\n    show(n, d)'),
])
data += r'''

# ---- Stage B: every person, same balanced-sampling rule ----
train_all = df.copy()
train_all["unit"] = train_all.subject_id + "|" + train_all.class_name
n_unit_all = train_all.groupby("label").unit.nunique().reindex(range(4), fill_value=0)
share_all = n_unit_all ** SAMPLING_POWER; share_all = share_all / share_all.sum()
w_all = train_all.label.map(share_all) / train_all.label.map(n_unit_all) / train_all.groupby("unit").path.transform("size")
train_p_all = (w_all / w_all.sum()).values
print("Stage B class share per batch:", {CLASSES[i]: round(float(share_all[i]), 3) for i in range(4)})
'''
code(data)

# ---- pipeline: unchanged, except there is no test set ----
pipe = sub(v4[3], [("val_ds, test_ds = eval_ds(val_df), eval_ds(test_df)", "val_ds = eval_ds(val_df)")])
pipe += r'''

def make_train_ds(d, p, seed):
    """Same sampler, augmentation-free loading and mixup as above, for any training table (used by stage B)."""
    r = np.random.default_rng(seed)
    Q0, Q1, Q2, L = d.path_prev.values, d.path.values, d.path_next.values, d.label.values.astype("int32")
    def gen():
        while True:
            for i in r.choice(len(Q1), size=STEPS_PER_EPOCH * BATCH, p=p):
                yield Q0[i], Q1[i], Q2[i], L[i]
    return (tf.data.Dataset.from_generator(gen, output_signature=(
                tf.TensorSpec((), tf.string), tf.TensorSpec((), tf.string), tf.TensorSpec((), tf.string),
                tf.TensorSpec((), tf.int32)))
            .map(lambda a, b, c, y: (load3(a, b, c), tf.one_hot(y, 4)), num_parallel_calls=tf.data.AUTOTUNE)
            .batch(BATCH, drop_remainder=True).map(mixup, num_parallel_calls=tf.data.AUTOTUNE)
            .prefetch(tf.data.AUTOTUNE))
'''
code(pipe)

# ---- models: unchanged ----
code(v4[4])

# ---- stage A: unchanged training cell, then save model A and record its schedule ----
code("# ============ STAGE A: the exact cross-validated procedure (best epoch picked on validation people) ============\n" + v4[5])
code(r'''
# ============ STAGE A: save model A, sanity score, and the schedule to replay ============
model.save(f"{OUT}/model_stageA_val.keras")
hist.to_csv(f"{OUT}/history_stageA.csv", index=False)
histA = hist.copy()

def replay(phase):
    """Learning rate used in every epoch of a phase, up to and including the epoch whose weights were kept."""
    h = histA[histA.phase == phase].reset_index(drop=True)
    best_i = int(np.argmax(h.val_macro_f1.values))          # MacroF1 keeps the FIRST epoch with the best score
    return [float(v) for v in h.learning_rate.values[: best_i + 1]]
LR_HEAD, LR_FT = replay("head"), replay("finetune")
print("Replay schedule -> head epochs:", len(LR_HEAD), LR_HEAD, "| fine-tune epochs:", len(LR_FT), LR_FT)

from sklearn.metrics import confusion_matrix
def session_probs(m, d, ds):
    pr = m.predict(ds, verbose=0)
    t = d[["session", "label", "source"]].copy(); t[[f"p_{i}" for i in range(4)]] = pr
    return t.groupby("session").agg(label=("label", "first"), source=("source", "first"),
                                    **{f"p_{i}": (f"p_{i}", "mean") for i in range(4)})
sesA = session_probs(model, val_df, val_ds)
yA, pA = sesA.label.values, sesA[[f"p_{i}" for i in range(4)]].values.argmax(1)
val_A = {"visits": int(len(sesA)), "accuracy": float(accuracy_score(yA, pA)),
         "macro_f1_present": float(f1_score(yA, pA, average="macro", labels=VAL_LABELS, zero_division=0)),
         "binary_accuracy": float(accuracy_score(yA > 0, pA > 0)),
         "confusion_matrix": confusion_matrix(yA, pA, labels=range(4)).tolist()}
print("Stage A validation (people held out from A; also used to pick its epoch, so slightly optimistic):", val_A)
''')

# ---- stage B ----
code(r'''
# ============ STAGE B: retrain from scratch on 100% of people, replaying stage A's schedule ============
keras.backend.clear_session()
tf.random.set_seed(SEED + 100); np.random.seed(SEED + 100)
model, base = build_pretrained(MODEL_NAME, WEIGHTS)
train_ds_all = make_train_ds(train_all, train_p_all, SEED + 100)

def fit_replay(lrs, tag, wd=5e-4):
    model.compile(optimizer=keras.optimizers.AdamW(lrs[0], weight_decay=wd),
                  loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05), metrics=["accuracy"])
    t = time.time()
    h = model.fit(train_ds_all, steps_per_epoch=STEPS_PER_EPOCH, epochs=len(lrs), verbose=2,
                  callbacks=[keras.callbacks.LearningRateScheduler(lambda e, lr: lrs[e])])
    print(f"[{tag}] {len(lrs)} epochs in {(time.time()-t)/60:.1f} min")
    return pd.DataFrame(h.history).assign(phase=tag)

hB1 = fit_replay(LR_HEAD, "head")                                         # 1) new head only
base.trainable = True                                                     # 2) same layers as stage A
n_freeze = int(len(base.layers) * (1 - FINETUNE_FRACTION))
for i, l in enumerate(base.layers):
    l.trainable = i >= n_freeze and not isinstance(l, layers.BatchNormalization)
print(f"Fine-tuning {sum(l.trainable for l in base.layers)} of {len(base.layers)} base layers")
hB2 = fit_replay(LR_FT, "finetune")
histB = pd.concat([hB1, hB2], ignore_index=True)
histB.to_csv(f"{OUT}/history_stageB.csv", index=False)
model.save(f"{OUT}/model_final_all.keras")
''')

# ---- checks + summary ----
code(r'''
# ============ CHECKS AND SUMMARY ============
import platform, datetime
# 1) the saved file reloads and gives identical predictions
reloaded = keras.models.load_model(f"{OUT}/model_final_all.keras", compile=False)
xb = next(iter(val_ds))[0][:8]
diff = float(np.abs(model.predict(xb, verbose=0) - reloaded.predict(xb, verbose=0)).max())
assert diff < 1e-4, f"reloaded model differs: {diff}"
# 2) agreement with model A on the validation people (B trained on them, so this is a consistency check, not a test)
sesB = session_probs(model, val_df, val_ds)
agree = float((sesB[[f"p_{i}" for i in range(4)]].values.argmax(1) == pA).mean())
fitB = float(accuracy_score(yA, sesB[[f"p_{i}" for i in range(4)]].values.argmax(1)))

info = {
    "version": "final_v4_alldata", "created_utc": datetime.datetime.utcnow().isoformat(timespec="seconds"),
    "model": MODEL_NAME, "file_for_app": "model_final_all.keras", "fallback": "model_stageA_val.keras",
    "tensorflow": tf.__version__, "keras": keras.__version__, "python": platform.python_version(),
    "classes": CLASSES, "people": int(df.subject_id.nunique()), "visits": int(df.session.nunique()), "images": int(len(df)),
    "preprocessing": {"input": "slices k-2, k, k+2 of one scan as 3 channels (2.5D)", "neighbour": NEIGHBOUR,
                      "head_crop_threshold": 25, "head_crop_margin": [4, 5], "resize_with_pad": [IMG_H, IMG_W],
                      "value_range": "0-255 (EfficientNet normalises internally)"},
    "recipe": {"head_epochs_max": HEAD_EPOCHS, "finetune_epochs_max": FT_EPOCHS, "finetune_lr": FT_LR,
               "steps_per_epoch": STEPS_PER_EPOCH, "batch": BATCH, "mixup_alpha": MIXUP_ALPHA,
               "sampling_power": SAMPLING_POWER, "finetune_fraction": FINETUNE_FRACTION, "label_smoothing": 0.05,
               "weight_decay": 5e-4},
    "stage_b_schedule": {"head_lrs": LR_HEAD, "finetune_lrs": LR_FT},
    "stage_a_validation": val_A, "stage_b_agreement_with_a_on_val_visits": agree,
    "stage_b_accuracy_on_val_visits_seen_in_training": fitB,
    "cross_validated_performance": {"source": "notebook 05 (v4), 5 folds pooled, people never seen in training",
                                    "visits": 720, "people": 497, "accuracy": 0.774, "binary_accuracy": 0.833,
                                    "sensitivity": 0.726, "specificity": 0.890, "macro_f1": 0.622},
}
json.dump(info, open(f"{OUT}/final_info.json", "w"), indent=2)

print("\n================ SUMMARY (copy this to Claude) ================")
print(f"FINAL MODEL {MODEL_NAME} | {info['people']} people, {info['visits']} visits, {info['images']} images | TF {tf.__version__}, Keras {keras.__version__}")
print(f"Stage A: best val macro-F1 {best:.3f} | val visits {val_A['visits']} | acc {val_A['accuracy']:.3f} | binary {val_A['binary_accuracy']:.3f}")
print(f"  confusion {val_A['confusion_matrix']}")
print(f"Replayed schedule: head {len(LR_HEAD)} epochs, fine-tune {len(LR_FT)} epochs | final LR {LR_FT[-1]:.2e}")
print(f"Stage B: trained on everyone | agreement with A on val visits {agree:.3f} | reload check max diff {diff:.2e}")
print(f"Stage B last-epoch training accuracy {histB.accuracy.values[-1]:.3f} (with mixup, so below 100% is expected)")
print("Expected accuracy on new people (cross-validation): 77.4% four-stage, 83.3% dementia vs no dementia")
print("Files:", sorted(os.listdir(OUT)))
print("Saved to:", OUT)
''')

nb = nbf.v4.new_notebook(cells=cells, metadata={"accelerator": "GPU", "colab": {"provenance": []},
                                                "kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, "notebooks/07_final_model_all_data.ipynb")
print("notebook 07 written")
