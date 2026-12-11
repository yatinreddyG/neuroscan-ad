"""Builds notebooks/03_prepare_oasis2.ipynb (CPU runtime is enough).

Phase A: reproduce the Kaggle OASIS-1 slice recipe from the official OASIS-1 raw scans and verify it.
Phase B: stream both OASIS-2 raw archives, cut slices 100-160 of every scan with the verified recipe,
         label each visit by its own CDR, and save zips + manifest to Google Drive.
"""
import nbformat as nbf

labels_csv = open("data/oasis2_labels.csv").read().strip()

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Step 2 — Prepare OASIS-2 slices (CPU runtime is enough, no GPU needed)
**Project:** Alzheimer's Disease Detection and Classification from MRI Brain Scans Using CNN

**What this notebook does**
- **Phase A, recipe check:** streams the start of OASIS-1 disc 1 (the official raw scans), finds how the Kaggle JPGs were cut from them, and verifies the match against your Kaggle images. If the match is not convincing, it **stops**, and nothing is merged.
- **Phase B, OASIS-2:** streams both OASIS-2 raw archives (10 GB + 8 GB). It cuts axial slices 100–160 from every scan of all 150 people / 373 visits, using the verified recipe, and never stores the raw scans. Each visit is labelled with its own CDR score.
- **Output (on your Drive, folder `MAJOR_PROJECT_FINAL/oasis2/`):** `recipe.json`, `recipe_check.png`, `oasis2_part1_slices.zip`, `oasis2_part2_slices.zip`, `oasis2_manifest.csv`.

**How to run:** Runtime → Change runtime type → **CPU** → **Run all** → approve Drive. Keep the tab open. It can take 1–3 hours depending on download speed. If it disconnects, just **Run all** again: finished parts are skipped.

Data: OASIS (Marcus et al. 2007, 2010), used under the OASIS Data Use Agreement.
""")

code(r"""
# ===================== CONFIG =====================
DRIVE_DIR = "/content/drive/MyDrive/MAJOR_PROJECT_FINAL"
OUT_DIR   = f"{DRIVE_DIR}/oasis2"
OASIS1_DISC1 = "https://download.nrg.wustl.edu/data/oasis_cross-sectional_disc1.tar.gz"
OASIS2_PARTS = {"part1": "https://download.nrg.wustl.edu/data/OAS2_RAW_PART1.tar.gz",
                "part2": "https://download.nrg.wustl.edu/data/OAS2_RAW_PART2.tar.gz"}
SLICES = list(range(100, 161))       # same axial range as the Kaggle OASIS-1 set
OUT_H, OUT_W = 248, 496              # same size as the Kaggle images
REF_SUBJECT = "OAS1_0001_MR1"        # its Kaggle images are inside oasis1_package.zip
MIN_CORR = 0.95                      # recipe must reproduce the Kaggle images at least this well
LOCAL_TEST = False                   # internal smoke-test switch, leave False
""")

code(r"""
import os, io, re, json, time, tarfile, zipfile, shutil, tempfile
import numpy as np, pandas as pd, requests
from PIL import Image
try:
    import nibabel as nib
except ImportError:
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "nibabel"], check=True)
    import nibabel as nib

if not LOCAL_TEST:
    from google.colab import drive
    drive.mount("/content/drive")
    # Check that the download links answer before doing anything long
    for name, url in [("OASIS-1 disc1", OASIS1_DISC1)] + list(OASIS2_PARTS.items()):
        r = requests.head(url, allow_redirects=True, timeout=60)
        size = int(r.headers.get("Content-Length", 0)) / 1e9
        print(f"{name:14s} HTTP {r.status_code}  {size:.1f} GB")
        assert r.status_code == 200, f"{name} is not downloadable right now (HTTP {r.status_code}) - tell Claude"
os.makedirs(OUT_DIR, exist_ok=True)

# ---- helpers shared by both phases ----
def stream_members(url):
    # Yields (name, bytes) for every .hdr/.img file in a remote .tar.gz, without saving the archive.
    r = requests.get(url, stream=True, timeout=300); r.raise_for_status()
    r.raw.decode_content = False                      # tarfile does the gunzip itself
    with tarfile.open(fileobj=r.raw, mode="r|gz") as tar:
        for m in tar:
            if m.isfile() and m.name.endswith((".hdr", ".img")):
                yield m.name, tar.extractfile(m).read()

def pairs(member_iter):
    # Groups .hdr + .img of the same scan; yields (stem, volume) as soon as both halves arrived.
    pending = {}
    for name, data in member_iter:
        stem, ext = name[:-4], name[-3:]
        pending.setdefault(stem, {})[ext] = data
        if len(pending[stem]) == 2:
            p = pending.pop(stem)
            d = tempfile.mkdtemp()
            open(f"{d}/v.hdr", "wb").write(p["hdr"]); open(f"{d}/v.img", "wb").write(p["img"])
            vol = np.asarray(nib.load(f"{d}/v.hdr").dataobj, dtype=np.float32).squeeze()
            shutil.rmtree(d)
            yield stem, vol

def cut(vol, k, v):
    idx = vol.shape[v["axis"]] - 1 - k if v["reverse"] else k
    s = np.rot90(np.take(vol, idx, axis=v["axis"]), v["rot"])
    return np.fliplr(s) if v["flip"] else s

def to_uint8(s, vol, mode):
    if mode == "slice_minmax":
        lo, hi = float(s.min()), float(s.max())
    elif mode == "volume_minmax":
        lo, hi = float(vol.min()), float(vol.max())
    else:                                             # volume_percentile
        lo, hi = np.percentile(vol, [0.5, 99.5])
    s = np.clip((s - lo) / max(hi - lo, 1e-6), 0, 1) * 255
    return np.array(Image.fromarray(s.astype(np.uint8)).resize((OUT_W, OUT_H), Image.BILINEAR))

corr = lambda a, b: float(np.corrcoef(np.asarray(a, np.float32).ravel(), np.asarray(b, np.float32).ravel())[0, 1])
print("ready")
""")

code(r"""
# ============ PHASE A: find and verify the Kaggle slicing recipe ============
recipe_path = f"{OUT_DIR}/recipe.json"

refs = {}   # (mpr, slice) -> Kaggle image of REF_SUBJECT
with zipfile.ZipFile(f"{DRIVE_DIR}/oasis1_package.zip") as z:
    for n in z.namelist():
        m = re.search(rf"{REF_SUBJECT}_mpr-(\d+)_(\d+)\.jpg$", n)
        if m:
            refs[(int(m[1]), int(m[2]))] = np.array(Image.open(io.BytesIO(z.read(n))).convert("L"))
print(f"Kaggle reference slices for {REF_SUBJECT}: {len(refs)}")
assert refs, "No reference slices found in oasis1_package.zip"

if os.path.exists(recipe_path):
    recipe = json.load(open(recipe_path)); print("Recipe already verified earlier:", recipe)
else:
    # 1) get the reference subject's raw scans (stop downloading as soon as we have them)
    raw = {}
    for stem, vol in pairs((n, d) for n, d in stream_members(OASIS1_DISC1) if REF_SUBJECT in n):
        mm = re.search(r"mpr-(\d+)", stem)
        print(" found", stem.split("/")[-1], vol.shape)
        if mm and "RAW" in stem:
            raw[int(mm[1])] = vol
        if {k[0] for k in refs} <= set(raw):           # stop once every reference scan is found
            break
    assert raw, "Could not find the raw scans of the reference subject in disc1 - tell Claude"

    # 2) try every orientation on a few slices of one scan
    mpr = sorted(set(raw) & {k[0] for k in refs})[0]
    vol = raw[mpr]
    test_k = [k for (m_, k) in sorted(refs) if m_ == mpr][::4][:5]
    best = []
    for ax in range(3):
        if vol.shape[ax] <= max(SLICES):
            continue
        for rev in (False, True):
            for rot in range(4):
                for flip in (False, True):
                    v = dict(axis=ax, reverse=rev, rot=rot, flip=flip)
                    try:
                        c = np.mean([corr(to_uint8(cut(vol, k, v), vol, "slice_minmax"), refs[(mpr, k)]) for k in test_k])
                    except ValueError:
                        continue
                    best.append((c, v))
    best.sort(key=lambda t: -t[0])
    c0, v0 = best[0]
    print(f"Best orientation: {v0}  mean correlation {c0:.4f}  (next best {best[1][0]:.4f})")

    # 3) choose the brightness scaling that matches best (mean absolute pixel difference)
    scores = {}
    for mode in ["slice_minmax", "volume_minmax", "volume_percentile"]:
        scores[mode] = np.mean([np.abs(to_uint8(cut(vol, k, v0), vol, mode).astype(float) - refs[(mpr, k)]).mean() for k in test_k])
    mode = min(scores, key=scores.get)
    print("Brightness scaling (mean abs diff, lower is better):", {k: round(s, 2) for k, s in scores.items()}, "->", mode)

    # 4) verify on ALL reference slices of ALL available scans
    cs = [corr(to_uint8(cut(raw[m_], k, v0), raw[m_], mode), img) for (m_, k), img in refs.items() if m_ in raw]
    print(f"Verification on {len(cs)} slices: mean corr {np.mean(cs):.4f}, min {np.min(cs):.4f}")

    # 5) JPEG quality that gives similar file sizes to Kaggle's
    ref_bytes = np.mean([len(zipfile.ZipFile(f"{DRIVE_DIR}/oasis1_package.zip").read(n)) for n in
                         [n for n in zipfile.ZipFile(f"{DRIVE_DIR}/oasis1_package.zip").namelist() if REF_SUBJECT in n][:10]])
    sample = Image.fromarray(to_uint8(cut(vol, test_k[0], v0), vol, mode))
    q_best = min(range(60, 101, 5), key=lambda q: abs(len((lambda b: (sample.save(b, "JPEG", quality=q), b.getvalue())[1])(io.BytesIO())) - ref_bytes))
    print(f"JPEG quality {q_best} (Kaggle files average {ref_bytes/1024:.1f} KB)")

    # 6) picture for the log / report
    import matplotlib.pyplot as plt
    ks = test_k[:3]
    fig, ax = plt.subplots(len(ks), 2, figsize=(10, 2.6 * len(ks)))
    for i, k in enumerate(ks):
        ax[i, 0].imshow(refs[(mpr, k)], cmap="gray"); ax[i, 0].set_title(f"Kaggle  mpr-{mpr} slice {k}")
        ax[i, 1].imshow(to_uint8(cut(vol, k, v0), vol, mode), cmap="gray"); ax[i, 1].set_title("Recreated from raw OASIS")
        for a in ax[i]: a.axis("off")
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/recipe_check.png", dpi=80); plt.show()

    recipe = dict(**v0, scaling=mode, jpeg_quality=int(q_best), mean_corr=float(np.mean(cs)), min_corr=float(np.min(cs)),
                  reference=REF_SUBJECT, slices=[SLICES[0], SLICES[-1]], size=[OUT_H, OUT_W])
    assert recipe["mean_corr"] >= MIN_CORR, (f"Recipe match too weak ({recipe['mean_corr']:.3f}). "
                                             "STOP - send this output to Claude; nothing will be merged.")
    json.dump(recipe, open(recipe_path, "w"), indent=2)
    print("Recipe verified and saved ✔", recipe)
""")

code(r"""
# ============ OASIS-2 visit labels (from oasis_longitudinal_demographics.xlsx) ============
LABELS_CSV = '''
""" + labels_csv + r"""
'''
labels = pd.read_csv(io.StringIO(LABELS_CSV.strip()))
CDR_TO_CLASS = {0.0: "Non Demented", 0.5: "Very mild Dementia", 1.0: "Mild Dementia", 2.0: "Moderate Dementia"}
labels["class_name"] = labels.CDR.map(CDR_TO_CLASS)
assert labels.class_name.notna().all()
print(labels.groupby("class_name").agg(visits=("MRI ID", "size"), people=("Subject ID", "nunique")))
LAB = labels.set_index("MRI ID")
""")

code(r"""
# ============ PHASE B: stream OASIS-2, cut slices, save to Drive ============
def process_part(part, url):
    zpath = f"{OUT_DIR}/oasis2_{part}_slices.zip"
    mpath = f"{OUT_DIR}/oasis2_{part}_manifest.csv"
    if os.path.exists(zpath) and os.path.exists(mpath):
        print(f"{part}: already done, skipping"); return pd.read_csv(mpath)
    work = f"/content/oasis2_{part}"; os.makedirs(work, exist_ok=True)
    rows, t0, n_scans, odd = [], time.time(), 0, []
    for stem, vol in pairs(stream_members(url)):
        ses = re.search(r"(OAS2_\d{4}_MR\d+)", stem); mpr = re.search(r"mpr-(\d+)", stem)
        if not ses or not mpr or "RAW" not in stem.upper():
            continue
        ses, mpr = ses[1], int(mpr[1])
        if ses not in LAB.index:
            odd.append(ses); continue
        if vol.shape[recipe["axis"]] <= max(SLICES):
            odd.append(f"{ses} shape {vol.shape}"); continue
        lab = LAB.loc[ses]
        for k in SLICES:
            img = to_uint8(cut(vol, k, recipe), vol, recipe["scaling"])
            fn = f"{ses}_mpr-{mpr}_{k}.jpg"
            Image.fromarray(img).save(f"{work}/{fn}", "JPEG", quality=recipe["jpeg_quality"])
            rows.append(dict(file=fn, subject_id=lab["Subject ID"], session=ses, visit=int(lab.Visit),
                             cdr=float(lab.CDR), class_name=lab.class_name, mpr=mpr, slice=k,
                             shape="x".join(map(str, vol.shape))))
        n_scans += 1
        if n_scans % 25 == 0:
            print(f"  {part}: {n_scans} scans, {len(rows)} slices, {(time.time()-t0)/60:.1f} min", flush=True)
    man = pd.DataFrame(rows)
    print(f"{part}: {n_scans} scans from {man.session.nunique()} visits / {man.subject_id.nunique()} people "
          f"in {(time.time()-t0)/60:.1f} min. Skipped: {odd[:10]}")
    with zipfile.ZipFile(zpath + ".tmp", "w", zipfile.ZIP_STORED) as z:     # write zip, then rename (safe on disconnect)
        for r in man.itertuples():
            z.write(f"{work}/{r.file}", f"oasis2/{r.class_name.replace(' ', '_')}/{r.file}")
    os.replace(zpath + ".tmp", zpath)
    man.to_csv(mpath, index=False)
    shutil.rmtree(work)
    return man

mans = [process_part(p, u) for p, u in OASIS2_PARTS.items()]
manifest = pd.concat(mans, ignore_index=True)
manifest.to_csv(f"{OUT_DIR}/oasis2_manifest.csv", index=False)
""")

code(r"""
# ============ SUMMARY (copy this to Claude) ============
print("================ SUMMARY (copy this to Claude) ================")
print("Recipe:", {k: recipe[k] for k in ["axis", "reverse", "rot", "flip", "scaling", "jpeg_quality"]},
      f"| match mean {recipe['mean_corr']:.4f} min {recipe['min_corr']:.4f}")
print(f"OASIS-2 slices: {len(manifest)} | visits {manifest.session.nunique()}/373 | people {manifest.subject_id.nunique()}/150")
print("Scan shapes:", manifest.drop_duplicates(['session', 'mpr'])['shape'].value_counts().to_dict())
s = manifest.drop_duplicates("session")
print("Visits per class :", s.class_name.value_counts().to_dict())
print("People by worst CDR:", manifest.groupby("subject_id").cdr.max().map(CDR_TO_CLASS).value_counts().to_dict())
missing = sorted(set(LAB.index) - set(manifest.session))
print("Visits missing:", len(missing), missing[:10])
print("Saved in:", OUT_DIR, os.listdir(OUT_DIR))
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"colab": {"provenance": []},
                                                "kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, "notebooks/03_prepare_oasis2.ipynb")
print("notebook 03 written")
