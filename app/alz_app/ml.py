"""Prediction pipeline: identical preprocessing to training (notebook 05, v4), 2.5D input,
multi-slice averaging, Grad-CAM, and a simple check that an upload looks like a brain MRI slice."""
import json
import re
import threading
from pathlib import Path

import cv2
import numpy as np

IMG_H, IMG_W = 224, 352       # training input size (keeps the 1:2 shape of the 248x496 slices)
NEIGHBOUR = 2                 # training used slices k-2, k, k+2 as the three channels
BG_THRESHOLD = 25             # pixels brighter than this count as head (same as training)

_tf = None


def tf_():
    """Import TensorFlow only when needed (keeps app start-up and tests fast)."""
    global _tf
    if _tf is None:
        import tensorflow as tf
        _tf = tf
    return _tf


# ------------------------------------------------------------------ upload checks
def read_gray(data: bytes):
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("The file is not a readable image.")
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    color = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return gray, color


def looks_like_mri(gray, color):
    """Heuristic screen for obviously wrong uploads (photos, documents). Returns (ok, reason)."""
    h, w = gray.shape
    if min(h, w) < 64:
        return False, "Image is too small (minimum 64 x 64 pixels)."
    b, g, r = [c.astype(np.int16) for c in cv2.split(color)]
    colourfulness = float(np.mean(np.abs(r - g)) + np.mean(np.abs(g - b)))
    if colourfulness > 20:
        return False, "Image is in colour; MRI slices are greyscale."
    dark = float(np.mean(gray < BG_THRESHOLD))
    if dark > 0.97:
        return False, "Image is almost completely black."
    edge = max(2, min(h, w) // 100)
    border = np.concatenate([gray[:edge].ravel(), gray[-edge:].ravel(), gray[:, :edge].ravel(), gray[:, -edge:].ravel()])
    if dark < 0.08 or float(np.mean(border < BG_THRESHOLD)) < 0.5:
        return False, "No dark background around the edges; an MRI slice shows the head on a black background."
    # the head should be one central blob, not many separate shapes (text, windows, photos)
    mask = cv2.morphologyEx((gray > BG_THRESHOLD).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return False, "No head region found."
    areas = stats[1:, cv2.CC_STAT_AREA]
    i = int(areas.argmax())
    share, frac = areas[i] / areas.sum(), areas[i] / float(h * w)
    cx, cy = cents[1 + i][0] / w, cents[1 + i][1] / h
    if share < 0.85 or not 0.08 <= frac <= 0.92 or not (0.25 <= cx <= 0.75 and 0.25 <= cy <= 0.75):
        return False, "The image does not look like a single axial brain slice centred on a black background."
    return True, ""


# ------------------------------------------------------------------ preprocessing (same as training)
def head_box(gray):
    mask = gray > BG_THRESHOLD
    rows, cols = np.where(mask.any(axis=1))[0], np.where(mask.any(axis=0))[0]
    if rows.size <= 10:
        return 0, gray.shape[0], 0, gray.shape[1]
    h, w = gray.shape
    return (max(int(rows[0]) - 4, 0), min(int(rows[-1]) + 5, h),
            max(int(cols[0]) - 4, 0), min(int(cols[-1]) + 5, w))


# Head shape in the training slices (OASIS-1 and OASIS-2, 248 x 496 images): height / width of the head
# box is 0.51-0.69, nose pointing right (or left after a flip). Usual hospital images show the nose up.
TRAIN_HW_LOW, TRAIN_HW_HIGH, TRAIN_HW_TARGET = 0.50, 0.72, 0.60


def head_ratio(gray):
    r0, r1, c0, c1 = head_box(gray)
    return (r1 - r0) / max(c1 - c0, 1)


def standardise_orientation(grays):
    """Auto-rotate: put every slice of one upload into the training view.
    1. Head taller than wide -> the nose points up (or down): turn 90 degrees clockwise so it points
       right (a nose-down image ends up pointing left, which the flip augmentation covered).
    2. Head shape outside the training range -> stretch the width so height / width is 0.60, like the
       training slices. OASIS slices are inside the range and are left exactly as they are.
    The decision uses the median over the upload, so all slices of a scan are treated the same way."""
    ratio = float(np.median([head_ratio(g) for g in grays]))
    rotated = ratio > 1.0
    if rotated:
        grays = [cv2.rotate(g, cv2.ROTATE_90_CLOCKWISE) for g in grays]
        ratio = 1.0 / ratio
    resized = not (TRAIN_HW_LOW <= ratio <= TRAIN_HW_HIGH)
    if resized:
        fx = ratio / TRAIN_HW_TARGET
        grays = [cv2.resize(g, None, fx=fx, fy=1.0, interpolation=cv2.INTER_AREA if fx < 1 else cv2.INTER_LINEAR)
                 for g in grays]
    return grays, {"rotated": rotated, "resized": resized}


def make_input(prev, centre, nxt):
    """3 greyscale slices -> float32 (224, 352, 3) in 0..255, cropped with the centre slice's head box."""
    tf = tf_()
    shape = centre.shape
    prev = cv2.resize(prev, (shape[1], shape[0])) if prev.shape != shape else prev
    nxt = cv2.resize(nxt, (shape[1], shape[0])) if nxt.shape != shape else nxt
    r0, r1, c0, c1 = head_box(centre)
    stack = np.stack([prev, centre, nxt], axis=-1)[r0:r1, c0:c1].astype(np.float32)
    return tf.image.resize_with_pad(stack, IMG_H, IMG_W).numpy()


def slice_number(name):
    m = re.findall(r"(\d+)", Path(name).stem)
    return int(m[-1]) if m else None


def build_triplets(names, grays):
    """Order uploaded slices and pick neighbours like training did (k-2, k, k+2 when available)."""
    nums = [slice_number(n) for n in names]
    if all(n is not None for n in nums) and len(set(nums)) == len(nums):
        order = sorted(range(len(names)), key=lambda i: nums[i])
        by_num = {nums[i]: i for i in order}
        def nb(i, step):
            for d in (NEIGHBOUR, 1):
                j = by_num.get(nums[i] + step * d)
                if j is not None:
                    return j
            return i
    else:
        order = sorted(range(len(names)), key=lambda i: names[i])
        pos = {i: p for p, i in enumerate(order)}
        def nb(i, step):
            p = pos[i] + step
            return order[p] if 0 <= p < len(order) else i
    return [(nb(i, -1), i, nb(i, +1)) for i in order]


# ------------------------------------------------------------------ model + Grad-CAM
class Predictor:
    def __init__(self, model_path, info_path=None):
        self.model_path, self.info_path = Path(model_path), Path(info_path) if info_path else None
        self.model = None
        self._lock = threading.Lock()
        self.info = {}

    @property
    def available(self):
        return self.model_path.exists()

    def load(self):
        with self._lock:
            if self.model is None:
                tf = tf_()
                import keras
                if not self.model_path.exists():
                    raise FileNotFoundError(f"Model file not found: {self.model_path}")
                self.model = keras.models.load_model(self.model_path, compile=False)
                if self.info_path and self.info_path.exists():
                    self.info = json.loads(self.info_path.read_text())
                self._prepare_gradcam()
        return self.model

    def warmup(self):
        """Load and compile once in the background so the first real upload is fast."""
        try:
            if self.available:
                x = np.zeros((1, IMG_H, IMG_W, 3), np.float32)
                self.predict(x)
                self.gradcam(x[0], 0)
        except Exception as e:                                # never crash the app because of warm-up
            print("model warm-up failed:", e)

    @property
    def version(self):
        return self.info.get("version", self.model_path.name)

    def _prepare_gradcam(self):
        import keras
        m = self.model
        nested = [l for l in m.layers if isinstance(l, keras.Model) and len(l.layers) > 20]
        if nested:                                            # pretrained backbone (EfficientNet / ConvNeXt)
            self.base = max(nested, key=lambda l: len(l.layers))
            idx = m.layers.index(self.base)
            self.head = m.layers[idx + 1:]
            self.flat_grad_model = None
        else:                                                 # custom CNN: last Conv2D layer
            conv = [l for l in m.layers if isinstance(l, keras.layers.Conv2D)][-1]
            self.base, self.head = None, []
            self.flat_grad_model = keras.Model(m.inputs, [conv.output, m.output])

    def predict(self, batch):
        self.load()
        tf = tf_()
        if getattr(self, "_pred_fn", None) is None:
            self._pred_fn = tf.function(lambda xb: self.model(xb, training=False), input_signature=[
                tf.TensorSpec((None, IMG_H, IMG_W, 3), tf.float32)])
        x = np.asarray(batch, np.float32)
        out = [self._pred_fn(tf.convert_to_tensor(x[i:i + 8])) for i in range(0, len(x), 8)]
        return np.concatenate([np.asarray(o, np.float64) for o in out])

    def gradcam(self, x, class_index):
        """x: (224, 352, 3). Returns heat map (224, 352) in 0..1."""
        tf = tf_()
        self.load()
        if getattr(self, "_cam_fn", None) is None:
            def cam_fn(xb, class_index):
                with tf.GradientTape() as tape:
                    if self.base is not None:
                        feat = self.base(xb, training=False)
                        tape.watch(feat)
                        h = feat
                        for layer in self.head:
                            h = layer(h, training=False)
                        preds = h
                    else:
                        feat, preds = self.flat_grad_model(xb, training=False)
                    score = tf.cast(tf.gather(preds, class_index, axis=1), tf.float32)
                grads = tf.cast(tape.gradient(score, feat), tf.float32)
                feat = tf.cast(feat, tf.float32)
                weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
                return tf.nn.relu(tf.reduce_sum(weights * feat, axis=-1))[0]
            self._cam_fn = tf.function(cam_fn, input_signature=[
                tf.TensorSpec((1, IMG_H, IMG_W, 3), tf.float32), tf.TensorSpec((), tf.int32)])
        cam = self._cam_fn(tf.convert_to_tensor(x[None].astype(np.float32)), tf.constant(int(class_index))).numpy()
        cam = cv2.resize(cam, (IMG_W, IMG_H))
        return cam / (cam.max() + 1e-8)


def overlay_png(x, cam, alpha=0.40):
    """Centre slice of x with a Grad-CAM colour map on top -> PNG bytes."""
    base = np.clip(x[..., 1], 0, 255).astype(np.uint8)
    base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat[x[..., 1] <= 1] = 0                                   # keep the padding black
    out = cv2.addWeighted(base, 1.0, heat, alpha, 0)
    return cv2.imencode(".png", out)[1].tobytes()


VIEW_MAX = 12          # slices shown in the slice-by-slice viewer


def analyse(predictor, files, review_confidence=0.60):
    """files: list of (filename, bytes). Validates, predicts every slice (2.5D), averages,
    and returns a dict with probabilities, Grad-CAM overlay and the representative slice."""
    names, grays = [], []
    for name, data in files:
        gray, color = read_gray(data)
        ok, why = looks_like_mri(gray, color)
        if not ok:
            raise ValueError(f"{name}: {why}")
        names.append(name)
        grays.append(gray)
    grays, view = standardise_orientation(grays)
    triplets = build_triplets(names, grays)
    inputs = np.stack([make_input(grays[a], grays[b], grays[c]) for a, b, c in triplets])
    probs_each = predictor.predict(inputs)
    probs = probs_each.mean(axis=0)
    probs = probs / probs.sum()
    pred = int(np.argmax(probs))
    top2 = np.sort(probs)[-2:]
    confidence = float(probs[pred])
    needs_review = confidence < review_confidence or (top2[1] - top2[0]) < 0.15
    mid = len(triplets) // 2                                   # representative slice = middle of the stack
    x_mid = inputs[mid]
    cam = predictor.gradcam(x_mid, pred)
    rep_name = names[triplets[mid][1]]
    # the slice exactly as the network saw it (head-cropped, padded) so it lines up with the Grad-CAM image
    rep_png = cv2.imencode(".png", np.clip(x_mid[..., 1], 0, 255).astype(np.uint8))[1].tobytes()
    # slice-by-slice view: each slice with its own vote and its own heat map (at most VIEW_MAX slices,
    # evenly spread over the stack, always including the middle one shown by default)
    view_idx = sorted(set(np.linspace(0, len(triplets) - 1, min(len(triplets), VIEW_MAX)).round().astype(int)))
    if mid not in view_idx:                                    # swap the nearest one for the middle slice
        view_idx[int(np.argmin([abs(i - mid) for i in view_idx]))] = mid
    slices = []
    for t in (int(i) for i in view_idx):
        own = int(np.argmax(probs_each[t]))
        cam_t = cam if (t == mid and own == pred) else predictor.gradcam(inputs[t], own)
        name = names[triplets[t][1]]
        slices.append({"name": name, "number": slice_number(name), "probs": [float(v) for v in probs_each[t]],
                       "pred": own, "is_default": bool(t == mid),
                       "slice_png": cv2.imencode(".png", np.clip(inputs[t][..., 1], 0, 255).astype(np.uint8))[1].tobytes(),
                       "cam_png": overlay_png(inputs[t], cam_t)})
    return {
        "probs": [float(p) for p in probs],
        "pred_index": pred,
        "confidence": confidence,
        "needs_review": bool(needs_review),
        "n_slices": len(files),
        "mode": "multi-slice (2.5D)" if len(files) >= 3 else "single slice",
        "per_slice": [[float(v) for v in p] for p in probs_each],
        "representative_name": rep_name,
        "representative_png": rep_png,
        "overlay_png": overlay_png(x_mid, cam),
        "slices": slices,
        "rotated": view["rotated"],
        "resized": view["resized"],
    }
