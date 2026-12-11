"""Stand-in model: SAME architecture as training notebook 05 but RANDOM weights. Software testing only.
Usage: python tools/make_standin_model.py model/standin_random_weights.keras"""
import sys, keras
from keras import layers
keras.mixed_precision.set_global_policy("mixed_float16")
IMG_H, IMG_W = 224, 352
aug = keras.Sequential([layers.RandomFlip("horizontal"), layers.RandomRotation(0.06), layers.RandomZoom(0.12),
                        layers.RandomTranslation(0.06, 0.06), layers.RandomContrast(0.2),
                        layers.RandomBrightness(0.15, value_range=(0, 255))], name="augmentation")
base = keras.applications.EfficientNetB3(include_top=False, weights=None, input_shape=(IMG_H, IMG_W, 3))
inp = keras.Input((IMG_H, IMG_W, 3))
x = aug(inp); x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x); x = layers.Dropout(0.4)(x)
out = layers.Dense(4, activation="softmax", dtype="float32", name="predictions")(x)
m = keras.Model(inp, out, name="efficientnet_b3")
m.save(sys.argv[1]); print("saved", m.count_params())
