import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import time
import tensorflow as tf
import numpy as np
from pathlib import Path
from PIL import Image

tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)
tf.keras.utils.set_random_seed(42)

root = (Path(os.environ["WCE_DATASET_ROOT"]).resolve() / "cleaned_v1/train")

print("Loading pretrained VGG16...", flush=True)

model = tf.keras.applications.VGG16(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

model.trainable = False

print("VGG16 loaded successfully")
print("Model parameters:", model.count_params())
print("Feature output shape:", model.output_shape)

paths = sorted(
    p for p in root.rglob("*")
    if p.is_file()
    and p.suffix.lower() in {
        ".jpg", ".jpeg", ".png", ".bmp"
    }
)[:32]

if not (len(paths) == 32):
    raise RuntimeError('Validation failed: len(paths) == 32')

def load_batch(paths):
    images = []

    for path in paths:
        with Image.open(path) as img:
            img = img.convert("RGB").resize(
                (224, 224)
            )
            images.append(
                np.asarray(img, dtype=np.float32)
            )

    return tf.keras.applications.vgg16.preprocess_input(
        np.stack(images)
    )

batch_size = 4

print("Warming up model...", flush=True)

model(
    load_batch(paths[:batch_size]),
    training=False
).numpy()

print("Starting CPU benchmark...", flush=True)

start = time.perf_counter()

for i in range(0, len(paths), batch_size):
    batch = load_batch(paths[i:i + batch_size])
    features = model(batch, training=False).numpy()

    if not (np.isfinite(features).all()):
        raise RuntimeError('Validation failed: np.isfinite(features).all()')

    print(
        f"Processed {min(i + batch_size, 32)}/32",
        flush=True
    )

elapsed = time.perf_counter() - start
rate = len(paths) / elapsed

print("\n=== VGG16 BENCHMARK RESULTS ===")
print(f"Images processed: {len(paths)}")
print(f"Elapsed seconds: {elapsed:.2f}")
print(f"Images per second: {rate:.2f}")
print(f"Feature shape: {features.shape}")
print(f"Estimated train+val extraction: "
      f"{4484 / rate / 60:.2f} minutes")
print("\nBENCHMARK COMPLETED")
