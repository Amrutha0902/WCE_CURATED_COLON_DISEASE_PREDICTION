import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import csv
import json
import time
import hashlib
import numpy as np
import tensorflow as tf
from pathlib import Path
from PIL import Image

tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)
tf.keras.utils.set_random_seed(42)

root = Path(os.environ["WCE_DATASET_ROOT"]).resolve()
dataset = root / "cleaned_v1"
out = root / "features_v1"

if out.exists():
    raise RuntimeError(
        "Feature directory already exists. Inspect before rerunning."
    )

out.mkdir()

classes = [
    "0_normal",
    "1_ulcerative_colitis",
    "2_polyps",
    "3_esophagitis"
]

class_index = {
    label: i for i, label in enumerate(classes)
}

with open(root / "audit/materialized_manifest.csv",
          encoding="utf-8") as f:
    records = list(csv.DictReader(f))

if not (len(records) == 5275):
    raise RuntimeError('Validation failed: len(records) == 5275')

model = tf.keras.applications.VGG16(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

model.trainable = False

batch_size = 4
summary = {}
overall_start = time.perf_counter()

def load_image(row):
    path = dataset / row["cleaned_path"]

    if not (path.resolve().is_relative_to(dataset.resolve())):
        raise RuntimeError('Validation failed: path.resolve().is_relative_to(dataset.resolve())')

    actual = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    if not (actual == row['Hash'].lower()):
        raise RuntimeError("Validation failed: actual == row['Hash'].lower()")

    with Image.open(path) as img:
        img = img.convert("RGB").resize(
            (224, 224),
            Image.Resampling.BICUBIC
        )
        return np.asarray(img, dtype=np.float32)

for split, expected in [
    ("train", 3693),
    ("val", 791)
]:

    rows = sorted(
        [r for r in records if r["new_split"] == split],
        key=lambda r: r["cleaned_path"]
    )

    if not (len(rows) == expected):
        raise RuntimeError('Validation failed: len(rows) == expected')

    features = np.lib.format.open_memmap(
        out / f"{split}_features.npy",
        mode="w+",
        dtype=np.float32,
        shape=(len(rows), 7, 7, 512)
    )

    labels = np.array([
        class_index[r["Class"]] for r in rows
    ], dtype=np.int32)

    np.save(out / f"{split}_labels.npy", labels)

    start = time.perf_counter()

    print(f"\nExtracting {split} features...", flush=True)

    for i in range(0, len(rows), batch_size):

        batch_rows = rows[i:i + batch_size]

        images = np.stack([
            load_image(r) for r in batch_rows
        ])

        images = (
            tf.keras.applications.vgg16
            .preprocess_input(images)
        )

        batch_features = model(
            images, training=False
        ).numpy()

        if not (np.isfinite(batch_features).all()):
            raise RuntimeError('Validation failed: np.isfinite(batch_features).all()')

        features[i:i + len(batch_rows)] = batch_features

        processed = i + len(batch_rows)

        if processed % 100 == 0 or processed == len(rows):
            features.flush()
            print(
                f"{split}: {processed}/{len(rows)}",
                flush=True
            )

    features.flush()

    with open(out / f"{split}_manifest.csv",
              "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    elapsed = time.perf_counter() - start

    summary[split] = {
        "images": len(rows),
        "feature_shape": list(features.shape),
        "label_shape": list(labels.shape),
        "elapsed_minutes": round(elapsed / 60, 2),
        "finite_features": True,
        "source_hashes_verified": True
    }

    del features

result = {
    "architecture": "VGG16",
    "weights": "imagenet",
    "backbone_frozen": True,
    "preprocessing": "vgg16.preprocess_input",
    "resize_interpolation": "bicubic",
    "class_mapping": class_index,
    "random_seed": 42,
    "batch_size": batch_size,
    "splits": summary,
    "test_images_processed": 0,
    "total_elapsed_minutes": round(
        (time.perf_counter() - overall_start) / 60, 2
    )
}

(out / "feature_extraction_summary.json").write_text(
    json.dumps(result, indent=2)
)

print("\n=== FEATURE EXTRACTION RESULTS ===")
print(json.dumps(result, indent=2))
print("\nFEATURE EXTRACTION COMPLETED")
