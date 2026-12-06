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

tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)
tf.keras.utils.set_random_seed(42)
tf.config.experimental.enable_op_determinism()

root = Path(os.environ["WCE_DATASET_ROOT"]).resolve()
features = root / "features_v1"
out = root / "trained_model_v1"

if not (not out.exists()):
    raise RuntimeError('Output directory already exists')

summary = json.loads(
    (features / "feature_extraction_summary.json").read_text()
)

if not (summary['test_images_processed'] == 0):
    raise RuntimeError("Validation failed: summary['test_images_processed'] == 0")
if not (summary['backbone_frozen'] is True):
    raise RuntimeError("Validation failed: summary['backbone_frozen'] is True")
if not (summary['preprocessing'] == 'vgg16.preprocess_input'):
    raise RuntimeError("Validation failed: summary['preprocessing'] == 'vgg16.preprocess_input'")

class_mapping = {
    "0_normal": 0,
    "1_ulcerative_colitis": 1,
    "2_polyps": 2,
    "3_esophagitis": 3
}

if not (summary['class_mapping'] == class_mapping):
    raise RuntimeError("Validation failed: summary['class_mapping'] == class_mapping")

with open(root / "audit/materialized_manifest.csv",
          encoding="utf-8") as f:
    manifest = list(csv.DictReader(f))

def load_split(split, expected):

    x = np.load(
        features / f"{split}_features.npy",
        mmap_mode="r",
        allow_pickle=False
    )

    y = np.load(
        features / f"{split}_labels.npy",
        allow_pickle=False
    )

    with open(features / f"{split}_manifest.csv",
              encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    expected_rows = sorted(
        [r for r in manifest if r["new_split"] == split],
        key=lambda r: r["cleaned_path"]
    )

    if not (rows == expected_rows):
        raise RuntimeError('Validation failed: rows == expected_rows')
    if not (x.shape == (expected, 7, 7, 512)):
        raise RuntimeError('Validation failed: x.shape == (expected, 7, 7, 512)')
    if not (x.dtype == np.float32):
        raise RuntimeError('Validation failed: x.dtype == np.float32')
    if not (y.shape == (expected,)):
        raise RuntimeError('Validation failed: y.shape == (expected,)')
    if not (len(rows) == expected):
        raise RuntimeError('Validation failed: len(rows) == expected')

    expected_labels = np.array([
        class_mapping[r["Class"]] for r in rows
    ])

    if not (np.array_equal(y, expected_labels)):
        raise RuntimeError('Validation failed: np.array_equal(y, expected_labels)')

    pooled = np.empty(
        (expected, 512),
        dtype=np.float32
    )

    for i in range(0, expected, 32):

        batch = x[i:i + 32]

        if not (np.isfinite(batch).all()):
            raise RuntimeError('Validation failed: np.isfinite(batch).all()')

        pooled[i:i + len(batch)] = batch.mean(
            axis=(1, 2)
        )

    print(
        f"{split}: {pooled.shape}, "
        f"labels: {y.shape}",
        flush=True
    )

    return pooled, y

print("Validating cached features...", flush=True)

x_train, y_train = load_split("train", 3693)
x_val, y_val = load_split("val", 791)

out.mkdir()

model = tf.keras.Sequential([
    tf.keras.Input(shape=(512,)),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(4, activation="softmax")
], name="wce_vgg16_classifier")

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(out / "best_classifier.keras"),
        monitor="val_loss",
        save_best_only=True
    ),
    tf.keras.callbacks.CSVLogger(
        str(out / "training_history.csv")
    )
]

start = time.perf_counter()

history = model.fit(
    x_train,
    y_train,
    validation_data=(x_val, y_val),
    epochs=30,
    batch_size=32,
    shuffle=True,
    callbacks=callbacks,
    verbose=2
)

best = tf.keras.models.load_model(
    out / "best_classifier.keras"
)

train_metrics = best.evaluate(
    x_train, y_train,
    verbose=0,
    return_dict=True
)

val_metrics = best.evaluate(
    x_val, y_val,
    verbose=0,
    return_dict=True
)

result = {
    "architecture": "Frozen VGG16 + GAP + Dense classifier",
    "random_seed": 42,
    "training_images": len(y_train),
    "validation_images": len(y_val),
    "test_images_processed": 0,
    "epochs_completed": len(history.history["loss"]),
    "best_epoch": int(
        np.argmin(history.history["val_loss"]) + 1
    ),
    "training_accuracy": float(train_metrics["accuracy"]),
    "training_loss": float(train_metrics["loss"]),
    "validation_accuracy": float(val_metrics["accuracy"]),
    "validation_loss": float(val_metrics["loss"]),
    "elapsed_seconds": round(
        time.perf_counter() - start, 2
    ),
    "manifest_sha256": hashlib.sha256(
        (root / "audit/materialized_manifest.csv").read_bytes()
    ).hexdigest(),
    "classifier_sha256": hashlib.sha256(
        (out / "best_classifier.keras").read_bytes()
    ).hexdigest(),
    "class_mapping": class_mapping,
    "preprocessing": summary["preprocessing"],
    "resize_interpolation": summary["resize_interpolation"]
}

(out / "training_summary.json").write_text(
    json.dumps(result, indent=2)
)

print("\n=== CLASSIFIER TRAINING RESULTS ===")
print(json.dumps(result, indent=2))
print("\nCLASSIFIER TRAINING COMPLETED")
