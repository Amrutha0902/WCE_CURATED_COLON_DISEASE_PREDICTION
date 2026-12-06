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
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    balanced_accuracy_score,
    log_loss
)

tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)
tf.keras.utils.set_random_seed(42)

root = Path(os.environ["WCE_DATASET_ROOT"]).resolve()
dataset = root / "cleaned_v1"
trained = root / "trained_model_v1"
out = root / "evaluation_v1"

if not (not out.exists()):
    raise RuntimeError('Evaluation directory already exists')

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

summary = json.loads(
    (trained / "training_summary.json").read_text()
)

manifest_path = root / "audit/materialized_manifest.csv"
classifier_path = trained / "best_classifier.keras"

if not (sha256(manifest_path) == summary['manifest_sha256']):
    raise RuntimeError("Validation failed: sha256(manifest_path) == summary['manifest_sha256']")
if not (sha256(classifier_path) == summary['classifier_sha256']):
    raise RuntimeError("Validation failed: sha256(classifier_path) == summary['classifier_sha256']")
if not (summary['test_images_processed'] == 0):
    raise RuntimeError("Validation failed: summary['test_images_processed'] == 0")
if not (summary['best_epoch'] == 11):
    raise RuntimeError("Validation failed: summary['best_epoch'] == 11")
if not (summary['preprocessing'] == 'vgg16.preprocess_input'):
    raise RuntimeError("Validation failed: summary['preprocessing'] == 'vgg16.preprocess_input'")
if not (summary['resize_interpolation'] == 'bicubic'):
    raise RuntimeError("Validation failed: summary['resize_interpolation'] == 'bicubic'")

classes = [
    "0_normal",
    "1_ulcerative_colitis",
    "2_polyps",
    "3_esophagitis"
]

class_mapping = {
    label: i for i, label in enumerate(classes)
}

if not (summary['class_mapping'] == class_mapping):
    raise RuntimeError("Validation failed: summary['class_mapping'] == class_mapping")

with open(manifest_path, encoding="utf-8") as f:
    records = list(csv.DictReader(f))

rows = sorted(
    [r for r in records if r["new_split"] == "test"],
    key=lambda r: r["cleaned_path"]
)

development = [
    r for r in records
    if r["new_split"] in {"train", "val"}
]

if not (len(rows) == 791):
    raise RuntimeError('Validation failed: len(rows) == 791')
if not (len(development) == 4484):
    raise RuntimeError('Validation failed: len(development) == 4484')

if not (not {r['Hash'] for r in rows} & {r['Hash'] for r in development}):
    raise RuntimeError("Validation failed: not {r['Hash'] for r in rows} & {r['Hash'] for r in development}")

if not (not {r['group_id'] for r in rows} & {r['group_id'] for r in development}):
    raise RuntimeError("Validation failed: not {r['group_id'] for r in rows} & {r['group_id'] for r in development}")

print("Test partition isolation verified")

backbone = tf.keras.applications.VGG16(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

backbone.trainable = False

classifier = tf.keras.models.load_model(
    classifier_path,
    compile=False
)

if not (classifier.input_shape == (None, 512)):
    raise RuntimeError('Validation failed: classifier.input_shape == (None, 512)')
if not (classifier.output_shape == (None, 4)):
    raise RuntimeError('Validation failed: classifier.output_shape == (None, 4)')

def load_image(row):
    path = (dataset / row["cleaned_path"]).resolve()

    if not (path.is_relative_to(dataset.resolve())):
        raise RuntimeError('Validation failed: path.is_relative_to(dataset.resolve())')
    if not (sha256(path) == row['Hash'].lower()):
        raise RuntimeError("Validation failed: sha256(path) == row['Hash'].lower()")

    with Image.open(path) as img:
        img = img.convert("RGB").resize(
            (224, 224),
            Image.Resampling.BICUBIC
        )

        return np.asarray(img, dtype=np.float32)

all_probabilities = []
start = time.perf_counter()

print("Starting reserved test evaluation...", flush=True)

for i in range(0, len(rows), 4):

    batch = rows[i:i + 4]

    images = np.stack([
        load_image(r) for r in batch
    ])

    images = (
        tf.keras.applications.vgg16
        .preprocess_input(images)
    )

    features = backbone(
        images, training=False
    ).numpy()

    pooled = features.mean(axis=(1, 2))

    probabilities = classifier(
        pooled, training=False
    ).numpy()

    if not (probabilities.shape == (len(batch), 4)):
        raise RuntimeError('Validation failed: probabilities.shape == (len(batch), 4)')
    if not (np.isfinite(probabilities).all()):
        raise RuntimeError('Validation failed: np.isfinite(probabilities).all()')
    if not (np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-05)):
        raise RuntimeError('Validation failed: np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-05)')

    all_probabilities.append(probabilities)

    processed = i + len(batch)

    if processed % 100 == 0 or processed == len(rows):
        print(
            f"Evaluated {processed}/{len(rows)}",
            flush=True
        )

probabilities = np.concatenate(all_probabilities)

y_true = np.array([
    class_mapping[r["Class"]] for r in rows
])

y_pred = probabilities.argmax(axis=1)

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(4)),
    target_names=classes,
    output_dict=True,
    zero_division=0
)

matrix = confusion_matrix(
    y_true, y_pred,
    labels=list(range(4))
)

result = {
    "evaluation_type": "held-out image-level benchmark",
    "test_images": len(rows),
    "correct_predictions": int(
        (y_true == y_pred).sum()
    ),
    "incorrect_predictions": int(
        (y_true != y_pred).sum()
    ),
    "test_accuracy": float(
        accuracy_score(y_true, y_pred)
    ),
    "balanced_accuracy": float(
        balanced_accuracy_score(y_true, y_pred)
    ),
    "macro_f1": float(
        f1_score(y_true, y_pred, average="macro")
    ),
    "weighted_f1": float(
        f1_score(y_true, y_pred, average="weighted")
    ),
    "test_loss": float(
        log_loss(y_true, probabilities, labels=list(range(4)))
    ),
    "validation_accuracy": summary["validation_accuracy"],
    "class_order": classes,
    "confusion_matrix": matrix.tolist(),
    "classification_report": report,
    "manifest_sha256": sha256(manifest_path),
    "classifier_sha256": sha256(classifier_path),
    "patient_level_independence_verified": False,
    "clinical_validation": False,
    "elapsed_minutes": round(
        (time.perf_counter() - start) / 60, 2
    )
}

out.mkdir()

(out / "evaluation_report.json").write_text(
    json.dumps(result, indent=2)
)

with open(out / "predictions.csv",
          "w", newline="", encoding="utf-8") as f:

    writer = csv.writer(f)

    writer.writerow([
        "image_path",
        "actual_class",
        "predicted_class",
        "max_softmax_probability",
        "correct"
    ] + [f"probability_{c}" for c in classes])

    for i, row in enumerate(rows):
        writer.writerow([
            row["cleaned_path"],
            classes[y_true[i]],
            classes[y_pred[i]],
            float(probabilities[i].max()),
            bool(y_true[i] == y_pred[i])
        ] + probabilities[i].tolist())

np.savetxt(
    out / "confusion_matrix.csv",
    matrix,
    delimiter=",",
    fmt="%d"
)

print("\n=== FINAL MODEL EVALUATION ===")
print(json.dumps(result, indent=2))

print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(
    y_true,
    y_pred,
    labels=list(range(4)),
    target_names=classes,
    zero_division=0
))

print("\nEVALUATION COMPLETED")
