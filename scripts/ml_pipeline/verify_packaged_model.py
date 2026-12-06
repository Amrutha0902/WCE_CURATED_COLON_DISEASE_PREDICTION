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
from keras.preprocessing.image import load_img, img_to_array

def accuracy_score(y_true, y_pred):
    return float(
        np.mean(np.asarray(y_true) == np.asarray(y_pred))
    )

def f1_score(y_true, y_pred, average="macro"):
    if not (average == 'macro'):
        raise RuntimeError("Validation failed: average == 'macro'")

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    scores = []

    for label in range(4):
        tp = np.sum((y_true == label) & (y_pred == label))
        fp = np.sum((y_true != label) & (y_pred == label))
        fn = np.sum((y_true == label) & (y_pred != label))

        denominator = 2 * tp + fp + fn

        scores.append(
            float(2 * tp / denominator)
            if denominator else 0.0
        )

    return float(np.mean(scores))


tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)

root = Path(os.environ["WCE_DATASET_ROOT"]).resolve()
repo = Path(__file__).resolve().parents[2]
dataset = root / "cleaned_v1"

model_path = repo / "model_1/WCE_VGG16_v1.keras"

metadata = json.loads(
    (root / "inference_model_v1/model_metadata.json").read_text()
)

evaluation = json.loads(
    (root / "evaluation_v1/evaluation_report.json").read_text()
)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

if not (sha256(model_path) == metadata['model_sha256']):
    raise RuntimeError("Validation failed: sha256(model_path) == metadata['model_sha256']")

manifest_path = root / "audit/materialized_manifest.csv"

if not (sha256(manifest_path) == evaluation['manifest_sha256']):
    raise RuntimeError("Validation failed: sha256(manifest_path) == evaluation['manifest_sha256']")

with manifest_path.open(encoding="utf-8") as f:
    records = list(csv.DictReader(f))

rows = sorted(
    [r for r in records if r["new_split"] == "test"],
    key=lambda r: r["cleaned_path"]
)

with open(
    root / "evaluation_v1/predictions.csv",
    encoding="utf-8"
) as f:
    previous = {
        r["image_path"]: r
        for r in csv.DictReader(f)
    }

if not (len(rows) == len(previous) == 791):
    raise RuntimeError('Validation failed: len(rows) == len(previous) == 791')

classes = evaluation["class_order"]

model = tf.keras.models.load_model(
    model_path,
    compile=False,
    safe_mode=True
)

if not (model.input_shape == (None, 224, 224, 3)):
    raise RuntimeError('Validation failed: model.input_shape == (None, 224, 224, 3)')
if not (model.output_shape == (None, 4)):
    raise RuntimeError('Validation failed: model.output_shape == (None, 4)')

y_true = []
y_pred = []
mismatches = []
max_error = 0.0

start = time.perf_counter()

print("Starting packaged model verification...", flush=True)

for i in range(0, len(rows), 4):

    batch = rows[i:i + 4]
    images = []

    for row in batch:

        path = (dataset / row["cleaned_path"]).resolve()

        if not (path.is_relative_to(dataset.resolve())):
            raise RuntimeError('Validation failed: path.is_relative_to(dataset.resolve())')
        if not (sha256(path) == row['Hash'].lower()):
            raise RuntimeError("Validation failed: sha256(path) == row['Hash'].lower()")

        with load_img(
            path,
            target_size=(224, 224),
            color_mode="rgb",
            interpolation="bicubic"
        ) as img:

            images.append(
                img_to_array(img) / 255.0
            )

    probabilities = model(
        np.stack(images),
        training=False
    ).numpy()

    if not (probabilities.shape == (len(batch), 4)):
        raise RuntimeError('Validation failed: probabilities.shape == (len(batch), 4)')
    if not (np.isfinite(probabilities).all()):
        raise RuntimeError('Validation failed: np.isfinite(probabilities).all()')

    if not (np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-05)):
        raise RuntimeError('Validation failed: np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-05)')

    for row, actual in zip(batch, probabilities):

        reference = previous[row["cleaned_path"]]

        if not (reference['actual_class'] == row['Class']):
            raise RuntimeError("Validation failed: reference['actual_class'] == row['Class']")

        expected = np.array([
            float(reference[f"probability_{c}"])
            for c in classes
        ])

        predicted = int(actual.argmax())

        y_true.append(classes.index(row["Class"]))
        y_pred.append(predicted)

        error = float(
            np.max(np.abs(expected - actual))
        )

        max_error = max(max_error, error)

        if (
            classes[predicted] != reference["predicted_class"]
            or not np.allclose(
                expected, actual,
                atol=1e-4,
                rtol=1e-4
            )
        ):
            mismatches.append({
                "image": row["cleaned_path"],
                "probability_difference": error
            })

    processed = i + len(batch)

    if processed % 100 == 0 or processed == len(rows):
        print(f"Verified {processed}/791", flush=True)

result = {
    "model_sha256": sha256(model_path),
    "images_verified": len(y_true),
    "correct_predictions": int(
        np.sum(np.array(y_true) == np.array(y_pred))
    ),
    "test_accuracy": float(
        accuracy_score(y_true, y_pred)
    ),
    "macro_f1": float(
        f1_score(y_true, y_pred, average="macro")
    ),
    "prediction_parity_mismatches": len(mismatches),
    "maximum_probability_difference": max_error,
    "tensorflow_version": tf.__version__,
    "numpy_version": np.__version__,
    "elapsed_minutes": round(
        (time.perf_counter() - start) / 60, 2
    ),
    "clinical_validation": False,
    "patient_level_independence_verified": False
}

report = root / "audit/packaged_model_verification.json"

report.write_text(json.dumps({
    **result,
    "mismatches": mismatches
}, indent=2))

print("\n=== PACKAGED MODEL VERIFICATION ===")
print(json.dumps(result, indent=2))

if not (not mismatches):
    raise RuntimeError('Prediction parity failed')

if not (np.isclose(result['test_accuracy'], evaluation['test_accuracy'])):
    raise RuntimeError("Validation failed: np.isclose(result['test_accuracy'], evaluation['test_accuracy'])")

if not (np.isclose(result['macro_f1'], evaluation['macro_f1'])):
    raise RuntimeError("Validation failed: np.isclose(result['macro_f1'], evaluation['macro_f1'])")

print("\nFULL TEST-SET PARITY PASSED")
