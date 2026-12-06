import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import csv
import json
import hashlib
import numpy as np
import tensorflow as tf
from pathlib import Path
from PIL import Image

tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)
tf.keras.utils.set_random_seed(42)

root = Path(os.environ["WCE_DATASET_ROOT"]).resolve()
trained = root / "trained_model_v1"
features = root / "features_v1"
dataset = root / "cleaned_v1"
out = root / "inference_model_v1"

if not (not out.exists()):
    raise RuntimeError('Output directory already exists')

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

summary = json.loads(
    (trained / "training_summary.json").read_text()
)

evaluation = json.loads(
    (root / "evaluation_v1/evaluation_report.json").read_text()
)

classifier_path = trained / "best_classifier.keras"

if not (sha256(classifier_path) == summary['classifier_sha256']):
    raise RuntimeError("Validation failed: sha256(classifier_path) == summary['classifier_sha256']")
if not (sha256(classifier_path) == evaluation['classifier_sha256']):
    raise RuntimeError("Validation failed: sha256(classifier_path) == evaluation['classifier_sha256']")

manifest_path = root / "audit/materialized_manifest.csv"

if not (sha256(manifest_path) == summary['manifest_sha256']):
    raise RuntimeError("Validation failed: sha256(manifest_path) == summary['manifest_sha256']")
if not (sha256(manifest_path) == evaluation['manifest_sha256']):
    raise RuntimeError("Validation failed: sha256(manifest_path) == evaluation['manifest_sha256']")

classifier = tf.keras.models.load_model(
    classifier_path,
    compile=False
)

classifier.trainable = False

backbone = tf.keras.applications.VGG16(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

backbone.trainable = False

inputs = tf.keras.Input(
    shape=(224, 224, 3),
    dtype="float32",
    name="normalized_rgb_image"
)

# Convert normalized RGB into VGG16 BGR preprocessing.
# A fixed 1x1 convolution avoids custom Lambda layers.

preprocessing = tf.keras.layers.Conv2D(
    filters=3,
    kernel_size=1,
    use_bias=True,
    trainable=False,
    name="vgg16_preprocessing"
)

x = preprocessing(inputs)

kernel = np.zeros(
    (1, 1, 3, 3),
    dtype=np.float32
)

kernel[0, 0, 2, 0] = 255.0
kernel[0, 0, 1, 1] = 255.0
kernel[0, 0, 0, 2] = 255.0

bias = np.array(
    [-103.939, -116.779, -123.68],
    dtype=np.float32
)

preprocessing.set_weights([kernel, bias])

x = backbone(x, training=False)

x = tf.keras.layers.GlobalAveragePooling2D(
    name="global_average_pooling"
)(x)

outputs = classifier(x, training=False)

model = tf.keras.Model(
    inputs,
    outputs,
    name="wce_vgg16_inference_v1"
)

model.trainable = False

if not (model.input_shape == (None, 224, 224, 3)):
    raise RuntimeError('Validation failed: model.input_shape == (None, 224, 224, 3)')
if not (model.output_shape == (None, 4)):
    raise RuntimeError('Validation failed: model.output_shape == (None, 4)')

model.summary()

print("\n=== PREPROCESSING PARITY TEST ===")

rng = np.random.default_rng(42)

sample = rng.random(
    (2, 224, 224, 3),
    dtype=np.float32
)

expected = (
    tf.keras.applications.vgg16
    .preprocess_input(sample.copy() * 255.0)
)

actual = preprocessing(sample).numpy()

preprocessing_error = float(
    np.max(np.abs(expected - actual))
)

if not (np.allclose(expected, actual, atol=0.0001, rtol=1e-05)):
    raise RuntimeError('Validation failed: np.allclose(expected, actual, atol=0.0001, rtol=1e-05)')

print("Preprocessing maximum error:", preprocessing_error)
print("PREPROCESSING PARITY PASSED")

print("\n=== VALIDATION PREDICTION PARITY ===")

with open(features / "val_manifest.csv",
          encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

with open(manifest_path, encoding="utf-8") as f:
    expected_rows = sorted(
        [r for r in csv.DictReader(f)
         if r["new_split"] == "val"],
        key=lambda r: r["cleaned_path"]
    )

if not (rows == expected_rows):
    raise RuntimeError('Validation failed: rows == expected_rows')

cached = np.load(
    features / "val_features.npy",
    mmap_mode="r",
    allow_pickle=False
)

if not (cached.shape == (791, 7, 7, 512)):
    raise RuntimeError('Validation failed: cached.shape == (791, 7, 7, 512)')

indices = []

for label in summary["class_mapping"]:
    candidates = [
        i for i, row in enumerate(rows)
        if row["Class"] == label
    ]

    if not (len(candidates) >= 8):
        raise RuntimeError('Validation failed: len(candidates) >= 8')
    indices.extend(candidates[:8])

max_error = 0.0
images = []

for i in indices:
    row = rows[i]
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

        image = np.asarray(
            img, dtype=np.float32
        ) / 255.0

    images.append(image)

    pooled = cached[i].mean(axis=(0, 1))[None, :]

    expected = classifier(
        pooled, training=False
    ).numpy()

    actual = model(
        image[None, :], training=False
    ).numpy()

    if not (np.isfinite(actual).all()):
        raise RuntimeError('Validation failed: np.isfinite(actual).all()')

    if not (np.argmax(expected) == np.argmax(actual)):
        raise RuntimeError('Validation failed: np.argmax(expected) == np.argmax(actual)')

    error = float(
        np.max(np.abs(expected - actual))
    )

    max_error = max(max_error, error)

    if not (np.allclose(expected, actual, atol=0.0001, rtol=0.0001)):
        raise RuntimeError('Validation failed: np.allclose(expected, actual, atol=0.0001, rtol=0.0001)')

print("Validation images checked:", len(indices))
print("Maximum probability difference:", max_error)
print("PREDICTION PARITY PASSED")

out.mkdir()

model_path = out / "WCE_VGG16_v1.keras"

model.save(model_path)

print("\n=== MODEL RELOAD TEST ===")

restored = tf.keras.models.load_model(
    model_path,
    compile=False,
    safe_mode=True
)

reload_error = 0.0

for image in images:
    original = model(
        image[None, :], training=False
    ).numpy()

    reloaded = restored(
        image[None, :], training=False
    ).numpy()

    if not (np.allclose(original, reloaded, atol=1e-06, rtol=1e-06)):
        raise RuntimeError('Validation failed: np.allclose(original, reloaded, atol=1e-06, rtol=1e-06)')

    reload_error = max(
        reload_error,
        float(np.max(np.abs(original - reloaded)))
    )

print("MODEL RELOAD PASSED")

result = {
    "model_name": model.name,
    "model_path": str(model_path),
    "model_size_mb": round(
        model_path.stat().st_size / 1024**2, 2
    ),
    "model_sha256": sha256(model_path),
    "classifier_sha256": sha256(classifier_path),
    "input_shape": list(model.input_shape),
    "output_shape": list(model.output_shape),
    "input_range": [0.0, 1.0],
    "color_mode": "RGB",
    "resize_interpolation": "bicubic",
    "total_parameters": model.count_params(),
    "class_mapping": summary["class_mapping"],
    "preprocessing_parity_passed": True,
    "preprocessing_max_error": preprocessing_error,
    "validation_images_checked": len(indices),
    "prediction_parity_passed": True,
    "prediction_max_error": max_error,
    "reload_parity_passed": True,
    "reload_max_error": reload_error,
    "source_pipeline_test_accuracy": evaluation["test_accuracy"],
    "source_pipeline_macro_f1": evaluation["macro_f1"],
    "test_images_used_during_packaging": 0,
    "tensorflow_version": tf.__version__,
    "numpy_version": np.__version__,
    "clinical_validation": False
}

(out / "model_metadata.json").write_text(
    json.dumps(result, indent=2)
)

print("\n=== INFERENCE MODEL BUILD RESULTS ===")
print(json.dumps(result, indent=2))
print("\nINFERENCE MODEL BUILD COMPLETED")
