import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import csv
import json
from pathlib import Path
from collections import Counter
from functools import lru_cache

import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps

root = (Path(os.environ["WCE_DATASET_ROOT"]).resolve() / "original")
out = root.parent / "audit"

with open(out / "near_duplicate_pairs.csv",
          encoding="utf-8") as f:
    pairs = list(csv.DictReader(f))

if not (len(pairs) == 8585):
    raise RuntimeError('Validation failed: len(pairs) == 8585')

@lru_cache(maxsize=256)
def load_image(relative):
    path = (root / relative.replace("\\", "/")).resolve()
    if not path.is_relative_to(root.resolve()):
        raise RuntimeError("Dataset path escapes original directory")
    if not path.is_file():
        raise RuntimeError("Dataset image is missing")
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB").resize(
            (128, 128), Image.Resampling.LANCZOS
        )
        return np.asarray(img, dtype=np.float32) / 255.0

results = []
batch_size = 32

print("Verifying candidate pairs...", flush=True)

for start in range(0, len(pairs), batch_size):
    batch = pairs[start:start + batch_size]

    a = np.stack([
        load_image(p["image_a"]) for p in batch
    ])

    b = np.stack([
        load_image(p["image_b"]) for p in batch
    ])

    scores = tf.image.ssim(
        a, b, max_val=1.0
    ).numpy()

    for pair, score in zip(batch, scores):
        results.append({
            **pair,
            "ssim": float(score)
        })

    if start % 512 == 0:
        print(
            f"Processed {len(results)}/{len(pairs)}",
            flush=True
        )

with open(out / "verified_similarity.csv",
          "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(results[0])
    )
    writer.writeheader()
    writer.writerows(results)

summary = {}

for threshold in [0.90, 0.95, 0.98, 0.99]:
    selected = [
        r for r in results
        if r["ssim"] >= threshold
    ]

    summary[str(threshold)] = {
        "candidate_pairs": len(selected),
        "cross_class_pairs": sum(
            r["class_a"] != r["class_b"]
            for r in selected
        ),
        "cross_split_representative_pairs": sum(
            r["split_a"] != r["split_b"]
            for r in selected
        )
    }

(out / "ssim_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n=== SSIM AUDIT RESULTS ===")
print(json.dumps(summary, indent=2))
print("\nAUDIT COMPLETED")
