import os
import csv
import json
from pathlib import Path
from itertools import combinations
from PIL import Image, ImageOps
import numpy as np

root = (Path(os.environ["WCE_DATASET_ROOT"]).resolve() / "original")
out = (Path(os.environ["WCE_DATASET_ROOT"]).resolve() / "audit")

with open(root.parent / "image_inventory.csv",
          encoding="utf-8-sig") as f:
    records = list(csv.DictReader(f))

if not (len(records) == 6000):
    raise RuntimeError('Inventory count mismatch')

unique = {}
for row in records:
    unique.setdefault(row["Hash"], row)

if not (len(unique) == 5275):
    raise RuntimeError('Unique count mismatch')

def dhash(path):
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        img = img.convert("L").resize(
            (9, 8), Image.Resampling.LANCZOS
        )
        pixels = np.asarray(img)
        bits = pixels[:, 1:] > pixels[:, :-1]
        return int.from_bytes(
            np.packbits(bits.flatten()).tobytes(), "big"
        )

items = []

print("Calculating perceptual hashes...", flush=True)

for i, row in enumerate(unique.values(), 1):
    path = (root / row["Path"].replace("\\", "/")).resolve()
    if not path.is_relative_to(root.resolve()):
        raise RuntimeError("Dataset path escapes original directory")
    if not path.is_file():
        raise RuntimeError("Dataset image is missing")
    items.append((row, dhash(path)))

    if i % 500 == 0:
        print(f"Processed {i}/{len(unique)}", flush=True)

print("Comparing image pairs...", flush=True)

total = 0
cross_class = 0
cross_split = 0
threshold = 5

with open(out / "near_duplicate_pairs.csv",
          "w", newline="", encoding="utf-8") as f:

    writer = csv.writer(f)
    writer.writerow([
        "image_a", "image_b",
        "class_a", "class_b",
        "split_a", "split_b", "distance"
    ])

    for (a, ha), (b, hb) in combinations(items, 2):
        distance = (ha ^ hb).bit_count()

        if distance <= threshold:
            total += 1
            cross_class += int(a["Class"] != b["Class"])
            cross_split += int(a["Split"] != b["Split"])

            writer.writerow([
                a["Path"], b["Path"],
                a["Class"], b["Class"],
                a["Split"], b["Split"], distance
            ])

result = {
    "original_images": len(records),
    "unique_exact_hashes": len(items),
    "hamming_distance_threshold": threshold,
    "candidate_near_duplicate_pairs": total,
    "cross_class_candidate_pairs": cross_class,
    "cross_split_representative_pairs": cross_split
}

(out / "near_duplicate_summary.json").write_text(
    json.dumps(result, indent=2)
)

print("\n=== NEAR-DUPLICATE AUDIT RESULTS ===")
print(json.dumps(result, indent=2))
print("\nAUDIT COMPLETED")
