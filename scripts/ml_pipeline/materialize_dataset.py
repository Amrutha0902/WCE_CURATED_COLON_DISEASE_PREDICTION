import os
import csv
import json
import hashlib
import shutil
from pathlib import Path
from collections import Counter
from PIL import Image

root = Path(os.environ["WCE_DATASET_ROOT"]).resolve()
source = root / "original"
target = root / "cleaned_v1"
audit = root / "audit"

with open(audit / "clean_split_manifest.csv",
          encoding="utf-8") as f:
    records = list(csv.DictReader(f))

if not (len(records) == 5275):
    raise RuntimeError('Validation failed: len(records) == 5275')
if not (len({r['Hash'] for r in records}) == 5275):
    raise RuntimeError("Validation failed: len({r['Hash'] for r in records}) == 5275")

if target.exists():
    raise RuntimeError(
        "Target already exists. Inspect it before rerunning."
    )

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def source_path(raw):
    path = raw.replace("\\", "/")
    if Path(path).is_absolute() or ":" in path:
        raise ValueError("Expected relative dataset path")

    resolved = (source / path).resolve()

    if not resolved.is_relative_to(source.resolve()):
        raise ValueError(f"Invalid source path: {raw}")

    return resolved

counts = Counter()
verified_hashes = set()
output_manifest = []

print("Creating cleaned dataset...", flush=True)

for i, row in enumerate(records, 1):

    src = source_path(row["Path"])
    expected = row["Hash"].lower()

    if not (src.is_file()):
        raise RuntimeError(f'Missing file: {src}')
    if not (sha256(src) == expected):
        raise RuntimeError(f'Hash mismatch: {src}')

    with Image.open(src) as img:
        img.verify()

    split = row["new_split"]
    label = row["Class"]

    if not (split in {'train', 'val', 'test'}):
        raise RuntimeError("Validation failed: split in {'train', 'val', 'test'}")
    if not (label in {'0_normal', '1_ulcerative_colitis', '2_polyps', '3_esophagitis'}):
        raise RuntimeError("Validation failed: label in {'0_normal', '1_ulcerative_colitis', '2_polyps', '3_esophagitis'}")

    dest = (
        target / split / label /
        f"{expected}{src.suffix.lower()}"
    )

    dest.parent.mkdir(parents=True, exist_ok=True)

    if not (not dest.exists()):
        raise RuntimeError('Validation failed: not dest.exists()')

    shutil.copy2(src, dest)

    actual = sha256(dest)

    if not (actual == expected):
        raise RuntimeError('Validation failed: actual == expected')
    if not (actual not in verified_hashes):
        raise RuntimeError('Validation failed: actual not in verified_hashes')

    verified_hashes.add(actual)
    counts[split] += 1

    output_manifest.append({
        **row,
        "cleaned_path": dest.relative_to(target).as_posix()
    })

    if i % 500 == 0:
        print(f"Verified {i}/5275 images", flush=True)

if not (len(verified_hashes) == 5275):
    raise RuntimeError('Validation failed: len(verified_hashes) == 5275')
if not (dict(counts) == {'train': 3693, 'val': 791, 'test': 791}):
    raise RuntimeError("Validation failed: dict(counts) == {'train': 3693, 'val': 791, 'test': 791}")

with open(audit / "materialized_manifest.csv",
          "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(output_manifest[0])
    )
    writer.writeheader()
    writer.writerows(output_manifest)

result = {
    "dataset_location": str(target),
    "total_copied_images": len(output_manifest),
    "verified_unique_hashes": len(verified_hashes),
    "hash_mismatches": 0,
    "distribution": dict(counts),
    "original_dataset_modified": False
}

(audit / "materialization_summary.json").write_text(
    json.dumps(result, indent=2)
)

print("\n=== PHYSICAL DATASET VALIDATION ===")
print(json.dumps(result, indent=2))
print("\nDATASET PREPARATION COMPLETED")
