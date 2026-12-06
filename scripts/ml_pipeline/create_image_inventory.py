import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from collections import defaultdict, Counter

parser = argparse.ArgumentParser()
parser.add_argument("--verify-only", action="store_true")
args = parser.parse_args()

root = Path(os.environ["WCE_DATASET_ROOT"]).resolve()
source = root / "original"

splits = ("train", "val", "test")

classes = (
    "0_normal",
    "1_ulcerative_colitis",
    "2_polyps",
    "3_esophagitis"
)

extensions = {".jpg", ".jpeg", ".png", ".bmp"}

records = []
groups = defaultdict(list)
distribution = Counter()

for split in splits:
    for label in classes:
        folder = source / split / label

        if not folder.is_dir():
            raise FileNotFoundError(folder)

        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue

            if path.suffix.lower() not in extensions:
                continue

            if not path.resolve().is_relative_to(source):
                raise ValueError("Unsafe image path")

            with path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()

            row = {
                "Split": split,
                "Class": label,
                "Path": path.relative_to(source).as_posix(),
                "Hash": digest
            }

            records.append(row)

            if len(records) % 100 == 0:
                print(
                    f"Verified {len(records)}/6000 images",
                    flush=True
                )
            groups[digest].append(row)
            distribution[(split, label)] += 1

if not (len(records) == 6000):
    raise RuntimeError('Validation failed: len(records) == 6000')
if not (len(groups) == 5275):
    raise RuntimeError('Validation failed: len(groups) == 5275')

for split in splits:
    for label in classes:
        expected = {"train": 800, "val": 500, "test": 200}
        if not (distribution[split, label] == expected[split]):
            raise RuntimeError('Validation failed: distribution[split, label] == expected[split]')

duplicates = [
    rows for rows in groups.values()
    if len(rows) > 1
]

cross_split = [
    rows for rows in duplicates
    if len({r["Split"] for r in rows}) > 1
]

result = {
    "original_images": len(records),
    "unique_hashes": len(groups),
    "redundant_images": len(records) - len(groups),
    "duplicate_groups": len(duplicates),
    "cross_split_duplicate_groups": len(cross_split),
    "cross_class_duplicate_groups": sum(
        len({r["Class"] for r in rows}) > 1
        for rows in duplicates
    )
}

if not (result['redundant_images'] == 725):
    raise RuntimeError("Validation failed: result['redundant_images'] == 725")
if not (result['duplicate_groups'] == 551):
    raise RuntimeError("Validation failed: result['duplicate_groups'] == 551")
if not (result['cross_split_duplicate_groups'] == 468):
    raise RuntimeError("Validation failed: result['cross_split_duplicate_groups'] == 468")
if not (result['cross_class_duplicate_groups'] == 0):
    raise RuntimeError("Validation failed: result['cross_class_duplicate_groups'] == 0")

if args.verify_only:
    existing = root / "image_inventory.csv"

    with existing.open(encoding="utf-8-sig") as f:
        previous = list(csv.DictReader(f))

    def normalize(rows):
        return sorted(
            (
                r["Split"],
                r["Class"],
                r["Path"].replace("\\", "/"),
                r["Hash"].lower()
            )
            for r in rows
        )

    if not (normalize(previous) == normalize(records)):
        raise RuntimeError('Validation failed: normalize(previous) == normalize(records)')
    print("EXISTING INVENTORY VERIFIED")

else:
    inventory = root / "image_inventory.csv"
    duplicate_file = root / "cross_split_duplicates.csv"
    summary = root / "exact_duplicate_summary.json"

    for path in (inventory, duplicate_file, summary):
        if path.exists():
            raise FileExistsError(path)

    fields = ["Split", "Class", "Path", "Hash"]

    for path, rows in [
        (inventory, records),
        (duplicate_file, [
            row for group in cross_split for row in group
        ])
    ]:
        with path.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    with summary.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

print(json.dumps(result, indent=2))
print("IMAGE INVENTORY VALIDATION PASSED")
