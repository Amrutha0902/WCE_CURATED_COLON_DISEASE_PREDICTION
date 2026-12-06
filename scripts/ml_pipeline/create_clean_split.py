import os
import csv
import json
import random
from pathlib import Path
from collections import defaultdict, Counter

root = Path(os.environ["WCE_DATASET_ROOT"]).resolve()
out = root / "audit"

SEED = 42
# Deterministic dataset splitting; not used for cryptography.
rng = random.Random(SEED)  # nosec B311

ratios = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15
}

with open(out / "deduplicated_inventory.csv",
          encoding="utf-8") as f:
    records = list(csv.DictReader(f))

if not (len(records) == 5275):
    raise RuntimeError('Validation failed: len(records) == 5275')
if not (len({r['Hash'] for r in records}) == 5275):
    raise RuntimeError("Validation failed: len({r['Hash'] for r in records}) == 5275")

groups = defaultdict(list)

for row in records:
    groups[row["group_id"]].append(row)

if not (len(groups) == 4992):
    raise RuntimeError('Validation failed: len(groups) == 4992')

class_groups = defaultdict(list)

for gid, rows in sorted(groups.items()):
    classes = {r["Class"] for r in rows}
    if not (len(classes) == 1):
        raise RuntimeError('Validation failed: len(classes) == 1')
    label = next(iter(classes))
    class_groups[label].append((gid, rows))

manifest = []

for label, items in sorted(class_groups.items()):

    rng.shuffle(items)
    items.sort(key=lambda x: len(x[1]), reverse=True)

    total = sum(len(rows) for _, rows in items)

    targets = {
        split: total * ratio
        for split, ratio in ratios.items()
    }

    counts = {split: 0 for split in ratios}

    for gid, rows in items:

        split = max(
            ratios,
            key=lambda s: targets[s] - counts[s]
        )

        counts[split] += len(rows)

        for row in rows:
            manifest.append({
                **row,
                "new_split": split
            })

if not (len(manifest) == 5275):
    raise RuntimeError('Validation failed: len(manifest) == 5275')

hash_splits = defaultdict(set)
group_splits = defaultdict(set)

for row in manifest:
    hash_splits[row["Hash"]].add(row["new_split"])
    group_splits[row["group_id"]].add(row["new_split"])

hash_leakage = sum(
    len(s) > 1 for s in hash_splits.values()
)

group_leakage = sum(
    len(s) > 1 for s in group_splits.values()
)

if not (hash_leakage == 0):
    raise RuntimeError('Validation failed: hash_leakage == 0')
if not (group_leakage == 0):
    raise RuntimeError('Validation failed: group_leakage == 0')

with open(out / "verified_similarity.csv",
          encoding="utf-8") as f:
    pairs = list(csv.DictReader(f))

with open(root / "image_inventory.csv",
          encoding="utf-8-sig") as f:
    original = list(csv.DictReader(f))

if not (len(pairs) == 8585):
    raise RuntimeError('Validation failed: len(pairs) == 8585')
if not (len(original) == 6000):
    raise RuntimeError('Validation failed: len(original) == 6000')

path_hash = {r["Path"]: r["Hash"] for r in original}

assignment = {
    r["Hash"]: r["new_split"] for r in manifest
}

similarity_leakage = sum(
    assignment[path_hash[p["image_a"]]] !=
    assignment[path_hash[p["image_b"]]]
    for p in pairs
    if float(p["ssim"]) >= 0.90
)

if not (similarity_leakage == 0):
    raise RuntimeError('Validation failed: similarity_leakage == 0')

with open(out / "clean_split_manifest.csv",
          "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(manifest[0])
    )
    writer.writeheader()
    writer.writerows(manifest)

distribution = {}

for split in ratios:
    rows = [
        r for r in manifest
        if r["new_split"] == split
    ]

    distribution[split] = {
        "total": len(rows),
        "classes": dict(Counter(
            r["Class"] for r in rows
        ))
    }

result = {
    "random_seed": SEED,
    "total_images": len(manifest),
    "total_groups": len(groups),
    "exact_hash_leakage": hash_leakage,
    "similarity_group_leakage": group_leakage,
    "accepted_similarity_pair_leakage": similarity_leakage,
    "distribution": distribution
}

(out / "clean_split_summary.json").write_text(
    json.dumps(result, indent=2)
)

print("\n=== CLEAN DATASET SPLIT RESULTS ===")
print(json.dumps(result, indent=2))
print("\nSPLIT VALIDATION COMPLETED")
