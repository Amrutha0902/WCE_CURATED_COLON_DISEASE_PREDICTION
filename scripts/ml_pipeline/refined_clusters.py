import os
import csv
import json
from pathlib import Path
from collections import defaultdict, Counter

root = Path(os.environ["WCE_DATASET_ROOT"]).resolve()
out = root / "audit"

with open(root / "image_inventory.csv",
          encoding="utf-8-sig") as f:
    records = list(csv.DictReader(f))

with open(out / "verified_similarity.csv",
          encoding="utf-8") as f:
    pairs = list(csv.DictReader(f))

if not (len(records) == 6000):
    raise RuntimeError('Validation failed: len(records) == 6000')
if not (len(pairs) == 8585):
    raise RuntimeError('Validation failed: len(pairs) == 8585')

threshold = 0.90

parent = {r["Hash"]: r["Hash"] for r in records}
path_hash = {r["Path"]: r["Hash"] for r in records}

def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

accepted = [
    p for p in pairs
    if float(p["ssim"]) >= threshold
]

for p in accepted:
    a = path_hash[p["image_a"]]
    b = path_hash[p["image_b"]]
    parent[find(b)] = find(a)

clusters = defaultdict(list)

for row in records:
    clusters[find(row["Hash"])].append(row)

inventory = []
summary = []
seen = set()

for i, key in enumerate(sorted(clusters), 1):
    rows = clusters[key]
    cid = f"G{i:05d}"

    classes = sorted({r["Class"] for r in rows})
    splits = sorted({r["Split"] for r in rows})
    hashes = {r["Hash"] for r in rows}

    summary.append({
        "group_id": cid,
        "original_images": len(rows),
        "unique_images": len(hashes),
        "classes": "|".join(classes),
        "original_splits": "|".join(splits),
        "cross_class": len(classes) > 1,
        "cross_split": len(splits) > 1
    })

    for row in sorted(rows, key=lambda r: r["Path"]):
        if row["Hash"] in seen:
            continue

        seen.add(row["Hash"])

        inventory.append({
            **row,
            "group_id": cid
        })

if not (len(inventory) == 5275):
    raise RuntimeError('Validation failed: len(inventory) == 5275')

for filename, data in [
    ("refined_group_summary.csv", summary),
    ("deduplicated_inventory.csv", inventory)
]:
    with open(out / filename, "w",
              newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(data[0])
        )
        writer.writeheader()
        writer.writerows(data)

result = {
    "original_images": len(records),
    "retained_unique_images": len(inventory),
    "redundant_exact_copies": (
        len(records) - len(inventory)
    ),
    "ssim_threshold": threshold,
    "accepted_similarity_pairs": len(accepted),
    "total_similarity_groups": len(clusters),
    "multi_image_groups": sum(
        s["unique_images"] > 1 for s in summary
    ),
    "cross_class_groups": sum(
        s["cross_class"] for s in summary
    ),
    "original_cross_split_groups": sum(
        s["cross_split"] for s in summary
    ),
    "largest_group": max(
        s["unique_images"] for s in summary
    ),
    "class_distribution": dict(
        Counter(r["Class"] for r in inventory)
    )
}

(out / "refined_cluster_results.json").write_text(
    json.dumps(result, indent=2)
)

print("\n=== REFINED CLUSTER RESULTS ===")
print(json.dumps(result, indent=2))
print("\nAUDIT COMPLETED")
