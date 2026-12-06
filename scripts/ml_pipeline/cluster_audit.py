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

with open(out / "near_duplicate_pairs.csv",
          encoding="utf-8") as f:
    pairs = list(csv.DictReader(f))

if not (len(records) == 6000):
    raise RuntimeError('Validation failed: len(records) == 6000')
if not (len(pairs) == 8585):
    raise RuntimeError('Validation failed: len(pairs) == 8585')

parent = {r["Hash"]: r["Hash"] for r in records}
path_hash = {r["Path"]: r["Hash"] for r in records}

def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

def union(a, b):
    parent[find(b)] = find(a)

for pair in pairs:
    union(
        path_hash[pair["image_a"]],
        path_hash[pair["image_b"]]
    )

clusters = defaultdict(list)

for row in records:
    clusters[find(row["Hash"])].append(row)

summary = []
inventory = []

for i, rows in enumerate(clusters.values(), 1):
    cid = f"C{i:05d}"
    classes = sorted({r["Class"] for r in rows})
    splits = sorted({r["Split"] for r in rows})
    hashes = {r["Hash"] for r in rows}

    summary.append({
        "cluster_id": cid,
        "original_images": len(rows),
        "unique_hashes": len(hashes),
        "classes": "|".join(classes),
        "splits": "|".join(splits),
        "cross_class": len(classes) > 1,
        "cross_split": len(splits) > 1
    })

    for row in rows:
        inventory.append({
            **row,
            "cluster_id": cid
        })

for filename, data in [
    ("cluster_summary.csv", summary),
    ("cluster_inventory.csv", inventory)
]:
    with open(out / filename, "w",
              newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(data[0])
        )
        writer.writeheader()
        writer.writerows(data)

result = {
    "total_images": len(records),
    "unique_exact_hashes": len(parent),
    "total_candidate_clusters": len(clusters),
    "multi_hash_clusters": sum(
        s["unique_hashes"] > 1 for s in summary
    ),
    "cross_class_clusters": sum(
        s["cross_class"] for s in summary
    ),
    "cross_split_clusters": sum(
        s["cross_split"] for s in summary
    ),
    "largest_cluster_images": max(
        s["original_images"] for s in summary
    ),
    "largest_cluster_unique_hashes": max(
        s["unique_hashes"] for s in summary
    ),
    "cluster_size_distribution": dict(
        Counter(s["unique_hashes"] for s in summary)
    )
}

(out / "cluster_audit_summary.json").write_text(
    json.dumps(result, indent=2)
)

print("\n=== CLUSTER AUDIT RESULTS ===")
print(json.dumps(result, indent=2))
print("\nAUDIT COMPLETED")
