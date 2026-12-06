import os
import csv
from pathlib import Path
from collections import defaultdict

root = Path(os.environ["WCE_DATASET_ROOT"]).resolve()

with open(root / "image_inventory.csv",
          encoding="utf-8-sig") as f:
    records = list(csv.DictReader(f))

with open(root / "audit/near_duplicate_pairs.csv",
          encoding="utf-8") as f:
    pairs = list(csv.DictReader(f))

path_hash = {r["Path"]: r["Hash"] for r in records}
hash_class = {r["Hash"]: r["Class"] for r in records}

print("\n=== THRESHOLD SENSITIVITY ANALYSIS ===\n")

for threshold in range(6):

    parent = {h: h for h in hash_class}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    accepted = [
        p for p in pairs
        if int(p["distance"]) <= threshold
    ]

    for p in accepted:
        a = path_hash[p["image_a"]]
        b = path_hash[p["image_b"]]
        parent[find(b)] = find(a)

    clusters = defaultdict(list)

    for h in parent:
        clusters[find(h)].append(h)

    cross_class = sum(
        len({hash_class[h] for h in members}) > 1
        for members in clusters.values()
    )

    print(f"Threshold: {threshold}")
    print(f"  Candidate pairs: {len(accepted)}")
    print(f"  Total clusters: {len(clusters)}")
    print(f"  Multi-image clusters: "
          f"{sum(len(v)>1 for v in clusters.values())}")
    print(f"  Largest cluster: "
          f"{max(map(len, clusters.values()))}")
    print(f"  Cross-class clusters: {cross_class}")
    print()

print("AUDIT COMPLETED")
