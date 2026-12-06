# WCE Machine Learning Pipeline

## Overview

This pipeline documents the development of the WCE VGG16 v1
image classification model, including dataset auditing,
duplicate remediation, group-aware splitting, feature
extraction, classifier training, held-out evaluation,
inference packaging and application compatibility verification.

## Environment

- Python 3.11
- TensorFlow 2.21.0
- Keras 3.16.0
- Training NumPy 2.2.6
- Application inference NumPy 1.26.4
- CPU-compatible execution
- Random seed: 42

Use a separate training environment. Do not upgrade the
application environment to satisfy training dependencies.

With Python 3.11 installed, create an external training environment:

    python3.11 -m venv "$HOME/wce-ml-training/.venv"
    source "$HOME/wce-ml-training/.venv/bin/activate"

Alternatively, use a managed Python 3.11 installation through uv.
    python -m pip install -r scripts/ml_pipeline/requirements-training.txt
    python -m pip check

## Dataset

Dataset source:

https://www.kaggle.com/datasets/francismon/curated-colon-dataset-for-deep-learning

Obtain the dataset independently and review its usage terms.

Configure WCE_DATASET_ROOT to an external dataset directory.
Keep datasets, feature caches and trained artifacts outside Git.

Expected directory structure:

    dataset-root/
        original/
            train/
            val/
            test/
        audit/

Each original split contains four class directories:

- 0_normal
- 1_ulcerative_colitis
- 2_polyps
- 3_esophagitis

## Execution order

Run from the repository root using the configured environment.

Use a fresh dataset workspace for a new experiment.
Do not rerun write-producing stages against historical evidence.

| Stage | Script |
|---|---|
| 1 | create_image_inventory.py |
| 2 | near_duplicate_audit.py |
| 3 | cluster_audit.py |
| 4 | threshold_audit.py |
| 5 | verify_similarity.py |
| 6 | refined_clusters.py |
| 7 | create_clean_split.py |
| 8 | materialize_dataset.py |
| 9 | benchmark_vgg.py |
| 10 | extract_features.py |
| 11 | train_classifier.py |
| 12 | evaluate_new_model.py |
| 13 | build_inference_model.py |
| 14 | verify_packaged_model.py |

Create the audit directory before running the audit stages.

Example read-only inventory verification:

    python scripts/ml_pipeline/create_image_inventory.py --verify-only

The benchmark stage is optional.

Run packaged-model verification using the application
inference environment, after placing the verified model
artifact in the repository's model_1 directory.

## Historical dataset results

- Original images: 6000
- Unique SHA-256 hashes: 5275
- Redundant images: 725
- Cross-split exact duplicate groups: 468
- Refined similarity groups: 4992
- Training images: 3693
- Validation images: 791
- Held-out test images: 791
- Detected exact-hash leakage after splitting: 0
- Accepted similarity-pair leakage after splitting: 0

## Historical model results

- Architecture: frozen ImageNet VGG16 with custom classifier
- Held-out test accuracy: 98.48%
- Macro F1: 98.57%
- Correct predictions: 779 of 791
- Total packaged model parameters: 14,780,880
- Packaged model size: approximately 56.48 MiB
- Packaged prediction class mismatches: 0

See ../../docs/model-evaluation/ for aggregate evidence
and the model card.

## Integrity and security

The pipeline includes explicit runtime validation for
dataset hashes, partition isolation, feature dimensions,
class mappings and model prediction parity.

Validation checks remain active under Python optimization.

The deterministic random generator is used only for
dataset splitting, not security or cryptography.

## Reproducibility limitations

These scripts preserve the historical experiment logic
and include dataset-specific validation counts.

The evaluation script also checks the historical best
training epoch. A different training outcome may require
a separately reviewed experiment configuration.

Inventory contents have been independently verified,
but inventory ordering and serialization may differ
from the original PowerShell-generated inventory.

Complete fresh-workspace reproduction has not been
verified. Identical splits, metrics and artifact hashes
are not guaranteed across environments.

The application pins the SHA-256 hash of the historically
verified v1 model. Newly trained artifacts must undergo
separate validation before application integration.

Patient identifiers were unavailable. Patient-level
independence, external generalization and clinical
validity have not been established.

This project is a research and educational prototype,
not a clinically validated diagnostic system.
