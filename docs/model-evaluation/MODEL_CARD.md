# WCE VGG16 — Model Card

## Intended Use

Research and portfolio demonstration of gastrointestinal
image classification. Not intended for clinical diagnosis,
treatment decisions or real patient care.

## Architecture

- ImageNet-pretrained VGG16 backbone
- Global average pooling
- Dense classification head
- Four-class softmax output
- Input: 224 x 224 RGB images
- Bicubic image resizing
- Embedded VGG16 preprocessing
- TensorFlow 2.21.0

## Dataset Remediation

Source: Curated Colon Dataset for Deep Learning (Kaggle).

- Original images: 6,000
- Redundant exact copies excluded: 725
- Unique retained images: 5,275
- Similarity groups: 4,992
- Training images: 3,693
- Validation images: 791
- Test images: 791
- Random seed: 42

SHA-256, perceptual hashing, SSIM and group-aware
splitting were used to address detected duplicate leakage.

No exact hash or accepted similarity group overlaps
were detected across the reconstructed partitions.

## Evaluation Results

| Metric | Result |
|---|---:|
| Training accuracy | 99.89% |
| Validation accuracy | 98.48% |
| Held-out test accuracy | 98.48% |
| Balanced accuracy | 98.56% |
| Macro F1-score | 98.57% |
| Weighted F1-score | 98.49% |
| Correct test predictions | 779/791 |
| Incorrect test predictions | 12 |

## Per-Class Performance

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Normal | 100.00% | 100.00% | 100.00% | 168 |
| Ulcerative Colitis | 95.41% | 99.05% | 97.20% | 210 |
| Polyps | 99.00% | 95.67% | 97.31% | 208 |
| Esophagitis | 100.00% | 99.51% | 99.76% | 205 |

## Packaged Model Verification

All 791 held-out test images were evaluated using
the packaged model in the application environment.

- Prediction parity mismatches: 0
- Maximum probability difference: 4.1723e-07
- TensorFlow: 2.21.0
- NumPy: 1.26.4

## Application Integration

The application supports two model configurations:

- legacy: Vgg.h5, nearest-neighbor resizing
- v1: WCE_VGG16_v1.keras, bicubic resizing

The legacy model remains the default.

The v1 model requires local provisioning and SHA-256
integrity verification before deserialization.

## Limitations

- Patient-level independence has not been verified.
- Clinical validation has not been performed.
- External dataset generalization remains untested.
- Softmax scores are not calibrated clinical probabilities.
- Dataset and model redistribution permissions remain unverified.
- Authenticated v1 database E2E passed locally on Windows; production deployment and clinical validation remain unverified.
- Similarity screening cannot guarantee removal of every
  possible near-duplicate or related patient image.

The reported metrics apply only to the reconstructed
held-out image-level benchmark.
