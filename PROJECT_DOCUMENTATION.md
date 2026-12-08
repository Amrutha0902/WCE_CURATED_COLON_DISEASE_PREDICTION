# WCE Colon Disease Prediction - Technical Documentation

## 1. Project Overview

A full-stack research and portfolio application for four-class gastrointestinal image classification, authenticated prediction history, analytics and CSV reporting.

This application is not clinically validated and must not be used for medical diagnosis or patient care.

## 2. Technology Stack

| Component | Technology |
| --- | --- |
| Backend | Python, Flask |
| Frontend | HTML, CSS, JavaScript, Chart.js |
| Machine learning | TensorFlow, Keras, saved VGG model |
| Image processing | Pillow, NumPy |
| Database | MySQL 8 |
| Analytics | Pandas |
| Authentication | Werkzeug password hashing, Flask sessions |
| Security | Flask-WTF, Flask-Limiter |
| Shared rate limiting | Redis |
| Containerization | Docker, Docker Compose |
| Application server | Gunicorn |
| Testing | pytest |
| CI | GitHub Actions, pip-audit |

Current inputs are `requirements-runtime.in`, `requirements-dev.in`, `requirements-production.in` and `requirements-security.in`; hash-verified Linux Python 3.11 development/production locks are used for reproducible CI/container installs. `requirements.txt` is a legacy compatibility file.

## 3. System Architecture

```mermaid
flowchart TD
    Browser["Browser / Chart.js"] --> Flask["Flask app.py"]
    Flask --> Auth["Password-hash authentication and CSRF"]
    Auth --> Sessions["SessionRegistry"]
    Flask --> Limiter["Flask-Limiter"]
    Sessions --> Shared["Redis in production or in-process memory locally"]
    Limiter --> Shared
    Flask --> MySQL["MySQL: users and predictions"]
    Flask --> Upload["Pillow validation and image preprocessing"]
    Upload --> VGG["TensorFlow/Keras saved VGG"]
    VGG --> MySQL
    MySQL --> Reports["Pandas analytics and CSV"]
    Reports --> Browser
```

**Trust boundaries:** Browser identity is insufficient by itself: protected routes verify server-side registry state and the current doctor account fingerprint. Production configuration uses a shared Redis URL for rate limiting and session state, while local `memory://` is process-local. User records and prediction history persist in MySQL; the configured VGG model loads on application import.

## 4. Core Application Workflow

1. User authenticates through the login interface.
2. The application validates credentials against stored password hashes.
3. An authenticated user submits an image through a CSRF-protected form.
4. The application validates the image format, dimensions and request size.
5. The image is resized to 224 x 224 RGB and normalized.
6. The saved VGG model generates a four-class output vector.
7. The application maps the highest-scoring output to a class label.
8. Prediction metadata is stored in MySQL under the authenticated username.
9. Temporary image files are removed on successful processing.
10. Users can access their own analytics and CSV reports.

### Portfolio interface improvements

- Registration validation feedback and standalone login error handling; accessible password visibility controls.
- Image preview, submission processing feedback and duplicate-submit guard in the browser; recovery page for busy or failed inference.
- Classification results with model confidence and research-use warnings.
- User-scoped analytics with six date filters, explicit ties for most predicted class, and no fabricated confidence values for unobserved classes.
- CSV export covers the complete account history, independently of the selected analytics date filter.
- Updated home, about and contact pages with research limitations and authenticated navigation.

Core browser flows were manually exercised locally. Automated regression tests cover analytics ties and prediction failure recovery; they do not establish comprehensive browser compatibility or accessibility compliance.

## 5. Model Inference

Supported model configurations:

| Version | Artifact | Resize |
| --- | --- | --- |
| legacy (default) | model_1/Vgg.h5 | Nearest |
| v1 | model_1/WCE_VGG16_v1.keras | Bicubic |

The v1 artifact embeds VGG16 preprocessing and requires
SHA-256 integrity verification before loading.

Held-out test accuracy: 98.48%.
Macro F1-score: 98.57%.
Packaged prediction mismatches: 0 of 791.

See [Model Card](docs/model-evaluation/MODEL_CARD.md).

Patient-level independence and clinical validation
remain unverified.

Runtime: TensorFlow with Keras.

Application class-label order:

- Normal
- Ulcerative Colitis
- Polyps
- Esophagitis

The v1 label mapping was verified against its training pipeline. The legacy artifact mapping and provenance remain unverified.

Model output scores are not calibrated clinical probabilities. Synthetic inference testing does not establish diagnostic accuracy.

## 6. Database Architecture

### Users

Stores usernames, password hashes, roles and optional profile information.

### Predictions

Stores predicted class, model output score, timestamp and username.

New predictions do not retain original upload filenames or image paths.

Legacy records may contain sensitive information and require separate review.

Database operations in reviewed application paths use parameterized queries.

## 7. Security Controls and Session Lifecycle

- **Authenticate:** validate doctor credentials against Werkzeug password hashes; use per-IP and per-account login throttling and generic failure responses.
- **Create:** use `secrets.token_hex(32)` to generate a 256-bit session identifier and bind the username to a current password-hash-derived fingerprint.
- **Validate:** on protected requests, recheck both registry entry and database account fingerprint. Registry storage keys are SHA-256-derived; binding comparison is constant-time.
- **Revoke/expire:** CSRF-protected POST logout explicitly revokes the server-side entry; default expiry is eight hours. Password hash changes invalidate old fingerprints. Redis permits shared state across workers; local memory does not.
- **Protect upload and inference:** 8 MiB request cap, JPEG/PNG file validation, 20-million-pixel and 8192-per-edge limits, random temporary names, 224 × 224 RGB input normalization and shape/finite-value/softmax output checks. An in-process semaphore limits concurrent inference per worker; this is **not** a strict global resource limit.
- **Protect data:** parameterized SQL, user-scoped analytics and CSV export, minimized persisted file metadata, `HttpOnly`/`SameSite=Lax` cookies and `Secure` cookies when production mode is configured.
- **Handle failures:** storage outages can prevent authentication or inference; they do not silently grant access. Upload cleanup failure, old retained records and backend availability risks remain.

These are engineering controls, not penetration testing, clinical certification or a guarantee of resource isolation.

## 8. Environment Configuration

Local development:

- WCE_PRODUCTION=false
- RATELIMIT_STORAGE_URI=memory://
- COOKIE_SECURE=false

Production-mode requirements:

- WCE_PRODUCTION=true
- RATELIMIT_STORAGE_URI configured with Redis
- COOKIE_SECURE=true
- WCE_ALLOW_SELF_SIGNUP=false
- Unique Flask signing secret
- Restricted database credentials
- Proper HTTPS infrastructure

Redis errors are not silently bypassed through in-memory fallback.

See .env.example and README.md for configuration details.

## 9. Container Architecture

The Dockerfile defines a Python 3.11 application image with Gunicorn and non-root execution.

Docker Compose provides an isolated localhost demonstration with MySQL and local development settings.

The Compose demonstration is not intended for public deployment.

CI includes image construction, production-mode startup, non-root execution and Redis connectivity checks.

Container build, production-mode startup, HTTP readiness, non-root execution and Redis connectivity passed in [workflow #123](https://github.com/Amrutha0902/WCE_CURATED_COLON_DISEASE_PREDICTION/actions/runs/47543597277); this is **not** a full production infrastructure assessment.

## 10. Testing and Quality Assurance

### Portfolio-polish validation (December 7, 2026)

| Check | Observed result |
| --- | --- |
| Windows Python 3.12.10, `tests/test_flask_security.py` | 308 passed, 80.81 s |
| WSL Python 3.11.18, same suite | 308 passed, 83.31 s |
| Real v1 model / Flask test client / MySQL | 1 passed, 25.27 s |
| Bandit (excluding tests, Git and virtual environments) | 0 findings, 3,019 lines scanned |
| Linux installed-environment pip-audit | No known vulnerabilities found |
| Dependency consistency | pip check passed on both platforms |

Both regression runs used `--require-no-skips` and emitted one expected Pillow oversized-image warning. The v1 integration test used a synthetic image and a restricted disposable MySQL account; test tables were empty afterward and the temporary account was removed. These are local working-tree results, not remote CI results for the portfolio branch. The 308 tests are a subset, not an additional 308 distinct tests per operating system.

PR #5 (security hardening) and PR #6 (model integration) are merged into main. The post-PR #6 [main CI run 47644056829](https://github.com/Amrutha0902/WCE_CURATED_COLON_DISEASE_PREDICTION/actions/runs/47644056829) succeeded. Portfolio-polish validation passed all 14 push and pull-request CI checks on commit `791144b89a930bf7d3be841464902eed893762c6`. CI uses the legacy model by default; local v1 validation is separate.

### Historical security baseline

GitHub Actions [Security regression checks #123](https://github.com/Amrutha0902/WCE_CURATED_COLON_DISEASE_PREDICTION/actions/runs/47543597277) verified commit `e8c74ed` on December 5, 2026. Linux CI uses Python 3.11; the locally verified WSL environment used Python 3.11.18. The Windows Python 3.12 hashed lock was subsequently validated through hash-verified installation, dependency checks, 369 regression tests and authenticated v1 MySQL E2E testing.

| Test suite | Passed |
| --- | ---: |
| Security, session and infrastructure checks | 359 |
| Real MySQL integration | 11 |
| Redis integration | 14 |
| Real model smoke tests | 2 |
| Synthetic HTTP → VGG → MySQL end-to-end | 1 |
| **Total** | **387** |

Mandatory tests used `--require-no-skips`; the 359-test group emitted one non-failing image-validation warning. The MySQL and Redis test jobs use disposable services and test-only credentials, and `tests/conftest.py` prevents unexpected production data access during opt-in integration tests.

### Dependency and supply-chain validation

- `requirements-runtime.in` — application runtime constraints.
- `requirements-dev.in` — runtime and pytest testing dependencies.
- `requirements-production.in` — runtime and Gunicorn.
- `requirements-security.in` — security tooling.
- `requirements-linux-py311-dev.lock` and `requirements-linux-py311-production.lock` — hash-verified Linux Python 3.11 locks.
- `requirements-windows-py312-hashed.lock` — Windows Python 3.12 lock; hash-verified installation, dependency consistency, 369-test regression subset and v1 E2E passed.
- `requirements.txt` — legacy non-reproducible compatibility constraints.

Both Linux lock vulnerability audits reported no known vulnerabilities. Bandit reported no issues in its configured scan.

### Model integration regression results

369 local tests passed, including eight model configuration tests.
Authenticated v1 MySQL end-to-end testing passed on Windows Python 3.12 in 15.03 seconds. Test database cleanup was independently verified.

## 11. Continuous Integration

Seven jobs all passed in [run 47543597277](https://github.com/Amrutha0902/WCE_CURATED_COLON_DISEASE_PREDICTION/actions/runs/47543597277): `dependency-audit`, `static-security-checks`, `mysql-integration`, `model-smoke`, `full-e2e`, `redis-integration`, `docker-build`. Docker verification covers image construction and basic isolated startup, but not hardened production hosting, backups, external secrets or medical compliance.

## 12. Repository Structure

- app.py: Flask application.
- model_1/: Saved model artifact.
- templates/: HTML templates.
- static/: Frontend assets.
- tests/: Automated test suites.
- scripts/: Evaluation and administrative utilities, including `scripts/ml_pipeline/` for portable training and evaluation scripts. Full fresh-workspace reproduction has not been independently verified.
- docs/model-evaluation/: Aggregate model evaluation evidence and model card.
- docs/screenshots/: Local portfolio screenshots, subject to publication review.
- static/js/: Authentication and prediction interface behavior.
- migrations/: Database migration scripts.
- requirements-runtime.in, requirements-dev.in, requirements-production.in, requirements-security.in: dependency specifications.
- requirements-linux-py311-*.lock: hash-verified Linux dependency locks.
- requirements-windows-py312-hashed.lock: Windows 3.12 lock, installation and local regression subset verified.
- requirements.txt: legacy compatibility constraints.
- session_registry.py: server-side session storage, expiry, binding and revocation.
- Dockerfile: Application container definition.
- compose.yaml: Local demonstration environment.
- .github/workflows/: CI configuration.
- README.md: Setup and usage instructions.
- SECURITY.md: Security controls, incident history and limitations.

## 13. Outstanding Limitations

- Independent patient-disjoint evaluation, external validation and legacy artifact provenance verification.
- Verified healthcare account provisioning.
- Production HTTPS and trusted proxy configuration.
- Medical-data retention and privacy governance.
- Isolated inference with hard resource limits.
- Assessment of real deployment infrastructure beyond isolated Redis and Docker CI verification.
- Production infrastructure security assessment.
- Independent penetration testing.

## 14. Project Status

Locally tested full-stack machine learning portfolio project with security hardening, real database integration, automated regression tests and containerization.

Historical isolated CI validation passed across all seven jobs; this does not establish production readiness. Portfolio-polish remote CI passed all 14 checks on the validated revision.

Not a medical device or clinically validated diagnostic system.

Dataset attribution and evaluation instructions are maintained in README.md.

## Repository cleanup

- Removed the obsolete duplicate Flask application and model.
- Removed 20 legacy academic PDFs and reference templates.
- Preserved the primary Flask application and VGG16 model.
- Preserved all three training notebooks with their original cell sources.
- Removed 64 stored notebook outputs and reset execution counts.
- Earlier cleanup passed a legacy 24-test suite; the historical security baseline is the verified 387-test CI run.
- Historical Git copies of removed assets may still exist.
- Live Redis, Docker runtime and dependency vulnerability checks passed in CI.

## Final portfolio regression validation

Validation completed on December 8, 2026, on
`feature/wce-portfolio-polish`.

| Validation | Result |
| --- | --- |
| Windows Python 3.12.10 | 385 passed in 104.84 seconds |
| Linux Python 3.11.18 | 385 passed in 71.81 seconds |
| Failed tests | 0 |
| Mandatory test skips | 0 |
| Targeted dependency-isolation and analytics tests | 5 passed |
| Previous Bandit source scan | 3,019 lines; zero findings |
| Linux development dependency audit | No known vulnerabilities |
| Linux production dependency audit | No known vulnerabilities |
| Authenticated v1 MySQL E2E | 1 passed in 25.27 seconds |

The 385-test suite covers Flask security, security contracts,
infrastructure safety, session management, model configuration
and real model smoke testing.

Both platforms emitted one expected Pillow warning during
oversized-image rejection testing.

The Pandas collection-time dependency regression was resolved
using a runtime fixture without weakening the infrastructure
safety test.

Earlier 308-, 369- and 387-test results remain historical
evidence from different test scopes and revisions.

Portfolio-branch remote validation completed successfully on commit
`791144b89a930bf7d3be841464902eed893762c6`.

- [Push CI run 47907001126](https://github.com/Amrutha0902/WCE_CURATED_COLON_DISEASE_PREDICTION/actions/runs/47907001126): 7/7 jobs passed.
- [Pull request CI run 47907012896](https://github.com/Amrutha0902/WCE_CURATED_COLON_DISEASE_PREDICTION/actions/runs/47907012896): 7/7 jobs passed.
- MySQL analytics assertions were updated to distinguish missing confidence values from numerical zero.
- All 14 remote checks passed on the validated revision.
- CI validates the repository's legacy model; v1 validation was performed separately.
- Full fresh-workspace reproduction of the ML training pipeline has not been independently verified.
These results do not establish clinical validity or complete
production security.
