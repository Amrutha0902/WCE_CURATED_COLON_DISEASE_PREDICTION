# WCE Colon Disease Prediction

**ColonPredict — full-stack gastrointestinal image-classification research demo:** authenticated Flask application, TensorFlow/Keras VGG inference, user-scoped MySQL prediction history, analytics, CSV export, Redis-backed rate limiting, and verified GitHub Actions CI.

> **Research/portfolio demonstration only. Not for clinical diagnosis, treatment decisions, or real patient care.** The saved model has not been independently clinically validated. A successful inference is not evidence of diagnostic accuracy.

## What it does

- Accepts JPG, JPEG, or PNG image uploads from an authenticated session, with an 8 MiB request limit and basic image validation.
- Supports the legacy model and optionally provisioned v1 model through Keras with a **TensorFlow** backend and preprocesses images to 224 × 224 RGB, normalized to [0, 1].
- Displays a predicted class and model output score; stores the result in MySQL with the authenticated username.
- Provides user-scoped analytics with date filters and a downloadable CSV report.
- Uses Flask-WTF CSRF protection, salted Werkzeug password hashes, per-IP and per-account login throttling, and a server-side session registry with expiry and revocation.
- Supports hash-verified Linux Python 3.11 development/production dependency locks and container tests in CI.

**Application class-label order:** `Normal`, `Ulcerative Colitis`, `Polyps`, `Esophagitis`. This mapping was verified for v1 against its training pipeline; legacy artifact provenance and mapping remain unverified. A model output score must not be described as a calibrated clinical probability.

### Portfolio interface improvements

- Registration validation feedback and standalone login error handling; accessible password visibility controls.
- Image preview, submission processing feedback and duplicate-submit guard in the browser; recovery page for busy or failed inference.
- Classification results with model confidence and research-use warnings.
- User-scoped analytics with six date filters, explicit ties for most predicted class, and no fabricated confidence values for unobserved classes.
- CSV export covers the complete account history, independently of the selected analytics date filter.
- Updated home, about and contact pages with research limitations and authenticated navigation.

Core browser flows were manually exercised locally. Automated regression tests cover analytics ties and prediction failure recovery; they do not establish comprehensive browser compatibility or accessibility compliance.

## Application screenshots

Local research demonstration (not clinical results).

| Registration | Sign-in |
| --- | --- |
| ![Registration](docs/screenshots/03_signup.png) | ![Sign-in](docs/screenshots/02_login.png) |

| Image upload | Classification result |
| --- | --- |
| ![Upload](docs/screenshots/05_prediction_upload.png) | ![Result](docs/screenshots/06_prediction_result.png) |

| Analytics | Model evaluation |
| --- | --- |
| ![Analytics](docs/screenshots/07_analytics.png) | ![About](docs/screenshots/10_about.png) |

Additional screenshots: [charts](docs/screenshots/08_analytics_charts.png), [export interface](docs/screenshots/08b_analytics_export.png), [model limitations](docs/screenshots/10b_model_limitations.png).

Publish screenshots only after verifying privacy and asset redistribution permissions.

## Architecture

```mermaid
flowchart TD
    Browser["Browser: Flask templates, Chart.js"] --> Flask["Flask app.py: auth, CSRF, upload, reports"]
    Flask --> Sessions["SessionRegistry: expiry and revocation"]
    Sessions --> Storage["Redis in production or local memory"]
    Flask --> Limits["Flask-Limiter: login and inference throttling"]
    Limits --> Storage
    Flask --> Database["MySQL: accounts and user-scoped predictions"]
    Flask --> Images["Pillow validation and image preprocessing"]
    Images --> Model["TensorFlow/Keras saved VGG model"]
    Model --> Database
    Database --> Reports["Pandas analytics and CSV"]
    Reports --> Browser
```

**Authentication:** validate a doctor password hash → create a random server-side session ID bound to the username and current password-hash-derived fingerprint → recheck the registry and account on protected requests → revoke the entry on POST logout. Password resets invalidate previously issued sessions through the changed account fingerprint. In-memory storage is process-local; Redis can support shared sessions.

**Prediction:** authenticated CSRF-protected upload → file type/size/dimension checks → 224 × 224 RGB preprocessing → bounded per-process inference → output validation → user-scoped MySQL persistence → analytics and CSV reporting. Temporary files are removed on the normal processing path, but cleanup failure is possible.

| Layer | Technologies |
| --- | --- |
| Frontend | HTML, CSS, JavaScript, Chart.js |
| Backend | Python 3.11, Flask, Flask-WTF, Flask-Limiter, Werkzeug |
| ML inference | TensorFlow 2.21.0, Keras, NumPy, Pillow, saved VGG model |
| Persistence and reporting | MySQL 8, mysql-connector-python, Pandas |
| Infrastructure | Docker, Gunicorn, Redis |
| Quality checks | pytest, GitHub Actions, pip-audit, Bandit |

Dependencies are defined in [requirements-runtime.in](requirements-runtime.in), [requirements-dev.in](requirements-dev.in), [requirements-production.in](requirements-production.in) and [requirements-security.in](requirements-security.in). Hash-verified Linux Python 3.11 locks are [development](requirements-linux-py311-dev.lock) and [production](requirements-linux-py311-production.lock). [requirements.txt](requirements.txt) is a legacy compatibility list of ranges; do not use it for reproducible CI/container installs. TensorFlow—not JAX—is the inference backend.

## Getting started

**Setup verification matrix**

| Environment | Dependency source | Verification |
| --- | --- | --- |
| Linux / WSL, Python 3.11 | `requirements-linux-py311-dev.lock` | Hash-verified installation and local 369-test subset; Linux GitHub CI passed |
| Linux Docker container, Python 3.11 | `requirements-linux-py311-production.lock` | Build and startup verified in GitHub CI |
| Windows PowerShell, Python 3.12 | `requirements-windows-py312-hashed.lock` | Hash-verified installation, dependency consistency, v1 inference smoke test and authenticated MySQL E2E passed; 369-test Windows regression subset passed |
| Windows PowerShell, Python 3.11 | `requirements.txt` | Legacy non-reproducible installation path only |

Clone the repository:

```bash
git clone https://github.com/Amrutha0902/WCE_CURATED_COLON_DISEASE_PREDICTION.git
cd WCE_CURATED_COLON_DISEASE_PREDICTION
```

### Linux / WSL — verified Python 3.11 path

Install Python 3.11 and its virtual-environment support, then:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements-linux-py311-dev.lock
python -m pip check
```

The tested WSL environment used a Python 3.11.18 interpreter installed through `uv`. Its default system `python3` was *not* Python 3.11, so use an explicitly selected interpreter. An equivalent managed virtual environment from `uv` is appropriate.

### Windows PowerShell — Python 3.12 lock (locally validated)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --require-hashes -r requirements-windows-py312-hashed.lock
python -m pip check
```

Validate that the lock is installable on your particular Windows/Python setup before describing it as a supported, tested deployment path.

### Database and environment configuration

1. Inspect `setup_database.sql`, then initialize a **new disposable MySQL 8 database** with a trusted administrator. Do **not** execute setup scripts or migrations on an existing database without inspecting them and taking a backup. Provision a restricted account with only required privileges; never use MySQL `root` as the app account. No default doctor account is seeded.
2. Create an untracked `.env` based on [.env.example](.env.example). For **isolated localhost HTTP development only**, override the production template:

```dotenv
DB_HOST=localhost
DB_USER=your_restricted_app_user
DB_PASSWORD=your_unique_database_password
DB_NAME=colon_disease_db
FLASK_SECRET_KEY=your_unique_random_signing_secret
WCE_PRODUCTION=false
RATELIMIT_STORAGE_URI=memory://
COOKIE_SECURE=false
WCE_ALLOW_SELF_SIGNUP=false
KERAS_BACKEND=tensorflow
```

Generate the signing key with `python -c "import secrets; print(secrets.token_urlsafe(48))"`. Never commit `.env`, real credentials, or medical images. Memory-backed rate limits and sessions are single-process demo settings and **not appropriate for multi-worker production**.

3. Ensure `model_1/Vgg.h5` exists, then run `python app.py` and visit `http://127.0.0.1:5000`. Public doctor signup is off by default; enabling `WCE_ALLOW_SELF_SIGNUP=true` is appropriate only for an isolated disposable demo. Legacy plaintext-password accounts require trusted administrator reset; see [SECURITY.md](SECURITY.md).

## Main routes

| Route | Method | Behavior |
| --- | --- | --- |
| `/` | GET | Home and login interface |
| `/login-home` | POST | Rate-limited authentication |
| `/signup-page`, `/signup` | GET, POST | Demo registration, disabled by default |
| `/predict` | GET | Upload page |
| `/result` | POST | Authenticated image inference and MySQL save |
| `/analysis` | GET | Authenticated, user-scoped analytics |
| `/download-report` | GET | Authenticated, user-scoped CSV export |
| `/logout` | POST | CSRF-protected session logout |
| `/healthz` | GET | Basic liveness response; not a DB/model readiness check |

`/result` returns rendered HTML, not a JSON prediction API. New prediction records deliberately store empty filename and image-path fields; uploaded images are deleted after inference on the normal success path. Legacy records may still contain sensitive filenames or paths, and temporary files may remain if deletion fails. Treat database exports and medical images as sensitive.

## Database and migrations

- `users`: username, password hash, role and optional profile fields.
- `predictions`: filename, predicted class, confidence score, timestamp, image path, and username.
- The `predictions.username` field is nullable to accommodate legacy data; **a database foreign-key constraint is not defined by the setup script**.
- Historical predictions without verified ownership must not be reassigned automatically.
- Review `migrations/001_predictions_username.sql` before use on a backed-up legacy database.

## Testing and CI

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


**Historical security baseline:** commit `e8c74ed`, branch `feature/wce-security-reliability`, [Security regression checks #123, run 47543597277](https://github.com/Amrutha0902/WCE_CURATED_COLON_DISEASE_PREDICTION/actions/runs/47543597277) (December 5, 2026). **Seven of seven jobs passed** in 2 minutes 24 seconds. Mandatory pytest groups used `--require-no-skips`.

| CI test job | Tests passed |
| --- | ---: |
| `static-security-checks`: security, sessions and infrastructure safety | 359 |
| `mysql-integration`: disposable database and restricted account | 11 |
| `redis-integration`: shared throttling and failure handling | 14 |
| `model-smoke`: real TensorFlow/VGG inference | 2 |
| `full-e2e`: synthetic HTTP → VGG → disposable MySQL | 1 |
| **Total** | **387** |

The two additional successful jobs audited both Linux locks for known vulnerabilities (`dependency-audit`) and validated the production image, container startup, basic HTTP readiness, non-root execution and Redis connectivity (`docker-build`). Bandit identified no issues in its configured scope. The 359-test suite emitted **one non-failing image-validation warning**. These results do **not** establish clinical accuracy, complete security or production infrastructure readiness.

Run local non-integration suites after installing the Linux Python 3.11 development lock:

```bash
python -m pip check
python -m pytest --require-no-skips -q tests/test_flask_security.py tests/test_security_contract.py tests/test_infrastructure_safety.py tests/test_session_registry.py tests/test_model_configuration.py
python -m pytest --require-no-skips -q tests/test_model_smoke.py
```

Real MySQL and Redis tests need the dedicated disposable CI services, appropriate opt-in flags and `tests/conftest.py` safeguards. Never run integration tests against personal or production data.

## Docker demo (localhost only)

`Dockerfile` uses Python 3.11, TensorFlow and Gunicorn. `compose.yaml` provides a localhost-bound demo with a disposable MySQL service and enables demo signup. Set unique `DB_PASSWORD`, `MYSQL_ROOT_PASSWORD`, and `FLASK_SECRET_KEY` values locally, then:

```powershell
docker compose config
docker compose up --build
```

Visit `http://127.0.0.1:8000`. **Do not expose this demo to the public Internet or use patient data.** Container runtime validation passed in GitHub Actions workflow #123. Persistent MySQL volumes are not automatically migrated.

## Dataset sources and attribution

The model-training notebooks reference the [Curated Colon Dataset for Deep Learning](https://www.kaggle.com/datasets/francismon/curated-colon-dataset-for-deep-learning), uploaded by **francismon**. Its dataset description asks users to consult the original sources and credits:

- **KVASIR:** K. Pogorelov et al., *KVASIR*, Proceedings of the 8th ACM Multimedia Systems Conference (2017). [DOI: 10.1145/3083187.3083212](https://doi.org/10.1145/3083187.3083212).
- **ETIS-Larib-Polyp DB:** J. Silva et al., *Toward embedded detection of polyps in WCE images for early diagnosis of colorectal cancer*, International Journal of Computer Assisted Radiology and Surgery 9, 283–293 (2013). [DOI: 10.1007/s11548-013-0926-3](https://doi.org/10.1007/s11548-013-0926-3).
- **Related study cited in the dataset description:** F. J. P. Montalbo, *Diagnosing Gastrointestinal Diseases from Endoscopy Images through a Multi-Fused CNN with Auxiliary Layers, Alpha Dropouts, and a Fusion Residual Block*, Biomedical Signal Processing and Control 76 (2022). [DOI: 10.1016/j.bspc.2022.103683](https://doi.org/10.1016/j.bspc.2022.103683).

**Licensing and provenance:** The supplied dataset description does not establish permission to redistribute individual medical images. All 14 legacy JPGs in the archived Flask `uploads/` directory failed byte-for-byte SHA256 matching against the locally downloaded dataset; this does not rule out transformed copies. The identified legacy uploads were removed from Git tracking and rewritten repository history. Previously downloaded copies and external backups may still exist. Do not commit patient images or identifying data.

## Model evaluation

The retrained VGG16 model was evaluated on a reconstructed,
group-aware held-out image-level test partition.

| Metric | Result |
| --- | ---: |
| Original dataset images | 6,000 |
| Redundant exact copies excluded | 725 |
| Retained unique images | 5,275 |
| Held-out test images | 791 |
| Test accuracy | 98.48% |
| Macro F1-score | 98.57% |
| Balanced accuracy | 98.56% |
| Prediction parity mismatches | 0 |

See the [Model Card](docs/model-evaluation/MODEL_CARD.md)
and [Evaluation Evidence](docs/model-evaluation/).

### Model selection

- Default: WCE_MODEL_VERSION=legacy
- Optional: WCE_MODEL_VERSION=v1
- Required v1 artifact: model_1/WCE_VGG16_v1.keras
- SHA-256 verification is required before v1 loading.
- Missing or modified v1 artifacts are rejected.
- New model weights are excluded from Git and default Docker builds.

The v1 class mapping was verified against its training pipeline.
Legacy artifact provenance remains unverified.

The existing scripts/evaluate_vgg.py utility retains its
patient-ID manifest requirement for independent evaluation.

### Local regression verification

At the model-integration milestone, 369 mandatory tests passed, including eight new model
configuration tests.

The previous 387-test CI result remains historical evidence.

### Limitations

- Patient-level independence remains unverified.
- Clinical validation has not been performed.
- External dataset generalization remains untested.
- Model redistribution permissions remain unverified.
- Authenticated v1 MySQL E2E passed locally on Windows Python 3.12 using Flask's test client. Live production deployment remains unverified.

## Security status and limitations

The hardened application improves credential configuration, password hashing, CSRF, login throttling, basic upload validation and user-scoped reporting. It is **not production-ready**. The outstanding issues include:

- Identified sensitive Git history was rewritten and local credentials were rotated. External credential rotation and historical exposure impact remain unverified.
- Legacy plaintext-password accounts need verified reset/re-provisioning; no public doctor credential verification workflow exists.
- Production mode (`WCE_PRODUCTION=true`) requires a Redis `RATELIMIT_STORAGE_URI`, secure cookies, and disabled self-signup. The limiter has no in-memory fallback; a Redis outage may cause request failures rather than bypassing throttling. Development mode may use in-memory storage, which is unsuitable for multi-worker production use.
- Uploads have an 8 MiB request limit and configured image-dimension checks (20 million pixels; 8192 pixels per edge), but these do not guarantee hard CPU/memory/inference limits. Temporary uploads are deleted on the normal completion path; deletion failures, legacy stored images, and retention/access policies still need review.
- Legacy model class mapping, clinical performance, medical-data privacy and **real-world deployment infrastructure** remain unverified; Docker startup was validated only inside isolated GitHub CI.

See [SECURITY.md](SECURITY.md) and [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md) for details.

**Status:** Historical security CI passed 387 tests and seven jobs; model integration is merged and portfolio-polish local validation is recorded above. Portfolio-polish remote CI passed all 14 checks on the validated revision. Research/portfolio demo only; not a medical device or clinical decision-support system.

## Repository cleanup

- Removed the obsolete duplicate Flask application and model.
- Removed 20 legacy academic PDFs and reference templates.
- Preserved the primary Flask application and VGG16 model.
- Preserved all three training notebooks with their original cell sources.
- Removed 64 stored notebook outputs and reset execution counts.
- The earlier cleanup was validated against a 24-test legacy suite; the historical security baseline is the 387-test CI run above.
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
