# Security Policy and Engineering Assessment

## 1. Application Scope

This application is a research and portfolio demonstration.

It is not clinically validated, approved for patient care, or certified for healthcare production deployment.

## 2. Historical Credential Exposure

Previous repository history contained database credentials, a Flask signing secret and a default plaintext account.

Treat all historically exposed credentials as compromised.

Remediation performed:

- Removed hardcoded application credentials.
- Removed seeded default account credentials.
- Rewrote repository history to remove identified sensitive content.
- Local Git history secret scan reported zero findings.
- Local database credentials and Flask signing secret were rotated.
- GitHub Support confirmed cleanup of historical pull-request references.
- Historical pull-request references were subsequently checked and returned HTTP 404.

These actions cannot revoke previously downloaded copies, external clones, forks or backups.

External deployment credentials, historical database access and incident impact remain unverified.

## 3. Implemented Security Controls

| Control | Implementation status |
| --- | --- |
| Password hashing | Werkzeug hashes verified in tests and disposable MySQL integration |
| CSRF protection | Implemented and locally tested |
| Login and inference throttling | Per-IP login limits, per-account protection and inference throttling verified in regression tests |
| Shared Redis rate limiting | Configured; integration tests passed in CI |
| Redis failure handling | Configured without memory fallback |
| Secure session cookies | Required in production mode |
| Server-side session registry | 256-bit random IDs, SHA-256-derived storage keys, username/password-hash fingerprint binding, constant-time comparison, eight-hour TTL, logout revocation |
| Account validity checks | Locally tested |
| POST-only logout | Locally tested |
| User-scoped reporting | Locally tested |
| Generic error responses | Tested for analytics and reporting |
| HTTP security headers | Implemented |
| Upload validation | Implemented and locally tested |
| Temporary image cleanup | Implemented on successful processing |
| Prediction metadata minimization | Implemented |
| Public doctor registration | Disabled by default |
| Non-root Docker execution | Configured; runtime verification passed in CI |
| Dependency vulnerability scanning | Both Linux lock audits found no known vulnerabilities in workflow #123 |
| Static security analysis | Bandit found no issues within the configured scan scope in workflow #123 |

### Server-side session design

Flask's signed session cookie carries a session reference and authentication metadata, but it is **not** the sole authorization authority. `SessionRegistry` generates 32 random bytes (`secrets.token_hex(32)`), indexes entries by SHA-256-derived storage keys, and binds each entry to the canonical username and a fingerprint derived using HMAC-SHA256 from the current stored password hash and the Flask signing secret. Protected requests confirm the account and the registry entry. Constant-time comparisons are used for binding validation. Password changes invalidate previously issued session fingerprints; POST logout removes the registry entry. Default expiry is eight hours.

Process-local memory uses a lock and monotonic expiry; Redis (`redis://` or `rediss://`) stores shared entries with a TTL and allows cross-process invalidation. **Process-local sessions cannot be shared across Gunicorn workers.** Redis failures do not silently become successful authorizations. Although password reset invalidates the fingerprint, old registry records can remain stored until expiry. Deployment-level revocation, monitoring, scaling and Redis availability still need operational validation.

### Model artifact security

- Explicit model-version allowlist.
- Legacy model remains the default.
- Unsupported versions are rejected.
- Missing or modified v1 artifacts fail closed.
- SHA-256 verification before v1 deserialization.
- Keras safe-mode loading requested.
- New weights excluded from Git and default Docker builds.

At the model-integration milestone, eight model configuration tests and 369 combined local
regression tests passed. Configuration tests use isolated
fixtures; actual inference was verified separately.

### Portfolio interface and publication safeguards

Password visibility controls remask fields on page exit; server-side authentication and CSRF remain authoritative. Client-side duplicate-submit prevention is not server-side idempotency. Busy inference and model exceptions have regression-tested recovery paths. Public screenshots must exclude credentials, identifying records and unauthorized medical images or illustrations.

## 4. Production Configuration

Production mode requires:

- WCE_PRODUCTION=true
- RATELIMIT_STORAGE_URI using redis:// or rediss://
- COOKIE_SECURE=true
- WCE_ALLOW_SELF_SIGNUP=false
- A unique Flask signing secret

The rate limiter does not silently fall back to in-memory storage when Redis is unavailable.

Production infrastructure must additionally provide:

- HTTPS and trusted proxy configuration.
- Restricted database credentials.
- Redis authentication and restricted networking.
- TLS where appropriate.
- Monitoring and secure secret management.
- Database backups and recovery procedures.

The application does not automatically provision these services.

## 5. Account Management

Legacy plaintext passwords are intentionally rejected.

Existing accounts require trusted administrator-led reset or re-provisioning.

The scripts/admin_reset_password.py utility supports an operator-only password reset.

Usage:

    python scripts/admin_reset_password.py --username ACCOUNT

The operator must verify identity out of band and explicitly configure:

    WCE_ADMIN_RESET_CONFIRM=I_VERIFIED_IDENTITY

This utility does not verify medical qualifications or automatically revoke every existing session.

Unverified self-registration is permitted only for isolated disposable demonstrations.

## 6. Medical Image and Data Protection

Implemented controls:

- Eight MiB request limit.
- JPEG and PNG image validation.
- Maximum image size of 20 million pixels.
- Maximum dimension of 8192 pixels per edge.
- Random temporary upload filenames.
- Temporary image removal on successful processing.
- Empty filename and image-path fields for new predictions.
- User-scoped analytics and CSV reporting.

Legacy images, records and backups are not automatically deleted.

Temporary file deletion failures remain possible.

These controls do not guarantee hard inference CPU, memory or execution-time limits.

Do not upload real patient data.

## 7. Data Retention

The retention utility supports previewing eligible prediction metadata:

    python scripts/retention_predictions.py --days 90 --database YOUR_DB_NAME

Execution requires explicit authorization, backup, an approved retention policy and the confirmation variable:

    WCE_RETENTION_DELETE_CONFIRM=DELETE_EXPIRED_PREDICTIONS_FROM_YOUR_DB_NAME

Deletion requires the explicit --execute flag.

The example 90-day period is not a healthcare retention recommendation.

The utility does not automatically remove image files, user accounts or backups.

## 8. Security verification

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

**Verified baseline:** [Security regression checks #123, run 47543597277](https://github.com/Amrutha0902/WCE_CURATED_COLON_DISEASE_PREDICTION/actions/runs/47543597277), December 5, 2026, on commit `e8c74ed` / `feature/wce-security-reliability`. **7/7 CI jobs succeeded**.

| Mandatory test suite | Passed |
| --- | ---: |
| Security, session registry and infrastructure safety | 359 |
| Disposable MySQL integration with restricted credentials | 11 |
| Redis integration | 14 |
| Real VGG model smoke | 2 |
| Synthetic end-to-end HTTP/model/MySQL | 1 |
| **Total** | **387** |

All required pytest suites used `--require-no-skips`; the security suite logged one non-failing Pillow validation warning. Both Linux lock audits identified no known vulnerabilities, Bandit reported no issues in its configured source scan, and the Docker CI job verified image build, isolated startup, HTTP readiness, non-root execution and Redis connectivity. Passing CI does not certify the system against undiscovered vulnerabilities, clinical risk or production threats.

`tests/conftest.py` disables `.env` loading during pytest, sets isolated environment values, rejects non-disposable MySQL schemas/administrative DB users for opt-in tests, and restricts Redis integration to the dedicated CI database 15. These guardrails are not a substitute for deployment access controls.

## 9. Outstanding Security and Operational Risks

| Priority | Outstanding requirement |
| --- | --- |
| Critical | Verify external credential rotation and historical exposure impact |
| High | Complete verified account provisioning and legacy account review |
| High | Verify legacy model labels and independently validate patient-disjoint performance |
| High | Establish medical-data privacy and retention governance |
| High | Isolate inference with hard resource limits |
| High | Monitor Redis availability and validate failure handling in deployment |
| High | Assess real deployment infrastructure beyond isolated CI Docker checks |
| Medium | Configure trusted proxies, HTTPS and operational monitoring |
| Medium | Conduct independent penetration testing |
| Low | Review CI action versions and dependency maintenance |

## 10. Release Status

The previous security-hardening baseline passed 387 tests
and seven CI jobs and was merged into main.

The model-integration branch passed 369 local regression tests.
Authenticated v1 MySQL E2E passed locally using a restricted test account. Test records were cleaned up and the temporary account was removed. PR #6 was merged into main and post-merge CI run 47644056829 succeeded. Portfolio-polish remote CI passed all 14 checks on the validated revision.

Passing engineering tests does not establish clinical efficacy, regulatory compliance or complete production security.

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
