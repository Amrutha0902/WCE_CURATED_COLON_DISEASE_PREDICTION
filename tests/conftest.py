"""Shared safety controls for isolated and integration tests."""

import os

import pytest


def pytest_addoption(parser):
    """Allow CI to reject skipped and expected-failure tests."""
    parser.addoption(
        "--require-no-skips",
        action="store_true",
        default=False,
        help="Fail if any required test is skipped or xfailed.",
    )


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session, exitstatus):
    """Prevent incomplete test execution from passing CI."""
    if not session.config.getoption("--require-no-skips"):
        return

    reporter = session.config.pluginmanager.get_plugin(
        "terminalreporter"
    )

    if reporter is None:
        if exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
        return

    incomplete = {
        category: len(reporter.stats.get(category, []))
        for category in ("skipped", "xfailed", "xpassed")
    }

    if any(incomplete.values()):
        reporter.write_sep(
            "=",
            f"Mandatory test execution violated: {incomplete}",
        )
        if exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_configure(config):
    """Establish test safety before collecting test modules."""
    import dotenv

    patch = pytest.MonkeyPatch()
    config.add_cleanup(patch.undo)

    patch.setattr(
        dotenv,
        "load_dotenv",
        lambda *args, **kwargs: False,
    )

    safe_values = {
        "PYTHON_DOTENV_DISABLED": "1",
        "KERAS_BACKEND": "tensorflow",
        "WCE_PRODUCTION": "false",
        "COOKIE_SECURE": "false",
        "WCE_ALLOW_SELF_SIGNUP": "false",
        "RATELIMIT_STORAGE_URI": "memory://",
        "FLASK_SECRET_KEY": (
            "isolated-test-only-signing-key-not-for-production"
        ),
    }

    for variable, value in safe_values.items():
        patch.setenv(variable, value)

    database_enabled = (
        os.getenv("WCE_MYSQL_TEST") == "1"
        or os.getenv("WCE_E2E_TEST") == "1"
    )

    if database_enabled:
        if os.getenv("DB_USER", "").strip().lower() == "root":
            raise pytest.UsageError(
                "Administrative database accounts are not permitted"
            )

        if os.getenv("DB_NAME") != "colon_disease_db_test":
            raise pytest.UsageError(
                "Refusing non-disposable test database"
            )

        if os.getenv("DB_HOST") not in ("localhost", "127.0.0.1"):
            raise pytest.UsageError(
                "Only local test database hosts are permitted"
            )

        for variable in ("DB_USER", "DB_PASSWORD"):
            if not os.getenv(variable):
                raise pytest.UsageError(
                    f"Missing required test setting: {variable}"
                )
    else:
        patch.setenv("DB_HOST", "127.0.0.1")
        patch.setenv("DB_NAME", "colon_disease_db_test")
        patch.setenv("DB_USER", "disabled_test_user")
        patch.setenv("DB_PASSWORD", "disabled-test-password")

    if os.getenv("WCE_REDIS_TEST") == "1":
        if os.getenv("WCE_TEST_REDIS_URI") != (
            "redis://127.0.0.1:6379/15"
        ):
            raise pytest.UsageError(
                "Only the dedicated local CI Redis database is allowed"
            )


@pytest.fixture(autouse=True, scope="session")
def safe_test_environment():
    """Preserve the shared fixture interface."""
    assert os.getenv("PYTHON_DOTENV_DISABLED") == "1"
    yield


@pytest.fixture(scope="session")
def verify_disposable_database(safe_test_environment):
    """Verify the actual connection before allowing test writes."""
    def verify(connection):
        cursor = connection.cursor()
        try:
            cursor.execute("SELECT DATABASE(), CURRENT_USER()")
            database, account = cursor.fetchone()

            if database != "colon_disease_db_test":
                pytest.fail("Connected to an unexpected database")

            expected_user = os.environ["DB_USER"]

            if account.rsplit("@", 1)[0] != expected_user:
                pytest.fail("Connected using an unexpected database account")
        finally:
            cursor.close()

    return verify
