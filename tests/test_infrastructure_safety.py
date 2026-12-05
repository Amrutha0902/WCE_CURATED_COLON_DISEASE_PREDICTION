
"""Regression tests for test isolation and mandatory CI execution."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent


def isolated_environment():
    env = os.environ.copy()

    for key in (
        "PYTEST_ADDOPTS",
        "PYTEST_PLUGINS",
        "PYTHONPATH",
        "DB_PASSWORD",
        "FLASK_SECRET_KEY",
    ):
        env.pop(key, None)

    env.update({
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "WCE_MYSQL_TEST": "0",
        "WCE_E2E_TEST": "0",
        "WCE_REDIS_TEST": "0",
        "DB_HOST": "127.0.0.1",
        "DB_NAME": "colon_disease_db_test",
        "DB_USER": "wce_ci_test",
        "DB_PASSWORD": "synthetic-test-password",
        "WCE_TEST_REDIS_URI": "redis://127.0.0.1:6379/15",
    })

    return env


def run_probe(tmp_path, source, overrides=None,
              mandatory=False, collect_only=False,
              extra_source=None):

    shutil.copy2(
        ROOT / "conftest.py",
        tmp_path / "conftest.py",
    )

    probe = tmp_path / "test_probe.py"

    probe.write_text(
        "import pytest\n\n" + source + "\n",
        encoding="utf-8",
    )

    env = isolated_environment()
    env.update(overrides or {})

    command = [
        sys.executable, "-m", "pytest",
        "-q", "-p", "no:cacheprovider",
        "--basetemp", str(tmp_path / "runtime"),
    ]

    if mandatory:
        command.append("--require-no-skips")

    if collect_only:
        command.append("--collect-only")

    command.append(str(probe))

    if extra_source is not None:
        extra = tmp_path / "test_extra.py"
        extra.write_text(extra_source, encoding="utf-8")
        command.append(str(extra))

    return subprocess.run(
        command,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.mark.parametrize(
    "overrides,message",
    [
        (
            {"WCE_MYSQL_TEST": "1",
             "DB_NAME": "colon_disease_db"},
            "Refusing non-disposable test database",
        ),
        (
            {"WCE_MYSQL_TEST": "1",
             "DB_HOST": "192.0.2.100"},
            "Only local test database hosts are permitted",
        ),
        (
            {"WCE_MYSQL_TEST": "1", "DB_PASSWORD": ""},
            "Missing required test setting: DB_PASSWORD",
        ),
        (
            {"WCE_MYSQL_TEST": "1", "DB_USER": ""},
            "Missing required test setting: DB_USER",
        ),
        (
            {"WCE_E2E_TEST": "1",
             "DB_NAME": "colon_disease_db"},
            "Refusing non-disposable test database",
        ),
        (
            {"WCE_REDIS_TEST": "1",
             "WCE_TEST_REDIS_URI": "redis://127.0.0.1:6379/0"},
            "Only the dedicated local CI Redis database is allowed",
        ),
        (
            {"WCE_MYSQL_TEST": "1", "DB_USER": "root"},
            "Administrative database accounts are not permitted",
        ),
        (
            {"WCE_E2E_TEST": "1", "DB_USER": "root"},
            "Administrative database accounts are not permitted",
        ),
    ],
    ids=[
        "unsafe-database",
        "external-database-host",
        "missing-password",
        "missing-username",
        "unsafe-e2e-database",
        "unsafe-redis-database",
        "mysql-root",
        "e2e-root",
    ],
)
def test_unsafe_environment_rejected_before_collection(
    tmp_path, overrides, message
):
    result = run_probe(
        tmp_path,
        "raise AssertionError('UNSAFE_COLLECTION_REACHED')",
        overrides=overrides,
        collect_only=True,
    )

    output = result.stdout + result.stderr

    assert result.returncode == 4, output
    assert message in output
    assert "UNSAFE_COLLECTION_REACHED" not in output


def test_environment_isolation_before_collection(tmp_path):
    source = """
import os
import dotenv

assert os.environ["PYTHON_DOTENV_DISABLED"] == "1"
assert os.environ["WCE_PRODUCTION"] == "false"
assert os.environ["COOKIE_SECURE"] == "false"
assert os.environ["WCE_ALLOW_SELF_SIGNUP"] == "false"
assert os.environ["RATELIMIT_STORAGE_URI"] == "memory://"
assert os.environ["KERAS_BACKEND"] == "tensorflow"
assert os.environ["DB_NAME"] == "colon_disease_db_test"
assert os.environ["DB_USER"] == "disabled_test_user"
assert os.environ["DB_HOST"] == "127.0.0.1"
assert os.environ["DB_PASSWORD"] == "disabled-test-password"
assert os.environ["FLASK_SECRET_KEY"] != "unsafe-inherited-key"
assert dotenv.load_dotenv() is False

def test_probe():
    assert True
"""

    result = run_probe(
        tmp_path,
        source,
        overrides={
            "WCE_PRODUCTION": "true",
            "COOKIE_SECURE": "true",
            "WCE_ALLOW_SELF_SIGNUP": "true",
            "RATELIMIT_STORAGE_URI": "redis://192.0.2.100:6379/0",
            "DB_HOST": "192.0.2.100",
            "DB_NAME": "colon_disease_db",
            "DB_USER": "root",
            "FLASK_SECRET_KEY": "unsafe-inherited-key",
            "KERAS_BACKEND": "jax",
        },
        mandatory=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "source,mandatory,expected",
    [
        ("def test_probe(): assert True", True, 0),
        ("def test_probe(): assert False", True, 1),
        ("def test_probe(): pytest.skip('skip')", True, 1),
        ("@pytest.mark.skip(reason='skip')\ndef test_probe(): pass",
         True, 1),
        ("@pytest.mark.xfail(reason='xfail')\ndef test_probe(): assert False",
         True, 1),
        ("@pytest.mark.xfail(reason='xpass', strict=False)\ndef test_probe(): pass",
         True, 1),
        ("def test_probe(): pytest.skip('optional')", False, 0),
        ("pytest.skip('collection', allow_module_level=True)", True, 5),
        ("value = 1", True, 5),
        ("@pytest.fixture\ndef resource(): pytest.skip('setup skip')\n"
         "def test_probe(resource): pass", True, 1),
    ],
    ids=[
        "pass",
        "failure",
        "runtime-skip",
        "marker-skip",
        "xfail",
        "xpass",
        "optional-skip",
        "collection-skip",
        "empty-suite",
        "fixture-skip",
    ],
)
def test_mandatory_execution_gate(
    tmp_path, source, mandatory, expected
):
    result = run_probe(
        tmp_path,
        source,
        mandatory=mandatory,
    )

    assert result.returncode == expected, result.stdout + result.stderr


def test_mixed_collection_skip_fails_mandatory_gate(tmp_path):
    result = run_probe(
        tmp_path,
        "def test_probe(): assert True",
        mandatory=True,
        extra_source=(
            "import pytest\n"
            "pytest.skip('collection skip', allow_module_level=True)\n"
        ),
    )

    output = result.stdout + result.stderr

    assert result.returncode == 1, output
    assert "Mandatory test execution violated" in output
    assert "1 passed" in output
    assert "1 skipped" in output


def test_collection_without_optional_dependencies(tmp_path):
    project = ROOT.parent

    script = """
import sys
import importlib.abc
import pytest

blocked = {
    "mysql", "numpy", "tensorflow",
    "keras", "pandas", "PIL", "redis",
}

attempts = []

class BlockOptionalDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in blocked:
            attempts.append(fullname)
            raise ModuleNotFoundError(
                "Blocked optional dependency: " + fullname
            )
        return None

preloaded = [
    name for name in sys.modules
    if name.split(".")[0] in blocked
]

assert not preloaded, preloaded

sys.meta_path.insert(0, BlockOptionalDependencies())

result = pytest.main([
    "tests",
    "--collect-only",
    "-q",
    "-p", "no:cacheprovider",
    "--basetemp", sys.argv[1],
])

assert not attempts, attempts
sys.exit(int(result))
"""

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(tmp_path / "collection"),
        ],
        cwd=project,
        env=isolated_environment(),
        capture_output=True,
        text=True,
        timeout=60,
    )

    output = result.stdout + result.stderr

    assert result.returncode == 0, output
    assert "test_full_e2e.py::" in output
    assert "test_mysql_integration.py::" in output
    assert "test_model_smoke.py::" in output
    assert "test_redis_integration.py::" in output
    assert "tests collected" in output
