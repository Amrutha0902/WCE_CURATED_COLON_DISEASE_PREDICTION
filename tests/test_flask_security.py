"""Flask request-level security tests using isolated model/database substitutes.

These tests exercise Flask routes/CSRF/session/rate-limits. They are NOT real MySQL
or neural-network integration tests.
"""
import importlib.util
import io
import re
import sys
import types
from pathlib import Path

import pytest
from werkzeug.security import check_password_hash

ROOT = Path(__file__).resolve().parents[1]


class FakeCursor:
    def __init__(self, users):
        self.users = users
        self.result = None

    def execute(self, query, params=()):
        sql = " ".join(query.split())
        if sql.startswith("SELECT * FROM users WHERE username"):
            self.result = (params[0],) if params[0] in self.users else None
        elif sql.startswith("SELECT username FROM users"):
            self.result = (
                (params[0],)
                if params[0] in self.users else None
            )
        elif sql.startswith("SELECT password FROM users"):
            entry = self.users.get(params[0])
            self.result = (entry["password"],) if entry and entry["role"] == params[1] else None
        elif sql.startswith("INSERT INTO users"):
            name, hashed, role = params
            self.users[name] = {"password": hashed, "role": role}
            self.result = None
        else:
            raise AssertionError(f"Unexpected SQL in test: {sql[:100]}")

    def fetchone(self):
        return self.result

    def close(self):
        pass


class FakeConnection:
    def __init__(self, users):
        self.users = users

    def cursor(self):
        return FakeCursor(self.users)

    def commit(self):
        pass

    def close(self):
        pass


@pytest.fixture
def application(monkeypatch):
    # Installing entire JAX/Keras/DB/ML model is unnecessary for isolated HTTP
    # tests; stub external integration boundaries before importing the real app.
    monkeypatch.setenv("FLASK_SECRET_KEY", "unit-testing-only-secret-not-for-production-12345")
    monkeypatch.setenv("COOKIE_SECURE", "false")
    monkeypatch.setenv("WCE_ALLOW_SELF_SIGNUP", "true")

    keras = types.ModuleType("keras")
    keras.__path__ = []
    preprocessing = types.ModuleType("keras.preprocessing")
    preprocessing.__path__ = []
    image = types.ModuleType("keras.preprocessing.image")
    image.load_img = lambda *a, **k: None
    image.img_to_array = lambda *a, **k: None
    models = types.ModuleType("keras.models")
    models.load_model = lambda path, **kwargs: object()
    for name, mod in [
        ("keras", keras), ("keras.preprocessing", preprocessing),
        ("keras.preprocessing.image", image), ("keras.models", models)
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    mysql = types.ModuleType("mysql")
    mysql.__path__ = []
    connector = types.ModuleType("mysql.connector")
    class DatabaseError(Exception):
        pass
    connector.Error = DatabaseError
    connector.connect = lambda **kwargs: None
    mysql.connector = connector
    monkeypatch.setitem(sys.modules, "mysql", mysql)
    monkeypatch.setitem(sys.modules, "mysql.connector", connector)

    pandas = types.ModuleType("pandas")
    monkeypatch.setitem(sys.modules, "pandas", pandas)

    spec = importlib.util.spec_from_file_location("wce_test_application", ROOT / "app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.app.config.update(TESTING=True, RATELIMIT_ENABLED=True)
    users = {}
    monkeypatch.setattr(module, "get_db_connection", lambda: FakeConnection(users))
    monkeypatch.setattr(module, "account_session_fingerprint", lambda username: ('test-fingerprint' if username in users or username == 'test-doctor' else None))
    return module.app, users




def _register_test_session(app, sess):
    """Register synthetic authentication using the real session registry."""
    module = app.view_functions["analysis"].__wrapped__.__globals__
    registry = module["session_registry"]

    sess["session_id"] = registry.create(
        sess["username"],
        sess["account_fingerprint"],
    )
    sess.permanent = True


def csrf_token(client, page="/"):
    response = client.get(page)
    assert response.status_code == 200
    match = re.search(rb'name="csrf_token"\s+value="([^"]+)"', response.data)
    assert match, f"CSRF token missing from {page}"
    return match.group(1).decode()


def test_registration_and_login_use_hashes(application):
    app, users = application
    with app.test_client() as client:
        token = csrf_token(client, "/signup-page")
        response = client.post("/signup", data={
            "signup_username": "alice",
            "signup_password": "a-good-password-1234",
            "signup_confirm_password": "a-good-password-1234",
            "csrf_token": token,
        })
        assert response.status_code == 200
        assert "alice" in users
        hashed = users["alice"]["password"]
        assert hashed != "a-good-password-1234"
        assert check_password_hash(hashed, "a-good-password-1234")
        token = csrf_token(client, "/")
        response = client.post("/login-home", data={
            "login_username": "alice",
            "login_password": "a-good-password-1234",
            "csrf_token": token,
        })
        assert response.status_code == 200
        with client.session_transaction() as session:
            assert session["account_fingerprint"] == "test-fingerprint"
            assert session["username"] == "alice"
            assert session["logged_in"] is True


def test_login_rejects_legacy_plaintext_and_wrong_password(application):
    app, users = application
    users["old"] = {"password": "legacy-plaintext-example", "role": "doctor"}
    with app.test_client() as client:
        token = csrf_token(client, "/")
        response = client.post("/login-home", data={
            "login_username": "old",
            "login_password": "legacy-plaintext-example",
            "csrf_token": token,
        })
        assert response.status_code == 200
        assert b"Invalid username or password" in response.data
        with client.session_transaction() as session:
            assert "logged_in" not in session


def test_post_requires_csrf(application):
    app, _users = application
    with app.test_client() as client:
        response = client.post("/login-home", data={
            "login_username": "user", "login_password": "password",
        })
        assert response.status_code == 400


def test_login_is_rate_limited(application, monkeypatch):
    import inspect

    app, _users = application

    namespace = inspect.unwrap(
        app.view_functions["login_home"]
    ).__globals__

    original = namespace["resolve_login_account"]
    calls = []

    def tracked_lookup(username):
        calls.append(username)
        return original(username)

    monkeypatch.setitem(
        namespace, "resolve_login_account", tracked_lookup
    )

    with app.test_client() as client:
        token = csrf_token(client, "/")
        outcomes = []

        for index in range(6):
            response = client.post(
                "/login-home",
                data={
                    "login_username": f"absent_{index}",
                    "login_password": "incorrect",
                    "csrf_token": token,
                },
            )

            outcomes.append(response.status_code)

        assert outcomes == [200] * 5 + [429]
        assert calls == [
            f"absent_{index}" for index in range(5)
        ], "IP throttling must precede account lookup"


@pytest.mark.parametrize("filename,data", [
    ("../../malicious.txt", b"not an image"),
    ("pretend.jpg", b"not actually a jpeg"),
])
def test_upload_rejects_invalid_files(application, filename, data):
    app, _users = application
    with app.test_client() as client:
        with client.session_transaction() as session:
            session["username"] = "test-doctor"
            session["logged_in"] = True
            session["account_fingerprint"] = "test-fingerprint"
            _register_test_session(app, session)
        token = csrf_token(client, "/predict")
        response = client.post("/result", data={
            "csrf_token": token,
            "image": (io.BytesIO(data), filename),
        })
        assert response.status_code == 400


def test_doctor_self_signup_is_disabled_by_default(application, monkeypatch):
    app, _users = application
    monkeypatch.delenv("WCE_ALLOW_SELF_SIGNUP", raising=False)
    with app.test_client() as client:
        assert client.get("/signup-page").status_code == 403
        token = csrf_token(client, "/")
        response = client.post("/signup", data={
            "csrf_token": token,
            "signup_username": "unverified",
            "signup_password": "long-password-12345",
            "signup_confirm_password": "long-password-12345",
        })
        assert response.status_code == 403


def test_auth_guard_rejects_session_without_username(application):
    app, _users = application
    with app.test_client() as client:
        with client.session_transaction() as sess:
            sess["logged_in"] = True
            sess["account_fingerprint"] = "test-fingerprint"
        assert client.get("/analysis").status_code == 200
        assert b"auth" in client.get("/analysis").data.lower()
        assert client.get("/predict").status_code in (302, 303)


def test_analysis_exception_does_not_disclose_internal_details(application, monkeypatch):
    app, _users = application
    module = app.view_functions["analysis"].__wrapped__.__globals__
    class BrokenCursor:
        def execute(self, *args, **kwargs):
            raise RuntimeError("private-db-host-and-secret")

        def close(self):
            pass

    class BrokenConnection:
        def cursor(self):
            return BrokenCursor()

        def close(self):
            pass

    monkeypatch.setitem(module, "get_db_connection", BrokenConnection)
    with app.test_client() as client:
        with client.session_transaction() as sess:
            sess["logged_in"] = True
            sess["username"] = "test-doctor"
            sess["account_fingerprint"] = "test-fingerprint"
            _register_test_session(app, sess)
        response = client.get("/analysis")
        assert response.status_code == 200
        assert b"private-db-host-and-secret" not in response.data
        assert b"temporarily unavailable" in response.data


def test_report_exception_does_not_disclose_internal_details(application, monkeypatch):
    app, _users = application
    module = app.view_functions["download_report"].__wrapped__.__globals__
    class BrokenCursor:
        def execute(self, *args, **kwargs):
            raise RuntimeError("private-db-host-and-secret")

        def close(self):
            pass

    class BrokenConnection:
        def cursor(self):
            return BrokenCursor()

        def close(self):
            pass

    monkeypatch.setitem(module, "get_db_connection", BrokenConnection)
    with app.test_client() as client:
        with client.session_transaction() as sess:
            sess["logged_in"] = True
            sess["username"] = "test-doctor"
            sess["account_fingerprint"] = "test-fingerprint"
            _register_test_session(app, sess)
        response = client.get("/download-report")
        assert response.status_code == 500
        assert b"private-db-host-and-secret" not in response.data
        assert b"temporarily unavailable" in response.data


def test_report_excludes_uploaded_image_identifiers_from_query(application, monkeypatch):
    app, _users = application
    module = app.view_functions["download_report"].__wrapped__.__globals__
    captured = []
    class FakeFrame:
        empty = True
    class CaptureCursor:
        description = [("id",), ("predicted_class",),
                       ("confidence",), ("prediction_timestamp",)]

        def execute(self, query, params):
            captured.append((query, params))

        def fetchall(self):
            return []

        def close(self):
            pass

    class CaptureConnection:
        def cursor(self):
            return CaptureCursor()

        def close(self):
            pass

    class FakeDataFrame:
        @staticmethod
        def from_records(*args, **kwargs):
            return FakeFrame()

    monkeypatch.setitem(module, "get_db_connection", CaptureConnection)
    monkeypatch.setattr(module["pd"], "DataFrame", FakeDataFrame, raising=False)
    with app.test_client() as client:
        with client.session_transaction() as sess:
            sess["logged_in"] = True
            sess["username"] = "test-doctor"
            sess["account_fingerprint"] = "test-fingerprint"
            _register_test_session(app, sess)
        response = client.get("/download-report")
        assert response.status_code == 404
    assert captured
    assert "filename" not in captured[0][0].lower()
    assert "image_path" not in captured[0][0].lower()
    assert captured[0][1] == ("test-doctor",)


def test_logout_requires_post_and_csrf(application):
    app, users = application
    with app.test_client() as client:
        with client.session_transaction() as sess:
            sess['logged_in'] = True
            sess['username'] = 'test-doctor'
            sess['account_fingerprint'] = 'test-fingerprint'
            _register_test_session(app, sess)
        assert client.get('/logout').status_code == 405
        assert client.post('/logout').status_code == 400
        token = csrf_token(client, '/')
        assert client.post('/logout', data={'csrf_token': token}).status_code in (302, 303)
        with client.session_transaction() as sess:
            assert 'logged_in' not in sess


def test_revoked_account_session_cannot_access_reports(application):
    app, users = application
    with app.test_client() as client:
        with client.session_transaction() as sess:
            sess['logged_in'] = True
            sess['username'] = 'revoked-doctor'
            sess['account_fingerprint'] = 'old-fingerprint'
            _register_test_session(app, sess)
        assert client.get('/download-report').status_code == 401
        with client.session_transaction() as sess:
            assert 'logged_in' not in sess


def test_logout_invalidates_previously_issued_cookie(application):
    from werkzeug.security import generate_password_hash

    app, users = application

    users["replay-test-doctor"] = {
        "password": generate_password_hash("synthetic-test-password-123"),
        "role": "doctor",
    }

    client = app.test_client()

    token = csrf_token(client, "/")

    response = client.post("/login-home", data={
        "login_username": "replay-test-doctor",
        "login_password": "synthetic-test-password-123",
        "csrf_token": token,
    })

    assert response.status_code == 200

    with client.session_transaction() as sess:
        assert sess["logged_in"] is True
        assert sess["username"] == "replay-test-doctor"

    assert client.get("/predict").status_code == 200

    token = csrf_token(client, "/")

    cookie_name = app.config["SESSION_COOKIE_NAME"]
    original_cookie = client.get_cookie(cookie_name)

    assert original_cookie is not None

    response = client.post("/logout", data={
        "csrf_token": token,
    })

    assert response.status_code in (302, 303)

    assert client.get("/predict").status_code in (302, 303, 401, 403)

    replay_client = app.test_client()

    replay_client.set_cookie(
        cookie_name,
        original_cookie.value,
        domain="localhost",
    )

    replay_response = replay_client.get("/predict")

    assert replay_response.status_code in (302, 303, 401, 403), (
        "Previously issued session cookie remains valid after logout"
    )


def test_login_account_rate_limit_across_ips(application):
    from werkzeug.security import generate_password_hash

    app, users = application

    username = "synthetic-rate-limit-doctor"

    users[username] = {
        "password": generate_password_hash("synthetic-valid-password-123"),
        "role": "doctor",
    }

    outcomes = []

    for index in range(1, 7):
        client = app.test_client()
        token = csrf_token(client, "/")

        response = client.post(
            "/login-home",
            data={
                "login_username": username,
                "login_password": "synthetic-wrong-password",
                "csrf_token": token,
            },
            environ_overrides={
                "REMOTE_ADDR": f"192.0.2.{index}"
            },
        )

        outcomes.append(response.status_code)

        with client.session_transaction() as sess:
            assert "logged_in" not in sess

    print("Cross-IP login outcomes:", outcomes)

    assert outcomes[:5] == [200] * 5
    assert outcomes[5] == 429, (
        "Account-level rate limiting missing across client IPs"
    )


def test_authenticated_inference_rate_limit(application, monkeypatch, tmp_path):
    import numpy as np
    from PIL import Image
    from types import SimpleNamespace

    app, _users = application
    module = app.view_functions["result"].__wrapped__.__globals__
    calls = []
    saved = []

    def predict(batch):
        calls.append(batch.shape)
        return np.array([[0.7, 0.1, 0.1, 0.1]])

    def save(**kwargs):
        saved.append(kwargs)
        return True

    monkeypatch.setitem(module, "__file__", str(tmp_path / "app.py"))
    monkeypatch.setitem(module, "model", SimpleNamespace(predict=predict))
    monkeypatch.setitem(module, "load_img", lambda *a, **k: None)
    monkeypatch.setitem(module, "img_to_array", lambda *a, **k: np.zeros((224, 224, 3), dtype=np.float32))
    monkeypatch.setitem(module, "save_prediction_to_db", save)

    client = app.test_client()

    with client.session_transaction() as sess:
        sess["username"] = "test-doctor"
        sess["logged_in"] = True
        sess["account_fingerprint"] = "test-fingerprint"
        _register_test_session(app, sess)

    token = csrf_token(client, "/predict")
    outcomes = []

    for _ in range(6):
        buffer = io.BytesIO()
        Image.new("RGB", (32, 32)).save(buffer, format="PNG")
        buffer.seek(0)

        response = client.post("/result", data={
            "csrf_token": token,
            "image": (buffer, "synthetic.png"),
        }, content_type="multipart/form-data")

        outcomes.append(response.status_code)

    print("Inference HTTP outcomes:", outcomes)
    print("Model invocations:", len(calls))
    print("Persistence invocations:", len(saved))

    assert not list((tmp_path / "uploads").iterdir())
    assert outcomes[:5] == [200] * 5
    assert outcomes[5] == 429, "Inference rate limiting missing"
    assert len(calls) == 5
    assert len(saved) == 5


def test_inference_concurrency_limit(application, monkeypatch, tmp_path):
    import numpy as np
    from PIL import Image
    from types import SimpleNamespace
    from threading import Event, Lock
    from concurrent.futures import ThreadPoolExecutor

    app, _users = application
    module = app.view_functions["result"].__wrapped__.__globals__

    entered = Event()
    release = Event()
    lock = Lock()
    active = 0
    peak = 0

    def predict(batch):
        nonlocal active, peak

        with lock:
            active += 1
            peak = max(peak, active)
            entered.set()

        try:
            assert release.wait(timeout=10)
            return np.array([[0.7, 0.1, 0.1, 0.1]])
        finally:
            with lock:
                active -= 1

    monkeypatch.setitem(module, "__file__", str(tmp_path / "app.py"))
    monkeypatch.setitem(module, "model", SimpleNamespace(predict=predict))
    monkeypatch.setitem(module, "load_img", lambda *a, **k: None)
    monkeypatch.setitem(module, "img_to_array", lambda *a, **k: np.zeros((224, 224, 3), dtype=np.float32))
    monkeypatch.setitem(module, "save_prediction_to_db", lambda **kwargs: True)

    def request_prediction():
        client = app.test_client()

        with client.session_transaction() as sess:
            sess["username"] = "test-doctor"
            sess["logged_in"] = True
            sess["account_fingerprint"] = "test-fingerprint"
            _register_test_session(app, sess)

        token = csrf_token(client, "/predict")
        buffer = io.BytesIO()
        Image.new("RGB", (32, 32)).save(buffer, format="PNG")
        buffer.seek(0)

        response = client.post("/result", data={
            "csrf_token": token,
            "image": (buffer, "synthetic.png"),
        }, content_type="multipart/form-data")

        return response.status_code

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(request_prediction)

        try:
            assert entered.wait(timeout=5)
            second = executor.submit(request_prediction)

            try:
                second.result(timeout=2)
            except TimeoutError:
                pass
        finally:
            release.set()

        outcomes = [
            first.result(timeout=10),
            second.result(timeout=10),
        ]

    print("Concurrent HTTP outcomes:", outcomes)
    print("Peak concurrent model invocations:", peak)

    assert outcomes[0] == 200
    assert outcomes[1] in (200, 429, 503)
    assert not list((tmp_path / "uploads").iterdir())
    assert peak == 1, "Concurrent model inference is unrestricted"


def test_upload_cleanup_after_unexpected_failure(application, monkeypatch, tmp_path):
    import numpy as np
    from PIL import Image
    from types import SimpleNamespace

    app, _users = application
    module = app.view_functions["result"].__wrapped__.__globals__

    persistence_calls = []

    def fail_save(**kwargs):
        persistence_calls.append(kwargs)
        raise RuntimeError("Synthetic persistence failure")

    monkeypatch.setitem(module, "__file__", str(tmp_path / "app.py"))
    monkeypatch.setitem(
        module, "model",
        SimpleNamespace(
            predict=lambda batch: np.array([[0.7, 0.1, 0.1, 0.1]])
        )
    )
    monkeypatch.setitem(module, "load_img", lambda *a, **k: None)
    monkeypatch.setitem(
        module, "img_to_array",
        lambda *a, **k: np.zeros((224, 224, 3), dtype=np.float32)
    )
    monkeypatch.setitem(module, "save_prediction_to_db", fail_save)

    app.config["PROPAGATE_EXCEPTIONS"] = False

    client = app.test_client()

    with client.session_transaction() as sess:
        sess["username"] = "test-doctor"
        sess["logged_in"] = True
        sess["account_fingerprint"] = "test-fingerprint"
        _register_test_session(app, sess)

    token = csrf_token(client, "/predict")

    buffer = io.BytesIO()
    Image.new("RGB", (32, 32)).save(buffer, format="PNG")
    buffer.seek(0)

    response = client.post("/result", data={
        "csrf_token": token,
        "image": (buffer, "synthetic.png"),
    }, content_type="multipart/form-data")

    remaining = list((tmp_path / "uploads").iterdir())

    print("HTTP status:", response.status_code)
    print("Persistence invocations:", len(persistence_calls))
    print("Remaining temporary uploads:", len(remaining))

    try:
        assert len(persistence_calls) == 1
        assert response.status_code == 503
        assert not remaining, "Temporary upload retained after unexpected failure"
    finally:
        for uploaded_file in remaining:
            uploaded_file.unlink()

@pytest.mark.parametrize("endpoint", [
    "/predict",
    "/analysis",
    "/download-report",
    "/result",
])
@pytest.mark.parametrize("session_values", [
    {},
    {"logged_in": True},
    {"username": "test-doctor"},
    {
        "logged_in": False,
        "username": "test-doctor",
        "account_fingerprint": "test-fingerprint",
    },
    {
        "logged_in": "true",
        "username": "test-doctor",
        "account_fingerprint": "test-fingerprint",
    },
    {
        "logged_in": 1,
        "username": "test-doctor",
        "account_fingerprint": "test-fingerprint",
    },
    {
        "logged_in": True,
        "username": "",
        "account_fingerprint": "test-fingerprint",
    },
    {
        "logged_in": True,
        "username": "test-doctor",
    },
    {
        "logged_in": True,
        "username": "test-doctor",
        "account_fingerprint": "incorrect-fingerprint",
    },
    {
        "logged_in": True,
        "username": "unknown-doctor",
        "account_fingerprint": "test-fingerprint",
    },
], ids=[
    "empty-session",
    "missing-username",
    "missing-login-flag",
    "false-login-flag",
    "string-login-flag",
    "integer-login-flag",
    "empty-username",
    "missing-fingerprint",
    "incorrect-fingerprint",
    "unknown-account",
])
def test_invalid_session_cannot_access_protected_routes(
    application, monkeypatch, endpoint, session_values
):
    app, _users = application

    module = app.view_functions["analysis"].__wrapped__.__globals__
    database_calls = []

    def unexpected_database_access():
        database_calls.append(True)
        raise AssertionError(
            "Invalid session reached protected database operations"
        )

    monkeypatch.setitem(
        module, "get_db_connection", unexpected_database_access
    )

    client = app.test_client()

    with client.session_transaction() as sess:
        sess.update(session_values)

    response = client.get(endpoint)

    if endpoint == "/predict":
        assert response.status_code in (302, 303, 401, 403)
    else:
        assert response.status_code in (200, 302, 303, 401, 403)

        if response.status_code == 200:
            assert b"auth" in response.data.lower()

    assert not database_calls
    assert response.mimetype != "text/csv"
    assert b"const chartData" not in response.data


@pytest.mark.parametrize("endpoint", [
    "/predict",
    "/analysis",
    "/download-report",
    "/result",
])
@pytest.mark.parametrize("fingerprint", [
    None,
    123,
    [],
    {},
], ids=[
    "null-fingerprint",
    "integer-fingerprint",
    "list-fingerprint",
    "dictionary-fingerprint",
])
def test_malformed_fingerprint_fails_closed(
    application, endpoint, fingerprint
):
    app, _users = application

    app.config["PROPAGATE_EXCEPTIONS"] = False

    client = app.test_client()

    with client.session_transaction() as sess:
        sess["logged_in"] = True
        sess["username"] = "test-doctor"
        sess["account_fingerprint"] = fingerprint

    response = client.get(endpoint)

    assert response.status_code in (302, 303, 401, 403), (
        f"Malformed fingerprint produced HTTP {response.status_code}"
    )
    assert response.mimetype != "text/csv"

@pytest.mark.parametrize("endpoint", [
    "/predict",
    "/analysis",
    "/download-report",
    "/result",
])
def test_tampered_session_cookie_is_rejected(application, endpoint):
    from werkzeug.security import generate_password_hash

    app, users = application

    users["integrity-doctor"] = {
        "password": generate_password_hash(
            "synthetic-integrity-password-123"
        ),
        "role": "doctor",
    }

    client = app.test_client()
    token = csrf_token(client, "/")

    response = client.post("/login-home", data={
        "login_username": "integrity-doctor",
        "login_password": "synthetic-integrity-password-123",
        "csrf_token": token,
    })

    assert response.status_code == 200

    with client.session_transaction() as sess:
        assert sess["logged_in"] is True

    assert client.get("/predict").status_code == 200

    cookie_name = app.config["SESSION_COOKIE_NAME"]
    cookie = client.get_cookie(cookie_name)

    assert cookie is not None

    payload, signature = cookie.value.rsplit(".", 1)

    replacement = "A" if signature[0] != "A" else "B"
    tampered = payload + "." + replacement + signature[1:]

    isolated_client = app.test_client()
    isolated_client.set_cookie(
        cookie_name, tampered, domain="localhost"
    )

    response = isolated_client.get(endpoint)

    assert response.status_code in (200, 302, 303, 401, 403)

    if response.status_code == 200:
        assert endpoint != "/predict"
        assert b"auth" in response.data.lower()

    assert response.mimetype != "text/csv"
    assert b"const chartData" not in response.data

    with isolated_client.session_transaction() as sess:
        assert sess.get("logged_in") is not True


@pytest.mark.parametrize("endpoint", [
    "/predict",
    "/analysis",
    "/download-report",
    "/result",
])
def test_expired_session_cookie_is_rejected(
    application, monkeypatch, endpoint
):
    import time
    from werkzeug.security import generate_password_hash
    from itsdangerous import TimestampSigner

    app, users = application

    users["expiry-doctor"] = {
        "password": generate_password_hash(
            "synthetic-expiry-password-123"
        ),
        "role": "doctor",
    }

    client = app.test_client()
    token = csrf_token(client, "/")

    response = client.post("/login-home", data={
        "login_username": "expiry-doctor",
        "login_password": "synthetic-expiry-password-123",
        "csrf_token": token,
    })

    assert response.status_code == 200

    with client.session_transaction() as sess:
        assert sess["logged_in"] is True
        assert sess.permanent is True

    assert client.get("/predict").status_code == 200

    cookie_name = app.config["SESSION_COOKIE_NAME"]
    cookie = client.get_cookie(cookie_name)

    assert cookie is not None

    lifetime = int(
        app.permanent_session_lifetime.total_seconds()
    )

    assert lifetime == 8 * 60 * 60

    future_timestamp = int(time.time()) + lifetime + 60

    monkeypatch.setattr(
        TimestampSigner,
        "get_timestamp",
        lambda self: future_timestamp,
    )

    isolated_client = app.test_client()
    isolated_client.set_cookie(
        cookie_name, cookie.value, domain="localhost"
    )

    response = isolated_client.get(endpoint)

    assert response.status_code in (200, 302, 303, 401, 403)

    if response.status_code == 200:
        assert endpoint != "/predict"
        assert b"auth" in response.data.lower()

    assert response.mimetype != "text/csv"
    assert b"const chartData" not in response.data

    with isolated_client.session_transaction() as sess:
        assert sess.get("logged_in") is not True

def _create_logout_test_account(users, username):
    from werkzeug.security import generate_password_hash

    password = "synthetic-logout-password-123"

    users[username] = {
        "password": generate_password_hash(password),
        "role": "doctor",
    }

    return password


def _authenticated_logout_test_client(app, username, password):
    client = app.test_client()
    token = csrf_token(client, "/")

    response = client.post("/login-home", data={
        "login_username": username,
        "login_password": password,
        "csrf_token": token,
    })

    assert response.status_code == 200

    with client.session_transaction() as sess:
        assert sess["logged_in"] is True
        assert sess["username"] == username

    assert client.get("/predict").status_code == 200

    return client


@pytest.mark.parametrize("endpoint", [
    "/predict",
    "/analysis",
    "/download-report",
    "/result",
])
def test_logout_rejects_old_cookie_across_routes(
    application, endpoint
):
    app, users = application

    username = "logout-replay-doctor"
    password = _create_logout_test_account(users, username)

    client = _authenticated_logout_test_client(
        app, username, password
    )

    token = csrf_token(client, "/predict")
    cookie_name = app.config["SESSION_COOKIE_NAME"]
    cookie = client.get_cookie(cookie_name)

    assert cookie is not None

    response = client.post("/logout", data={
        "csrf_token": token,
    })

    assert response.status_code in (302, 303)

    with client.session_transaction() as sess:
        assert sess.get("logged_in") is not True

    replay_client = app.test_client()

    replay_client.set_cookie(
        cookie_name, cookie.value, domain="localhost"
    )

    response = replay_client.get(endpoint)

    assert response.status_code in (302, 303, 401, 403)

    assert response.mimetype != "text/csv"

    with replay_client.session_transaction() as sess:
        assert sess.get("logged_in") is not True


@pytest.mark.parametrize("same_account", [
    True,
    False,
], ids=[
    "same-account-independent-session",
    "different-account",
])
def test_logout_preserves_independent_authenticated_session(
    application, same_account
):
    app, users = application

    first_username = "first-logout-doctor"

    second_username = (
        first_username if same_account
        else "second-logout-doctor"
    )

    first_password = _create_logout_test_account(
        users, first_username
    )

    second_password = (
        first_password if same_account
        else _create_logout_test_account(
            users, second_username
        )
    )

    first = _authenticated_logout_test_client(
        app, first_username, first_password
    )

    second = _authenticated_logout_test_client(
        app, second_username, second_password
    )

    token = csrf_token(first, "/predict")

    response = first.post("/logout", data={
        "csrf_token": token,
    })

    assert response.status_code in (302, 303)

    with first.session_transaction() as sess:
        assert sess.get("logged_in") is not True

    assert first.get("/predict").status_code in (
        302, 303, 401, 403
    )

    assert second.get("/predict").status_code == 200

    with second.session_transaction() as sess:
        assert sess["logged_in"] is True
        assert sess["username"] == second_username

@pytest.mark.parametrize("overrides", [
    {"signup_username": ""},
    {"signup_username": "   "},
    {"signup_username": "a" * 51},
    {"signup_username": "invalid username"},
    {"signup_username": "invalid@username"},
    {"signup_username": "___"},
    {"signup_password": ""},
    {"signup_confirm_password": ""},
    {
        "signup_password": "a" * 11,
        "signup_confirm_password": "a" * 11,
    },
    {"signup_confirm_password": "different-password"},
], ids=[
    "empty-username",
    "whitespace-username",
    "username-over-50",
    "username-with-space",
    "username-with-symbol",
    "underscore-only-username",
    "empty-password",
    "empty-confirmation",
    "password-under-12",
    "password-mismatch",
])
def test_signup_rejects_invalid_input(application, overrides):
    app, users = application
    client = app.test_client()

    data = {
        "signup_username": "boundary_doctor",
        "signup_password": "synthetic-password-123",
        "signup_confirm_password": "synthetic-password-123",
        "csrf_token": csrf_token(client, "/signup-page"),
    }

    data.update(overrides)

    response = client.post("/signup", data=data)

    assert response.status_code in (200, 400, 422)
    assert not users

    with client.session_transaction() as sess:
        assert sess.get("logged_in") is not True


@pytest.mark.parametrize("username", [
    "a",
    "a" * 50,
    "doctor_123",
], ids=[
    "minimum-username",
    "maximum-username",
    "valid-underscore",
])
def test_signup_accepts_valid_boundaries(application, username):
    app, users = application
    client = app.test_client()
    password = "a" * 12

    response = client.post("/signup", data={
        "signup_username": username,
        "signup_password": password,
        "signup_confirm_password": password,
        "csrf_token": csrf_token(client, "/signup-page"),
    })

    assert response.status_code == 200
    assert username in users
    assert users[username]["role"] == "doctor"
    assert check_password_hash(
        users[username]["password"], password
    )


def test_duplicate_signup_preserves_existing_account(application):
    from werkzeug.security import generate_password_hash

    app, users = application

    original_hash = generate_password_hash(
        "original-password-123"
    )

    users["existing_doctor"] = {
        "password": original_hash,
        "role": "doctor",
    }

    client = app.test_client()

    response = client.post("/signup", data={
        "signup_username": "existing_doctor",
        "signup_password": "replacement-password-123",
        "signup_confirm_password": "replacement-password-123",
        "csrf_token": csrf_token(client, "/signup-page"),
    })

    assert response.status_code in (200, 400, 409, 422)
    assert len(users) == 1
    assert users["existing_doctor"]["password"] == original_hash


@pytest.mark.parametrize("overrides", [
    {"login_username": ""},
    {"login_password": ""},
    {"login_username": "   "},
    {"login_username": "a" * 51},
    {"login_password": "incorrect-password"},
    {"login_username": "unknown_doctor"},
], ids=[
    "empty-username",
    "empty-password",
    "whitespace-username",
    "oversized-username",
    "incorrect-password",
    "unknown-account",
])
def test_login_rejects_invalid_credentials(application, overrides):
    from werkzeug.security import generate_password_hash

    app, users = application
    password = "synthetic-password-123"

    users["boundary_doctor"] = {
        "password": generate_password_hash(password),
        "role": "doctor",
    }

    client = app.test_client()

    data = {
        "login_username": "boundary_doctor",
        "login_password": password,
        "csrf_token": csrf_token(client, "/"),
    }

    data.update(overrides)

    response = client.post("/login-home", data=data)

    assert response.status_code in (200, 400, 401, 403, 422)

    with client.session_transaction() as sess:
        assert sess.get("logged_in") is not True

    assert client.get("/predict").status_code in (
        302, 303, 401, 403
    )


@pytest.mark.parametrize("role", [
    "viewer",
    "patient",
    "admin",
    "",
])
def test_non_doctor_account_cannot_login(application, role):
    from werkzeug.security import generate_password_hash

    app, users = application
    password = "synthetic-password-123"

    users["restricted_account"] = {
        "password": generate_password_hash(password),
        "role": role,
    }

    client = app.test_client()

    response = client.post("/login-home", data={
        "login_username": "restricted_account",
        "login_password": password,
        "csrf_token": csrf_token(client, "/"),
    })

    assert response.status_code in (200, 401, 403)

    with client.session_transaction() as sess:
        assert sess.get("logged_in") is not True


@pytest.mark.parametrize("missing_field", [
    "login_username",
    "login_password",
])
def test_login_rejects_missing_fields(application, missing_field):
    app, users = application
    client = app.test_client()

    data = {
        "login_username": "boundary_doctor",
        "login_password": "synthetic-password-123",
        "csrf_token": csrf_token(client, "/"),
    }

    del data[missing_field]

    response = client.post("/login-home", data=data)

    assert response.status_code in (200, 400, 401, 422)

    with client.session_transaction() as sess:
        assert sess.get("logged_in") is not True

@pytest.mark.parametrize("scenario,filename,expected", [
    ("missing-file", None, 400),
    ("empty-filename", "", 400),
    ("empty-content", "empty.png", 400),
    ("text-content", "fake.jpg", 400),
    ("unsupported-extension", "image.gif", 400),
    ("unsupported-encoding", "image.png", 400),
    ("corrupted-png", "broken.png", 400),
    ("valid-png", "image.png", 200),
    ("valid-jpeg", "image.jpg", 200),
    ("uppercase-extension", "image.PNG", 200),
    ("jpeg-extension", "image.jpeg", 200),
    ("path-traversal", "../../outside.png", 200),
])
def test_upload_content_validation(
    application, monkeypatch, tmp_path,
    scenario, filename, expected
):
    import numpy as np
    from PIL import Image
    from types import SimpleNamespace

    app, _users = application
    module = app.view_functions["result"].__wrapped__.__globals__

    model_calls = []
    persistence_calls = []
    loaded_paths = []

    upload_root = tmp_path / "application"
    upload_root.mkdir()
    upload_dir = upload_root / "uploads"

    def load_image(filepath, **kwargs):
        loaded_paths.append(Path(filepath))
        assert Path(filepath).resolve().parent == upload_dir.resolve()
        assert Path(filepath).is_file()
        assert kwargs["target_size"] == (224, 224)
        return None

    def predict(batch):
        model_calls.append(batch.shape)
        return np.array([[0.7, 0.1, 0.1, 0.1]])

    def save(**kwargs):
        persistence_calls.append(kwargs)
        return True

    monkeypatch.setitem(
        module, "__file__", str(upload_root / "app.py")
    )
    monkeypatch.setitem(module, "load_img", load_image)
    monkeypatch.setitem(
        module, "img_to_array",
        lambda *a, **k: np.zeros(
            (224, 224, 3), dtype=np.float32
        )
    )
    monkeypatch.setitem(
        module, "model", SimpleNamespace(predict=predict)
    )
    monkeypatch.setitem(
        module, "save_prediction_to_db", save
    )

    client = app.test_client()

    with client.session_transaction() as sess:
        sess["username"] = "test-doctor"
        sess["logged_in"] = True
        sess["account_fingerprint"] = "test-fingerprint"
        _register_test_session(app, sess)

    data = {"csrf_token": csrf_token(client, "/predict")}

    if scenario != "missing-file":
        buffer = io.BytesIO()

        if scenario == "text-content":
            buffer.write(b"Not an image")

        elif scenario != "empty-content":
            image_format = "PNG"

            if scenario in ("valid-jpeg", "jpeg-extension"):
                image_format = "JPEG"

            elif scenario in (
                "unsupported-extension",
                "unsupported-encoding"
            ):
                image_format = "GIF"

            Image.new("RGB", (32, 32)).save(
                buffer, format=image_format
            )

            if scenario == "corrupted-png":
                buffer = io.BytesIO(
                    buffer.getvalue()[:24]
                )

        buffer.seek(0)
        data["image"] = (buffer, filename)

    try:
        response = client.post(
            "/result",
            data=data,
            content_type="multipart/form-data"
        )

        assert response.status_code == expected

        if expected == 400:
            assert not model_calls
            assert not persistence_calls
            assert not loaded_paths

        else:
            assert model_calls == [(1, 224, 224, 3)]
            assert len(persistence_calls) == 1
            assert len(loaded_paths) == 1

            saved = persistence_calls[0]

            assert saved["filename"] == ""
            assert saved["image_path"] == ""
            assert saved["username"] == "test-doctor"
            assert saved["predicted_class"] == "Normal"
            assert saved["confidence"] == pytest.approx(0.7)

            assert re.fullmatch(
                r"[0-9a-f]{32}",
                loaded_paths[0].stem
            )

            assert b"Prediction:" in response.data

        assert not list(tmp_path.rglob("*.png"))
        assert not list(tmp_path.rglob("*.jpg"))
        assert not list(tmp_path.rglob("*.jpeg"))
        assert not list(tmp_path.rglob("*.gif"))

        if upload_dir.exists():
            assert not list(upload_dir.iterdir())

    finally:
        for residual in tmp_path.rglob("*"):
            if residual.is_file():
                residual.unlink()

@pytest.mark.parametrize("scenario,width,height,expected", [
    ("width-at-limit", 8192, 1, 200),
    ("width-over-limit", 8193, 1, 400),
    ("height-at-limit", 1, 8192, 200),
    ("height-over-limit", 1, 8193, 400),
    ("pixels-at-limit", 5000, 4000, 200),
    ("pixels-over-limit", 5000, 4001, 400),
    ("request-over-limit", 32, 32, 413),
])
def test_upload_size_and_dimension_boundaries(
    application, monkeypatch, tmp_path,
    scenario, width, height, expected
):
    import numpy as np
    from PIL import Image
    from types import SimpleNamespace

    app, _users = application
    module = app.view_functions["result"].__wrapped__.__globals__

    assert app.config["MAX_CONTENT_LENGTH"] == 8 * 1024 * 1024
    assert module["MAX_IMAGE_EDGE"] == 8192
    assert module["MAX_IMAGE_PIXELS"] == 20_000_000

    model_calls = []
    persistence_calls = []
    decoder_calls = []

    def load_image(filepath, **kwargs):
        decoder_calls.append(filepath)
        return None

    def predict(batch):
        model_calls.append(batch.shape)
        return np.array([[0.7, 0.1, 0.1, 0.1]])

    def save(**kwargs):
        persistence_calls.append(kwargs)
        return True

    monkeypatch.setitem(
        module, "__file__", str(tmp_path / "app.py")
    )
    monkeypatch.setitem(module, "load_img", load_image)
    monkeypatch.setitem(
        module, "img_to_array",
        lambda *a, **k: np.zeros(
            (224, 224, 3), dtype=np.float32
        )
    )
    monkeypatch.setitem(
        module, "model", SimpleNamespace(predict=predict)
    )
    monkeypatch.setitem(
        module, "save_prediction_to_db", save
    )

    client = app.test_client()

    with client.session_transaction() as sess:
        sess["username"] = "test-doctor"
        sess["logged_in"] = True
        sess["account_fingerprint"] = "test-fingerprint"
        _register_test_session(app, sess)

    token = csrf_token(client, "/predict")

    buffer = io.BytesIO()

    if scenario == "request-over-limit":
        buffer.write(b"x" * (8 * 1024 * 1024 + 1))
    else:
        with Image.new("L", (width, height)) as image:
            image.save(buffer, format="PNG")

    buffer.seek(0)

    upload_dir = tmp_path / "uploads"

    try:
        response = client.post("/result", data={
            "csrf_token": token,
            "image": (buffer, "synthetic.png"),
        }, content_type="multipart/form-data")

        assert response.status_code == expected, (
            f"{scenario}: HTTP {response.status_code}, "
            f"expected {expected}"
        )

        if expected == 200:
            assert len(decoder_calls) == 1
            assert model_calls == [(1, 224, 224, 3)]
            assert len(persistence_calls) == 1
            assert b"Prediction:" in response.data
        else:
            assert not decoder_calls
            assert not model_calls
            assert not persistence_calls

        if upload_dir.exists():
            assert not list(upload_dir.iterdir())

    finally:
        if upload_dir.exists():
            for residual in upload_dir.iterdir():
                if residual.is_file():
                    residual.unlink()

@pytest.mark.parametrize("scenario,expected", [
    ("valid-probabilities", 200),
    ("valid-one-hot", 200),
    ("one-dimensional-output", 503),
    ("missing-class", 503),
    ("extra-class", 503),
    ("multiple-rows", 503),
    ("nan-value", 503),
    ("positive-infinity", 503),
    ("negative-infinity", 503),
    ("negative-confidence", 503),
    ("confidence-over-one", 503),
    ("all-zero-probabilities", 503),
    ("invalid-probability-sum", 503),
    ("inference-exception", 503),
])
def test_model_output_validation(
    application, monkeypatch, tmp_path,
    scenario, expected
):
    import numpy as np
    from PIL import Image
    from types import SimpleNamespace

    app, _users = application
    module = app.view_functions["result"].__wrapped__.__globals__

    outputs = {
        "valid-probabilities": [[0.7, 0.1, 0.1, 0.1]],
        "valid-one-hot": [[1.0, 0.0, 0.0, 0.0]],
        "one-dimensional-output": [0.7, 0.1, 0.1, 0.1],
        "missing-class": [[0.8, 0.1, 0.1]],
        "extra-class": [[0.6, 0.1, 0.1, 0.1, 0.1]],
        "multiple-rows": [
            [0.7, 0.1, 0.1, 0.1],
            [0.1, 0.7, 0.1, 0.1],
        ],
        "nan-value": [[float("nan"), 0.1, 0.1, 0.1]],
        "positive-infinity": [[float("inf"), 0.1, 0.1, 0.1]],
        "negative-infinity": [[float("-inf"), 0.4, 0.3, 0.3]],
        "negative-confidence": [[0.8, -0.1, 0.2, 0.1]],
        "confidence-over-one": [[1.2, 0.0, 0.0, 0.0]],
        "all-zero-probabilities": [[0.0, 0.0, 0.0, 0.0]],
        "invalid-probability-sum": [[0.7, 0.7, 0.1, 0.1]],
    }

    model_calls = []
    persistence_calls = []

    def predict(batch):
        model_calls.append(batch.shape)

        if scenario == "inference-exception":
            raise RuntimeError("synthetic-inference-failure")

        return np.asarray(outputs[scenario], dtype=np.float32)

    def save(**kwargs):
        persistence_calls.append(kwargs)
        return True

    monkeypatch.setitem(
        module, "__file__", str(tmp_path / "app.py")
    )
    monkeypatch.setitem(
        module, "load_img", lambda *a, **k: None
    )
    monkeypatch.setitem(
        module, "img_to_array",
        lambda *a, **k: np.zeros(
            (224, 224, 3), dtype=np.float32
        )
    )
    monkeypatch.setitem(
        module, "model", SimpleNamespace(predict=predict)
    )
    monkeypatch.setitem(
        module, "save_prediction_to_db", save
    )

    client = app.test_client()

    with client.session_transaction() as sess:
        sess["username"] = "test-doctor"
        sess["logged_in"] = True
        sess["account_fingerprint"] = "test-fingerprint"
        _register_test_session(app, sess)

    token = csrf_token(client, "/predict")

    buffer = io.BytesIO()

    with Image.new("RGB", (32, 32)) as image:
        image.save(buffer, format="PNG")

    buffer.seek(0)

    upload_dir = tmp_path / "uploads"

    try:
        response = client.post("/result", data={
            "csrf_token": token,
            "image": (buffer, "synthetic.png"),
        }, content_type="multipart/form-data")

        assert model_calls == [(1, 224, 224, 3)]

        if expected == 200:
            assert len(persistence_calls) == 1

            saved = persistence_calls[0]

            assert saved["predicted_class"] == "Normal"
            assert saved["username"] == "test-doctor"
            assert saved["filename"] == ""
            assert saved["image_path"] == ""

            expected_confidence = (
                1.0 if scenario == "valid-one-hot" else 0.7
            )

            assert saved["confidence"] == pytest.approx(
                expected_confidence
            )

            assert b"Prediction:" in response.data

        else:
            assert not persistence_calls, (
                f"{scenario}: invalid output was persisted"
            )

            assert b"synthetic-inference-failure" not in response.data
            assert b"Prediction:" not in response.data

        assert response.status_code == expected, (
            f"{scenario}: HTTP {response.status_code}, "
            f"expected {expected}"
        )

        if upload_dir.exists():
            assert not list(upload_dir.iterdir())

    finally:
        if upload_dir.exists():
            for residual in upload_dir.iterdir():
                if residual.is_file():
                    residual.unlink()

@pytest.mark.parametrize("scenario,expected", [
    ("directory-creation-failure", 503),
    ("partial-write-failure", 503),
    ("decoder-exception", 503),
    ("non-numeric-model-output", 503),
    ("persistence-returns-false", 503),
    ("temporary-deletion-failure", 503),
    ("successful-cleanup", 200),
])
def test_upload_failure_recovery(
    application, monkeypatch, tmp_path,
    scenario, expected
):
    import errno
    import os
    import numpy as np
    from pathlib import Path
    from PIL import Image
    from types import SimpleNamespace
    from werkzeug.datastructures import FileStorage

    app, _users = application
    module = app.view_functions["result"].__wrapped__.__globals__

    upload_dir = tmp_path / "uploads"

    model_calls = []
    persistence_calls = []
    decoder_calls = []
    injected_failures = []

    real_makedirs = os.makedirs
    real_remove = os.remove
    real_save = FileStorage.save

    def guarded_makedirs(name, *args, **kwargs):
        if (
            scenario == "directory-creation-failure"
            and Path(name).resolve() == upload_dir.resolve()
        ):
            injected_failures.append("mkdir")
            raise PermissionError("synthetic-storage-failure")

        return real_makedirs(name, *args, **kwargs)

    def guarded_save(storage, destination, *args, **kwargs):
        if (
            scenario == "partial-write-failure"
            and isinstance(destination, (str, os.PathLike))
            and Path(destination).parent.resolve()
                == upload_dir.resolve()
        ):
            Path(destination).write_bytes(b"synthetic-partial-data")
            injected_failures.append("write")

            raise OSError(
                errno.ENOSPC, "synthetic-storage-failure"
            )

        return real_save(storage, destination, *args, **kwargs)

    def guarded_remove(name, *args, **kwargs):
        if (
            scenario == "temporary-deletion-failure"
            and Path(name).parent.resolve() == upload_dir.resolve()
        ):
            injected_failures.append("delete")
            raise PermissionError("synthetic-deletion-failure")

        return real_remove(name, *args, **kwargs)

    def decode(filepath, **kwargs):
        decoder_calls.append(filepath)

        if scenario == "decoder-exception":
            injected_failures.append("decode")
            raise OSError("synthetic-decoder-failure")

        return None

    def predict(batch):
        model_calls.append(batch.shape)

        if scenario == "non-numeric-model-output":
            injected_failures.append("output")
            return np.array(
                [["invalid", "invalid", "invalid", "invalid"]]
            )

        return np.array([[0.7, 0.1, 0.1, 0.1]])

    def save(**kwargs):
        persistence_calls.append(kwargs)

        if scenario == "persistence-returns-false":
            injected_failures.append("persistence")
            return False

        return True

    monkeypatch.setitem(
        module, "__file__", str(tmp_path / "app.py")
    )
    monkeypatch.setitem(module, "load_img", decode)
    monkeypatch.setitem(
        module, "img_to_array",
        lambda *a, **k: np.zeros(
            (224, 224, 3), dtype=np.float32
        )
    )
    monkeypatch.setitem(
        module, "model", SimpleNamespace(predict=predict)
    )
    monkeypatch.setitem(
        module, "save_prediction_to_db", save
    )

    monkeypatch.setattr(os, "makedirs", guarded_makedirs)
    monkeypatch.setattr(os, "remove", guarded_remove)
    monkeypatch.setattr(FileStorage, "save", guarded_save)

    monkeypatch.setitem(
        app.config, "PROPAGATE_EXCEPTIONS", False
    )

    client = app.test_client()

    with client.session_transaction() as sess:
        sess["username"] = "test-doctor"
        sess["logged_in"] = True
        sess["account_fingerprint"] = "test-fingerprint"
        _register_test_session(app, sess)

    token = csrf_token(client, "/predict")

    buffer = io.BytesIO()

    with Image.new("RGB", (32, 32)) as image:
        image.save(buffer, format="PNG")

    buffer.seek(0)

    try:
        response = client.post("/result", data={
            "csrf_token": token,
            "image": (buffer, "synthetic.png"),
        }, content_type="multipart/form-data")

        remaining = (
            list(upload_dir.iterdir())
            if upload_dir.exists() else []
        )

        print("Scenario:", scenario)
        print("HTTP status:", response.status_code)
        print("Injected failures:", injected_failures)
        print("Decoder calls:", len(decoder_calls))
        print("Model calls:", len(model_calls))
        print("Persistence calls:", len(persistence_calls))
        print("Remaining uploads:", len(remaining))

        expected_faults = {
            "directory-creation-failure": "mkdir",
            "partial-write-failure": "write",
            "decoder-exception": "decode",
            "non-numeric-model-output": "output",
            "persistence-returns-false": "persistence",
            "temporary-deletion-failure": "delete",
        }

        if scenario in expected_faults:
            assert expected_faults[scenario] in injected_failures
        else:
            assert not injected_failures

        if scenario in (
            "directory-creation-failure",
            "partial-write-failure",
        ):
            assert not decoder_calls
            assert not model_calls
            assert not persistence_calls

        elif scenario == "decoder-exception":
            assert len(decoder_calls) == 1
            assert not model_calls
            assert not persistence_calls

        elif scenario == "non-numeric-model-output":
            assert len(model_calls) == 1
            assert not persistence_calls

        elif scenario == "temporary-deletion-failure":
            assert len(model_calls) == 1
            assert not persistence_calls

        else:
            assert len(model_calls) == 1
            assert len(persistence_calls) == 1

        if scenario != "temporary-deletion-failure":
            assert not remaining, (
                f"{scenario}: temporary upload retained"
            )

        assert response.status_code == expected, (
            f"{scenario}: HTTP {response.status_code}, "
            f"expected {expected}"
        )

        assert b"synthetic-storage-failure" not in response.data
        assert b"synthetic-decoder-failure" not in response.data
        assert b"synthetic-deletion-failure" not in response.data

        if expected == 200:
            assert b"Prediction:" in response.data
        else:
            assert b"Prediction:" not in response.data

    finally:
        if upload_dir.exists():
            for residual in upload_dir.iterdir():
                if residual.is_file():
                    real_remove(residual)

@pytest.mark.parametrize("scenario", [
    "successful-connection",
    "connector-exception",
    "disconnected-connection",
    "health-check-exception",
])
def test_database_connection_lifecycle(
    application, monkeypatch, scenario
):
    from unittest.mock import Mock

    # The application fixture has already isolated external modules.
    # Import a fresh application to exercise the real connection helper.
    spec = importlib.util.spec_from_file_location(
        "wce_connection_lifecycle_test",
        ROOT / "app.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    connection = Mock()
    connection.is_connected.return_value = True

    connector = Mock(return_value=connection)

    if scenario == "connector-exception":
        connector.side_effect = module.Error(
            "synthetic-connection-failure"
        )

    elif scenario == "disconnected-connection":
        connection.is_connected.return_value = False

    elif scenario == "health-check-exception":
        connection.is_connected.side_effect = module.Error(
            "synthetic-health-check-failure"
        )

    monkeypatch.setattr(
        module.mysql.connector,
        "connect",
        connector,
    )

    result = module.get_db_connection()

    connector.assert_called_once()

    print("Scenario:", scenario)
    print("Connection returned:", result is connection)
    print("Health checks:", connection.is_connected.call_count)
    print("Connection closures:", connection.close.call_count)

    if scenario == "successful-connection":
        assert result is connection
        connection.is_connected.assert_called_once()
        connection.close.assert_not_called()

    elif scenario == "connector-exception":
        assert result is None
        connection.is_connected.assert_not_called()
        connection.close.assert_not_called()

    else:
        assert result is None
        connection.is_connected.assert_called_once()
        connection.close.assert_called_once()

@pytest.mark.parametrize("operation", [
    "user_exists",
    "register_user",
    "verify_doctor_credentials",
    "save_prediction_to_db",
])
@pytest.mark.parametrize("failure_stage", [
    "cursor-creation",
    "query-execution",
    "cursor-closure",
])
def test_database_resource_cleanup(
    application, monkeypatch, operation, failure_stage
):
    from unittest.mock import Mock

    app, _users = application

    module = (
        app.view_functions["analysis"]
        .__wrapped__.__globals__
    )

    connection = Mock()
    cursor = Mock()

    connection.cursor.return_value = cursor
    connection.is_connected.return_value = True
    cursor.fetchone.return_value = None

    error = module["Error"](
        "synthetic-database-resource-failure"
    )

    if failure_stage == "cursor-creation":
        connection.cursor.side_effect = error

    elif failure_stage == "query-execution":
        cursor.execute.side_effect = error

    elif failure_stage == "cursor-closure":
        cursor.close.side_effect = error

    monkeypatch.setitem(
        module,
        "get_db_connection",
        lambda: connection,
    )

    operations = {
        "user_exists": lambda: module["user_exists"](
            "synthetic_doctor"
        ),
        "register_user": lambda: module["register_user"](
            "synthetic_doctor",
            "synthetic-password-123"
        ),
        "verify_doctor_credentials":
            lambda: module["verify_doctor_credentials"](
                "synthetic_doctor",
                "synthetic-password-123"
            ),
        "save_prediction_to_db":
            lambda: module["save_prediction_to_db"](
                filename="",
                predicted_class="Normal",
                confidence=0.9,
                image_path="",
                username="synthetic_doctor",
            ),
    }

    unexpected_error = None

    try:
        operations[operation]()
    except Exception as exc:
        unexpected_error = exc

    print("Operation:", operation)
    print("Failure stage:", failure_stage)
    print("Cursor creation:", connection.cursor.call_count)
    print("Query executions:", cursor.execute.call_count)
    print("Cursor closures:", cursor.close.call_count)
    print("Connection closures:", connection.close.call_count)
    print("Commit calls:", connection.commit.call_count)
    print("Rollback calls:", connection.rollback.call_count)
    print(
        "Unhandled exception:",
        type(unexpected_error).__name__
        if unexpected_error else None
    )

    connection.cursor.assert_called_once()

    if failure_stage == "cursor-creation":
        cursor.execute.assert_not_called()
        cursor.close.assert_not_called()

    else:
        cursor.execute.assert_called_once()
        cursor.close.assert_called_once()

    connection.close.assert_called_once()

    if failure_stage in (
        "cursor-creation",
        "query-execution",
    ):
        connection.commit.assert_not_called()

    assert unexpected_error is None, (
        "Database resource failure escaped the helper"
    )

@pytest.mark.parametrize("operation", [
    "register_user",
    "save_prediction_to_db",
])
@pytest.mark.parametrize("scenario", [
    "successful-transaction",
    "query-failure",
    "commit-failure",
    "rollback-failure",
    "post-commit-cleanup-failure",
])
def test_database_transaction_recovery(
    application, monkeypatch, operation, scenario
):
    from unittest.mock import Mock

    app, _users = application

    module = (
        app.view_functions["analysis"]
        .__wrapped__.__globals__
    )

    connection = Mock()
    cursor = Mock()

    connection.cursor.return_value = cursor
    connection.is_connected.return_value = True

    error = module["Error"](
        "synthetic-transaction-failure"
    )

    if scenario == "query-failure":
        cursor.execute.side_effect = error

    elif scenario == "commit-failure":
        connection.commit.side_effect = error

    elif scenario == "rollback-failure":
        cursor.execute.side_effect = error
        connection.rollback.side_effect = error

    elif scenario == "post-commit-cleanup-failure":
        cursor.close.side_effect = error

    monkeypatch.setitem(
        module,
        "get_db_connection",
        lambda: connection,
    )

    result = None
    unexpected_error = None

    try:
        if operation == "register_user":
            result = module["register_user"](
                "synthetic_doctor",
                "synthetic-password-123",
            )
        else:
            result = module["save_prediction_to_db"](
                filename="",
                predicted_class="Normal",
                confidence=0.9,
                image_path="",
                username="synthetic_doctor",
            )
    except Exception as exc:
        unexpected_error = exc

    print("Operation:", operation)
    print("Scenario:", scenario)
    print("Result:", result)
    print("Query executions:", cursor.execute.call_count)
    print("Commit calls:", connection.commit.call_count)
    print("Rollback calls:", connection.rollback.call_count)
    print("Cursor closures:", cursor.close.call_count)
    print("Connection closures:", connection.close.call_count)
    print("Call sequence:", connection.mock_calls)
    print(
        "Unhandled exception:",
        type(unexpected_error).__name__
        if unexpected_error else None
    )

    connection.cursor.assert_called_once()
    cursor.execute.assert_called_once()

    if scenario in (
        "successful-transaction",
        "post-commit-cleanup-failure",
    ):
        connection.commit.assert_called_once()
        connection.rollback.assert_not_called()
        assert result is True

    else:
        if scenario == "commit-failure":
            connection.commit.assert_called_once()
        else:
            connection.commit.assert_not_called()

        connection.rollback.assert_called_once()
        assert result is False

    cursor.close.assert_called_once()
    connection.close.assert_called_once()

    assert unexpected_error is None

@pytest.mark.parametrize("operation", [
    "user_exists",
    "register_user",
    "verify_doctor_credentials",
    "save_prediction_to_db",
])
def test_database_outage_recovery(
    application, monkeypatch, operation
):
    from unittest.mock import Mock
    from werkzeug.security import generate_password_hash

    app, _users = application

    module = (
        app.view_functions["analysis"]
        .__wrapped__.__globals__
    )

    connection = Mock()
    cursor = Mock()

    connection.cursor.return_value = cursor
    connection.is_connected.return_value = True

    username = "synthetic_doctor"
    password = "synthetic-password-123"

    if operation == "verify_doctor_credentials":
        cursor.fetchone.return_value = (
            generate_password_hash(password),
        )
    elif operation == "user_exists":
        cursor.fetchone.return_value = (1,)

    connector = Mock(
        side_effect=[None, connection]
    )

    monkeypatch.setitem(
        module,
        "get_db_connection",
        connector,
    )

    operations = {
        "user_exists": lambda: module["user_exists"](
            username
        ),
        "register_user": lambda: module["register_user"](
            username, password
        ),
        "verify_doctor_credentials":
            lambda: module["verify_doctor_credentials"](
                username, password
            ),
        "save_prediction_to_db":
            lambda: module["save_prediction_to_db"](
                filename="",
                predicted_class="Normal",
                confidence=0.9,
                image_path="",
                username=username,
            ),
    }

    outage_result = operations[operation]()

    print("Operation:", operation)
    print("Outage result:", outage_result)

    connector.assert_called_once()
    connection.cursor.assert_not_called()
    connection.commit.assert_not_called()

    assert outage_result is False

    recovery_result = operations[operation]()

    print("Recovery result:", recovery_result)
    print("Connection attempts:", connector.call_count)
    print("Query executions:", cursor.execute.call_count)
    print("Commit calls:", connection.commit.call_count)
    print("Cursor closures:", cursor.close.call_count)
    print("Connection closures:", connection.close.call_count)

    assert recovery_result is True
    assert connector.call_count == 2

    connection.cursor.assert_called_once()
    cursor.execute.assert_called_once()
    cursor.close.assert_called_once()
    connection.close.assert_called_once()

    if operation in (
        "register_user",
        "save_prediction_to_db",
    ):
        connection.commit.assert_called_once()
    else:
        connection.commit.assert_not_called()

    connection.rollback.assert_not_called()


@pytest.mark.parametrize("endpoint", [
    "/predict",
    "/analysis",
    "/download-report",
    "/result",
    "/",
])
@pytest.mark.parametrize("overrides", [
    {"username": 123},
    {"username": ["test-doctor"]},
    {"username": {"name": "test-doctor"}},
    {"username": "   "},
    {"username": "a" * 51},
    {"account_fingerprint": "invalid-\u00e9"},
    {"account_fingerprint": "a" * 129},
    {"account_fingerprint": ""},
], ids=[
    "integer-username",
    "list-username",
    "dictionary-username",
    "whitespace-username",
    "oversized-username",
    "non-ascii-fingerprint",
    "oversized-fingerprint",
    "empty-fingerprint",
])
def test_session_validation_boundaries(
    application, monkeypatch, endpoint, overrides
):
    app, _users = application
    app.config["PROPAGATE_EXCEPTIONS"] = False

    module = app.view_functions["analysis"].__wrapped__.__globals__
    fingerprint_calls = []

    def unexpected_lookup(username):
        fingerprint_calls.append(username)
        raise AssertionError("Malformed session reached account lookup")

    monkeypatch.setitem(
        module, "account_session_fingerprint", unexpected_lookup
    )

    client = app.test_client()

    with client.session_transaction() as sess:
        sess.update({
            "logged_in": True,
            "username": "test-doctor",
            "account_fingerprint": "test-fingerprint",
        })
        sess.update(overrides)

    response = client.get(endpoint)

    if endpoint == "/":
        assert response.status_code == 200
    elif endpoint == "/predict":
        assert response.status_code in (302, 303, 401, 403)
    else:
        assert response.status_code in (401, 403)

    assert not fingerprint_calls
    assert response.mimetype != "text/csv"

    with client.session_transaction() as sess:
        assert "logged_in" not in sess
        assert "username" not in sess
        assert "account_fingerprint" not in sess


@pytest.mark.parametrize("state", [
    "anonymous",
    "false-login-flag",
    "revoked-account",
    "valid-account",
])
def test_homepage_authentication_state(
    application, monkeypatch, state
):
    app, _users = application
    module = app.view_functions["index"].__globals__
    rendered = []

    def capture_template(template, **context):
        rendered.append((template, context))
        return "Homepage"

    monkeypatch.setitem(
        module, "render_template", capture_template
    )

    client = app.test_client()

    if state != "anonymous":
        with client.session_transaction() as sess:
            sess.update({
                "logged_in": state != "false-login-flag",
                "username": (
                    "revoked-doctor"
                    if state == "revoked-account"
                    else "test-doctor"
                ),
                "account_fingerprint": "test-fingerprint",
            })
            if state in ("valid-account", "revoked-account"):
                _register_test_session(app, sess)

    response = client.get("/")

    assert response.status_code == 200
    assert len(rendered) == 1

    template, context = rendered[0]

    assert template == "index.html"
    assert context["is_logged_in"] is (state == "valid-account")

    with client.session_transaction() as sess:
        if state == "valid-account":
            assert sess["logged_in"] is True
        else:
            assert "logged_in" not in sess


@pytest.mark.parametrize("endpoint", [
    "/predict",
    "/analysis",
    "/download-report",
    "/result",
    "/",
])
def test_session_account_lookup_exception_fails_closed(
    application, monkeypatch, endpoint
):
    app, _users = application
    app.config["PROPAGATE_EXCEPTIONS"] = False

    module = app.view_functions["analysis"].__wrapped__.__globals__

    def unavailable_lookup(username):
        raise RuntimeError("Synthetic account lookup failure")

    monkeypatch.setitem(
        module, "account_session_fingerprint", unavailable_lookup
    )

    client = app.test_client()

    with client.session_transaction() as sess:
        sess.update({
            "logged_in": True,
            "username": "test-doctor",
            "account_fingerprint": "test-fingerprint",
        })
        _register_test_session(app, sess)

    response = client.get(endpoint)

    if endpoint == "/":
        assert response.status_code == 200
    else:
        assert response.status_code in (302, 303, 401, 403)

    assert response.mimetype != "text/csv"
    assert b"Synthetic account lookup failure" not in response.data

    with client.session_transaction() as sess:
        assert "logged_in" not in sess
        assert "username" not in sess
        assert "account_fingerprint" not in sess



@pytest.mark.parametrize("endpoint", [
    "/predict",
    "/analysis",
    "/download-report",
    "/result",
])
@pytest.mark.parametrize("identifier_state", [
    "missing",
    "unknown",
])
def test_session_registry_identifier_required(
    application, endpoint, identifier_state
):
    app, users = application

    username = "registry-identifier-doctor"
    password = _create_logout_test_account(users, username)

    client = _authenticated_logout_test_client(
        app, username, password
    )

    assert client.get("/predict").status_code == 200

    with client.session_transaction() as sess:
        if identifier_state == "missing":
            sess.pop("session_id", None)
        else:
            sess["session_id"] = "a" * 64

    response = client.get(endpoint)

    assert response.status_code in (302, 303, 401, 403)
    assert response.mimetype != "text/csv"

    with client.session_transaction() as sess:
        assert "logged_in" not in sess
        assert "username" not in sess
        assert "account_fingerprint" not in sess
        assert "session_id" not in sess


def test_session_registry_rotation_on_relogin(application):
    app, users = application

    username = "registry-rotation-doctor"
    password = _create_logout_test_account(users, username)

    client = _authenticated_logout_test_client(
        app, username, password
    )

    token = csrf_token(client, "/predict")

    cookie_name = app.config["SESSION_COOKIE_NAME"]
    old_cookie = client.get_cookie(cookie_name)

    assert old_cookie is not None

    with client.session_transaction() as sess:
        old_id = sess["session_id"]

    response = client.post("/login-home", data={
        "login_username": username,
        "login_password": password,
        "csrf_token": token,
    })

    assert response.status_code == 200

    with client.session_transaction() as sess:
        assert sess["logged_in"] is True
        assert sess["session_id"] != old_id

    assert client.get("/predict").status_code == 200

    replay = app.test_client()

    replay.set_cookie(
        cookie_name, old_cookie.value, domain="localhost"
    )

    assert replay.get("/predict").status_code in (
        302, 303, 401, 403
    )


def test_session_registry_creation_failure(
    application, monkeypatch
):
    app, users = application

    username = "registry-creation-doctor"
    password = _create_logout_test_account(users, username)

    module = app.view_functions["analysis"].__wrapped__.__globals__
    registry = module["session_registry"]

    client = app.test_client()
    token = csrf_token(client, "/")

    calls = []

    def unavailable(*args, **kwargs):
        calls.append(True)
        raise RuntimeError("Synthetic registry creation failure")

    monkeypatch.setattr(registry, "create", unavailable)

    response = client.post("/login-home", data={
        "login_username": username,
        "login_password": password,
        "csrf_token": token,
    })

    assert calls == [True]
    assert response.status_code == 503
    assert b"Synthetic registry creation failure" not in response.data

    with client.session_transaction() as sess:
        assert sess.get("logged_in") is not True
        assert "session_id" not in sess

    assert client.get("/predict").status_code in (
        302, 303, 401, 403
    )


@pytest.mark.parametrize("endpoint", [
    "/predict",
    "/analysis",
    "/download-report",
    "/result",
    "/",
])
def test_session_registry_validation_failure(
    application, monkeypatch, endpoint
):
    app, users = application

    username = "registry-validation-doctor"
    password = _create_logout_test_account(users, username)

    client = _authenticated_logout_test_client(
        app, username, password
    )

    assert client.get("/predict").status_code == 200

    module = app.view_functions["analysis"].__wrapped__.__globals__
    registry = module["session_registry"]

    calls = []

    def unavailable(*args, **kwargs):
        calls.append(True)
        raise RuntimeError("Synthetic registry validation failure")

    monkeypatch.setattr(registry, "is_active", unavailable)

    response = client.get(endpoint)

    assert calls

    if endpoint == "/":
        assert response.status_code == 200
    else:
        assert response.status_code in (302, 303, 401, 403)

    assert response.mimetype != "text/csv"
    assert b"Synthetic registry validation failure" not in response.data

    with client.session_transaction() as sess:
        assert "logged_in" not in sess
        assert "username" not in sess
        assert "account_fingerprint" not in sess
        assert "session_id" not in sess


@pytest.mark.parametrize("endpoint", [
    "/predict",
    "/analysis",
    "/download-report",
])
def test_session_registry_logout_failure_recovery(
    application, monkeypatch, endpoint
):
    app, users = application

    username = "registry-recovery-doctor"
    password = _create_logout_test_account(users, username)

    client = _authenticated_logout_test_client(
        app, username, password
    )

    token = csrf_token(client, "/predict")

    module = app.view_functions["analysis"].__wrapped__.__globals__
    registry = module["session_registry"]

    cookie_name = app.config["SESSION_COOKIE_NAME"]
    old_cookie = client.get_cookie(cookie_name)

    assert old_cookie is not None

    with client.session_transaction() as sess:
        original_id = sess["session_id"]

    original_revoke = registry.revoke
    calls = []

    def unavailable(*args, **kwargs):
        calls.append(True)
        raise RuntimeError("Synthetic registry revocation failure")

    monkeypatch.setattr(registry, "revoke", unavailable)

    response = client.post("/logout", data={
        "csrf_token": token,
    })

    assert calls == [True]
    assert response.status_code == 503
    assert b"Synthetic registry revocation failure" not in response.data

    with client.session_transaction() as sess:
        assert sess["session_id"] == original_id

    # Restore storage and retry the logout operation.
    monkeypatch.setattr(registry, "revoke", original_revoke)

    response = client.post("/logout", data={
        "csrf_token": token,
    })

    assert response.status_code in (302, 303)

    with client.session_transaction() as sess:
        assert "session_id" not in sess
        assert sess.get("logged_in") is not True

    replay = app.test_client()

    replay.set_cookie(
        cookie_name, old_cookie.value, domain="localhost"
    )

    response = replay.get(endpoint)

    assert response.status_code in (302, 303, 401, 403)
    assert response.mimetype != "text/csv"


def test_login_account_rate_limit_isolation(application):
    from werkzeug.security import generate_password_hash

    app, users = application

    password = "synthetic-valid-password-123"

    for username in ("doctor_alpha", "doctor_beta"):
        users[username] = {
            "password": generate_password_hash(password),
            "role": "doctor",
        }

    def attempt(username, index, supplied_password):
        client = app.test_client()
        token = csrf_token(client, "/")

        response = client.post(
            "/login-home",
            data={
                "login_username": username,
                "login_password": supplied_password,
                "csrf_token": token,
            },
            environ_overrides={
                "REMOTE_ADDR": f"192.0.2.{index}"
            },
        )

        return client, response

    for index in range(1, 6):
        _, response = attempt(
            "doctor_alpha", index, "incorrect"
        )
        assert response.status_code == 200

    _, blocked = attempt(
        "doctor_alpha", 6, password
    )

    assert blocked.status_code == 429

    client, allowed = attempt(
        "doctor_beta", 7, password
    )

    assert allowed.status_code == 200

    with client.session_transaction() as sess:
        assert sess["logged_in"] is True
        assert sess["username"] == "doctor_beta"


def test_login_account_lookup_outage_recovery(
    application, monkeypatch
):
    from werkzeug.security import generate_password_hash

    app, users = application

    username = "doctor_recovery"
    password = "synthetic-valid-password-123"

    users[username] = {
        "password": generate_password_hash(password),
        "role": "doctor",
    }

    namespace = app.view_functions[
        "login_home"
    ].__globals__

    # Locate the original application namespace if wrapped.
    import inspect

    namespace = inspect.unwrap(
        app.view_functions["login_home"]
    ).__globals__

    original = namespace["resolve_login_account"]

    def unavailable(username):
        raise RuntimeError("synthetic-private-error")

    monkeypatch.setitem(
        namespace, "resolve_login_account", unavailable
    )

    client = app.test_client()

    def attempt():
        token = csrf_token(client, "/")

        return client.post(
            "/login-home",
            data={
                "login_username": username,
                "login_password": password,
                "csrf_token": token,
            },
        )

    response = attempt()

    assert response.status_code == 503
    assert b"synthetic-private-error" not in response.data

    with client.session_transaction() as sess:
        assert "logged_in" not in sess

    monkeypatch.setitem(
        namespace, "resolve_login_account", original
    )

    response = attempt()

    assert response.status_code == 200

    with client.session_transaction() as sess:
        assert sess["logged_in"] is True
        assert sess["username"] == username


def test_login_account_rate_limit_expiration(
    application, monkeypatch
):
    import inspect
    import time
    from types import SimpleNamespace
    import limits.storage.memory as memory_module
    from werkzeug.security import generate_password_hash

    app, users = application

    username = "doctor_expiration"
    password = "synthetic-valid-password-123"

    users[username] = {
        "password": generate_password_hash(password),
        "role": "doctor",
    }

    namespace = inspect.unwrap(
        app.view_functions["login_home"]
    ).__globals__

    limiter = namespace["limiter"]
    storage = limiter.storage

    assert isinstance(storage, memory_module.MemoryStorage)

    now = [time.time()]

    # Replace only the storage module's clock.
    # Do not alter the global Python time module.
    monkeypatch.setattr(
        memory_module,
        "time",
        SimpleNamespace(time=lambda: now[0]),
    )

    def attempt(index, supplied_password):
        client = app.test_client()
        token = csrf_token(client, "/")

        response = client.post(
            "/login-home",
            data={
                "login_username": username,
                "login_password": supplied_password,
                "csrf_token": token,
            },
            environ_overrides={
                "REMOTE_ADDR": f"192.0.2.{index}"
            },
        )

        return client, response

    for index in range(1, 6):
        _, response = attempt(index, "incorrect")
        assert response.status_code == 200

    now[0] += 59

    _, blocked = attempt(6, password)
    assert blocked.status_code == 429

    now[0] += 2

    client, recovered = attempt(7, password)

    assert recovered.status_code == 200

    with client.session_transaction() as sess:
        assert sess["logged_in"] is True
        assert sess["username"] == username


def test_unknown_login_account_rate_limit(application):
    app, users = application

    username = "nonexistent_synthetic_account"

    assert username not in users

    outcomes = []

    for index in range(1, 7):
        client = app.test_client()
        token = csrf_token(client, "/")

        response = client.post(
            "/login-home",
            data={
                "login_username": username,
                "login_password": "incorrect",
                "csrf_token": token,
            },
            environ_overrides={
                "REMOTE_ADDR": f"192.0.2.{index}"
            },
        )

        outcomes.append(response.status_code)

        if index <= 5:
            assert b"Invalid username or password" in response.data

        with client.session_transaction() as sess:
            assert not sess.get("logged_in")

    assert outcomes == [200] * 5 + [429]


@pytest.mark.parametrize(
    "account_type",
    [
        "unknown",
        "non-doctor",
        "legacy-plaintext",
        "valid-doctor-wrong-password",
        "valid-doctor-correct-password",
    ],
)
def test_login_dummy_hash_verification(
    application, monkeypatch, account_type
):
    import inspect
    from werkzeug.security import generate_password_hash

    app, users = application

    username = "doctor_timing_test"
    password = "synthetic-valid-password-123"

    stored_hash = generate_password_hash(password)

    if account_type != "unknown":
        users[username] = {
            "password": (
                password
                if account_type == "legacy-plaintext"
                else stored_hash
            ),
            "role": (
                "viewer"
                if account_type == "non-doctor"
                else "doctor"
            ),
        }

    namespace = inspect.unwrap(
        app.view_functions["login_home"]
    ).__globals__

    original = namespace["check_password_hash"]
    dummy_hash = namespace["_DUMMY_LOGIN_PASSWORD_HASH"]

    calls = []

    def tracked_verification(hash_value, supplied_password):
        calls.append(hash_value)

        if hash_value == dummy_hash:
            # Even a successful dummy comparison must never authenticate.
            return True

        return original(hash_value, supplied_password)

    monkeypatch.setitem(
        namespace,
        "check_password_hash",
        tracked_verification,
    )

    supplied_password = (
        password
        if account_type != "valid-doctor-wrong-password"
        else "incorrect"
    )

    client = app.test_client()
    token = csrf_token(client, "/")

    response = client.post(
        "/login-home",
        data={
            "login_username": username,
            "login_password": supplied_password,
            "csrf_token": token,
        },
    )

    assert response.status_code == 200

    if account_type in (
        "unknown",
        "non-doctor",
        "legacy-plaintext",
    ):
        assert calls == [dummy_hash]
    else:
        assert calls == [stored_hash]

    with client.session_transaction() as sess:
        if account_type == "valid-doctor-correct-password":
            assert sess["logged_in"] is True
            assert sess["username"] == username
        else:
            assert not sess.get("logged_in")
            assert b"Invalid username or password" in response.data


def test_login_dummy_hash_respects_rate_limit(
    application, monkeypatch
):
    import inspect

    app, users = application
    username = "unknown_timing_account"

    assert username not in users

    namespace = inspect.unwrap(
        app.view_functions["login_home"]
    ).__globals__

    original = namespace["consume_dummy_password_hash"]
    calls = []

    def tracked_dummy(password):
        calls.append(password)
        return original(password)

    monkeypatch.setitem(
        namespace,
        "consume_dummy_password_hash",
        tracked_dummy,
    )

    outcomes = []

    for index in range(1, 7):
        client = app.test_client()
        token = csrf_token(client, "/")

        response = client.post(
            "/login-home",
            data={
                "login_username": username,
                "login_password": "incorrect",
                "csrf_token": token,
            },
            environ_overrides={
                "REMOTE_ADDR": f"192.0.2.{index}"
            },
        )

        outcomes.append(response.status_code)

        with client.session_transaction() as sess:
            assert not sess.get("logged_in")

    assert outcomes == [200] * 5 + [429]
    assert len(calls) == 5


@pytest.mark.parametrize(
    "scenario",
    [
        "cross-session-rate-limit",
        "account-isolation",
        "model-exception-recovery",
        "limiter-outage-recovery",
    ],
)
def test_inference_security_recovery(
    application, monkeypatch, tmp_path, scenario
):
    import inspect
    import numpy as np
    from PIL import Image
    from types import SimpleNamespace

    app, users = application

    namespace = inspect.unwrap(
        app.view_functions["result"]
    ).__globals__

    users["doctor_alpha"] = {
        "role": "doctor",
        "password": "unused-synthetic-value",
    }

    users["doctor_beta"] = {
        "role": "doctor",
        "password": "unused-synthetic-value",
    }

    calls = []
    saved = []
    state = {"model_failure": False}

    def predict(batch):
        calls.append(batch.shape)

        if state["model_failure"]:
            raise RuntimeError("synthetic-model-failure")

        return np.array([[0.7, 0.1, 0.1, 0.1]])

    def save(**kwargs):
        saved.append(kwargs)
        return True

    monkeypatch.setitem(
        namespace, "__file__", str(tmp_path / "app.py")
    )

    monkeypatch.setitem(
        namespace, "model", SimpleNamespace(predict=predict)
    )

    monkeypatch.setitem(
        namespace, "load_img", lambda *a, **k: None
    )

    monkeypatch.setitem(
        namespace,
        "img_to_array",
        lambda *a, **k: np.zeros(
            (224, 224, 3), dtype=np.float32
        ),
    )

    monkeypatch.setitem(
        namespace, "save_prediction_to_db", save
    )

    def submit(username, index):
        client = app.test_client()

        with client.session_transaction() as sess:
            sess["username"] = username
            sess["logged_in"] = True
            sess["account_fingerprint"] = "test-fingerprint"
            _register_test_session(app, sess)

        token = csrf_token(client, "/predict")

        buffer = io.BytesIO()
        Image.new("RGB", (32, 32)).save(
            buffer, format="PNG"
        )
        buffer.seek(0)

        return client.post(
            "/result",
            data={
                "csrf_token": token,
                "image": (buffer, "synthetic.png"),
            },
            content_type="multipart/form-data",
            environ_overrides={
                "REMOTE_ADDR": f"192.0.2.{index}"
            },
        )

    if scenario == "cross-session-rate-limit":
        outcomes = [
            submit("doctor_alpha", i).status_code
            for i in range(1, 7)
        ]

        assert outcomes == [200] * 5 + [429]
        assert len(calls) == 5
        assert len(saved) == 5

    elif scenario == "account-isolation":
        for i in range(1, 6):
            assert submit("doctor_alpha", i).status_code == 200

        assert submit("doctor_alpha", 6).status_code == 429
        assert submit("doctor_beta", 6).status_code == 200

        assert len(calls) == 6
        assert len(saved) == 6

    elif scenario == "model-exception-recovery":
        state["model_failure"] = True

        response = submit("doctor_alpha", 1)

        assert response.status_code == 503
        assert b"synthetic-model-failure" not in response.data
        assert len(calls) == 1
        assert len(saved) == 0

        state["model_failure"] = False

        assert submit("doctor_alpha", 2).status_code == 200
        assert len(calls) == 2
        assert len(saved) == 1

    elif scenario == "limiter-outage-recovery":
        limiter = namespace["limiter"]

        def unavailable(*args, **kwargs):
            raise RuntimeError("synthetic-limiter-outage")

        with monkeypatch.context() as patch:
            patch.setattr(limiter.storage, "incr", unavailable)

            response = submit("doctor_alpha", 1)

            assert response.status_code == 503
            assert b"synthetic-limiter-outage" not in response.data
            assert len(calls) == 0
            assert len(saved) == 0

        assert submit("doctor_alpha", 2).status_code == 200
        assert len(calls) == 1
        assert len(saved) == 1

    uploads = tmp_path / "uploads"

    assert not uploads.exists() or not list(uploads.iterdir())


@pytest.mark.parametrize("scenario,expected", [
    ("float32", True),
    ("float64", True),
    ("integer-one-hot", True),
    ("unsigned-one-hot", True),
    ("boolean", False),
    ("complex", False),
    ("object", False),
    ("numeric-string", False),
    ("non-numeric-string", False),
    ("python-list", False),
    ("none", False),
    ("empty-array", False),
    ("sum-within-tolerance", True),
    ("sum-above-tolerance", False),
    ("sum-below-tolerance", False),
    ("tiny-negative", False),
    ("tiny-over-one", False),
    ("uniform-probabilities", True),
])
def test_model_output_datatype_boundaries(
    application, scenario, expected
):
    import inspect
    import numpy as np

    app, _users = application

    namespace = inspect.unwrap(
        app.view_functions["result"]
    ).__globals__

    validate = namespace["validate_model_output"]

    outputs = {
        "float32": np.array(
            [[0.7, 0.1, 0.1, 0.1]], dtype=np.float32
        ),
        "float64": np.array(
            [[0.7, 0.1, 0.1, 0.1]], dtype=np.float64
        ),
        "integer-one-hot": np.array(
            [[1, 0, 0, 0]], dtype=np.int64
        ),
        "unsigned-one-hot": np.array(
            [[1, 0, 0, 0]], dtype=np.uint8
        ),
        "boolean": np.array(
            [[True, False, False, False]]
        ),
        "complex": np.array(
            [[0.7+0j, 0.1, 0.1, 0.1]]
        ),
        "object": np.array(
            [[0.7, 0.1, 0.1, 0.1]], dtype=object
        ),
        "numeric-string": np.array(
            [["0.7", "0.1", "0.1", "0.1"]]
        ),
        "non-numeric-string": np.array(
            [["invalid", "invalid", "invalid", "invalid"]]
        ),
        "python-list": [[0.7, 0.1, 0.1, 0.1]],
        "none": None,
        "empty-array": np.array([]),
        "sum-within-tolerance": np.array(
            [[0.700005, 0.1, 0.1, 0.1]]
        ),
        "sum-above-tolerance": np.array(
            [[0.70002, 0.1, 0.1, 0.1]]
        ),
        "sum-below-tolerance": np.array(
            [[0.69998, 0.1, 0.1, 0.1]]
        ),
        "tiny-negative": np.array(
            [[1.0, -0.000001, 0.000001, 0.0]]
        ),
        "tiny-over-one": np.array(
            [[1.000001, 0.0, 0.0, 0.0]]
        ),
        "uniform-probabilities": np.array(
            [[0.25, 0.25, 0.25, 0.25]]
        ),
    }

    assert validate(outputs[scenario]) is expected



def test_database_timeout_configuration(application, monkeypatch):
    import inspect
    from unittest.mock import MagicMock

    app, _ = application
    namespace = inspect.unwrap(
        app.view_functions["result"]
    ).__globals__

    connection = MagicMock()
    connection.is_connected.return_value = True

    connect = MagicMock(return_value=connection)

    monkeypatch.setattr(
        namespace["mysql"].connector,
        "connect",
        connect,
    )

    import ast
    from pathlib import Path

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    tree = ast.parse(app_path.read_text(encoding="utf-8"))

    nodes = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "get_db_connection"
    ]

    assert len(nodes) == 1

    isolated_namespace = dict(namespace)

    module = ast.Module(
        body=nodes,
        type_ignores=[],
    )

    exec(
        compile(module, str(app_path), "exec"),
        isolated_namespace,
    )

    actual_helper = isolated_namespace["get_db_connection"]

    assert actual_helper() is connection

    settings = connect.call_args.kwargs

    assert settings["connection_timeout"] == 5
    assert settings["read_timeout"] == 15
    assert settings["write_timeout"] == 15
    assert settings["autocommit"] is False

    connect.assert_called_once()
    connection.close.assert_not_called()


@pytest.mark.parametrize(
    "scenario",
    [
        "cursor-close-failure",
        "connection-close-failure",
        "both-close-failure",
    ],
)
def test_database_independent_cleanup(
    application, scenario, caplog
):
    import inspect
    from unittest.mock import MagicMock

    app, _ = application
    namespace = inspect.unwrap(
        app.view_functions["result"]
    ).__globals__

    cursor = MagicMock()
    connection = MagicMock()

    if scenario in (
        "cursor-close-failure",
        "both-close-failure",
    ):
        cursor.close.side_effect = RuntimeError(
            "synthetic-sensitive-cursor-error"
        )

    if scenario in (
        "connection-close-failure",
        "both-close-failure",
    ):
        connection.close.side_effect = RuntimeError(
            "synthetic-sensitive-connection-error"
        )

    namespace["close_database_resources"](
        cursor, connection
    )

    cursor.close.assert_called_once()
    connection.close.assert_called_once()

    assert "cleanup failed" in caplog.text
    assert "synthetic-sensitive" not in caplog.text


@pytest.mark.parametrize(
    "scenario",
    [
        "success",
        "cursor-close-failure",
        "query-failure",
        "query-and-close-failure",
        "fetch-failure",
    ],
)
def test_database_dataframe_cleanup(
    application, monkeypatch, scenario
):
    import inspect
    from unittest.mock import MagicMock

    app, _ = application
    namespace = inspect.unwrap(
        app.view_functions["result"]
    ).__globals__

    connection = MagicMock()
    cursor = connection.cursor.return_value

    cursor.fetchall.return_value = [("Normal", 0.9)]
    cursor.description = [
        ("predicted_class",),
        ("confidence",),
    ]

    dataframe = object()
    pandas = MagicMock()
    pandas.DataFrame.from_records.return_value = dataframe

    monkeypatch.setitem(namespace, "pd", pandas)

    if scenario in (
        "query-failure",
        "query-and-close-failure",
    ):
        cursor.execute.side_effect = RuntimeError(
            "synthetic-query-failure"
        )

    if scenario == "fetch-failure":
        cursor.fetchall.side_effect = RuntimeError(
            "synthetic-fetch-failure"
        )

    if scenario in (
        "cursor-close-failure",
        "query-and-close-failure",
    ):
        cursor.close.side_effect = RuntimeError(
            "synthetic-cleanup-failure"
        )

    query = "SELECT predicted_class, confidence FROM predictions WHERE username = %s"
    params = ("synthetic-user",)

    if scenario in ("success", "cursor-close-failure"):
        result = namespace["query_to_dataframe"](
            connection, query, params
        )

        assert result is dataframe

    else:
        expected = (
            "synthetic-fetch-failure"
            if scenario == "fetch-failure"
            else "synthetic-query-failure"
        )

        with pytest.raises(RuntimeError, match=expected):
            namespace["query_to_dataframe"](
                connection, query, params
            )

        pandas.DataFrame.from_records.assert_not_called()

    cursor.execute.assert_called_once_with(query, params)
    cursor.close.assert_called_once()

    # The calling route owns the connection.
    connection.close.assert_not_called()


@pytest.mark.parametrize("username,password,confirm,expected", [
    ("", "valid-password-123", "valid-password-123",
     "Username and password are required"),
    ("alice", "valid-password-123", "different-password-123",
     "Passwords do not match"),
    ("alice", "short123", "short123",
     "Password must be at least 12 characters"),
    ("invalid username", "valid-password-123", "valid-password-123",
     "Use a valid username"),
    ("a" * 51, "valid-password-123", "valid-password-123",
     "Use a valid username"),
])
def test_signup_validation_feedback(application, username, password,
                                    confirm, expected):
    app, users = application
    with app.test_client() as client:
        response = client.post("/signup", data={
            "csrf_token": csrf_token(client, "/signup-page"),
            "signup_username": username,
            "signup_password": password,
            "signup_confirm_password": confirm,
        })
        assert response.status_code == 200
        assert expected.encode() in response.data
        assert b'role="alert"' in response.data
        assert b'name="signup_password"' in response.data
        assert not users


def test_signup_success_feedback(application):
    app, users = application
    with app.test_client() as client:
        response = client.post("/signup", data={
            "csrf_token": csrf_token(client, "/signup-page"),
            "signup_username": "feedback_user",
            "signup_password": "valid-password-123",
            "signup_confirm_password": "valid-password-123",
        })
        assert response.status_code == 200
        assert b"Account created successfully!" in response.data
        assert b'role="status"' in response.data
        assert "feedback_user" in users
        assert check_password_hash(
            users["feedback_user"]["password"],
            "valid-password-123",
        )


def test_signup_duplicate_feedback(application):
    app, users = application
    with app.test_client() as client:
        payload = {
            "csrf_token": csrf_token(client, "/signup-page"),
            "signup_username": "duplicate_user",
            "signup_password": "valid-password-123",
            "signup_confirm_password": "valid-password-123",
        }

        first = client.post("/signup", data=payload)
        assert first.status_code == 200
        assert b"Account created successfully!" in first.data

        original_hash = users["duplicate_user"]["password"]

        second = client.post("/signup", data=payload)
        assert second.status_code == 200
        assert b"Username already exists" in second.data
        assert b'role="alert"' in second.data
        assert len(users) == 1
        assert users["duplicate_user"]["password"] == original_hash


@pytest.mark.parametrize("failure_mode", ["busy", "model_exception"])
def test_prediction_failure_recovery(
    application, monkeypatch, tmp_path, failure_mode
):
    import numpy as np
    from PIL import Image
    from types import SimpleNamespace
    from threading import BoundedSemaphore

    app, _users = application
    module = app.view_functions["result"].__wrapped__.__globals__

    semaphore = BoundedSemaphore(1)
    persistence_calls = []
    inference_calls = []

    def successful_predict(batch):
        inference_calls.append("success")
        return np.array([[0.7, 0.1, 0.1, 0.1]])

    def failed_predict(batch):
        inference_calls.append("failure")
        raise RuntimeError("Synthetic model failure")

    def save_prediction(**kwargs):
        persistence_calls.append(kwargs)
        return True

    monkeypatch.setitem(module, "__file__", str(tmp_path / "app.py"))
    monkeypatch.setitem(module, "_INFERENCE_SEMAPHORE", semaphore)
    monkeypatch.setitem(module, "load_img", lambda *a, **k: None)
    monkeypatch.setitem(
        module, "img_to_array",
        lambda *a, **k: np.zeros((224, 224, 3), dtype=np.float32),
    )
    monkeypatch.setitem(module, "save_prediction_to_db", save_prediction)
    monkeypatch.setitem(
        module, "model",
        SimpleNamespace(
            predict=failed_predict if failure_mode == "model_exception"
            else successful_predict
        ),
    )

    with app.test_client() as client:
        with client.session_transaction() as sess:
            sess["username"] = "test-doctor"
            sess["logged_in"] = True
            sess["account_fingerprint"] = "test-fingerprint"
            _register_test_session(app, sess)

        token = csrf_token(client, "/predict")

        def submit_prediction():
            buffer = io.BytesIO()
            Image.new("RGB", (32, 32)).save(buffer, format="PNG")
            buffer.seek(0)

            return client.post(
                "/result",
                data={
                    "csrf_token": token,
                    "image": (buffer, "synthetic.png"),
                },
                content_type="multipart/form-data",
            )

        if failure_mode == "busy":
            assert semaphore.acquire(blocking=False)
            try:
                response = submit_prediction()
                assert response.status_code == 503
                assert response.headers.get("Retry-After") == "1"
                assert b"Prediction service busy" in response.data
                assert b"Return to prediction" in response.data
                assert not inference_calls
            finally:
                semaphore.release()
        else:
            response = submit_prediction()
            assert response.status_code == 503
            assert inference_calls == ["failure"]

        assert not persistence_calls
        assert not list((tmp_path / "uploads").iterdir())

        monkeypatch.setitem(
            module, "model",
            SimpleNamespace(predict=successful_predict),
        )

        recovered = submit_prediction()

        assert recovered.status_code == 200
        assert b"Prediction:" in recovered.data
        assert len(persistence_calls) == 1
        assert persistence_calls[0]["filename"] == ""
        assert persistence_calls[0]["image_path"] == ""
        assert persistence_calls[0]["username"] == "test-doctor"
        assert not list((tmp_path / "uploads").iterdir())
        assert inference_calls[-1] == "success"


@pytest.mark.parametrize(
    "source,standalone",
    [
        ("standalone", True),
        ("home", False),
        ("../../unexpected.html", False),
    ],
)
def test_login_error_template_selection(
    application, source, standalone
):
    app, _users = application

    with app.test_client() as client:
        response = client.post(
            "/login-home",
            data={
                "csrf_token": csrf_token(client, "/login-page"),
                "login_username": "unknown_user",
                "login_password": "invalid-password-123",
                "login_source": source,
            },
        )

        assert response.status_code == 200
        assert b"Invalid username or password" in response.data
        assert b'role="alert"' in response.data

        marker = b'name="login_source" value="standalone"'
        assert (marker in response.data) == standalone

        with client.session_transaction() as sess:
            assert not sess.get("logged_in")


@pytest.fixture
def real_analytics_pandas():
    import pandas
    return pandas


@pytest.mark.parametrize(
    "classes,expected",
    [
        (
            ["Polyps", "Polyps", "Normal"],
            "Polyps",
        ),
        (
            ["Polyps", "Ulcerative Colitis"],
            "Tie: Polyps, Ulcerative Colitis",
        ),
        (
            ["Normal", "Polyps", "Ulcerative Colitis", "Esophagitis"],
            "Tie: Esophagitis, Normal, Polyps, Ulcerative Colitis",
        ),
        (
            [],
            "No prediction data for your account yet",
        ),
    ],
)
def test_analytics_top_class_distribution(
    real_analytics_pandas, application, monkeypatch,
    classes, expected
):
    from datetime import datetime
    import re

    app, _users = application
    module = app.view_functions["analysis"].__wrapped__.__globals__

    import sys

    monkeypatch.setitem(
        sys.modules, "pandas", real_analytics_pandas
    )

    monkeypatch.setitem(
        module, "pd", real_analytics_pandas
    )

    frame = real_analytics_pandas.DataFrame({
        "predicted_class": classes,
        "confidence": [0.85] * len(classes),
        "prediction_timestamp": [datetime.now()] * len(classes),
    })

    class FakeConnection:
        def close(self):
            pass

    def fake_query(connection, query, params):
        assert params == ("test-doctor",)
        return frame

    monkeypatch.setitem(
        module, "get_db_connection", FakeConnection
    )
    monkeypatch.setitem(
        module, "query_to_dataframe", fake_query
    )

    with app.test_client() as client:
        with client.session_transaction() as sess:
            sess["logged_in"] = True
            sess["username"] = "test-doctor"
            sess["account_fingerprint"] = "test-fingerprint"
            _register_test_session(app, sess)

        response = client.get("/analysis")
        assert response.status_code == 200

        html = response.get_data(as_text=True)

        if classes:
            match = re.search(
                r"Most Predicted Class</h3>\s*<div[^>]*>(.*?)</div>",
                html,
                re.DOTALL,
            )
            assert match is not None
            assert match.group(1).strip() == expected
        else:
            assert expected in html
