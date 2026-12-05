import importlib.util
import os
import re
import uuid
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.getenv("WCE_REDIS_TEST") != "1",
    reason="Requires an isolated Redis integration environment",
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def redis_uri(monkeypatch):
    import redis

    uri = os.environ["WCE_TEST_REDIS_URI"]
    assert uri == "redis://127.0.0.1:6379/15", (
        "Only the dedicated local CI Redis database is allowed"
    )

    connection = redis.Redis.from_url(uri)
    assert connection.ping()

    monkeypatch.setenv("WCE_PRODUCTION", "true")
    monkeypatch.setenv("COOKIE_SECURE", "true")
    monkeypatch.setenv("WCE_ALLOW_SELF_SIGNUP", "false")
    monkeypatch.setenv("RATELIMIT_STORAGE_URI", uri)
    monkeypatch.setenv(
        "FLASK_SECRET_KEY",
        "disposable-redis-integration-test-secret-123456",
    )

    try:
        yield uri
    finally:
        connection.close()


def load_application(monkeypatch):
    name = "wce_redis_" + uuid.uuid4().hex
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "app.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    module.app.config.update(
        TESTING=False,
        PROPAGATE_EXCEPTIONS=False,
    )

    calls = []

    def reject_credentials(username, password):
        calls.append(username)
        return False

    monkeypatch.setattr(
        module, "verify_doctor_credentials", reject_credentials
    )
    monkeypatch.setattr(
        module,
        "resolve_login_account",
        lambda username: username,
    )
    return module, calls


def login_attempt(client, ip, username="absent"):
    options = {
        "base_url": "https://localhost",
        "environ_overrides": {"REMOTE_ADDR": ip},
    }

    page = client.get("/", **options)
    assert page.status_code == 200

    match = re.search(
        rb'name="csrf_token"\s+value="([^"]+)"',
        page.data,
    )
    assert match, "CSRF token missing"

    return client.post(
        "/login-home",
        data={
            "login_username": username,
            "login_password": "incorrect",
            "csrf_token": match.group(1).decode(),
        },
        headers={"Referer": "https://localhost/"},
        **options,
    )


def test_shared_redis_rate_limit(redis_uri, monkeypatch):
    first, first_calls = load_application(monkeypatch)
    second, second_calls = load_application(monkeypatch)

    ip = "198.18." + ".".join(
        str(value) for value in uuid.uuid4().bytes[:2]
    )

    client_a = first.app.test_client()
    client_b = second.app.test_client()

    for client in [
        client_a, client_b, client_a, client_b, client_a
    ]:
        username = "test_" + uuid.uuid4().hex

        response = login_attempt(client, ip, username)

        assert response.status_code == 200
        assert b"Invalid username or password" in response.data

    response = login_attempt(
        client_b, ip, "test_" + uuid.uuid4().hex
    )

    assert response.status_code == 429
    assert len(first_calls) + len(second_calls) == 5


def test_redis_unavailable_fails_closed(redis_uri, monkeypatch):
    monkeypatch.setenv(
        "RATELIMIT_STORAGE_URI",
        "redis://127.0.0.1:1/15?socket_connect_timeout=1",
    )

    module, calls = load_application(monkeypatch)

    with module.app.test_client() as client:
        response = login_attempt(client, "198.19.0.1")
        assert response.status_code in (500, 503)

    assert not calls, "Authentication executed without rate limiting"


@pytest.mark.parametrize("variable,value,message", [
    (
        "RATELIMIT_STORAGE_URI", "memory://",
        "Production requires a Redis",
    ),
    (
        "COOKIE_SECURE", "false",
        "Production requires secure session cookies",
    ),
    (
        "WCE_ALLOW_SELF_SIGNUP", "true",
        "Production forbids unverified doctor self-signup",
    ),
])
def test_production_rejects_unsafe_configuration(
    redis_uri, monkeypatch, variable, value, message
):
    monkeypatch.setenv(variable, value)

    with pytest.raises(RuntimeError, match=message):
        load_application(monkeypatch)



def test_redis_shared_session_storage(redis_uri):
    from session_registry import SessionRegistry

    first = SessionRegistry(redis_uri)
    second = SessionRegistry(redis_uri)

    username = "test_" + uuid.uuid4().hex
    fingerprint = "synthetic-fingerprint"
    sid = first.create(username, fingerprint)

    try:
        assert second.is_active(
            sid, username, fingerprint
        )
        assert not second.is_active(
            sid, username, "incorrect-fingerprint"
        )
        assert not second.is_active(
            sid, "another-account", fingerprint
        )
    finally:
        first.revoke(sid)


def test_redis_cross_instance_revocation(redis_uri):
    from session_registry import SessionRegistry

    first = SessionRegistry(redis_uri)
    second = SessionRegistry(redis_uri)

    username = "test_" + uuid.uuid4().hex
    fingerprint = "synthetic-fingerprint"
    sid = first.create(username, fingerprint)

    try:
        assert second.is_active(
            sid, username, fingerprint
        )
        assert second.revoke(sid)
        assert not first.is_active(
            sid, username, fingerprint
        )
        assert not second.is_active(
            sid, username, fingerprint
        )
        assert not first.revoke(sid)
    finally:
        first.revoke(sid)


def test_redis_independent_sessions(redis_uri):
    from session_registry import SessionRegistry

    first = SessionRegistry(redis_uri)
    second = SessionRegistry(redis_uri)

    username = "test_" + uuid.uuid4().hex
    fingerprint = "synthetic-fingerprint"

    ids = []

    try:
        ids.append(first.create(username, fingerprint))
        ids.append(second.create(username, fingerprint))

        assert ids[0] != ids[1]
        assert second.revoke(ids[0])

        assert not first.is_active(
            ids[0], username, fingerprint
        )
        assert first.is_active(
            ids[1], username, fingerprint
        )
    finally:
        for sid in ids:
            first.revoke(sid)


def test_redis_session_expiration_configuration(redis_uri):
    from session_registry import SessionRegistry

    registry = SessionRegistry(
        redis_uri, ttl_seconds=60
    )

    username = "test_" + uuid.uuid4().hex
    fingerprint = "synthetic-fingerprint"
    sid = registry.create(username, fingerprint)

    try:
        key = registry._key(sid)
        ttl = registry._redis.ttl(key)

        assert 0 < ttl <= 60

        # Force expiration without a long sleep.
        assert registry._redis.pexpire(key, 0)

        assert not registry.is_active(
            sid, username, fingerprint
        )
    finally:
        registry.revoke(sid)


def test_redis_session_storage_unavailable(redis_uri):
    import redis
    from session_registry import SessionRegistry

    registry = SessionRegistry(
        "redis://127.0.0.1:1/15"
        "?socket_connect_timeout=1&socket_timeout=1"
    )

    username = "test_" + uuid.uuid4().hex
    fingerprint = "synthetic-fingerprint"
    sid = "a" * 64

    with pytest.raises(redis.exceptions.RedisError):
        registry.create(username, fingerprint)

    with pytest.raises(redis.exceptions.RedisError):
        registry.is_active(
            sid, username, fingerprint
        )

    with pytest.raises(redis.exceptions.RedisError):
        registry.revoke(sid)

    assert not registry._sessions



@pytest.mark.parametrize("same_account", [True, False])
def test_redis_http_cross_instance_logout(
    redis_uri, monkeypatch, same_account
):
    first, _ = load_application(monkeypatch)
    second, _ = load_application(monkeypatch)

    assert first.session_registry is not second.session_registry
    assert first.session_registry._redis is not None
    assert second.session_registry._redis is not None

    username = "test_" + uuid.uuid4().hex
    other_username = (
        username if same_account
        else "test_" + uuid.uuid4().hex
    )

    password = "synthetic-integration-password"
    fingerprint = "synthetic-integration-fingerprint"

    accounts = {username, other_username}

    for module in (first, second):
        monkeypatch.setattr(
            module,
            "verify_doctor_credentials",
            lambda user, pwd: (
                user in accounts and pwd == password
            ),
        )
        monkeypatch.setattr(
            module,
            "account_session_fingerprint",
            lambda user: (
                fingerprint if user in accounts else None
            ),
        )

    options = {
        "base_url": "https://localhost",
        "environ_overrides": {
            "REMOTE_ADDR": "198.18." + ".".join(
                str(value)
                for value in uuid.uuid4().bytes[:2]
            )
        },
    }

    headers = {"Referer": "https://localhost/"}

    def get_token(client, page="/"):
        response = client.get(page, **options)
        assert response.status_code == 200

        match = re.search(
            rb'name="csrf_token"\s+value="([^"]+)"',
            response.data,
        )
        assert match, "CSRF token missing"

        return match.group(1).decode()

    session_ids = []

    def authenticate(module, user):
        client = module.app.test_client()
        token = get_token(client)

        response = client.post(
            "/login-home",
            data={
                "login_username": user,
                "login_password": password,
                "csrf_token": token,
            },
            headers=headers,
            **options,
        )

        assert response.status_code == 200

        with client.session_transaction(
            base_url="https://localhost"
        ) as sess:
            assert sess["logged_in"] is True
            assert sess["username"] == user

            sid = sess["session_id"]
            session_ids.append(sid)

        assert module.session_registry.is_active(
            sid, user, fingerprint
        )

        assert client.get(
            "/predict", **options
        ).status_code == 200

        return client, sid

    try:
        client_a, sid_a = authenticate(first, username)

        independent, sid_independent = authenticate(
            second, other_username
        )

        assert sid_a != sid_independent

        cookie_name = first.app.config[
            "SESSION_COOKIE_NAME"
        ]

        cookie = client_a.get_cookie(cookie_name)
        assert cookie is not None

        client_b = second.app.test_client()

        client_b.set_cookie(
            cookie_name,
            cookie.value,
            domain="localhost",
            secure=True,
        )

        # Application B accepts the session issued by A.
        assert client_b.get(
            "/predict", **options
        ).status_code == 200

        assert second.session_registry.is_active(
            sid_a, username, fingerprint
        )

        token = get_token(client_b, "/predict")

        # Revoke the shared session through application B.
        response = client_b.post(
            "/logout",
            data={"csrf_token": token},
            headers=headers,
            **options,
        )

        assert response.status_code in (302, 303)

        assert not first.session_registry.is_active(
            sid_a, username, fingerprint
        )

        assert not second.session_registry.is_active(
            sid_a, username, fingerprint
        )

        # Application A must reject its original cookie.
        response = client_a.get("/predict", **options)

        assert response.status_code in (
            302, 303, 401, 403
        )

        # Replay the original cookie against both instances.
        for module in (first, second):
            for endpoint in (
                "/predict",
                "/analysis",
                "/download-report",
                "/result",
            ):
                replay = module.app.test_client()

                replay.set_cookie(
                    cookie_name,
                    cookie.value,
                    domain="localhost",
                    secure=True,
                )

                response = replay.get(
                    endpoint, **options
                )

                assert response.status_code in (
                    302, 303, 401, 403
                )

                assert response.mimetype != "text/csv"

        # Independent authenticated sessions remain valid.
        assert second.session_registry.is_active(
            sid_independent,
            other_username,
            fingerprint,
        )

        assert independent.get(
            "/predict", **options
        ).status_code == 200

    finally:
        for sid in session_ids:
            first.session_registry.revoke(sid)


def test_redis_account_rate_limit_across_instances(
    redis_uri, monkeypatch
):
    first, first_calls = load_application(monkeypatch)
    second, second_calls = load_application(monkeypatch)

    username = "test_" + uuid.uuid4().hex
    other = "test_" + uuid.uuid4().hex

    client_a = first.app.test_client()
    client_b = second.app.test_client()

    ips = set()

    def unique_ip():
        while True:
            ip = "198.19." + ".".join(
                str(value) for value in uuid.uuid4().bytes[:2]
            )

            if ip not in ips:
                ips.add(ip)
                return ip

    for client in [
        client_a, client_b, client_a, client_b, client_a
    ]:
        response = login_attempt(
            client, unique_ip(), username
        )

        assert response.status_code == 200

    response = login_attempt(
        client_b, unique_ip(), username
    )

    assert response.status_code == 429

    assert len(first_calls) + len(second_calls) == 5

    response = login_attempt(
        client_b, unique_ip(), other
    )

    assert response.status_code == 200
    assert len(first_calls) + len(second_calls) == 6


def test_redis_inference_rate_limit_across_instances(
    redis_uri, monkeypatch, tmp_path
):
    import io
    import numpy as np
    from PIL import Image
    from types import SimpleNamespace

    first, _ = load_application(monkeypatch)
    second, _ = load_application(monkeypatch)

    assert first.limiter is not second.limiter
    assert first.session_registry is not second.session_registry

    username = "test_" + uuid.uuid4().hex
    other = "test_" + uuid.uuid4().hex

    accounts = {username, other}
    fingerprint = "synthetic-inference-fingerprint"

    calls = []
    saved = []
    session_ids = []

    def predict(batch):
        calls.append(batch.shape)
        return np.array([[0.7, 0.1, 0.1, 0.1]])

    def save(**kwargs):
        saved.append(kwargs)
        return True

    for index, module in enumerate((first, second)):
        location = tmp_path / str(index)
        location.mkdir()

        monkeypatch.setattr(
            module, "__file__", str(location / "app.py")
        )

        monkeypatch.setattr(
            module,
            "account_session_fingerprint",
            lambda user: (
                fingerprint if user in accounts else None
            ),
        )

        monkeypatch.setattr(
            module,
            "model",
            SimpleNamespace(predict=predict),
        )

        monkeypatch.setattr(
            module, "load_img", lambda *a, **k: None
        )

        monkeypatch.setattr(
            module,
            "img_to_array",
            lambda *a, **k: np.zeros(
                (224, 224, 3), dtype=np.float32
            ),
        )

        monkeypatch.setattr(
            module, "save_prediction_to_db", save
        )

    def submit(module, user, index):
        client = module.app.test_client()

        sid = module.session_registry.create(
            user, fingerprint
        )
        session_ids.append(sid)

        with client.session_transaction(
            base_url="https://localhost"
        ) as sess:
            sess["logged_in"] = True
            sess["username"] = user
            sess["account_fingerprint"] = fingerprint
            sess["session_id"] = sid

        options = {
            "base_url": "https://localhost",
            "environ_overrides": {
                "REMOTE_ADDR": f"192.0.2.{index}"
            },
        }

        page = client.get("/predict", **options)

        assert page.status_code == 200

        match = re.search(
            rb'name="csrf_token"\s+value="([^"]+)"',
            page.data,
        )

        assert match, "CSRF token missing"

        buffer = io.BytesIO()

        Image.new("RGB", (32, 32)).save(
            buffer, format="PNG"
        )

        buffer.seek(0)

        return client.post(
            "/result",
            data={
                "csrf_token": match.group(1).decode(),
                "image": (buffer, "synthetic.png"),
            },
            content_type="multipart/form-data",
            headers={
                "Referer": "https://localhost/predict"
            },
            **options,
        )

    try:
        modules = [
            first, second, first, second, first
        ]

        for index, module in enumerate(modules, 1):
            response = submit(module, username, index)

            assert response.status_code == 200

        response = submit(second, username, 6)

        assert response.status_code == 429
        assert len(calls) == 5
        assert len(saved) == 5

        response = submit(second, other, 7)

        assert response.status_code == 200
        assert len(calls) == 6
        assert len(saved) == 6

        assert [
            entry["username"] for entry in saved
        ] == [username] * 5 + [other]

        assert len(set(session_ids)) == 7

        for index in range(2):
            uploads = tmp_path / str(index) / "uploads"

            assert (
                not uploads.exists()
                or not list(uploads.iterdir())
            )

    finally:
        for sid in session_ids:
            first.session_registry.revoke(sid)
