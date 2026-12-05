"""Regression tests for server-side session storage."""

import importlib.util
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest


ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location(
    "wce_session_registry_test",
    ROOT / "session_registry.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

SessionRegistry = module.SessionRegistry


@pytest.fixture
def registry():
    return SessionRegistry(ttl_seconds=60)


def test_unique_session_identifiers(registry):
    ids = {
        registry.create("doctor", "fingerprint")
        for _ in range(100)
    }

    assert len(ids) == 100
    assert all(len(value) == 64 for value in ids)


def test_active_session_validation(registry):
    sid = registry.create("doctor", "fingerprint")

    assert registry.is_active(
        sid, "doctor", "fingerprint"
    )


@pytest.mark.parametrize("username,fingerprint", [
    ("another_doctor", "fingerprint"),
    ("doctor", "different-fingerprint"),
])
def test_session_binding(registry, username, fingerprint):
    sid = registry.create("doctor", "fingerprint")

    assert not registry.is_active(
        sid, username, fingerprint
    )


def test_session_revocation(registry):
    sid = registry.create("doctor", "fingerprint")

    assert registry.revoke(sid)
    assert not registry.is_active(
        sid, "doctor", "fingerprint"
    )
    assert not registry.revoke(sid)


@pytest.mark.parametrize("username", [
    "doctor",
    "another_doctor",
])
def test_independent_sessions(registry, username):
    first = registry.create("doctor", "fingerprint")
    second = registry.create(username, "fingerprint")

    assert registry.revoke(first)
    assert registry.is_active(
        second, username, "fingerprint"
    )


@pytest.mark.parametrize("sid", [
    None, "", 123, [], {}, "x" * 64,
    "a" * 63, "a" * 65,
])
def test_malformed_session_ids(registry, sid):
    assert not registry.is_active(
        sid, "doctor", "fingerprint"
    )
    assert not registry.revoke(sid)


def test_session_expiration(registry, monkeypatch):
    clock = Mock(return_value=100)

    monkeypatch.setattr(
        module.time, "monotonic", clock
    )

    sid = registry.create("doctor", "fingerprint")

    clock.return_value = 159

    assert registry.is_active(
        sid, "doctor", "fingerprint"
    )

    clock.return_value = 160

    assert not registry.is_active(
        sid, "doctor", "fingerprint"
    )

    assert not registry._sessions


def test_concurrent_session_lifecycle(registry):
    with ThreadPoolExecutor(max_workers=8) as executor:
        ids = list(executor.map(
            lambda _: registry.create(
                "doctor", "fingerprint"
            ),
            range(100),
        ))

    assert len(set(ids)) == 100

    assert all(
        registry.is_active(
            sid, "doctor", "fingerprint"
        )
        for sid in ids
    )

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(
            registry.revoke, ids
        ))

    assert all(results)

    assert not any(
        registry.is_active(
            sid, "doctor", "fingerprint"
        )
        for sid in ids
    )


@pytest.mark.parametrize("username,fingerprint", [
    (None, "fingerprint"),
    ("", "fingerprint"),
    ("   ", "fingerprint"),
    ("a" * 51, "fingerprint"),
    (123, "fingerprint"),
    ("doctor", None),
    ("doctor", ""),
    ("doctor", 123),
    ("doctor", "a" * 129),
    ("doctor", chr(233)),
])
def test_invalid_session_binding(
    registry, username, fingerprint
):
    with pytest.raises(ValueError):
        registry.create(username, fingerprint)

    assert not registry._sessions


@pytest.mark.parametrize("ttl", [
    0, -1, 1.5, None, "60", True, False,
])
def test_invalid_session_lifetime(ttl):
    with pytest.raises(ValueError):
        SessionRegistry(ttl_seconds=ttl)


def test_unsupported_storage():
    with pytest.raises(ValueError):
        SessionRegistry(storage_uri="unsupported://")


def test_unknown_session(registry):
    assert not registry.is_active(
        "a" * 64, "doctor", "fingerprint"
    )


def test_registry_instance_isolation():
    first = SessionRegistry()
    second = SessionRegistry()

    sid = first.create("doctor", "fingerprint")

    assert first.is_active(
        sid, "doctor", "fingerprint"
    )

    assert not second.is_active(
        sid, "doctor", "fingerprint"
    )


def test_identifier_collision_recovery(
    registry, monkeypatch
):
    first = "a" * 64
    second = "b" * 64

    generator = Mock(
        side_effect=[first, first, second]
    )

    monkeypatch.setattr(
        module.secrets, "token_hex", generator
    )

    assert registry.create(
        "doctor", "fingerprint"
    ) == first

    assert registry.create(
        "doctor", "fingerprint"
    ) == second

    assert generator.call_count == 3


def test_identifier_collision_exhaustion(
    registry, monkeypatch
):
    generator = Mock(return_value="a" * 64)

    monkeypatch.setattr(
        module.secrets, "token_hex", generator
    )

    registry.create("doctor", "fingerprint")

    with pytest.raises(RuntimeError):
        registry.create("doctor", "fingerprint")

    assert len(registry._sessions) == 1
    assert generator.call_count == 4
