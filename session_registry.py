"""Server-side authentication session registry."""

import hashlib
import hmac
import json
import secrets
import threading
import time


class SessionRegistry:
    def __init__(self, storage_uri="memory://", ttl_seconds=28800):
        if type(ttl_seconds) is not int or ttl_seconds <= 0:
            raise ValueError("Invalid session lifetime")

        self.ttl_seconds = ttl_seconds
        self._lock = threading.RLock()
        self._sessions = {}
        self._redis = None

        if storage_uri.startswith(("redis://", "rediss://")):
            import redis

            self._redis = redis.Redis.from_url(
                storage_uri,
                socket_connect_timeout=2,
                socket_timeout=2,
                decode_responses=True,
            )
        elif storage_uri != "memory://":
            raise ValueError("Unsupported session storage")

    @staticmethod
    def _valid_id(session_id):
        return (
            isinstance(session_id, str)
            and len(session_id) == 64
            and all(c in "0123456789abcdef" for c in session_id)
        )

    @staticmethod
    def _key(session_id):
        digest = hashlib.sha256(
            session_id.encode("ascii")
        ).hexdigest()

        return "wce:auth-session:v1:" + digest

    @staticmethod
    def _binding(username, fingerprint):
        return json.dumps(
            [username, fingerprint],
            ensure_ascii=True,
            separators=(",", ":"),
        )

    def _purge_expired(self, now):
        expired = [
            key for key, (_, deadline) in self._sessions.items()
            if deadline <= now
        ]

        for key in expired:
            self._sessions.pop(key, None)

    def create(self, username, fingerprint):
        if (
            not isinstance(username, str)
            or not username.strip()
            or len(username) > 50
            or not isinstance(fingerprint, str)
            or not fingerprint
            or not fingerprint.isascii()
            or len(fingerprint) > 128
        ):
            raise ValueError("Invalid session binding")

        binding = self._binding(username, fingerprint)

        for _ in range(3):
            session_id = secrets.token_hex(32)
            key = self._key(session_id)

            if self._redis is not None:
                created = self._redis.set(
                    key,
                    binding,
                    ex=self.ttl_seconds,
                    nx=True,
                )

                if created:
                    return session_id
            else:
                with self._lock:
                    now = time.monotonic()
                    self._purge_expired(now)

                    if key not in self._sessions:
                        self._sessions[key] = (
                            binding,
                            now + self.ttl_seconds,
                        )
                        return session_id

        raise RuntimeError("Unable to allocate session")

    def is_active(self, session_id, username, fingerprint):
        if not self._valid_id(session_id):
            return False

        key = self._key(session_id)
        expected = self._binding(username, fingerprint)

        if self._redis is not None:
            actual = self._redis.get(key)
        else:
            with self._lock:
                self._purge_expired(time.monotonic())
                record = self._sessions.get(key)
                actual = record[0] if record else None

        return (
            isinstance(actual, str)
            and hmac.compare_digest(actual, expected)
        )

    def revoke(self, session_id):
        if not self._valid_id(session_id):
            return False

        key = self._key(session_id)

        if self._redis is not None:
            return bool(self._redis.delete(key))

        with self._lock:
            return self._sessions.pop(key, None) is not None
