"""MySQL integration tests against a throwaway CI database.

These tests exercise real parameterized SQL and commits.
Keras/model inference is stubbed, while real Pandas is used
for HTTP analytics and CSV integration.
Run only when WCE_MYSQL_TEST=1 and ONLY against a disposable test database.
"""
import importlib.util
from itertools import count
import os
import sys
import types
import uuid
from pathlib import Path

import pytest
from werkzeug.security import check_password_hash

ROOT = Path(__file__).resolve().parents[1]
_test_client_ips = count(1)


def isolated_test_client(app):
    client = app.test_client()
    client.environ_base['REMOTE_ADDR'] = (
        f'192.0.2.{next(_test_client_ips)}'
    )
    return client

@pytest.fixture(scope="module")
def integration_app(safe_test_environment, verify_disposable_database):
    if os.getenv("WCE_MYSQL_TEST") != "1":
        pytest.skip("MySQL integration disabled; set WCE_MYSQL_TEST=1 for disposable CI DB")
    dbname = os.environ.get("DB_NAME", "")
    if dbname != "colon_disease_db_test":
        pytest.fail("Refusing tests on non-disposable database: use DB_NAME=colon_disease_db_test")
    with pytest.MonkeyPatch.context() as patch:

        # Stub expensive ML modules only. mysql.connector remains fully real.
        model_module = types.ModuleType("keras.models")
        model_module.load_model = lambda path, **kwargs: object()
        preprocessing_image = types.ModuleType("keras.preprocessing.image")
        preprocessing_image.load_img = lambda *args, **kw: None
        preprocessing_image.img_to_array = lambda *args, **kw: None
        keras_module = types.ModuleType("keras")
        keras_module.__path__ = []
        preprocessing = types.ModuleType("keras.preprocessing")
        preprocessing.__path__ = []
        for name, module in [
            ("keras", keras_module), ("keras.models", model_module),
            ("keras.preprocessing", preprocessing), ("keras.preprocessing.image", preprocessing_image),
        ]:
            patch.setitem(sys.modules, name, module)
        # Use real Pandas for HTTP analytics and CSV isolation tests.
        import pandas
        assert hasattr(pandas, "DataFrame")
        spec = importlib.util.spec_from_file_location("wce_mysql_integration_app", ROOT / "app.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.app.config.update(TESTING=True)
        connection = module.get_db_connection()
        assert connection is not None
        try:
            verify_disposable_database(connection)
        finally:
            connection.close()
        yield module

@pytest.fixture
def db(integration_app, verify_disposable_database):
    import mysql.connector

    connection = mysql.connector.connect(**integration_app.DB_CONFIG)
    try:
        verify_disposable_database(connection)
        yield connection
    finally:
        connection.rollback()
        connection.close()


def test_real_mysql_registration_hashing_and_authentication(integration_app, db):
    username = "ci_" + uuid.uuid4().hex[:20]
    password = "correct-test-password-123"
    try:
        assert integration_app.register_user(username, password)
        cur = db.cursor()
        cur.execute("SELECT password, role FROM users WHERE username=%s", (username,))
        row = cur.fetchone()
        cur.close()
        assert row is not None
        assert row[0] != password
        assert check_password_hash(row[0], password)
        assert row[1] == "doctor"
        assert integration_app.verify_doctor_credentials(username, password)
        assert not integration_app.verify_doctor_credentials(username, "incorrect")
        assert not integration_app.verify_doctor_credentials(username + "' OR 1=1 --", password)
    finally:
        db.rollback()
        cur = db.cursor()
        cur.execute("DELETE FROM users WHERE username=%s", (username,))
        db.commit()
        cur.close()


def test_real_mysql_predictions_user_isolation(integration_app, db):
    owner = "ci_" + uuid.uuid4().hex[:20]
    other = "ci_" + uuid.uuid4().hex[:20]
    try:
        assert integration_app.save_prediction_to_db(
            "example.png", "Normal", 0.91, "/temporary/not-a-real-medical-file.png", owner
        )
        cur = db.cursor()
        cur.execute("SELECT COUNT(*) FROM predictions WHERE username=%s", (owner,))
        assert cur.fetchone()[0] == 1
        cur.execute("SELECT COUNT(*) FROM predictions WHERE username=%s", (other,))
        assert cur.fetchone()[0] == 0
        cur.close()
    finally:
        db.rollback()
        cur = db.cursor()
        cur.execute("DELETE FROM predictions WHERE username=%s", (owner,))
        db.commit()
        cur.close()


@pytest.mark.parametrize("change", [
    "password_reset",
    "role_change",
    "account_deletion",
])
def test_real_mysql_session_revocation(integration_app, db, change):
    import re
    from werkzeug.security import generate_password_hash

    username = "ci_" + uuid.uuid4().hex[:20]
    password = "synthetic-test-password-123"
    app = integration_app.app

    try:
        assert integration_app.register_user(username, password)

        fingerprint = integration_app.account_session_fingerprint(username)
        assert fingerprint
        assert len(fingerprint) == 64

        client = isolated_test_client(app)

        page = client.get("/")
        assert page.status_code == 200

        match = re.search(
            rb'name="csrf_token"\s+value="([^"]+)"',
            page.data
        )
        assert match

        response = client.post("/login-home", data={
            "login_username": username,
            "login_password": password,
            "csrf_token": match.group(1).decode(),
        })

        assert response.status_code == 200

        with client.session_transaction() as sess:
            assert sess["logged_in"] is True
            assert sess["account_fingerprint"] == fingerprint

        assert client.get("/predict").status_code == 200

        cursor = db.cursor()
        try:
            if change == "password_reset":
                cursor.execute(
                    "UPDATE users SET password=%s WHERE username=%s",
                    (generate_password_hash("new-test-password-456"), username)
                )
            elif change == "role_change":
                cursor.execute(
                    "UPDATE users SET role=%s WHERE username=%s",
                    ("viewer", username)
                )
            else:
                cursor.execute(
                    "DELETE FROM users WHERE username=%s",
                    (username,)
                )

            assert cursor.rowcount == 1
            db.commit()
        finally:
            cursor.close()

        updated = integration_app.account_session_fingerprint(username)

        if change == "password_reset":
            assert updated and updated != fingerprint
        else:
            assert updated is None

        response = client.get("/download-report")
        assert response.status_code == 401

        with client.session_transaction() as sess:
            assert "logged_in" not in sess

    finally:
        db.rollback()
        cursor = db.cursor()
        try:
            cursor.execute(
                "DELETE FROM users WHERE username=%s",
                (username,)
            )
            db.commit()
        finally:
            cursor.close()


def test_database_outage_denies_authenticated_access(
    integration_app, db, monkeypatch
):
    import re

    username = "ci_" + uuid.uuid4().hex[:20]
    password = "synthetic-outage-test-password-123"
    app = integration_app.app

    try:
        assert integration_app.register_user(username, password)

        client = isolated_test_client(app)

        page = client.get("/")
        assert page.status_code == 200

        match = re.search(
            rb'name="csrf_token"\s+value="([^"]+)"',
            page.data
        )
        assert match

        response = client.post("/login-home", data={
            "login_username": username,
            "login_password": password,
            "csrf_token": match.group(1).decode(),
        })

        assert response.status_code == 200

        with client.session_transaction() as sess:
            assert sess["logged_in"] is True
            assert sess["account_fingerprint"]

        assert client.get("/predict").status_code == 200

        with monkeypatch.context() as outage:
            outage.setattr(
                integration_app,
                "get_db_connection",
                lambda: None
            )

            assert integration_app.account_session_fingerprint(username) is None

            response = client.get("/download-report")

            assert response.status_code == 401

            with client.session_transaction() as sess:
                assert "logged_in" not in sess

        assert integration_app.account_session_fingerprint(username)

        with client.session_transaction() as sess:
            assert "logged_in" not in sess

        assert client.get("/predict").status_code in (302, 303, 401, 403)

    finally:
        db.rollback()
        cursor = db.cursor()
        try:
            cursor.execute(
                "DELETE FROM users WHERE username=%s",
                (username,)
            )
            db.commit()
        finally:
            cursor.close()


def test_real_mysql_http_analytics_isolation(integration_app, db):
    import re
    import json

    owner = "ci_" + uuid.uuid4().hex[:20]
    other = "ci_" + uuid.uuid4().hex[:20]
    password = "synthetic-isolation-password-123"
    app = integration_app.app

    def login(username):
        client = isolated_test_client(app)
        page = client.get("/")
        assert page.status_code == 200

        match = re.search(
            rb'name="csrf_token"\s+value="([^"]+)"',
            page.data
        )
        assert match

        response = client.post("/login-home", data={
            "login_username": username,
            "login_password": password,
            "csrf_token": match.group(1).decode(),
        })
        assert response.status_code == 200

        with client.session_transaction() as sess:
            assert sess["logged_in"] is True
            assert sess["username"] == username
            assert sess["account_fingerprint"]

        return client

    def analytics(client, range_option):
        response = client.get(
            "/analysis",
            query_string={"range": range_option}
        )
        assert response.status_code == 200
        assert b"Analysis temporarily unavailable" not in response.data

        match = re.search(
            rb'const chartData\s*=\s*(\{.*?\});',
            response.data,
            re.DOTALL
        )
        assert match, "Analytics chart data missing"

        data = json.loads(match.group(1))

        assert len(data["labels"]) == len(data["counts"])
        assert len(data["labels"]) == len(data["avg_confidence"])

        return (
            dict(zip(data["labels"], data["counts"])),
            dict(zip(data["labels"], data["avg_confidence"]))
        )

    try:
        assert integration_app.register_user(owner, password)
        assert integration_app.register_user(other, password)

        records = [
            (owner, "Normal", 0.80),
            (owner, "Normal", 0.90),
            (owner, "Polyps", 0.70),
            (other, "Esophagitis", 0.60),
            (other, "Esophagitis", 0.80),
        ]

        for username, label, confidence in records:
            assert integration_app.save_prediction_to_db(
                "", label, confidence, "", username
            )

        owner_client = login(owner)
        other_client = login(other)

        expected_owner = {
            "Normal": 2,
            "Ulcerative Colitis": 0,
            "Polyps": 1,
            "Esophagitis": 0,
        }

        expected_other = {
            "Normal": 0,
            "Ulcerative Colitis": 0,
            "Polyps": 0,
            "Esophagitis": 2,
        }

        for range_option in ("till_date", "week"):
            owner_counts, owner_confidence = analytics(
                owner_client, range_option
            )
            other_counts, other_confidence = analytics(
                other_client, range_option
            )

            print("Range:", range_option)
            print("Account A:", owner_counts)
            print("Account B:", other_counts)

            assert owner_counts == expected_owner
            assert other_counts == expected_other

            assert sum(owner_counts.values()) == 3
            assert sum(other_counts.values()) == 2

            assert owner_confidence["Normal"] == pytest.approx(0.85)
            assert owner_confidence["Polyps"] == pytest.approx(0.70)
            assert owner_confidence["Esophagitis"] is None

            assert other_confidence["Esophagitis"] == pytest.approx(0.70)
            assert other_confidence["Normal"] is None
            assert other_confidence["Polyps"] is None

    finally:
        db.rollback()
        cursor = db.cursor()
        try:
            cursor.execute(
                "DELETE FROM predictions WHERE username IN (%s, %s)",
                (owner, other)
            )
            cursor.execute(
                "DELETE FROM users WHERE username IN (%s, %s)",
                (owner, other)
            )
            db.commit()
        finally:
            cursor.close()

def test_real_mysql_http_csv_isolation(integration_app, db):
    import csv
    import io
    import re
    from datetime import datetime

    owner = "ci_" + uuid.uuid4().hex[:20]
    other = "ci_" + uuid.uuid4().hex[:20]
    password = "synthetic-csv-password-123"
    app = integration_app.app

    def login(username):
        client = isolated_test_client(app)
        page = client.get("/")
        assert page.status_code == 200

        match = re.search(
            rb'name="csrf_token"\s+value="([^"]+)"',
            page.data
        )
        assert match

        response = client.post("/login-home", data={
            "login_username": username,
            "login_password": password,
            "csrf_token": match.group(1).decode(),
        })

        assert response.status_code == 200

        with client.session_transaction() as sess:
            assert sess["logged_in"] is True
            assert sess["username"] == username
            assert sess["account_fingerprint"]

        return client

    def expected_records(username):
        cursor = db.cursor()
        try:
            cursor.execute(
                """
                SELECT id, predicted_class, confidence,
                       prediction_timestamp
                FROM predictions
                WHERE username=%s
                """,
                (username,)
            )

            return {
                row[0]: (row[1], float(row[2]), row[3])
                for row in cursor.fetchall()
            }
        finally:
            cursor.close()

    def verify_report(client, expected, forbidden):
        response = client.get("/download-report")

        assert response.status_code == 200
        assert response.mimetype == "text/csv"
        assert "attachment" in response.headers.get(
            "Content-Disposition", ""
        )

        reader = csv.DictReader(
            io.StringIO(response.data.decode("utf-8"))
        )

        assert reader.fieldnames == [
            "id",
            "predicted_class",
            "confidence",
            "prediction_timestamp",
        ]

        rows = list(reader)
        assert len(rows) == len(expected)

        actual_ids = {int(row["id"]) for row in rows}

        assert actual_ids == set(expected)
        assert actual_ids.isdisjoint(forbidden)

        for row in rows:
            record_id = int(row["id"])
            label, confidence, timestamp = expected[record_id]

            assert row["predicted_class"] == label
            assert float(row["confidence"]) == pytest.approx(
                confidence
            )
            assert datetime.fromisoformat(
                row["prediction_timestamp"]
            ) == timestamp

        print("CSV records verified:", len(rows))

    try:
        assert integration_app.register_user(owner, password)
        assert integration_app.register_user(other, password)

        records = [
            (owner, "Normal", 0.91),
            (owner, "Polyps", 0.73),
            (other, "Esophagitis", 0.82),
        ]

        for username, label, confidence in records:
            assert integration_app.save_prediction_to_db(
                "", label, confidence, "", username
            )

        owner_client = login(owner)
        other_client = login(other)

        owner_expected = expected_records(owner)
        other_expected = expected_records(other)

        assert len(owner_expected) == 2
        assert len(other_expected) == 1

        assert set(owner_expected).isdisjoint(other_expected)

        print("Verifying Account A report")
        verify_report(
            owner_client,
            owner_expected,
            set(other_expected)
        )

        print("Verifying Account B report")
        verify_report(
            other_client,
            other_expected,
            set(owner_expected)
        )

    finally:
        db.rollback()
        cursor = db.cursor()

        try:
            cursor.execute(
                "DELETE FROM predictions WHERE username IN (%s, %s)",
                (owner, other)
            )
            cursor.execute(
                "DELETE FROM users WHERE username IN (%s, %s)",
                (owner, other)
            )
            db.commit()
        finally:
            cursor.close()

def test_real_mysql_http_identity_manipulation(integration_app, db):
    import csv
    import io
    import re
    import json

    owner = "ci_" + uuid.uuid4().hex[:20]
    other = "ci_" + uuid.uuid4().hex[:20]
    password = "synthetic-identity-password-123"
    app = integration_app.app

    def login(username):
        client = isolated_test_client(app)
        page = client.get("/")
        assert page.status_code == 200

        match = re.search(
            rb'name="csrf_token"\s+value="([^"]+)"',
            page.data
        )
        assert match

        response = client.post("/login-home", data={
            "login_username": username,
            "login_password": password,
            "csrf_token": match.group(1).decode(),
        })

        assert response.status_code == 200

        with client.session_transaction() as sess:
            assert sess["logged_in"] is True
            assert sess["username"] == username
            assert sess["account_fingerprint"]

        return client

    try:
        assert integration_app.register_user(owner, password)
        assert integration_app.register_user(other, password)

        assert integration_app.save_prediction_to_db(
            "", "Normal", 0.91, "", owner
        )

        assert integration_app.save_prediction_to_db(
            "", "Esophagitis", 0.73, "", other
        )

        cursor = db.cursor()
        try:
            cursor.execute(
                "SELECT id, username FROM predictions "
                "WHERE username IN (%s, %s)",
                (owner, other)
            )
            ids = {
                username: record_id
                for record_id, username in cursor.fetchall()
            }
        finally:
            cursor.close()

        assert set(ids) == {owner, other}

        scenarios = [
            (owner, other, "Normal"),
            (other, owner, "Esophagitis"),
        ]

        for username, target, expected_class in scenarios:
            client = login(username)

            attempts = [
                {"username": target},
                {"user": target},
                {"user_id": target},
                {"id": ids[target]},
                {"username": target + "' OR 1=1 --"},
                {"username": [username, target]},
            ]

            for params in attempts:
                response = client.get(
                    "/analysis",
                    query_string={
                        "range": "till_date",
                        **params
                    }
                )

                assert response.status_code == 200

                match = re.search(
                    rb'const chartData\s*=\s*(\{.*?\});',
                    response.data,
                    re.DOTALL
                )
                assert match

                data = json.loads(match.group(1))
                counts = dict(zip(
                    data["labels"], data["counts"]
                ))

                assert counts[expected_class] == 1
                assert sum(counts.values()) == 1

                report = client.get(
                    "/download-report",
                    query_string=params
                )

                assert report.status_code == 200
                assert report.mimetype == "text/csv"

                rows = list(csv.DictReader(
                    io.StringIO(report.data.decode("utf-8"))
                ))

                assert len(rows) == 1
                assert int(rows[0]["id"]) == ids[username]
                assert rows[0]["predicted_class"] == expected_class
                assert int(rows[0]["id"]) != ids[target]

                with client.session_transaction() as sess:
                    assert sess["username"] == username

            report = client.get(
                "/download-report",
                data={"username": target}
            )

            assert report.status_code == 200
            assert report.mimetype == "text/csv"

            rows = list(csv.DictReader(
                io.StringIO(report.data.decode("utf-8"))
            ))

            assert len(rows) == 1
            assert int(rows[0]["id"]) == ids[username]

            print("Authenticated identity checks: PASSED")

        anonymous = app.test_client()

        for target in (owner, other):
            for endpoint in ("/analysis", "/download-report"):
                response = anonymous.get(
                    endpoint,
                    query_string={"username": target}
                )

                assert response.status_code in (
                    200, 302, 303, 401, 403
                )
                assert response.mimetype != "text/csv"
                assert b"const chartData =" not in response.data
                assert b"prediction_timestamp" not in response.data
                assert b"Data Analysis Dashboard" not in response.data

        print("Unauthenticated data access checks: PASSED")

    finally:
        db.rollback()
        cursor = db.cursor()

        try:
            cursor.execute(
                "DELETE FROM predictions WHERE username IN (%s, %s)",
                (owner, other)
            )
            cursor.execute(
                "DELETE FROM users WHERE username IN (%s, %s)",
                (owner, other)
            )
            db.commit()
        finally:
            cursor.close()


def test_mysql_canonical_login_identity(integration_app, db):
    username = "ci_cafe_" + uuid.uuid4().hex[:20]
    password = "synthetic-password-123"

    try:
        assert integration_app.register_user(username, password)

        variants = [
            username,
            username.upper(),
            username.replace("cafe", "caf\u00e9"),
            username + " ",
        ]

        keys = set()

        for variant in variants:
            canonical = integration_app.resolve_login_account(
                variant
            )

            assert canonical == username

            keys.add(
                integration_app.login_account_rate_key(canonical)
            )

        assert len(keys) == 1
        assert integration_app.resolve_login_account(
            "missing_" + uuid.uuid4().hex
        ) is None

    finally:
        db.rollback()
        cursor = db.cursor()
        try:
            cursor.execute(
                "DELETE FROM users WHERE username=%s",
                (username,),
            )
            db.commit()
        finally:
            cursor.close()


def test_mysql_equivalent_username_rate_limit(
    integration_app, db
):
    import re

    username = "ci_cafe_" + uuid.uuid4().hex[:20]
    other = "ci_other_" + uuid.uuid4().hex[:20]
    password = "synthetic-password-123"

    app = integration_app.app

    def attempt(identity, supplied_password):
        client = isolated_test_client(app)
        page = client.get("/")
        assert page.status_code == 200

        match = re.search(
            rb'name="csrf_token"\s+value="([^"]+)"',
            page.data,
        )
        assert match

        response = client.post(
            "/login-home",
            data={
                "login_username": identity,
                "login_password": supplied_password,
                "csrf_token": match.group(1).decode(),
            },
        )

        return client, response

    try:
        assert integration_app.register_user(username, password)
        assert integration_app.register_user(other, password)

        variants = [
            username,
            username.upper(),
            username.replace("cafe", "caf\u00e9"),
            username + " ",
            username.upper() + " ",
        ]

        for variant in variants:
            client, response = attempt(variant, "incorrect")
            assert response.status_code == 200

            with client.session_transaction() as sess:
                assert not sess.get("logged_in")

        client, response = attempt(username, password)

        assert response.status_code == 429

        with client.session_transaction() as sess:
            assert not sess.get("logged_in")

        client, response = attempt(other.upper(), password)

        assert response.status_code == 200

        with client.session_transaction() as sess:
            assert sess["logged_in"] is True
            assert sess["username"] == other

    finally:
        db.rollback()
        cursor = db.cursor()
        try:
            cursor.execute(
                "DELETE FROM users WHERE username IN (%s, %s)",
                (username, other),
            )
            db.commit()
        finally:
            cursor.close()
