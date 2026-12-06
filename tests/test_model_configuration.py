"""Verify model selection and artifact integrity controls."""

import ast
import hashlib
import hmac
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]


def execute_loader(tmp_path, version, artifact=None):
    source = (ROOT / "app.py").read_text(
        encoding="utf-8"
    )

    tree = ast.parse(source)

    start = next(
        i for i, node in enumerate(tree.body)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Name)
            and t.id == "MODEL_VARIANTS"
            for t in node.targets
        )
    )

    end = next(
        i for i, node in enumerate(tree.body)
        if i > start
        and isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Name)
            and t.id == "model"
            for t in node.targets
        )
    )

    directory = tmp_path / "model_1"
    directory.mkdir()

    if artifact is not None:
        (directory / "WCE_VGG16_v1.keras").write_bytes(
            artifact
        )

    loader = Mock(return_value=object())

    environment = (
        {} if version is None
        else {"WCE_MODEL_VERSION": version}
    )

    namespace = {
        "os": SimpleNamespace(getenv=environment.get),
        "Path": Path,
        "hashlib": hashlib,
        "hmac": hmac,
        "load_model": loader,
        "__file__": str(tmp_path / "app.py"),
    }

    isolated = ast.Module(
        body=tree.body[start:end + 1],
        type_ignores=[]
    )

    exec(
        compile(isolated, "app.py", "exec"),
        namespace
    )

    return namespace, loader


def test_default_model_is_legacy(tmp_path):
    ns, loader = execute_loader(tmp_path, None)

    assert ns["MODEL_VERSION"] == "legacy"
    assert ns["MODEL_INTERPOLATION"] == "nearest"

    loader.assert_called_once_with(
        str(tmp_path / "model_1" / "Vgg.h5"),
        compile=False,
        safe_mode=True
    )


@pytest.mark.parametrize("version", [
    "unknown",
    "",
    "../external",
    "V1"
])
def test_unsupported_model_rejected(tmp_path, version):
    with pytest.raises(
        RuntimeError,
        match="Unsupported WCE_MODEL_VERSION"
    ):
        execute_loader(tmp_path, version)


def test_missing_model_rejected(tmp_path):
    with pytest.raises(
        RuntimeError,
        match="Configured inference model is missing"
    ):
        execute_loader(tmp_path, "v1")


def test_corrupted_model_rejected(tmp_path):
    with pytest.raises(
        RuntimeError,
        match="Inference model integrity check failed"
    ):
        execute_loader(
            tmp_path,
            "v1",
            artifact=b"corrupted-model-test-fixture"
        )


def test_valid_model_configuration(tmp_path, monkeypatch):
    artifact = b"synthetic-model-test-fixture"

    expected = (
        "77a6670b305586817d78a2bd01aceefe6"
        "b41874d1d3e84e64796d0987ab76935"
    )

    original_digest = hashlib.file_digest

    def verified_digest(file, algorithm):
        original_digest(file, algorithm)
        return SimpleNamespace(
            hexdigest=lambda: expected
        )

    monkeypatch.setattr(
        hashlib,
        "file_digest",
        verified_digest
    )

    ns, loader = execute_loader(
        tmp_path,
        "v1",
        artifact=artifact
    )

    assert ns["MODEL_VERSION"] == "v1"
    assert ns["MODEL_INTERPOLATION"] == "bicubic"

    loader.assert_called_once_with(
        str(tmp_path / "model_1" / "WCE_VGG16_v1.keras"),
        compile=False,
        safe_mode=True
    )
