"""Smoke test loading the committed VGG model with the real Keras/TensorFlow stack.

Proves only that deserialization and a single CPU inference work. Does not
establish diagnostic accuracy or medical validity.
"""
from pathlib import Path



ROOT = Path(__file__).resolve().parents[1]


def test_vgg_loads_and_predicts_a_four_class_vector():
    import numpy as np
    from keras.models import load_model

    path = ROOT / "model_1" / "Vgg.h5"
    assert path.is_file(), "Committed VGG model artifact is missing"
    model = load_model(str(path), compile=False)
    batch = np.zeros((1, 224, 224, 3), dtype=np.float32)
    prediction = np.asarray(model.predict(batch, verbose=0))
    assert prediction.shape == (1, 4), f"Unexpected output shape: {prediction.shape}"
    assert np.all(np.isfinite(prediction)), "Model produced NaN/Inf values"


def test_vgg_output_satisfies_application_validator():
    import ast
    import numpy as np
    from keras.models import load_model

    source = (ROOT / "app.py").read_text(
        encoding="utf-8"
    )

    tree = ast.parse(source)

    validators = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "validate_model_output"
    ]

    assert len(validators) == 1

    isolated = ast.Module(
        body=validators, type_ignores=[]
    )

    namespace = {"np": np}

    exec(
        compile(isolated, "app.py", "exec"),
        namespace,
    )

    validate = namespace["validate_model_output"]

    model = load_model(
        str(ROOT / "model_1" / "Vgg.h5"),
        compile=False,
    )

    rng = np.random.default_rng(42)

    batches = {
        "black": np.zeros(
            (1, 224, 224, 3), dtype=np.float32
        ),
        "white": np.ones(
            (1, 224, 224, 3), dtype=np.float32
        ),
        "gray": np.full(
            (1, 224, 224, 3), 0.5, dtype=np.float32
        ),
        "random": rng.random(
            (1, 224, 224, 3), dtype=np.float32
        ),
    }

    for name, batch in batches.items():
        prediction = model.predict(batch, verbose=0)

        assert validate(prediction), (
            f"Real VGG output rejected for {name}"
        )

        print(
            f"{name}: shape={prediction.shape}, "
            f"sum={float(np.sum(prediction)):.8f}, "
            "validation=PASS"
        )
