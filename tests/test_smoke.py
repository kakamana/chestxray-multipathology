import base64
import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from api.main import app
from chestxray import PATHOLOGIES

client = TestClient(app)


def _b64_blank() -> str:
    img = Image.new("L", (64, 64), color=120)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_classify_stub():
    r = client.post("/classify", json={"image_b64": _b64_blank()})
    assert r.status_code == 200
    body = r.json()
    assert set(body["pathologies"].keys()) == set(PATHOLOGIES)
    for v in body["pathologies"].values():
        assert 0.0 <= v <= 1.0
    assert body["disclaimer"]
    assert body["attention_map_b64"]


def test_label_set_constant():
    assert len(PATHOLOGIES) == 5


def test_data_seed_determinism(tmp_path, monkeypatch):
    """Seed-based generator should be deterministic for the manifest labels."""
    from chestxray import data as data_mod

    # Point all directories to tmp_path so the generator writes inside the sandbox.
    monkeypatch.setattr(data_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(data_mod, "PROCESSED", tmp_path / "processed")
    monkeypatch.setattr(data_mod, "IMG_DIR", tmp_path / "processed" / "images")
    df1 = data_mod.make_dataset(n=12, seed=7)
    label_cols = list(PATHOLOGIES)
    a = df1[label_cols].to_numpy()
    df2 = data_mod.make_dataset(n=12, seed=7)
    b = df2[label_cols].to_numpy()
    assert np.array_equal(a, b)
