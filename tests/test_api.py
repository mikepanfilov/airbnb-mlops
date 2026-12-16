import json
import pickle
from pathlib import Path

from fastapi.testclient import TestClient

import api.app as api_module


def test_predict(fitted_pipeline, tmp_path, monkeypatch):
    path = tmp_path / "model.pkl"
    with path.open("wb") as file:
        pickle.dump(fitted_pipeline, file)
    monkeypatch.setattr(api_module, "MODEL_PATH", path)
    row = json.loads((Path(__file__).parent.parent / "request.json").read_text())

    with TestClient(api_module.app) as client:
        response = client.post("/predict", json=row)
        assert response.status_code == 200
        body = response.json()
        assert isinstance(body["price"], float)
        assert body["model_version"] == api_module.MODEL_VERSION

        bad = client.post("/predict", json={})
        assert bad.status_code == 422