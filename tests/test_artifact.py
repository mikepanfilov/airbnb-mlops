import pickle

import numpy as np


def test_pickle_roundtrip(features, fitted_pipeline, tmp_path):
    path = tmp_path / "model.pkl"
    with path.open("wb") as file:
        pickle.dump(fitted_pipeline, file)
    with path.open("rb") as file:
        restored = pickle.load(file)

    np.testing.assert_array_equal(restored.predict(features), fitted_pipeline.predict(features))