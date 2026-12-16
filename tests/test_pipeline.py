import numpy as np


def test_transform_fills_gaps(features, fitted_pipeline):
    transformed = fitted_pipeline.named_steps["prepare"].transform(features)

    assert transformed.shape[0] == len(features)
    assert np.isfinite(transformed).all()


def test_one_prediction_per_row(features, fitted_pipeline):
    prediction = fitted_pipeline.predict(features.head(5))

    assert prediction.shape == (5,)