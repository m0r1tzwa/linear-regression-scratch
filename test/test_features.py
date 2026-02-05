import numpy as np

from src.engine.features import FeatureTransformer


def test_polynomial_expansion():
    X = np.array([[1], [2], [3]])
    transformer = FeatureTransformer(degree=2, include_bias=True)
    X_expanded = transformer.fit_transform(X)
    assert X_expanded.shape == (3, 3), f"Expected (3, 3), but got {X_expanded.shape}"


def test_scaling():
    X = np.random.rand(100, 1) * 10
    transformer = FeatureTransformer(degree=1, include_bias=True)
    X_trans = transformer.fit_transform(X)

    feature_col = X_trans[:, 1]
    np.testing.assert_allclose(
        np.mean(feature_col), 0, atol=1e-7, err_msg="Mean is not 0 after scaling"
    )
    np.testing.assert_allclose(
        np.std(feature_col), 1, atol=1e-7, err_msg="Std is not 1 after scaling"
    )


def test_bias_term():
    X = np.array([[1], [2], [3]])
    transformer = FeatureTransformer(degree=1, include_bias=True)
    X_trans = transformer.fit_transform(X)
    assert np.all(X_trans[:, 0] == 1), "Bias term is not correctly added"
