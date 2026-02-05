import numpy as np

from src.engine.features import FeatureTransformer
from src.engine.loss import MSELoss
from src.engine.model import LinearRegression
from src.engine.optimizer import GradientDescent


def test_overfitting_on_perfect_data():
    X = np.array([[1], [2], [3], [4], [5]], dtype=float)
    y = 2 * X + 1

    transformer = FeatureTransformer(degree=1, include_bias=True)
    X_poly = transformer.fit_transform(X)

    loss = MSELoss(lambda_reg=0.0)
    optimizer = GradientDescent(learning_rate=0.1)
    model = LinearRegression(loss_fn=loss, optimizer=optimizer, n_iterations=1000)

    model.fit(X_poly, y)
    preds = model.predict(X_poly)
    mse = np.mean((preds - y) ** 2)

    assert mse < 0.01, f"Expected MSE < 0.01, but got {mse}"
