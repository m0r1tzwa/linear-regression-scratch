from typing import List, Optional

import numpy as np

from .loss import MSELoss
from .optimizer import GradientDescent


class LinearRegression:
    """
    A modular Linear Regression model
    """

    def __init__(
        self,
        loss_fn: MSELoss,
        optimizer: GradientDescent,
        n_iterations: int = 1000,
        verbose: bool = False,
    ):
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.n_iterations = n_iterations
        self.verbose = verbose

        self.theta: Optional[np.ndarray] = None
        self.history: List[float] = []
        self.theta_history: List[np.ndarray] = []
        self.rng = np.random.default_rng(42)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.theta is None:
            raise RuntimeError("Model is not trained. Call 'fit' first.")
        return X.dot(self.theta)

    def fit(
        self, X: np.ndarray, y: np.ndarray, batch_size: Optional[int] = None
    ) -> "LinearRegression":
        m, n_features = X.shape

        if batch_size is None:
            batch_size = m

        # Initialize weights randomly
        self.theta = self.rng.random((n_features, 1))
        self.history = []
        self.theta_history = []

        for iteration in range(self.n_iterations):
            if batch_size < m:
                indices = self.rng.integers(0, m, size=batch_size)
                X_batch = X[indices]
                y_batch = y[indices]
            else:
                X_batch = X
                y_batch = y

            # 1. Forward Pass
            y_pred = X_batch.dot(self.theta)

            # 2. Compute Cost (for history/monitoring)
            current_cost = self.loss_fn.compute(y_batch, y_pred, self.theta)
            self.history.append(current_cost)

            # 3. Backward Pass (Calculate Gradients)
            grad = self.loss_fn.gradient(X_batch, y_batch, y_pred, self.theta)

            # 4. Optimization Step (Update Weights)
            self.theta = self.optimizer.step(self.theta, grad)
            self.theta_history.append(self.theta.copy())
            if self.verbose and iteration % 100 == 0:
                print(f"Iteration {iteration}: Cost = {current_cost:.4f}")

        return self
