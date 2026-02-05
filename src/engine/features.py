import numpy as np


class FeatureTransformer:
    """
    Transforms input features by expanding them to polynomial features,
    scaling them to zero mean and unit variance, and optionally adding a bias term.
    Args:
        degree (int): Degree of polynomial features to create. Default is 1 (no expansion).
        include_bias (bool): Whether to include a bias (intercept) term. Default is True.
    """

    def __init__(self, degree: int = 1, include_bias: bool = True):
        self.degree = degree
        self.include_bias = include_bias
        self.mean = None
        self.std = None

    def _expand_features(self, X: np.ndarray) -> np.ndarray:
        """
        Creates polynomial features up to the specified degree.
        """
        X_poly = X.copy()
        for power in range(2, self.degree + 1):
            X_poly = np.hstack((X_poly, X**power))
        return X_poly

    def fit(self, X: np.ndarray):
        """
        Learns scaling parameters on the already expanded features.
        """
        X_expanded = self._expand_features(X)

        self.mean = np.mean(X_expanded, axis=0)
        self.std = np.std(X_expanded, axis=0)

        self.std[self.std == 0] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Applies expansion, scaling, and bias.
        """
        if self.mean is None or self.std is None:
            raise RuntimeError("Transformer must be fitted before transform!")

        X_poly = self._expand_features(X)

        X_scaled = (X_poly - self.mean) / self.std

        if self.include_bias:
            ones = np.ones((X_scaled.shape[0], 1))
            X_final = np.hstack((ones, X_scaled))
        else:
            X_final = X_scaled

        return X_final

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.transform(X)
