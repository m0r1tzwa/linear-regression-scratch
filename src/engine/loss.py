import numpy as np


class MSELoss:
    """
    Mean Squared Error Loss with optional L2 Regularization.
    Args:
        lambda_ (float): Regularization strength. Default is 0.0 (no regularization).
    """

    def __init__(self, lambda_reg: float = 0.0):
        self.lambda_ = lambda_reg

    def compute(
        self, y_true: np.ndarray, y_pred: np.ndarray, theta: np.ndarray = None
    ) -> float:
        """
        Computes the Mean Squared Error loss with L2 regularization if theta is provided.
        Args:
            y_true (np.ndarray): True target values.
            y_pred (np.ndarray): Predicted target values.
            theta (np.ndarray, optional): Model coefficients for regularization. Default is None.
        Returns:
            float: Computed loss value.
        """
        m = y_true.shape[0]
        mse_cost = (1 / (2 * m)) * np.sum((y_pred - y_true) ** 2)

        # L2 Regularization (if theta is provided) excluse bias at index 0
        if theta is not None:
            theta_no_bias = theta.copy()
            theta_no_bias[0] = 0
            reg_cost = (self.lambda_ / (2 * m)) * np.sum(theta_no_bias**2)

        else:
            reg_cost = 0.0

        return mse_cost + reg_cost

    def gradient(
        self, X: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, theta: np.ndarray
    ) -> np.ndarray:
        """
        Computes the gradient of the loss function with respect to model coefficients.
        Args:
            X (np.ndarray): Input features.
            y_true (np.ndarray): True target values.
            y_pred (np.ndarray): Predicted target values.
            theta (np.ndarray): Model coefficients.
        Returns:
            np.ndarray: Gradient vector.
        """
        m = y_true.shape[0]
        error = y_pred - y_true

        grad_mse = (1 / m) * (X.T.dot(error))
        theta_reg = theta.copy()
        theta_reg[0] = 0
        grad_reg = (self.lambda_ / m) * theta_reg

        return grad_mse + grad_reg
