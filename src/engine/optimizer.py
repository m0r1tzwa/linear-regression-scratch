import numpy as np


class GradientDescent:
    """
    Standard Gradient Descent Optimizer.
    """

    def __init__(self, learning_rate: float = 0.01):
        self.learning_rate = learning_rate

    def step(self, theta: np.ndarray, gradient: np.ndarray) -> np.ndarray:
        """
        Performs a single optimization step.
        Args:
            theta (np.ndarray): Current model coefficients.
            gradient (np.ndarray): Gradient of the loss with respect to theta.
        Returns:
            np.ndarray: Updated model coefficients.
        """
        return theta - self.learning_rate * gradient
