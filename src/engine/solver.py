import numpy as np


class NormalEquation:
    """
    Computes the closed-form analytical solution for linear regression using the Normal Equation.
    """

    def __init__(self, lambda_reg: float = 0.0):
        self.lambda_reg = lambda_reg

    def solve(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        m, n = X.shape

        X_T_X = X.T.dot(X)

        I_prime = np.eye(n)
        I_prime[0, 0] = 0

        reg_matrix = self.lambda_reg * I_prime

        try:
            inv_matrix = np.linalg.inv(X_T_X + reg_matrix)
        except np.linalg.LinAlgError:
            inv_matrix = np.linalg.pinv(X_T_X + reg_matrix)

        theta_optimal = inv_matrix.dot(X.T).dot(y)

        return theta_optimal
