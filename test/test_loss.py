import numpy as np

from src.engine.loss import MSELoss


def test_mse_manual():
    # Test case with known values
    # y_true = [1], y_pred = [3]
    # m = 1
    # Squared error = (3 - 1)^2 = 4
    # Loss = 1/(2*m) * 4 = 1/2 *4 = 2.0

    loss_fn = MSELoss(lambda_reg=0.0)
    y_true = np.array([[1]])
    y_pred = np.array([[3]])
    loss = loss_fn.compute(y_true, y_pred)
    assert loss == 2.0, f"Expected loss of 2.0, but got {loss}"


def test_regularization_excludes_bias():
    loss_fn = MSELoss(lambda_reg=1.0)
    y_true = np.array([[0.0]])
    y_pred = np.array([[0.0]])

    theta = np.array([[100.0], [1.0]])
    m = 1

    # MSE part is zero since y_true == y_pred
    # Reg Cost = (lambda/(2*m)) * sum(theta[1:]^2) = (1/(2*1)) * (0^2 + 1^2) = 0.5
    loss = loss_fn.compute(y_true, y_pred, theta)
    assert loss == 0.5, f"Expected loss of 0.5, but got {loss}"
