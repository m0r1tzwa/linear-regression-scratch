from typing import Optional, Tuple

import numpy as np


class DataGenerator:
    """
    Generates synthetic polynomial data for regression tasks.
    Args:
        degree (int): Degree of the polynomial to generate. Default is 1 (linear).
        x_range (Tuple[int, int]): Range of x values. Default is (-10, 10).
        num_samples (int): Number of samples to generate. Default is 100.
        noise (float): Standard deviation of Gaussian noise added to y values. Default is 0.1.
        random_seed (Optional[int]): Seed for random number generator for reproducibility. Default is None.
    """

    def __init__(
        self,
        degree: int = 1,
        x_range: Tuple[int, int] = (-10, 10),
        num_samples: int = 100,
        noise: float = 0.1,
        random_seed: Optional[int] = None,
    ):
        if degree < 1:
            raise ValueError("Degree must be at least 1.")

        self.degree = degree
        self.x_range = x_range
        self.num_samples = num_samples
        self.noise = noise
        self.random_seed = random_seed
        self.rng = np.random.default_rng(random_seed)

    def generate(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generates X, y and the true coefficients
        Returns:
            X: Form [num_samples, 1]
            y: Form [num_samples, 1]
            coeffs: the true coefficients that were used to generate y
        """

        X = self.rng.uniform(
            low=self.x_range[0], high=self.x_range[1], size=(self.num_samples, 1)
        )

        true_coeffs = self.rng.standard_normal(self.degree + 1)
        true_coeffs[0] = self.rng.uniform(-2, 2)

        y = np.zeros((self.num_samples, 1))

        for power, coeff in enumerate(true_coeffs):
            y += coeff * (X**power)

        noise = self.rng.normal(loc=0.0, scale=self.noise, size=(self.num_samples, 1))
        y_noisy = y + noise

        return X, y_noisy, true_coeffs
