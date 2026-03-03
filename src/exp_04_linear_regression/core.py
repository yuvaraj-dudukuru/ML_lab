import numpy as np
from typing import Tuple, Dict, Any
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class SimpleLinearRegressionScratch:
    """
    Ordinary Least Squares (OLS) implementation of Simple Linear Regression.
    Built from scratch for educational purposes.
    """
    def __init__(self):
        self.slope = 0.0
        self.intercept = 0.0
        logger.info("SimpleLinearRegressionScratch model initialized.")

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'SimpleLinearRegressionScratch':
        """Fits the model to the data using OLS formulas."""
        X_mean = np.mean(X)
        y_mean = np.mean(y)
        
        numerator = np.sum((X - X_mean) * (y - y_mean))
        denominator = np.sum((X - X_mean) ** 2)
        
        self.slope = numerator / denominator
        self.intercept = y_mean - (self.slope * X_mean)
        
        logger.info(f"Model fitted. Slope: {self.slope:.4f}, Intercept: {self.intercept:.4f}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicts values for given input features."""
        return self.intercept + self.slope * X

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Calculates regression metrics (MSE, R2)."""
        y_pred = self.predict(X)
        
        mse = np.mean((y - y_pred) ** 2)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        
        return {"MSE": mse, "R2 Score": r2}
