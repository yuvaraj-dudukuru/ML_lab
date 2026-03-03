from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split, cross_val_score
import pandas as pd
from typing import Dict, Any

from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class MultipleLinearRegressionModel:
    """
    Professional wrapper for Multiple Linear Regression using Scikit-Learn.
    Includes cross-validation and standardized metrics.
    """
    def __init__(self):
        self.model = LinearRegression()
        logger.info("MultipleLinearRegressionModel initialized.")

    def train_and_evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """Trains the model and returns a detailed evaluation report."""
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        logger.info("Fitting model on training data.")
        self.model.fit(X_train, y_train)
        
        y_pred = self.model.predict(X_test)
        
        # Performance Metrics
        metrics = {
            "MSE": mean_squared_error(y_test, y_pred),
            "MAE": mean_absolute_error(y_test, y_pred),
            "R2 Score": r2_score(y_test, y_pred)
        }
        
        # Cross-validation (Reproducibility & Robustness)
        cv_scores = cross_val_score(self.model, X, y, cv=5)
        metrics["CV Accuracy (Mean)"] = cv_scores.mean()
        
        logger.info(f"Evaluation complete. R2: {metrics['R2 Score']:.4f}")
        return {
            "metrics": metrics,
            "y_test": y_test,
            "y_pred": y_pred
        }
