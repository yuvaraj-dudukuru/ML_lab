from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, auc, classification_report, confusion_matrix
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple

from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class LogisticRegressionModel:
    """
    Logistic Regression Classifier with ROC analysis and decision boundary support.
    """
    def __init__(self, random_state: int = 42):
        self.model = LogisticRegression(random_state=random_state)
        self.scaler = StandardScaler()
        logger.info("LogisticRegressionModel initialized.")

    def train(self, X: pd.DataFrame, y: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
        """Trains the model and returns test set predictions/probabilities."""
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
        
        # Scaling is important for Logistic Regression convergence
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        logger.info("Fitting Logistic Regression model.")
        self.model.fit(X_train_scaled, y_train)
        
        y_pred = self.model.predict(X_test_scaled)
        y_prob = self.model.predict_proba(X_test_scaled)[:, 1]
        
        return X_test_scaled, y_test, y_pred, y_prob

    def get_roc_data(self, y_test: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
        """Calculates values for ROC curve."""
        fpr, tpr, thresholds = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        return {"fpr": fpr, "tpr": tpr, "auc": roc_auc}
