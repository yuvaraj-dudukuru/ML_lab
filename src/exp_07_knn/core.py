from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
import numpy as np
import pandas as pd
from typing import List, Dict, Any

from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class KNNModel:
    """
    K-Nearest Neighbors Classifier with automatic feature scaling.
    """
    def __init__(self, n_neighbors: int = 5):
        self.n_neighbors = n_neighbors
        self.model = KNeighborsClassifier(n_neighbors=n_neighbors)
        self.scaler = StandardScaler()
        logger.info(f"KNNModel initialized with K={n_neighbors}")

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Scales data and fits the model."""
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        logger.info("Model fitted on standardized features.")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Scales data and predicts labels."""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def analyze_elbow(self, X: pd.DataFrame, y: pd.Series, max_k: int = 40) -> List[float]:
        """Calculates error rates for K values from 1 to max_k."""
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        
        # Scale
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        error_rates = []
        logger.info(f"Starting Elbow Analysis up to K={max_k}")
        for k in range(1, max_k):
            knn = KNeighborsClassifier(n_neighbors=k)
            knn.fit(X_train_scaled, y_train)
            pred = knn.predict(X_test_scaled)
            error_rates.append(np.mean(pred != y_test))
            
        return error_rates
