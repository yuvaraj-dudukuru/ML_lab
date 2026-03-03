import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from typing import List, Dict, Any

from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class PerformanceAnalyzer:
    """
    Comparative performance analyzer for multiple classification models.
    """
    def __init__(self, models: Dict[str, Any] = None):
        self.models = models or {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "KNN (K=5)": KNeighborsClassifier(n_neighbors=5),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Random Forest": RandomForestClassifier(random_state=42)
        }
        logger.info(f"PerformanceAnalyzer initialized with {len(self.models)} models.")

    def compare_models(self, X_train, X_test, y_train, y_test) -> pd.DataFrame:
        """Trains and evaluates each model, returning a summary DataFrame."""
        results = []
        
        for name, model in self.models.items():
            logger.info(f"Evaluating {name}...")
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            results.append({
                "Model": name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, average='weighted'),
                "Recall": recall_score(y_test, y_pred, average='weighted'),
                "F1-Score": f1_score(y_test, y_pred, average='weighted')
            })
            
        logger.info("Comparison analysis finished.")
        return pd.DataFrame(results)
