from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils.logger import setup_logger
from src.utils.plotting import save_plot

logger = setup_logger(__name__)

class DecisionTreeModel:
    """
    Decision Tree Classifier with built-in hyperparameter tuning and evaluation.
    """
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.model = None
        logger.info("DecisionTreeModel initialized.")

    def tune_and_fit(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """Performs grid search to find optimal hyperparameters and fits the model."""
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=self.random_state)
        
        param_grid = {
            'criterion': ['gini', 'entropy'],
            'max_depth': [None, 3, 5, 7, 10],
            'min_samples_split': [2, 5, 10]
        }
        
        logger.info("Starting GridSearchCV for Decision Tree.")
        grid_search = GridSearchCV(
            DecisionTreeClassifier(random_state=self.random_state),
            param_grid, cv=5, scoring='accuracy'
        )
        grid_search.fit(X_train, y_train)
        self.model = grid_search.best_estimator_
        
        logger.info(f"Tuning complete. Best params: {grid_search.best_params_}")
        
        y_pred = self.model.predict(X_test)
        
        return {
            "best_params": grid_search.best_params_,
            "accuracy": accuracy_score(y_test, y_pred),
            "cm": confusion_matrix(y_test, y_pred),
            "report": classification_report(y_test, y_pred, output_dict=True),
            "X_test": X_test,
            "y_test": y_test,
            "y_pred": y_pred
        }

    def visualize_tree(self, feature_names: list, class_names: list, filename: str = "tree.png") -> None:
        """Plots and saves the decision tree structure."""
        if not self.model:
            raise ValueError("Model must be fitted before visualization.")
            
        plt.figure(figsize=(20, 10))
        plot_tree(self.model, feature_names=feature_names, class_names=class_names, filled=True, rounded=True)
        plt.title("Tuned Decision Tree Structure")
        save_plot(filename, folder="output/exp_06")
        plt.show()
