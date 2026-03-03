import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing, load_iris, load_wine, load_breast_cancer
from typing import Tuple, Any

def load_regression_data() -> Tuple[pd.DataFrame, pd.Series]:
    """Loads California housing data for regression experiments."""
    data = fetch_california_housing()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="Price")
    return X, y

def load_classification_data(dataset_name: str = "iris") -> Tuple[pd.DataFrame, pd.Series, list]:
    """Loads various classification datasets."""
    if dataset_name == "iris":
        data = load_iris()
    elif dataset_name == "wine":
        data = load_wine()
    elif dataset_name == "cancer":
        data = load_breast_cancer()
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
        
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="Target")
    return X, y, list(data.target_names)

def generate_sample_stats_data(size: int = 100, seed: int = 42) -> np.ndarray:
    """Generates synthetic data for statistical analysis."""
    np.random.seed(seed)
    return np.random.normal(loc=50, scale=15, size=size)
