from sklearn.cluster import KMeans
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class KMeansClusteringModel:
    """
    K-Means Clustering implementation with support for Elbow method analysis.
    """
    def __init__(self, n_clusters: int = 4, random_state: int = 42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.model = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
        logger.info(f"KMeansClusteringModel initialized with K={n_clusters}")

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fits the model and returns cluster labels."""
        logger.info("Fitting KMeans model.")
        return self.model.fit_predict(X)

    @staticmethod
    def calculate_wcss(X: np.ndarray, max_k: int = 10) -> List[float]:
        """Calculates Within-Cluster Sum of Squares (WCSS) for Elbow method."""
        wcss = []
        logger.info(f"Calculating WCSS for K up to {max_k}")
        for i in range(1, max_k + 1):
            kmeans = KMeans(n_clusters=i, n_init=10, random_state=42)
            kmeans.fit(X)
            wcss.append(kmeans.inertia_)
        return wcss

    def get_centroids(self) -> np.ndarray:
        """Returns the cluster centers."""
        return self.model.cluster_centers_
