import sys
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_blobs

# Root path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.exp_09_kmeans.core import KMeansClusteringModel
from src.utils.logger import setup_logger
from src.utils.plotting import set_style, save_plot

logger = setup_logger("Exp_09_Main")

def run_experiment():
    try:
        set_style()
        logger.info("Starting Experiment 09: K-Means Clustering")
        
        # 1. Generate Data
        X, _ = make_blobs(n_samples=300, centers=4, cluster_std=0.60, random_state=0)
        
        # 2. Elbow Method Analysis
        wcss = KMeansClusteringModel.calculate_wcss(X)
        
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, 11), wcss, marker='o')
        plt.title('Elbow Method for Optimal K')
        plt.xlabel('Number of Clusters')
        plt.ylabel('WCSS')
        save_plot("exp_09_elbow_plot.png", folder="output/exp_09")
        plt.show()
        
        # 3. Final Clustering (K=4)
        clusterer = KMeansClusteringModel(n_clusters=4)
        labels = clusterer.fit_predict(X)
        centroids = clusterer.get_centroids()
        
        # 4. Visualization
        plt.figure(figsize=(10, 6))
        sns.scatterplot(x=X[:, 0], y=X[:, 1], hue=labels, palette='viridis', s=50, alpha=0.7)
        plt.scatter(centroids[:, 0], centroids[:, 1], s=250, c='red', marker='X', label='Centroids')
        plt.title('K-Means Clustering Results (K=4)')
        plt.legend()
        save_plot("exp_09_clusters.png", folder="output/exp_09")
        plt.show()
        
    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    run_experiment()
