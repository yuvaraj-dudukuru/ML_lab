import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

def generate_data():
    """Generates synthetic data for clustering."""
    X, y = make_blobs(n_samples=300, centers=4, cluster_std=0.60, random_state=0)
    return X

def perform_elbow_method(X):
    """Calculates WCSS for different K values to find the 'elbow'."""
    wcss = []
    for i in range(1, 11):
        kmeans = KMeans(n_clusters=i, init='k-means++', max_iter=300, n_init=10, random_state=0)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    return wcss

def visualize_elbow(wcss):
    """Plots the Elbow Method graph."""
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, 11), wcss, marker='o', linestyle='--')
    plt.title('The Elbow Method', fontsize=15)
    plt.xlabel('Number of clusters (K)', fontsize=12)
    plt.ylabel('WCSS (Inertia)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.show()

def visualize_clusters(X, n_clusters):
    """Trains final KMeans and visualizes the resulting clusters."""
    kmeans = KMeans(n_clusters=n_clusters, init='k-means++', max_iter=300, n_init=10, random_state=0)
    y_kmeans = kmeans.fit_predict(X)
    
    plt.figure(figsize=(10, 6))
    # Plotting the clusters
    colors = ['red', 'blue', 'green', 'cyan', 'magenta']
    for i in range(n_clusters):
        plt.scatter(X[y_kmeans == i, 0], X[y_kmeans == i, 1], s=50, c=colors[i], label=f'Cluster {i+1}')
        
    # Plotting the centroids
    plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], 
                s=200, c='yellow', label='Centroids', marker='*', edgecolors='black')
    
    plt.title(f'Clusters of Data (K={n_clusters})', fontsize=15)
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

def main():
    print("--- Experiment 09: K-Means Clustering ---")
    
    # 1. Data Generation
    X = generate_data()
    print("Synthetic dataset with 300 samples generated.\n")
    
    # 2. Elbow Method
    print("Performing Elbow Method analysis...")
    wcss = perform_elbow_method(X)
    visualize_elbow(wcss)
    
    # 3. Final Clustering (Choosing K=4 based on make_blobs centers)
    optimal_k = 4
    print(f"Applying K-Means with optimal K={optimal_k}...")
    visualize_clusters(X, optimal_k)

if __name__ == "__main__":
    main()
