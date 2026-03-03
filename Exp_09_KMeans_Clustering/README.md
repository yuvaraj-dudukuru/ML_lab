# Experiment 09: K-Means Clustering

## 🎯 Aim

To implement the K-Means Clustering algorithm for unsupervised learning and use the Elbow Method to determine the optimal number of clusters.

## 💡 Theory

### 1. K-Means Clustering Overview

K-Means is one of the simplest and most popular unsupervised machine learning algorithms. It groups data points into 'K' clusters by minimizing the distance between points and their respective cluster centroid.

- **Centroid**: The center of a cluster.
- **Iterative Process**:
  1. Initialize K centroids randomly.
  2. Assign each data point to the nearest centroid.
  3. Recompute the centroids as the mean of the assigned points.
  4. Repeat until convergence (centroids no longer move).

### 2. The Elbow Method

To find the optimal number of clusters (K), we plot the **Within-Cluster Sum of Squares (WCSS)** against the number of clusters. The "elbow" point in the graph represents the value of K where adding more clusters doesn't significantly improve the model.
$$WCSS = \sum_{P_i \in Cluster_1} dist(P_i, C_1)^2 + \sum_{P_i \in Cluster_2} dist(P_i, C_2)^2 + ...$$

## 📊 Dataset

We use a synthetic dataset generated with `make_blobs`, creating several distinct clusters of data points to demonstrate the algorithm's effectiveness.

## 📝 Implementation Details

- **Library**: `KMeans` from `sklearn.cluster`.
- **Optimization**: Running the algorithm for K=1 to 10 to perform Elbow Analysis.
- **Visualization**:
  - Elbow Method plot.
  - Scatter plot of clusters with highlighted centroids.

## 📈 Expected Output

A clearly defined elbow plot and a second plot showing the final clustered data with distinct colors for each group and marked centroids.
