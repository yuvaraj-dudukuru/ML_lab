# Experiment 07: K-Nearest Neighbors (KNN)

## 🎯 Aim

To implement the K-Nearest Neighbors (KNN) classification algorithm using Scikit-Learn and analyze the effect of the parameter 'K' on model performance.

## 💡 Theory

### 1. K-Nearest Neighbors Overview

KNN is a simple, versatile, and easy-to-implement supervised machine learning algorithm that can be used to solve both classification and regression problems. It is a **lazy learner**, meaning it doesn't learn a discriminative function from the training data but "memorizes" the training dataset instead.

- **How it works**: For a given data point, the algorithm finds the 'K' closest points in the training set and assigns the class that is most common among those neighbors.
- **Distance Metrics**: Usually uses Euclidean Distance:
  $$d(x, y) = \sqrt{\sum_{i=1}^n (x_i - y_i)^2}$$

### 2. Importance of Feature Scaling

Since KNN relies on distance between data points, features with larger scales will dominate the distance calculation. Therefore, **Standardization** or **Normalization** is mandatory before applying KNN.

### 3. Choosing the Optimal K

Selecting the right 'K' is critical:

- A small K (e.g., K=1) makes the model sensitive to noise (Overfitting).
- A large K makes the model smooth but may miss local patterns (Underfitting).

## 📊 Dataset

We use the **Breast Cancer Wisconsin (Diagnostic) Dataset**, which contains features computed from a digitized image of a fine needle aspirate (FNA) of a breast mass.

## 📝 Implementation Details

- **Preprocessing**: Feature scaling using `StandardScaler`.
- **Model**: `KNeighborsClassifier` from `sklearn.neighbors`.
- **Optimization**: Finding the best 'K' by plotting Error Rate vs. K value.
- **Evaluation**: Accuracy score, Confusion Matrix, and Classification Report.

## 📈 Expected Output

A plot showing the error rate for different K values and the performance metrics for the chosen optimal K.
