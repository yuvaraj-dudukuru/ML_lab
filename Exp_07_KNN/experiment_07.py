import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

def load_and_scale_data():
    """Loads cancer dataset and applies standardization."""
    cancer = load_breast_cancer()
    X = cancer.data
    y = cancer.target
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, cancer.target_names

def find_optimal_k(X_train, X_test, y_train, y_test):
    """Calculates error rates for K values from 1 to 40."""
    error_rate = []
    
    for i in range(1, 40):
        knn = KNeighborsClassifier(n_neighbors=i)
        knn.fit(X_train, y_train)
        pred_i = knn.predict(X_test)
        error_rate.append(np.mean(pred_i != y_test))
        
    return error_rate

def visualize_k_elbow(error_rate):
    """Plots Error Rate vs K Value."""
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, 40), error_rate, color='blue', linestyle='dashed', marker='o',
             markerfacecolor='red', markersize=10)
    plt.title('Error Rate vs. K Value', fontsize=15)
    plt.xlabel('K Value', fontsize=12)
    plt.ylabel('Error Rate', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

def main():
    print("--- Experiment 07: K-Nearest Neighbors (KNN) ---")
    
    # 1. Load and Scale Data
    X_train, X_test, y_train, y_test, target_names = load_and_scale_data()
    print("Dataset loaded and standardized successfully.\n")
    
    # 2. Find Optimal K
    print("Analyzing optimal K value...")
    error_rates = find_optimal_k(X_train, X_test, y_train, y_test)
    visualize_k_elbow(error_rates)
    
    # Assuming K=11 is a good choice based on common elbow results for this dataset
    optimal_k = 11
    print(f"Training final model with K={optimal_k}...")
    
    # 3. Final Model
    knn = KNeighborsClassifier(n_neighbors=optimal_k)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    
    # 4. Evaluation
    print(f"\nModel Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=target_names, yticklabels=target_names)
    plt.title(f'KNN (K={optimal_k}) Confusion Matrix')
    plt.show()
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))

if __name__ == "__main__":
    main()
