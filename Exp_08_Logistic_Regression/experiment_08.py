import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

def create_synthetic_data():
    """Generates synthetic data for binary classification."""
    np.random.seed(0)
    X = np.random.randn(200, 2)
    # Target: 1 if sum of features > 0.5, else 0 (with some noise)
    y = (X[:, 0] + X[:, 1] > 0.5).astype(int)
    return X, y

def train_and_visualize_roc(X_train, X_test, y_train, y_test):
    """Trains Logistic Regression and plots ROC Curve."""
    classifier = LogisticRegression(random_state=0)
    classifier.fit(X_train, y_train)
    
    y_pred = classifier.predict(X_test)
    y_prob = classifier.predict_proba(X_test)[:, 1]
    
    # ROC Curve calculation
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.show()
    
    return classifier, y_pred

def visualize_decision_boundary(X, y, classifier, scaler):
    """Visualizes the decision boundary for the logistic regression model."""
    from matplotlib.colors import ListedColormap
    
    X_set, y_set = X, y
    X1, X2 = np.meshgrid(np.arange(start=X_set[:, 0].min() - 1, stop=X_set[:, 0].max() + 1, step=0.01),
                         np.arange(start=X_set[:, 1].min() - 1, stop=X_set[:, 1].max() + 1, step=0.01))
    
    plt.figure(figsize=(10, 6))
    plt.contourf(X1, X2, classifier.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape),
                 alpha=0.75, cmap=ListedColormap(('salmon', 'lightgreen')))
    plt.xlim(X1.min(), X1.max())
    plt.ylim(X2.min(), X2.max())
    
    for i, j in enumerate(np.unique(y_set)):
        plt.scatter(X_set[y_set == j, 0], X_set[y_set == j, 1],
                    c=ListedColormap(('red', 'green'))(i), label=j)
        
    plt.title('Logistic Regression (Decision Boundary)')
    plt.xlabel('Age (Scaled)')
    plt.ylabel('Estimated Salary (Scaled)')
    plt.legend()
    plt.show()

def main():
    print("--- Experiment 08: Logistic Regression Implementation ---")
    
    # 1. Dataset Generation
    X, y = create_synthetic_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
    
    # 2. Preprocessing
    sc = StandardScaler()
    X_train = sc.fit_transform(X_train)
    X_test = sc.transform(X_test)
    
    # 3. Model Training & ROC
    classifier, y_pred = train_and_visualize_roc(X_train, X_test, y_train, y_test)
    
    # 4. Evaluation
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # 5. Visualization
    visualize_decision_boundary(X_test, y_test, classifier, sc)

if __name__ == "__main__":
    main()
