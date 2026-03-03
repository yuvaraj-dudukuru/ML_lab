import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns

def load_data():
    """Loads iris data and splits into train/test sets."""
    iris = load_iris()
    X = iris.data
    y = iris.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    return X_train, X_test, y_train, y_test, iris.feature_names, iris.target_names

def tune_decision_tree(X_train, y_train):
    """Performs hyperparameter tuning using GridSearchCV."""
    param_grid = {
        'criterion': ['gini', 'entropy'],
        'max_depth': [None, 3, 5, 7, 10],
        'min_samples_split': [2, 5, 10]
    }
    
    dtree = DecisionTreeClassifier(random_state=42)
    grid_search = GridSearchCV(dtree, param_grid, cv=5, scoring='accuracy')
    grid_search.fit(X_train, y_train)
    
    return grid_search.best_estimator_, grid_search.best_params_

def visualize_results(model, X_test, y_test, feature_names, target_names):
    """Visualizes the Decision Tree and the Confusion Matrix."""
    # 1. Plot the Tree
    plt.figure(figsize=(20, 10))
    plot_tree(model, feature_names=feature_names, class_names=target_names, filled=True, rounded=True)
    plt.title("Decision Tree Visualization (Tuned Model)", fontsize=20)
    plt.show()

    # 2. Confusion Matrix
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
    plt.title('Confusion Matrix', fontsize=15)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()

def main():
    print("--- Experiment 06: Decision Tree & Parameter Tuning ---")
    
    # 1. Load Data
    X_train, X_test, y_train, y_test, feature_names, target_names = load_data()
    print(f"Iris Dataset loaded. Features: {feature_names}\n")
    
    # 2. Tuning
    print("Performing Hyperparameter Tuning using GridSearch...")
    best_model, best_params = tune_decision_tree(X_train, y_train)
    print(f"Best Parameters found: {best_params}\n")
    
    # 3. Evaluation
    y_pred = best_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Model Accuracy on Test Set: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))
    
    # 4. Visualization
    visualize_results(best_model, X_test, y_test, feature_names, target_names)

if __name__ == "__main__":
    main()
