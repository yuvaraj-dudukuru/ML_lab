# Experiment 06: Decision Tree and Parameter Tuning

## 🎯 Aim

To implement a Decision Tree classifier using Scikit-Learn and perform hyperparameter tuning to optimize model performance.

## 💡 Theory

### 1. Decision Tree Overview

A Decision Tree is a non-parametric supervised learning method used for classification and regression. The goal is to create a model that predicts the value of a target variable by learning simple decision rules inferred from the data features.

- **Root Node**: The top-most node representing the best predictor.
- **Splitting Criteria**:
  - **Gini Impurity**: A measure of how often a randomly chosen element from the set would be incorrectly labeled.
  - **Entropy (Information Gain)**: Measures the reduction in uncertainty after a dataset is split on an attribute.

### 2. Parameter Tuning (Hyperparameters)

Decision Trees are prone to overfitting. We can control this using hyperparameters:

- `max_depth`: The maximum depth of the tree.
- `min_samples_split`: The minimum number of samples required to split an internal node.
- `criterion`: 'gini' or 'entropy'.

### 3. Grid Search CV

`GridSearchCV` is a process that performs hyperparameter tuning in order to determine the optimal values for a given model. It exhaustively considers all parameter combinations.

## 📊 Dataset

We use the **Iris Dataset**, a classic multi-class classification dataset containing measurements of three species of iris flowers.

## 📝 Implementation Details

- **Model**: `DecisionTreeClassifier` from `sklearn.tree`.
- **Tuning**: `GridSearchCV` to find the best `max_depth` and `criterion`.
- **Evaluation**: Accuracy score and Confusion Matrix.
- **Visualization**: Plotting the actual decision tree structure.

## 📈 Expected Output

The best-found parameters, the accuracy of the tuned model, and a visualization of the decision tree.
