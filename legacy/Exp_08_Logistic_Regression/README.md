# Experiment 08: Logistic Regression

## 🎯 Aim

To implement Logistic Regression using Scikit-Learn for a binary classification task and evaluate its performance using standard metrics.

## 💡 Theory

### 1. Logistic Regression Overview

Despite its name, Logistic Regression is a classification algorithm. it is used to predict the probability of a categorical dependent variable. In binary logistic regression, the dependent variable is binary (e.g., 0 or 1, Yes or No).

- **Sigmoid Function**: Unlike Linear Regression, Logistic Regression uses the logistic (sigmoid) function to map predicted values to probabilities between 0 and 1.
  $$\sigma(z) = \frac{1}{1 + e^{-z}}$$
  Where $z = \beta_0 + \beta_1 x_1 + ... + \beta_n x_n$.

### 2. Decision Boundary

A threshold (usually 0.5) is used to map the probability to a class. If $P(y=1) \ge 0.5$, then class 1, else class 0.

### 3. Evaluation Metrics for Classification

- **Accuracy**: (TP + TN) / Total
- **Precision**: TP / (TP + FP)
- **Recall**: TP / (TP + FN)
- **F1-Score**: Harmonic mean of Precision and Recall.
- **ROC-AUC**: Area Under the Receiver Operating Characteristic curve.

## 📊 Dataset

We use a synthetic dataset representing "User Ad Clicks" based on Age and Estimated Salary.

## 📝 Implementation Details

- **Preprocessing**: Feature scaling using `StandardScaler`.
- **Model**: `LogisticRegression` from `sklearn.linear_model`.
- **Visualization**:
  - Decision Boundary (Training vs Test set).
  - Confusion Matrix.
  - ROC Curve.

## 📈 Expected Output

A classification report highlighting the model's accuracy and a visual representation of the decision boundary separating the two classes.
