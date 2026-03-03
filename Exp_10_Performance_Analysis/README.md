# Experiment 10: Performance Analysis of Classification Algorithms (Mini Project)

## 🎯 Aim

To perform a comparative performance analysis of various classification algorithms (Logistic Regression, KNN, and Decision Tree) on a specific dataset and identify the most suitable model based on multiple evaluation metrics.

## 💡 Theory

### 1. Comparative Analysis

In real-world machine learning tasks, no single algorithm works best for every problem (No Free Lunch Theorem). Performance analysis involves:

- **Consistent Testing**: Using the same training and testing splits for all models.
- **Multi-metric Evaluation**: Comparing models not just on Accuracy, but also on Precision, Recall, and F1-Score, especially for imbalanced datasets.
- **Inference Speed**: Considering how long a model takes to train and predict (important for real-time applications).

### 2. Algorithms Compared

1. **Logistic Regression**: Linear model for binary/multiclass classification.
2. **K-Nearest Neighbors (KNN)**: Instance-based, non-parametric method.
3. **Decision Tree**: Rule-based hierarchical splitting model.
4. **Random Forest (Optional)**: An ensemble method of multiple decision trees for improved robustness.

## 📊 Dataset

We use the **Wine Recognition Dataset**, which contains the results of a chemical analysis of wines grown in the same region in Italy by three different cultivators. It features 13 different constituents found in each of the three types of wines.

## 📝 Implementation Details

- **Unified Pipeline**: Automation of the training and evaluation process for multiple models.
- **Metrics Tracked**: Accuracy, Precision, Recall, and F1-Score.
- **Visualization**:
  - A comparative bar chart showing all metrics for all models.
  - Discussion on which model performed best and why.

## 📈 Expected Output

A comprehensive table summarizing the performance of each algorithm and a visualization that clearly identifies the winner for this specific dataset.
