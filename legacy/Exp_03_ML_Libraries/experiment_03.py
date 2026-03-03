import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# 1. DATA INGESTION & PREPARATION (Pandas)
# Creating a professional synthetic dataset
np.random.seed(42)
data = {
    'YearsExperience': np.random.normal(5, 2, 50).clip(0, 15),
    'Salary': [0] * 50
}
# Salary = 30000 + (Experience * 5000) + Noise
data['Salary'] = 30000 + (data['YearsExperience'] * 5000) + np.random.normal(0, 2000, 50)

df = pd.DataFrame(data)

def run_ml_pipeline(dataframe):
    print("--- PANDAS: Dataset Insights ---")
    print(dataframe.head())
    print("\nSummary Statistics:")
    print(dataframe.describe())

    # 2. EXPLORATORY DATA ANALYSIS (Matplotlib)
    plt.figure(figsize=(12, 5))

    # Subplot 1: Distribution
    plt.subplot(1, 2, 1)
    plt.hist(dataframe['Salary'], bins=10, color='skyblue', edgecolor='black')
    plt.title('Salary Distribution')
    plt.xlabel('Salary')

    # Subplot 2: Regression Trend
    plt.subplot(1, 2, 2)
    plt.scatter(dataframe['YearsExperience'], dataframe['Salary'], color='gray', alpha=0.6)
    plt.title('Experience vs Salary (Raw Data)')
    plt.xlabel('Years of Experience')
    plt.ylabel('Salary')
    
    plt.tight_layout()
    plt.show()

    # 3. MODELING (Scikit-Learn)
    X = dataframe[['YearsExperience']]
    y = dataframe['Salary']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # 4. MODEL EVALUATION VISUALIZATION
    plt.figure(figsize=(8, 5))
    plt.scatter(X_test, y_test, color='blue', label='Actual Data')
    plt.plot(X_test, y_pred, color='red', linewidth=2, label='Regression Line')
    plt.title('Model Prediction Accuracy')
    plt.xlabel('Experience')
    plt.ylabel('Salary')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.show()

if __name__ == "__main__":
    run_ml_pipeline(df)