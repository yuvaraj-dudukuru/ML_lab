import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

def load_and_preprocess_data():
    """Loads the California housing dataset and splits it into train/test sets."""
    housing = fetch_california_housing()
    df = pd.DataFrame(housing.data, columns=housing.feature_names)
    df['Price'] = housing.target
    
    X = df.drop('Price', axis=1)
    y = df['Price']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Feature Scaling: Linear Regression can benefit from scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, X.columns

def train_and_evaluate(X_train, X_test, y_train, y_test):
    """Trains the Multiple Linear Regression model and returns metrics."""
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    metrics = {
        'mse': mean_squared_error(y_test, y_pred),
        'mae': mean_absolute_error(y_test, y_pred),
        'r2': r2_score(y_test, y_pred)
    }
    
    return model, y_pred, metrics

def visualize_performance(y_test, y_pred):
    """Visualizes the actual vs predicted house prices."""
    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    
    plt.scatter(y_test, y_pred, color='navy', alpha=0.5, label='Predicted vs Actual')
    
    # Perfect Prediction Line
    max_val = max(y_test.max(), y_pred.max())
    min_val = min(y_test.min(), y_pred.min())
    plt.plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--', linewidth=2, label='Ideal Prediction')
    
    plt.title('Multiple Linear Regression: Actual vs Predicted House Prices', fontsize=15)
    plt.xlabel('Actual Price (in 100k)', fontsize=12)
    plt.ylabel('Predicted Price (in 100k)', fontsize=12)
    plt.legend()
    plt.show()

def main():
    print("--- Experiment 05: Multiple Linear Regression (House Prices) ---")
    
    # 1. Load Data
    X_train, X_test, y_train, y_test, features = load_and_preprocess_data()
    print(f"Dataset loaded. Features: {list(features)}")
    print(f"Training set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}\n")
    
    # 2. Train and Evaluate
    model, y_pred, metrics = train_and_evaluate(X_train, X_test, y_train, y_test)
    
    # 3. Print Results
    print("Model Parameters:")
    print(f"  Intercept: {model.intercept_:.4f}")
    # Show coefficients for features
    coeff_df = pd.DataFrame(model.coef_, features, columns=['Coefficient'])
    print("\nCoefficients:")
    print(coeff_df)
    
    print("\nModel Evaluation Metrics:")
    print(f"  Mean Squared Error (MSE):    {metrics['mse']:.4f}")
    print(f"  Mean Absolute Error (MAE):   {metrics['mae']:.4f}")
    print(f"  R-Squared Score (R2):       {metrics['r2']:.4f}")
    
    # 4. Visualize
    visualize_performance(y_test, y_pred)

if __name__ == "__main__":
    main()
