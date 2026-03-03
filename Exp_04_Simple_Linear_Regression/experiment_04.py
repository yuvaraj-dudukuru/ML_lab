import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

class SimpleLinearRegression:
    """
    A professional implementation of Simple Linear Regression using 
    the Ordinary Least Squares (OLS) method.
    """
    def __init__(self):
        self.slope = None
        self.intercept = None
        self.r2_score = None
        self.mse = None

    def fit(self, x, y):
        """
        Calculates the slope and intercept using the OLS formula.
        """
        n = len(x)
        x_mean = np.mean(x)
        y_mean = np.mean(y)
        
        # Calculate B1 (Slope)
        num = np.sum((x - x_mean) * (y - y_mean))
        den = np.sum((x - x_mean)**2)
        
        self.slope = num / den
        self.intercept = y_mean - (self.slope * x_mean)
        
        # Calculate Evaluation Metrics
        y_pred = self.predict(x)
        self.mse = np.mean((y - y_pred)**2)
        
        ss_res = np.sum((y - y_pred)**2)
        ss_tot = np.sum((y - y_mean)**2)
        self.r2_score = 1 - (ss_res / ss_tot)
        
        return self

    def predict(self, x):
        """Predicts output for given input x."""
        return self.intercept + self.slope * x

def visualize_results(x, y, y_pred, model):
    """Generates professional plots for the regression model."""
    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    
    # Scatter plot for actual data
    plt.scatter(x, y, color='blue', label='Actual Data', s=60, alpha=0.7)
    
    # Line plot for predictions
    plt.plot(x, y_pred, color='red', linewidth=2, label='Regression Line')
    
    plt.title('Simple Linear Regression: Salary vs Experience', fontsize=15)
    plt.xlabel('Years of Experience', fontsize=12)
    plt.ylabel('Salary ($)', fontsize=12)
    
    # Annotation for the equation
    equation_text = f"y = {model.intercept:.2f} + {model.slope:.2f}x"
    plt.annotate(equation_text, xy=(0.05, 0.9), xycoords='axes fraction', 
                 fontsize=12, color='darkred', fontweight='bold')
    
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

def main():
    print("Experiment 04: Simple Linear Regression Implementation")
    print("=====================================================")
    
    # 1. Dataset (Years of Experience vs Salary)
    X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    Y = np.array([45000, 50000, 60000, 80000, 110000, 150000, 190000, 230000, 260000, 300000])
    
    # 2. Model Training
    model = SimpleLinearRegression()
    model.fit(X, Y)
    
    # 3. Prediction
    Y_pred = model.predict(X)
    
    # 4. Print Results
    print(f"Model Parameters:")
    print(f"  Intercept (B0): {model.intercept:.4f}")
    print(f"  Slope (B1):     {model.slope:.4f}")
    print(f"\nModel Evaluation:")
    print(f"  Mean Squared Error (MSE): {model.mse:.4f}")
    print(f"  R-Squared Score (R2):    {model.r2_score:.4f}")
    
    # 5. Visualization
    visualize_results(X, Y, Y_pred, model)

if __name__ == "__main__":
    main()
