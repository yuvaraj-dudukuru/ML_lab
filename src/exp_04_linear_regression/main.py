import sys
import os
import numpy as np

# Root path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.exp_04_linear_regression.core import SimpleLinearRegressionScratch
from src.utils.logger import setup_logger
from src.utils.plotting import set_style, save_plot
import matplotlib.pyplot as plt
import seaborn as sns

logger = setup_logger("Exp_04_Main")

def run_experiment():
    try:
        set_style()
        logger.info("Starting Experiment 04: Simple Linear Regression (from scratch)")
        
        # Synthetic data: Salary vs Experience
        X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        y = np.array([45000, 50000, 60000, 80000, 110000, 150000, 190000, 230000, 260000, 300000])
        
        model = SimpleLinearRegressionScratch()
        model.fit(X, y)
        metrics = model.evaluate(X, y)
        y_pred = model.predict(X)
        
        print(f"\n {' MODEL METRICS ':=^50}")
        for k, v in metrics.items():
            print(f"{k:20}: {v:.4f}")
        print("=" * 50)
        
        # Visualization
        plt.figure(figsize=(10, 6))
        plt.scatter(X, y, color='blue', label='Actual Data')
        plt.plot(X, y_pred, color='red', label='Regression Line')
        plt.title('Simple Linear Regression (Scratch): Salary vs Experience')
        plt.xlabel('Years of Experience')
        plt.ylabel('Salary')
        plt.legend()
        
        save_plot("exp_04_regression_scratch.png", folder="output/exp_04")
        plt.show()
        
    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    run_experiment()
