import sys
import os

# Root path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.exp_05_multiple_regression.core import MultipleLinearRegressionModel
from src.utils.data_loader import load_regression_data
from src.utils.logger import setup_logger
from src.utils.plotting import set_style, save_plot
import matplotlib.pyplot as plt
import seaborn as sns

logger = setup_logger("Exp_05_Main")

def run_experiment():
    try:
        set_style()
        logger.info("Starting Experiment 05: Multiple Linear Regression (House Price Prediction)")
        
        # 1. Load Data
        X, y = load_regression_data()
        
        # 2. Train and Evaluate
        model_wrapper = MultipleLinearRegressionModel()
        results = model_wrapper.train_and_evaluate(X, y)
        
        # 3. Print Report
        print(f"\n {' HOUSE PRICE PREDICTION METRICS ':=^50}")
        for k, v in results['metrics'].items():
            print(f"{k:25}: {v:.4f}")
        print("="*50)
        
        # 4. Visualization: Actual vs Predicted
        plt.figure(figsize=(10, 6))
        plt.scatter(results['y_test'], results['y_pred'], alpha=0.5, color='teal')
        plt.plot([y.min(), y.max()], [y.min(), y.max()], color='red', linestyle='--', lw=2)
        plt.title('Actual vs Predicted House Prices')
        plt.xlabel('Actual Price')
        plt.ylabel('Predicted Price')
        
        save_plot("exp_05_actual_vs_predicted.png", folder="output/exp_05")
        plt.show()
        
    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    run_experiment()
