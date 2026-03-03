import sys
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Root path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.exp_06_decision_tree.core import DecisionTreeModel
from src.utils.data_loader import load_classification_data
from src.utils.logger import setup_logger
from src.utils.plotting import set_style, save_plot

logger = setup_logger("Exp_06_Main")

def run_experiment():
    try:
        set_style()
        logger.info("Starting Experiment 06: Decision Tree classification & Tuning")
        
        # 1. Load Data
        X, y, target_names = load_classification_data("iris")
        
        # 2. Train and Tune
        dt_wrapper = DecisionTreeModel()
        results = dt_wrapper.tune_and_fit(X, y)
        
        # 3. Print Results
        print(f"\n {' DECISION TREE PERFORMANCE ':=^50}")
        print(f"Best Params: {results['best_params']}")
        print(f"Test Accuracy: {results['accuracy']:.4f}")
        print("-" * 50)
        
        # 4. Visualization: Tree Structure
        dt_wrapper.visualize_tree(feature_names=X.columns, class_names=target_names, filename="exp_06_tree_plot.png")
        
        # 5. Visualization: Confusion Matrix
        plt.figure(figsize=(8, 6))
        sns.heatmap(results['cm'], annot=True, fmt='d', cmap='Blues', 
                    xticklabels=target_names, yticklabels=target_names)
        plt.title("Confusion Matrix: Decision Tree")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        save_plot("exp_06_confusion_matrix.png", folder="output/exp_06")
        plt.show()
        
    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    run_experiment()
