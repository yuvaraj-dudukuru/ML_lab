import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Root path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.exp_08_logistic_regression.core import LogisticRegressionModel
from src.utils.data_loader import load_classification_data
from src.utils.logger import setup_logger
from src.utils.plotting import set_style, save_plot

logger = setup_logger("Exp_08_Main")

def run_experiment():
    try:
        set_style()
        logger.info("Starting Experiment 08: Logistic Regression")
        
        # 1. Load Data (Simplified 2-feature subset for boundary visualization)
        X, y, target_names = load_classification_data("cancer")
        X = X.iloc[:, :2] # Use first 2 features for 2D visualization
        
        # 2. Train
        lr_wrapper = LogisticRegressionModel()
        X_test_scaled, y_test, y_pred, y_prob = lr_wrapper.train(X, y)
        
        # 3. ROC Curve
        roc_data = lr_wrapper.get_roc_data(y_test, y_prob)
        
        plt.figure(figsize=(10, 6))
        plt.plot(roc_data['fpr'], roc_data['tpr'], color='darkorange', lw=2, label=f'ROC (AUC = {roc_data["auc"]:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', linestyle='--')
        plt.title('Receiver Operating Characteristic (ROC)')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.legend()
        save_plot("exp_08_roc_curve.png", folder="output/exp_08")
        plt.show()
        
        # 4. Decision Boundary
        from matplotlib.colors import ListedColormap
        X_set, y_set = X_test_scaled, y_test
        X1, X2 = np.meshgrid(np.arange(X_set[:, 0].min() - 1, X_set[:, 0].max() + 1, 0.02),
                             np.arange(X_set[:, 1].min() - 1, X_set[:, 1].max() + 1, 0.02))
        
        plt.figure(figsize=(10, 6))
        plt.contourf(X1, X2, lr_wrapper.model.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape),
                     alpha=0.3, cmap=ListedColormap(('salmon', 'lightgreen')))
        plt.scatter(X_set[y_set == 0, 0], X_set[y_set == 0, 1], c='red', label=target_names[0])
        plt.scatter(X_set[y_set == 1, 0], X_set[y_set == 1, 1], c='green', label=target_names[1])
        plt.title('Logistic Regression Decision Boundary (Test Set)')
        plt.legend()
        save_plot("exp_08_decision_boundary.png", folder="output/exp_08")
        plt.show()
        
    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    run_experiment()
